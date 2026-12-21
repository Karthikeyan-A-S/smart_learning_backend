"""Standalone local PDF-to-lesson API."""
import json
import os
import shutil
import subprocess
import tempfile
import threading
import uuid
from typing import Literal

Provider = Literal["gemini", "groq"]
from pathlib import Path
from contextlib import asynccontextmanager

from pydantic import BaseModel, Field
from dotenv import load_dotenv
from fastapi import APIRouter, Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response

import jobs
import classroom
import circuits
import hashlib
import fitz
from tracing import trace, review_data


@asynccontextmanager
async def lifespan(app):
    load_dotenv(jobs.ROOT/".env")
    jobs.initialize()
    classroom.initialize()
    scratch = jobs.DATA / "tmp"
    scratch.mkdir(exist_ok=True)
    tempfile.tempdir = str(scratch)
    stop = threading.Event()
    worker = threading.Thread(target=jobs.work, args=(stop,), daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join()


app = FastAPI(title="Smart circuit lab backend", lifespan=lifespan)


tools = APIRouter()


def store_image(file, folder):
    signature = file.file.read(8)
    file.file.seek(0)
    if signature == b"\x89PNG\r\n\x1a\n":
        suffix = ".png"
    elif signature.startswith(b"\xff\xd8\xff"):
        suffix = ".jpg"
    else:
        raise HTTPException(415, "Upload a PNG or JPEG circuit image.")
    image = folder / ("circuit" + suffix)
    with image.open("wb") as dest:
        shutil.copyfileobj(file.file, dest)
    try:
        fitz.Pixmap(str(image))
    except (fitz.mupdf.FzErrorBase, RuntimeError, ValueError) as exc:
        raise HTTPException(400, "The circuit image could not be decoded.") from exc
    return image


@tools.post("/image-jobs", status_code=202)
def enqueue_image(file: UploadFile = File(...)):
    job = str(uuid.uuid4())
    folder = jobs.DATA / job
    folder.mkdir()
    try:
        image = store_image(file, folder)
        info = dict(name=file.filename or image.name, source=image.name)
        classroom.register_job(job,info["name"],"image")
        with jobs.database() as db:
            db.execute("INSERT INTO jobs(id) VALUES(?)",(job,))
            db.execute("INSERT INTO checkpoints VALUES(?,?,?)",(job,"image",json.dumps(info)))
    except Exception:
        shutil.rmtree(folder)
        raise
    return dict(job_id=job, status="queued", name=info["name"])


@tools.get("/image-jobs")
def image_jobs():
    with jobs.database() as db:
        rows = db.execute("SELECT id AS job_id,status,error,payload FROM jobs JOIN checkpoints "
                          "ON job=id WHERE name='image' ORDER BY jobs.rowid").fetchall()
    return classroom.filter_images([dict(job_id=r["job_id"],status=r["status"],name=json.loads(r["payload"])["name"],
                 error="Tracing failed. Retry or check the source image." if r["error"] else None) for r in rows])


@tools.get("/image-jobs/{job}/source")
def image_source(job: str):
    return FileResponse(jobs.DATA / job / payload(job,"image")["source"])


@tools.post("/circuits/netlist", summary="Trace a circuit image")
def circuit_netlist(file: UploadFile = File(...), review: bool = False):
    """Upload a PNG or JPEG. Returns the simulator netlist or a needs_review result."""
    with tempfile.TemporaryDirectory(dir=jobs.DATA) as temp:
        folder = Path(temp)
        image = store_image(file,folder)
        try:
            traced = trace({"id":"circuit"}, folder, image_path=image)
            if review:
                image_id = "image-" + hashlib.sha256(image.read_bytes()).hexdigest()
                return dict(traced["netlist"], review=traced["review"], circuit_id=image_id)
            return traced["netlist"]
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(504, "Circuit tracing timed out.") from exc
        except (RuntimeError, OSError, subprocess.CalledProcessError) as exc:
            raise HTTPException(503, "Circuit tracing is unavailable.") from exc


@tools.post("/jobs", status_code=202)
def upload(file: UploadFile = File(...), provider: Literal["gemini", "groq", "none"] = "gemini"):
    if b"%PDF-" not in file.file.read(1024):
        raise HTTPException(400, "Upload a PDF document.")
    file.file.seek(0)
    job = str(uuid.uuid4())
    folder = jobs.DATA / job
    folder.mkdir()
    try:
        classroom.register_job(job,Path(file.filename or "Manual").stem,"pdf")
        with (folder/"upload.pdf").open("xb") as dest:
            shutil.copyfileobj(file.file,dest)
            dest.flush()
            os.fsync(dest.fileno())
        with jobs.database() as db:
            db.execute("INSERT INTO jobs(id) VALUES(?)",(job,))
            db.execute("INSERT INTO checkpoints VALUES(?,?,?)",(job,"provider",json.dumps(provider)))
    except Exception:
        shutil.rmtree(folder)
        raise
    return dict(job_id=job,status="queued",status_url=f"/jobs/{job}",result_url=f"/jobs/{job}/result")


@tools.get("/jobs/{job}")
def status(job: str):
    with jobs.database() as db:
        row = db.execute("SELECT id AS job_id,status,stage,completed,total,error FROM jobs WHERE id=?",(job,)).fetchone()
    if not row:
        raise HTTPException(404,"Unknown job.")
    state = dict(row)
    if state["status"] == "failed":
        with jobs.database() as db:
            provider = db.execute("SELECT payload FROM checkpoints WHERE job=? AND name='provider'", (job,)).fetchone()
        if provider:
            state["provider"] = json.loads(provider[0])
    return state


def payload(job, name):
    with jobs.database() as db:
        row = db.execute("SELECT payload FROM checkpoints WHERE job=? AND name=?", (job,name)).fetchone()
    if not row:
        raise HTTPException(404,"Artifact unavailable.")
    return json.loads(row[0])


def reviewed_payload(job, name):
    data = payload(job, name)
    # Older jobs stored the geometry alongside the overlay only.
    assets = None
    for exp in data["experiments"]:
        for fig in exp["figures"]:
            if fig.get("kind") != "circuit" or "graph" in (fig.get("review") or {}) or not fig.get("overlay_url"):
                continue
            if assets is None:
                assets = payload(job, "artifacts")
            overlay = assets.get(fig["id"]+"-overlay")
            if overlay:
                try:
                    path = (jobs.DATA/job/overlay).with_name("result.json")
                    fig.update(review_data(json.loads(path.read_text(encoding="utf8"))))
                except (OSError, ValueError, KeyError, TypeError):
                    continue
        exp["figures"] = [f for f in exp["figures"] if f.get("component_count") != 0]
    data["experiments"]=jobs.separate_diagrams(data["experiments"])
    return data


@tools.get("/jobs/{job}/result")
def result(job: str):
    state = status(job)
    if state["status"] == "failed":
        return JSONResponse(state,status_code=409)
    if state["status"] != "succeeded":
        return JSONResponse(state,status_code=202)
    with jobs.database() as db:
        image = db.execute("SELECT payload FROM checkpoints WHERE job=? AND name='image_result'",(job,)).fetchone()
    return json.loads(image[0]) if image else reviewed_payload(job,"result")


@tools.delete("/jobs/{job}")
def delete_job(job: uuid.UUID):
    key = str(job)
    folder = jobs.DATA / key
    with jobs.database() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT status FROM jobs WHERE id=?", (key,)).fetchone()
        if not row:
            raise HTTPException(404,"Unknown job.")
        if row[0]=="running":
            raise HTTPException(409,"Wait for processing to finish before deleting.")
        if folder.exists():
            if folder.resolve().parent != jobs.DATA.resolve() or folder.is_symlink() or folder.is_junction():
                raise HTTPException(409,"Invalid upload folder.")
            shutil.rmtree(folder)
        db.execute("DELETE FROM checkpoints WHERE job=?", (key,))
        db.execute("DELETE FROM jobs WHERE id=?", (key,))
    if classroom.identity.get():
        with classroom.engine.begin() as db:
            classroom.query(db,"DELETE FROM documents WHERE job=:j",j=key)
    return {"deleted":key}


@tools.get("/jobs/{job}/artifacts/{artifact_id}")
def artifact(job: str, artifact_id: str):
    filename = payload(job,"artifacts").get(artifact_id)
    if not filename:
        raise HTTPException(404,"Unknown artifact.")
    return FileResponse(jobs.DATA/job/filename,media_type="image/png")


@tools.post("/jobs/{job}/retry", status_code=202)
def retry(job: str, provider: Literal["gemini", "groq", "none"] | None = None):
    with jobs.database() as db:
        updated = db.execute("UPDATE jobs SET status='queued', stage='retry', error=NULL, completed=NULL, total=NULL "
                             "WHERE id=? AND status='failed'", (job,))
        if not updated.rowcount:
            raise HTTPException(409, "Only failed jobs can be retried.")
        if provider:
            db.execute("INSERT OR REPLACE INTO checkpoints VALUES(?,?,?)",(job,"provider",json.dumps(provider)))
    return {"job_id":job, "status":"queued"}


@tools.get("/jobs/{job}/figures")
def figures(job: str):
    return reviewed_payload(job, "figures")


def change_lesson(job, index=None, provider=None, revision=None):
    if status(job)["status"]!="succeeded":
        raise HTTPException(409,"Wait for processing to finish or retry the job.")
    data = reviewed_payload(job,"result")
    entries = data["experiments"]
    if index is not None and not 0 <= index < len(entries):
        raise HTTPException(404,"Unknown diagram.")
    previous = data.get("lesson_revision",0)
    if revision is not None and revision != previous:
        raise HTTPException(409, "Lessons changed. Reload the PDF before trying again.")
    if provider:
        item = entries[index]
        context = {k:v for k,v in item.items() if k not in ("lesson","lesson_provider","lesson_model","lesson_error")}
        context["figures"] = [dict(f) for f in item["figures"]]
        with jobs.database() as db:
            for f in context["figures"]:
                if f["kind"]!="circuit":
                    continue
                key=f"jobs-{job}-artifacts-{f['id']}"
                row=db.execute("SELECT netlist FROM circuit_versions WHERE id=? ORDER BY revision DESC LIMIT 1",(key,)).fetchone()
                account = classroom.identity.get()
                if account:
                    with classroom.engine.connect() as pg:
                        latest=classroom.query(pg,"SELECT netlist FROM netlists WHERE owner=:u AND id=:i ORDER BY revision DESC LIMIT 1",u=account["id"],i=key).scalar()
                else:
                    latest=json.loads(row[0]) if row else None
                if latest:
                    f.update(netlist=latest,assumptions=[],component_labels={},review_status="ready")
        source,selected,controls=jobs.observation(context["figures"])
        context.update(observation_source=source,figure_ref=selected["id"] if selected else None,available_controls=controls)
        model=jobs.model_for(provider)
        try:
            lesson=jobs.generate(context,model,provider)
        except (ValueError,RuntimeError,KeyError,IndexError) as exc:
            raise HTTPException(502,str(exc)) from exc
        item.pop("lesson_error",None)
        item.update(lesson=lesson,lesson_provider=provider,lesson_model=model,
                    observation_source=source,figure_ref=context["figure_ref"],available_controls=controls)
    else:
        for item in entries if index is None else [entries[index]]:
            for field in ("lesson","lesson_model","lesson_provider","lesson_error"):
                item.pop(field,None)
    return save_experiments(job,data,previous)


@tools.patch("/jobs/{job}/experiments/{index}")
@tools.delete("/jobs/{job}/experiments/{index}")
def edit_experiment(job: str,index: int,revision: int,request: Request,name: str = ""):
    if status(job)["status"]!="succeeded":
        raise HTTPException(409,"Finish processing before editing experiments.")
    data = reviewed_payload(job,"result")
    entries = data["experiments"]
    if not 0 <= index < len(entries):
        raise HTTPException(404,"Unknown experiment.")
    if request.method=="DELETE":
        if len(entries)==1 and not any(f["kind"]=="circuit" for f in entries[index]["figures"]):
            raise HTTPException(409,"Delete the manual to remove its last experiment.")
        entries.pop(index)
    else:
        name=name.strip()
        if not 1 <= len(name) <= 120:
            raise HTTPException(400,"Use an experiment name of 1 to 120 characters.")
        entries[index]["display_name"]=name
    return save_experiments(job,data,revision)


@tools.get("/jobs/{job}/pages/{number}")
def source_page(job: uuid.UUID, number: int):
    pdf = jobs.DATA / str(job) / "upload.pdf"
    if not pdf.is_file():
        raise HTTPException(404, "Manual unavailable.")
    with fitz.open(pdf) as doc:
        if not 1 <= number <= len(doc):
            raise HTTPException(404, "Unknown page.")
        page = doc[number-1]
        scale = min(2, 2000 / max(page.rect.width, page.rect.height))
        return Response(page.get_pixmap(matrix=fitz.Matrix(scale,scale)).tobytes("png"),
                        media_type="image/png")


@tools.post("/jobs/{job}/experiments/{index}/diagrams")
def attach_diagram(job: uuid.UUID, index: int, revision: int, file: UploadFile = File(...)):
    job = str(job)
    if status(job)["status"] != "succeeded":
        raise HTTPException(409, "Wait for processing to finish.")
    data = reviewed_payload(job, "result")
    entries = data["experiments"]
    if not 0 <= index < len(entries):
        raise HTTPException(404, "Unknown section.")
    if data.get("lesson_revision",0) != revision:
        raise HTTPException(409, "Reload the manual before adding a diagram.")
    section = entries[index]
    folder = jobs.DATA/job
    key = "attached-" + uuid.uuid4().hex
    target = folder/key
    target.mkdir()
    try:
        image = store_image(file, target)
        # Use PNG for the artifact endpoint even when given a JPEG.
        if image.suffix != ".png":
            pix = fitz.Pixmap(str(image))
            image = target/"source.png"
            fitz.Pixmap(fitz.csRGB, pix).save(str(image))
        fig = dict(id=key, kind="circuit", caption=Path(file.filename or "Circuit").stem[:120],
                   attached=True, page=section["pages"][0], image_url=f"/jobs/{job}/artifacts/{key}")
        try:
            result = trace(fig, target, image_path=image)
        except (RuntimeError,OSError,subprocess.SubprocessError) as exc:
            raise HTTPException(503, "Tracing failed. Check the local tracing service and try again.") from exc
        if result.get("component_count") == 0:
            raise HTTPException(422, "No components detected. Try a closer, clearer image.")
        assets = payload(job,"artifacts")
        assets[key] = str(image.relative_to(folder))
        if "overlay_path" in result:
            assets[key+"-overlay"] = str(Path(key)/result.pop("overlay_path"))
            fig["overlay_url"] = fig["image_url"]+"-overlay"
        fig.update(result)
        fig["review_status"] = fig["netlist"].get("status","ready")
        source, _, controls = jobs.observation([fig])
        entries.append(dict(title=section["title"], pages=section["pages"], text=section["text"],
                            figures=[fig], diagram_caption=fig["caption"], figure_ref=key,
                            available_controls=controls, observation_source=source,
                            web_sources=[], search_status="disabled"))
        return save_experiments(job,data,revision,assets)
    except Exception:
        shutil.rmtree(target,ignore_errors=True)
        raise


def save_experiments(job,data,previous,assets=None):
    data["lesson_revision"]=previous+1
    with jobs.database() as db:
        db.execute("BEGIN IMMEDIATE")
        current=db.execute("SELECT payload FROM checkpoints WHERE job=? AND name='result'",(job,)).fetchone()
        if not current or json.loads(current[0]).get("lesson_revision",0)!=previous:
            raise HTTPException(409,"Lessons changed. Reload the PDF before trying again.")
        db.execute("UPDATE checkpoints SET payload=? WHERE job=? AND name='result'",(json.dumps(data),job))
        if assets is not None:
            db.execute("UPDATE checkpoints SET payload=? WHERE job=? AND name='artifacts'",(json.dumps(assets),job))
        # Completed jobs use the result document. Retire stale generation caches.
        db.execute("DELETE FROM checkpoints WHERE job=? AND name LIKE 'pdf_lesson:%'",(job,))
    return data


class WrittenLesson(BaseModel):
    title: str = Field(max_length=160)
    content: str = Field(max_length=100000)


@tools.put("/jobs/{job}/lessons/{index}")
def write_lesson(job: str, index: int, revision: int, lesson: WrittenLesson):
    if status(job)["status"] != "succeeded":
        raise HTTPException(409, "Wait for processing to finish.")
    data = reviewed_payload(job, "result")
    if not 0 <= index < len(data["experiments"]):
        raise HTTPException(404, "Unknown diagram.")
    title, content = lesson.title.strip(), lesson.content.strip()
    if not title or not content:
        raise HTTPException(400, "Enter a lesson title and content.")
    item = data["experiments"][index]
    item.pop("lesson_error", None)
    item.pop("lesson_model", None)
    item.update(lesson=dict(title=title, content=content), lesson_provider="manual")
    return save_experiments(job, data, revision)


@tools.post("/jobs/{job}/lessons/{index}")
def generate_lesson(job: str,index: int,provider: Provider,revision: int | None = None):
    return change_lesson(job,index,provider,revision)


@tools.delete("/jobs/{job}/lessons/{index}")
def delete_lesson(job: str,index: int,revision: int | None = None):
    return change_lesson(job,index,revision=revision)


@tools.delete("/jobs/{job}/lessons")
def delete_pdf_lessons(job: str,revision: int | None = None):
    return change_lesson(job,revision=revision)


@tools.post("/circuits/orientation")
def check_orientation(label: str, file: UploadFile = File(...),
                      mode: Literal["gray","contrast","binary"]="gray"):
    from smart_pipeline.confidence import MIN_CONFIDENCE
    if label not in MIN_CONFIDENCE:
        raise HTTPException(422,"Choose a supported orientation class.")
    payload=file.file.read(8_000_001)
    if len(payload)>8_000_000 or not payload.startswith(b"\x89PNG\r\n\x1a\n"):
        raise HTTPException(422,"Submit a square PNG crop under 8 MB.")
    pipeline=jobs.ROOT/"smart_pipeline"
    python=pipeline/".venv"/("Scripts/python.exe" if os.name=="nt" else "bin/python")
    with circuits.slots:
        try:
            result=subprocess.run([python,"-B",pipeline/"orientation_check.py",label,mode],
                                  input=payload,capture_output=True,timeout=60,check=True)
            return json.loads(result.stdout)
        except subprocess.TimeoutExpired:
            raise HTTPException(504,"Orientation check timed out.")
        except (OSError,subprocess.CalledProcessError,ValueError):
            raise HTTPException(503,"Orientation check failed. Check the crop and local V3 model.")

@app.middleware("http")
async def same_origin(request,call_next):
    if request.method not in ("GET","HEAD","OPTIONS"):
        origin=request.headers.get("origin")
        if request.headers.get("sec-fetch-site")=="cross-site" or (origin and origin not in
            ("https://"+request.headers["host"],"http://"+request.headers["host"])):
            return JSONResponse({"detail":"Cross-site request refused."},403)
    response=await call_next(request)
    response.headers["Cache-Control"]="private, no-store"
    response.headers["X-Content-Type-Options"]="nosniff"
    return response


app.include_router(classroom.router)
app.include_router(tools,dependencies=[Depends(classroom.guard)])
