"""SQLite job queue and restartable processing stages."""
import json
import hashlib
import logging
import os
import sqlite3
import subprocess
from contextlib import closing, contextmanager
from pathlib import Path

from lab_pdf import extract
from lessons import generate, observation
from tracing import ambiguous_wiring, trace

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


@contextmanager
def database():
    DATA.mkdir(exist_ok=True)
    with closing(sqlite3.connect(DATA / "jobs.sqlite3", timeout=20)) as db, db:
        db.row_factory = sqlite3.Row
        yield db


def initialize():
    with database() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, status TEXT NOT NULL DEFAULT 'queued',
            stage TEXT NOT NULL DEFAULT 'upload', completed INTEGER, total INTEGER, error TEXT
        );
        CREATE TABLE IF NOT EXISTS circuit_versions (
            id TEXT NOT NULL, revision INTEGER NOT NULL, netlist TEXT NOT NULL,
            samples INTEGER NOT NULL, saved_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY(id,revision)
        );
        CREATE TABLE IF NOT EXISTS checkpoints (
            job TEXT NOT NULL, name TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(job,name)
        );
        """)
        repair_crossing_reviews(db)


def repair_crossing_reviews(db):
    """Recheck saved backend warnings against the original pipeline export."""
    db.execute("BEGIN IMMEDIATE")
    rows = db.execute("SELECT job,name,payload FROM checkpoints WHERE name LIKE 'trace:%' "
                      "AND payload LIKE '%Ambiguous wire crossing.%'").fetchall()
    for job, name, raw in rows:
        figure = json.loads(raw)
        old = figure.get("netlist", {})
        if old.get("reason") != "Ambiguous wire crossing." or not figure.get("overlay_path"):
            continue
        folder = (DATA / job / figure["overlay_path"]).parent
        try:
            original = json.loads((folder/"netlist.json").read_text(encoding="utf8"))
            analysis = json.loads((folder/"result.json").read_text(encoding="utf8"))
            if original != old.get("candidate") or not original.get("parts") or not original.get("wires") or ambiguous_wiring(analysis):
                continue
        except (OSError, ValueError, KeyError, TypeError):
            continue
        figure["netlist"] = original
        db.execute("UPDATE checkpoints SET payload=? WHERE job=? AND name=?", (json.dumps(figure),job,name))
        row = db.execute("SELECT payload FROM checkpoints WHERE job=? AND name='result'", (job,)).fetchone()
        if row:
            result = json.loads(row[0])
            for exp in result["experiments"]:
                for f in exp["figures"]:
                    if f["id"] == name.removeprefix("trace:").removeprefix("visual3:") and f.get("netlist") == old:
                        f.update(netlist=original, review_status="ready")
            db.execute("UPDATE checkpoints SET payload=? WHERE job=? AND name='result'", (json.dumps(result),job))


def checkpoint(job, name, produce):
    with database() as db:
        row = db.execute("SELECT payload FROM checkpoints WHERE job=? AND name=?", (job,name)).fetchone()
    if row:
        return json.loads(row[0])
    value = produce()
    with database() as db:
        db.execute("INSERT INTO checkpoints VALUES(?,?,?)", (job,name,json.dumps(value)))
    return value


def progress(job, stage, completed=None, total=None):
    with database() as db:
        db.execute("UPDATE jobs SET stage=?,completed=?,total=? WHERE id=?", (stage,completed,total,job))


models = {}


def model_for(provider):
    if provider in models:
        return models[provider]
    if provider=="gemini":
        return os.getenv("GEMINI_MODEL") or "gemini-3.1-flash-lite"
    return os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b"


def separate_diagrams(experiments):
    result = []
    for exp in experiments:
        circuits = [f for f in exp["figures"] if f["kind"]=="circuit"]
        if len(circuits)<2:
            result.append(exp)
            continue
        # Preserve a prior combined lesson as a PDF overview on older jobs.
        if exp.get("lesson"):
            result.append(dict(exp, figures=[], title=exp["title"]+" · Overview",
                               figure_ref=None, observation_source="pdf_text", available_controls=[]))
        grouped = [[c] for c in circuits]
        def location(f):
            return f["page"], f.get("bbox",[0,0])[1]
        for f in exp["figures"]:
            if f["kind"]=="circuit":
                continue
            page,y=location(f)
            nearest=min(range(len(circuits)),key=lambda i:(
                abs(circuits[i]["page"]-page),abs(location(circuits[i])[1]-y)))
            grouped[nearest].append(f)
        for n,figures in enumerate(grouped,1):
            circuit=figures[0]
            label=circuit.get("caption") or "Circuit"
            source,selected,controls=observation(figures)
            item=dict(exp, figures=figures, title=f"{exp['title']} · Diagram {n}",
                      diagram_number=n, diagram_caption=label,
                      observation_source=source, figure_ref=selected["id"], available_controls=controls)
            item.pop("lesson",None)
            result.append(item)
    return result


def process(job):
    folder = DATA / job
    with database() as db:
        image = db.execute("SELECT payload FROM checkpoints WHERE job=? AND name='image'", (job,)).fetchone()
    if image:
        progress(job, "tracing", 0, 1)
        source = folder / json.loads(image[0])["source"]
        traced = trace({"id":"circuit"}, folder, image_path=source)
        result = dict(traced["netlist"], review=traced["review"],
                      circuit_id="image-" + hashlib.sha256(source.read_bytes()).hexdigest())
        with database() as db:
            db.execute("INSERT OR REPLACE INTO checkpoints VALUES(?,?,?)",(job,"image_result",json.dumps(result)))
            db.execute("UPDATE jobs SET status='succeeded',stage='complete',completed=1,total=1 WHERE id=?", (job,))
        return
    progress(job, "extracting")
    pages, experiments = checkpoint(job, "extraction", lambda: extract(folder/"upload.pdf", folder))
    circuits = [f for exp in experiments for f in exp["figures"] if f["kind"] == "circuit"]
    for index, fig in enumerate(circuits):
        progress(job, "tracing", index, len(circuits))
        def infer():
            try:
                return trace(fig, folder)
            except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
                reason = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
                return {"netlist":{"status":"needs_review","reason":"Tracing unavailable: "+reason}}
        fig.update(checkpoint(job, "trace:visual3:"+fig["id"], infer))
        fig["review_status"] = fig["netlist"].get("status", "ready")
    provider = checkpoint(job, "provider", lambda: "groq")
    model = None if provider == "none" else model_for(provider)
    for exp in experiments:
        exp["figures"] = [f for f in exp["figures"] if f.get("component_count") != 0]
    with_circuits = [e for e in experiments if any(f["kind"] == "circuit" for f in e["figures"])]
    if not with_circuits:
        # Worksheets may ask the student to supply the circuit. Keep the
        # original section, pages and graphs even with lesson generation off.
        for exp in experiments:
            exp["source_section"] = True
    elif provider == "none":
        experiments = with_circuits
    experiments = separate_diagrams(experiments)
    assets = {}
    for index, exp in enumerate(experiments):
        for fig in exp["figures"]:
            key = fig["id"]
            assets[key] = key+".png"
            fig["image_url"] = f"/jobs/{job}/artifacts/{key}"
            if "overlay_path" in fig:
                assets[key+"-overlay"] = fig.pop("overlay_path")
                fig["overlay_url"] = f"/jobs/{job}/artifacts/{key}-overlay"
        source, selected, controls = observation(exp["figures"])
        exp.update(observation_source=source, figure_ref=selected["id"] if selected else None,
                   available_controls=controls, web_sources=[], search_status="disabled")
    # Keep figures available even if the lesson service is rate limited.
    with database() as db:
        db.executemany("INSERT OR REPLACE INTO checkpoints VALUES(?,?,?)",
                       [(job, "figures", json.dumps(dict(job_id=job, experiments=experiments))),
                        (job, "artifacts", json.dumps(assets))])
    for index, exp in enumerate(experiments):
        if provider == "none":
            break
        progress(job, "generating_lessons", index, len(experiments))
        exp["lesson_provider"]=provider
        try:
            exp["lesson"] = checkpoint(job, f"pdf_lesson:visual3:{provider}:{model}:{index}", lambda: generate(exp,model,provider))
        except (RuntimeError, ValueError, KeyError, IndexError) as exc:
            if len(experiments)==1:
                raise
            exp["lesson_error"]=str(exc)
            if "429" in str(exc) or "API_KEY" in str(exc):
                break
    result = dict(schema_version=1, job_id=job, page_count=pages, provider=provider, model=model, experiments=experiments)
    with database() as db:
        db.executemany("INSERT OR REPLACE INTO checkpoints VALUES(?,?,?)",
                       [(job, "result", json.dumps(result)), (job, "artifacts", json.dumps(assets))])
        db.execute("UPDATE jobs SET status='succeeded',stage='complete',completed=?,total=? WHERE id=?",
                   (len(experiments),len(experiments),job))


def work(stop):
    # A dedicated SQLite file provides an OS-released process lock without blocking API queries.
    with closing(sqlite3.connect(DATA/"worker.lock.sqlite3", timeout=0)) as lock:
        while not stop.is_set():
            try:
                lock.execute("BEGIN EXCLUSIVE")
                break
            except sqlite3.OperationalError:
                stop.wait(0.5)
        if stop.is_set():
            return
        with database() as db:
            db.execute("UPDATE jobs SET status='queued' WHERE status='running'")
        while not stop.is_set():
            with database() as db:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY rowid LIMIT 1").fetchone()
                if row:
                    db.execute("UPDATE jobs SET status='running' WHERE id=?", (row[0],))
            if not row:
                stop.wait(0.3)
                continue
            try:
                process(row[0])
            except Exception as exc:
                logging.exception("Job %s failed", row[0])
                with database() as db:
                    db.execute("UPDATE jobs SET status='failed',error=? WHERE id=?", (str(exc),row[0]))
