"""Authenticated classroom API. The extraction worker keeps its restartable SQLite queue."""
import hashlib
import json
import os
import secrets
import time
from contextvars import ContextVar
from typing import Literal
from collections import defaultdict, deque
from threading import Lock

from alembic import command
from alembic.config import Config
from argon2 import PasswordHasher
from argon2.exceptions import VerificationError
from fastapi import APIRouter, Depends, HTTPException, Request, Response, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError

import circuits
import jobs

router = APIRouter()
engine = None
identity = ContextVar("identity", default=None)
passwords = PasswordHasher()
cookie = "lab_session"
attempts = defaultdict(deque)
lock = Lock()
Role = Literal["student","teacher","admin"]


def query(db, sql, **params):
    return db.execute(text(sql), params)


def rows(db, sql, **params):
    return [dict(row) for row in query(db,sql,**params).mappings()]


def one(db, sql, **params):
    records = rows(db,sql,**params)
    if not records:
        raise HTTPException(404,"Item unavailable.")
    return records[0]


def audit(db,user,action,detail):
    query(db,"INSERT INTO audit(actor,action,detail) VALUES(:u,:a,:d)",u=user["id"],a=action,d=str(detail))


def setup_file():
    return jobs.DATA/"first-admin-code.txt"


def initialize(url=None):
    global engine
    from local_pg import local_url
    engine = create_engine(url or os.getenv("CLASSROOM_DATABASE_URL") or local_url(),pool_pre_ping=True)
    cfg = Config()
    cfg.set_main_option("script_location", str(jobs.ROOT/"migrations"))
    with engine.begin() as db:
        query(db,"SELECT pg_advisory_xact_lock(812728)")
        cfg.attributes["connection"] = db
        command.upgrade(cfg,"head")
        jobs.models = dict(query(db,"SELECT provider,model FROM model_settings").all())
        if not query(db,"SELECT 1 FROM imports WHERE name='legacy'").first():
            with jobs.database() as old:
                for row in old.execute("SELECT id FROM jobs"):
                    key=row[0]
                    cp=dict(old.execute("SELECT name,payload FROM checkpoints WHERE job=? AND name IN ('result','image','extraction')",(key,)))
                    image=json.loads(cp.get("image","null"))
                    data=json.loads(cp.get("result","null") or "null")
                    sections=(data or {}).get("experiments",[])
                    title=sections[0]["title"] if sections else "Manual "+key[:8]
                    query(db,"INSERT INTO documents(job,name,kind,source) VALUES(:j,:n,:k,cast(:s as jsonb))",
                          j=key,n=image["name"] if image else title,k="image" if image else "pdf",s=cp.get("result"))
                for row in old.execute("SELECT * FROM circuit_versions"):
                    query(db,"INSERT INTO netlists VALUES(0,:id,:revision,cast(:netlist as jsonb),:samples,:saved_at)",**dict(row))
            query(db,"INSERT INTO imports VALUES('legacy')")
        if not query(db,"SELECT 1 FROM accounts WHERE role='admin'").first() and not setup_file().exists():
            with setup_file().open("x") as f:
                f.write(secrets.token_urlsafe(24))


def token_hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def session(db,request):
    return query(db,"""SELECT id,name,email,registration,role FROM accounts JOIN sessions ON id=account
        WHERE token=:t AND expires>now() AND active""",t=token_hash(request.cookies.get(cookie,""))).mappings().first()


def user(request:Request):
    with engine.connect() as db:
        u=session(db,request)
        if not u:
            raise HTTPException(401,"Sign in to continue.")
        return dict(u)


def teacher(u=Depends(user)):
    if u["role"]=="student":
        raise HTTPException(403,"Teacher access required.")
    return u


def admin(u=Depends(teacher)):
    if u["role"]!="admin":
        raise HTTPException(403,"Admin access required.")
    return u


def owns(u,item):
    if u["role"]!="admin" and item["owner"]!=u["id"]:
        raise HTTPException(403,"Access denied.")
    return item


def document(db,u,job):
    return owns(u,one(db,"SELECT job,owner,name,kind FROM documents WHERE job=:j",j=str(job)))


async def guard(request:Request,u=Depends(user)):
    """Protect all original job, artifact, image and review paths before dispatch."""
    identity.set(u)
    path=request.scope["route"].path
    job=request.path_params.get("job")
    if job:
        with engine.connect() as db:
            doc=document(db,u,job)
            if doc["kind"]=="pdf" and u["role"]=="student":
                raise HTTPException(403,"Open this material through your course.")
            if request.method=="DELETE" and path=="/jobs/{job}" and query(db,"SELECT 1 FROM experiments WHERE job=:j",j=str(job)).first():
                raise HTTPException(409,"Remove linked course experiments before deleting this manual.")
    elif path=="/jobs" and u["role"]=="student":
        raise HTTPException(403,"Only teachers can upload manuals.")


def register_job(key,name,kind):
    u=identity.get()
    if u:
        with engine.begin() as db:
            query(db,"INSERT INTO documents(job,name,kind,owner) VALUES(:j,:n,:k,:u)",j=key,n=name,k=kind,u=u["id"])


def filter_images(records):
    u=identity.get()
    if not u or u["role"]=="admin":
        return records
    with engine.connect() as db:
        allowed=set(query(db,"SELECT job FROM documents WHERE owner=:u AND kind='image'",u=u["id"]).scalars())
    return [r for r in records if r["job_id"] in allowed]


class Credentials(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8,max_length=256)
    name: str = Field(default="",max_length=100)
    registration: str = Field(default="",max_length=50)
    code: str = ""


def create_account(db,body,role):
    name=body.name.strip()
    if not name:
        raise HTTPException(422,"Enter your name.")
    try:
        return query(db,"""INSERT INTO accounts(name,email,registration,password,role)
            VALUES(:n,:e,:r,:p,:role) RETURNING id""",n=name,e=str(body.email).lower(),
            r=body.registration.strip().upper() or None,p=passwords.hash(body.password),role=role).scalar_one()
    except IntegrityError:
        raise HTTPException(409,"That email or register number is already in use.")


@router.get("/auth/me")
def me(request:Request):
    with engine.connect() as db:
        return dict(user=session(db,request),setup=not query(db,"SELECT 1 FROM accounts WHERE role='admin'").first())


@router.post("/auth/{action}")
def authenticate(action:Literal["login","register","setup"],body:Credentials,request:Request,response:Response):
    key=request.client.host if request.client else "local"
    with lock:
        recent=attempts[key]
        while recent and recent[0]<time.monotonic()-60:
            recent.popleft()
        if len(recent)>=30:
            raise HTTPException(429,"Too many attempts. Try again in a minute.")
        recent.append(time.monotonic())
    with engine.begin() as db:
        if action=="login":
            record=query(db,"SELECT id,password FROM accounts WHERE email=:e AND active",e=str(body.email).lower()).first()
            try:
                if not record or not passwords.verify(record.password,body.password):
                    raise HTTPException(401,"Check your email and password.")
            except VerificationError:
                raise HTTPException(401,"Check your email and password.")
            uid=record.id
        else:
            if action=="setup":
                query(db,"SELECT pg_advisory_xact_lock(812728)")
                if query(db,"SELECT 1 FROM accounts WHERE role='admin'").first() or not setup_file().exists() or not secrets.compare_digest(body.code.strip().encode(),setup_file().read_bytes().strip()):
                    raise HTTPException(403,"Invalid or expired setup code.")
            uid=create_account(db,body,"admin" if action=="setup" else "student")
            if action=="setup":
                query(db,"UPDATE documents SET owner=:u WHERE owner IS NULL",u=uid)
                query(db,"UPDATE netlists SET owner=:u WHERE owner=0",u=uid)
        token=secrets.token_urlsafe(36)
        query(db,"DELETE FROM sessions WHERE expires<=now() OR token=:t",t=token_hash(request.cookies.get(cookie,"")))
        query(db,"INSERT INTO sessions(token,account) VALUES(:t,:u)",t=token_hash(token),u=uid)
        audit(db,{"id":uid},action,uid)
    if action=="setup":
        setup_file().unlink(missing_ok=True)
    response.set_cookie(cookie,token,max_age=604800,httponly=True,samesite="lax",
                        secure=request.url.scheme=="https" or os.getenv("LAB_SECURE_COOKIE")=="1")
    return {"id":uid}


@router.delete("/auth/session")
def logout(request:Request,response:Response):
    with engine.begin() as db:
        query(db,"DELETE FROM sessions WHERE token=:t",t=token_hash(request.cookies.get(cookie,"")))
    response.delete_cookie(cookie)
    return {"ok":True}


class Account(Credentials):
    role: Role


@router.post("/school/accounts")
def add_account(body:Account,u=Depends(admin)):
    with engine.begin() as db:
        uid=create_account(db,body,body.role)
        audit(db,u,"create account",uid)
        return {"id":uid}


class AccountChange(BaseModel):
    role: Role
    active: bool


@router.patch("/school/accounts/{uid}")
def change_account(uid:int,body:AccountChange,u=Depends(admin)):
    if uid==u["id"]:
        raise HTTPException(409,"Another admin must change your account.")
    with engine.begin() as db:
        old=one(db,"SELECT role FROM accounts WHERE id=:i FOR UPDATE",i=uid)
        if old["role"]!=body.role:
            if body.role=="student" and query(db,"SELECT 1 FROM courses WHERE owner=:i UNION SELECT 1 FROM classrooms WHERE owner=:i",i=uid).first():
                raise HTTPException(409,"Reassign this teacher’s courses and classrooms first.")
            query(db,"DELETE FROM members WHERE student=:i",i=uid)
            query(db,"DELETE FROM grants WHERE student=:i",i=uid)
        query(db,"UPDATE accounts SET role=:r,active=:a WHERE id=:i",r=body.role,a=body.active,i=uid)
        query(db,"DELETE FROM sessions WHERE account=:i",i=uid)
        audit(db,u,"account permissions",f"{uid} {body.role} {body.active}")
    return {"ok":True}

def manage(db,u,table,key):
    return owns(u,one(db,f"SELECT * FROM {table} WHERE id=:id",id=key))


def student_grants(db,uid):
    return rows(db,"""SELECT course,experiment FROM grants WHERE student=:u OR room IN
        (SELECT room FROM members WHERE student=:u)""",u=uid)


def accessible(grants,course,exp=None):
    return any(g["course"]==course and g["experiment"] in (None,exp) for g in grants)


@router.get("/school")
def dashboard(u=Depends(user)):
    staff=u["role"]!="student"
    root=u["role"]=="admin"
    with engine.connect() as db:
        result={"courses":[],"rooms":[],"grants":[],"users":[],"manuals":[]}
        grants=[] if staff else student_grants(db,u["id"])
        for course in rows(db,"SELECT * FROM courses ORDER BY id DESC"):
            if staff and not root and course["owner"]!=u["id"]:
                continue
            entries=rows(db,"""SELECT id,title,version,published_version,published->>'title' AS live_title
                FROM experiments WHERE course=:c ORDER BY position,id""",c=course["id"])
            if not staff:
                entries=[dict(id=e["id"],title=e["live_title"]) for e in entries
                         if e["live_title"] and accessible(grants,course["id"],e["id"])]
                if not entries:
                    continue
            result["courses"].append(dict(course,experiments=entries))
        if not staff:
            return result
        result["rooms"]=rows(db,"SELECT * FROM classrooms WHERE :root OR owner=:u ORDER BY id DESC",root=root,u=u["id"])
        for room in result["rooms"]:
            room["members"]=rows(db,"""SELECT id,name,email,registration FROM accounts JOIN members ON student=id
                WHERE room=:r ORDER BY name""",r=room["id"])
        result["grants"]=rows(db,"""SELECT g.*,coalesce(a.name,r.name) AS target FROM grants g
            JOIN courses c ON c.id=g.course LEFT JOIN accounts a ON a.id=g.student
            LEFT JOIN classrooms r ON r.id=g.room WHERE :root OR c.owner=:u""",root=root,u=u["id"])
        result["manuals"]=rows(db,"SELECT job AS id,name FROM documents WHERE kind='pdf' AND (:root OR owner=:u)",root=root,u=u["id"])
        with jobs.database() as old:
            states={r["id"]:r["status"] for r in old.execute("SELECT id,status FROM jobs")}
        result["manuals"]=[dict(m,status=states[m["id"]]) for m in result["manuals"] if m["id"] in states]
        if root:
            result["models"]={p:jobs.model_for(p) for p in ("gemini","groq")}
            result["configured"]={"gemini":bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),"groq":bool(os.getenv("GROQ_API_KEY"))}
            result["circuits"]=rows(db,"""SELECT DISTINCT ON (owner,n.id) n.id,owner,a.name AS creator,
                 n.netlist->>'name' AS name,revision FROM netlists n JOIN accounts a ON a.id=n.owner
                 ORDER BY owner,n.id,revision DESC""")
            result["users"]=rows(db,"SELECT id,name,email,registration,role,active FROM accounts ORDER BY id")
            result["audit"]=rows(db,"SELECT a.name,l.action,l.detail,l.created FROM audit l JOIN accounts a ON a.id=l.actor ORDER BY l.id DESC LIMIT 40")
        return result


class Named(BaseModel):
    name: str = Field(min_length=1,max_length=150)


@router.post("/school/groups/{kind}")
def create_group(kind:Literal["courses","classrooms"],body:Named,u=Depends(teacher)):
    with engine.begin() as db:
        if not body.name.strip():
            raise HTTPException(422,"Enter a name.")
        return one(db,f"INSERT INTO {kind}(owner,name) VALUES(:u,:n) RETURNING id",u=u["id"],n=body.name.strip())


@router.patch("/school/groups/{kind}/{key}")
def rename_group(kind:Literal["courses","classrooms"],key:int,body:Named,u=Depends(teacher)):
    with engine.begin() as db:
        manage(db,u,kind,key)
        query(db,f"UPDATE {kind} SET name=:n WHERE id=:i",n=body.name,i=key)
    return {"ok":True}


def student(db,value):
    return one(db,"""SELECT id,name FROM accounts WHERE active AND role='student'
        AND (email=:e OR registration=:r)""",e=value.strip().lower(),r=value.strip().upper())


@router.post("/school/rooms/{room}/members")
def enroll(room:int,body:Named,u=Depends(teacher)):
    with engine.begin() as db:
        manage(db,u,"classrooms",room)
        target=student(db,body.name)
        query(db,"INSERT INTO members VALUES(:r,:s) ON CONFLICT DO NOTHING",r=room,s=target["id"])
        audit(db,u,"enroll",f'{room}/{target["id"]}')
        return target


@router.delete("/school/rooms/{room}/members/{uid}")
def unenroll(room:int,uid:int,u=Depends(teacher)):
    with engine.begin() as db:
        manage(db,u,"classrooms",room)
        query(db,"DELETE FROM members WHERE room=:r AND student=:s",r=room,s=uid)
        audit(db,u,"remove member",f"{room}/{uid}")
    return {"ok":True}


class Grant(BaseModel):
    course:int
    experiment:int|None=None
    room:int|None=None
    student:str=""


@router.post("/school/grants")
def assign(body:Grant,u=Depends(teacher)):
    with engine.begin() as db:
        manage(db,u,"courses",body.course)
        if body.experiment is not None:
            one(db,"SELECT id FROM experiments WHERE course=:c AND id=:e",c=body.course,e=body.experiment)
        uid=None
        if body.room is not None:
            manage(db,u,"classrooms",body.room)
        else:
            uid=student(db,body.student)["id"]
        query(db,"""INSERT INTO grants(course,experiment,room,student) VALUES(:c,:e,:r,:s)
            ON CONFLICT DO NOTHING""",c=body.course,e=body.experiment,r=body.room,s=uid)
        audit(db,u,"grant",f"{body.course}/{body.experiment} room={body.room} student={uid}")
    return {"ok":True}


@router.delete("/school/grants/{key}")
def revoke(key:int,u=Depends(teacher)):
    with engine.begin() as db:
        manage(db,u,"courses",one(db,"SELECT course FROM grants WHERE id=:i",i=key)["course"])
        query(db,"DELETE FROM grants WHERE id=:i",i=key)
        audit(db,u,"revoke",key)
    return {"ok":True}


def lesson_text(item):
    lesson=item.get("lesson") or {}
    if "content" in lesson:
        return lesson["content"]
    fields=["opening_question","big_idea","action","watch_for","why_it_happens","prediction_question","where_its_used"]
    return "\n\n".join("\n".join(lesson[k]) if isinstance(lesson[k],list) else str(lesson[k])
                       for k in fields if lesson.get(k))


def load_source(db,u,job):
    import main
    doc=document(db,u,job)
    if doc["kind"]!="pdf" or main.status(job)["status"]!="succeeded":
        raise HTTPException(409,"Finish processing this PDF first.")
    result=main.reviewed_payload(job,"result")
    query(db,"UPDATE documents SET source=cast(:s as jsonb) WHERE job=:j",s=json.dumps(result),j=job)
    return result


class NewExperiment(BaseModel):
    title:str=Field(default="",max_length=180)
    job:str|None=None
    index:int|None=None


@router.post("/school/courses/{course}/experiments")
def new_experiment(course:int,body:NewExperiment,u=Depends(teacher)):
    with engine.begin() as db:
        manage(db,u,"courses",course)
        sources=load_source(db,u,body.job)["experiments"] if body.job else [{"title":body.title,"figures":[]}]
        if body.index is not None:
            if not 0<=body.index<len(sources):
                raise HTTPException(404,"Unknown experiment.")
            sources=[sources[body.index]]
        if not sources:
            raise HTTPException(409,"No sections available in this manual.")
        added=[]
        for item in sources:
            title=item.get("display_name") or (item.get("lesson") or {}).get("title") or item["title"]
            if not title.strip():
                raise HTTPException(422,"Enter an experiment title.")
            exp=one(db,"""INSERT INTO experiments(course,title,position,job,source,draft)
                SELECT :c,:t,coalesce(max(position),0)+1,:j,cast(:s as jsonb),cast(:d as jsonb)
                FROM experiments WHERE course=:c RETURNING id""",c=course,t=title,j=body.job,
                s=json.dumps(item),d=json.dumps({"text":lesson_text(item)}))
            added.append(exp["id"])
    return {"ids":added}


def experiment(db,u,key):
    exp=one(db,"SELECT * FROM experiments WHERE id=:i",i=key)
    if u["role"]!="student":
        manage(db,u,"courses",exp["course"])
        return exp,True
    grants=student_grants(db,u["id"])
    if not exp["published"] or not accessible(grants,exp["course"],key):
        raise HTTPException(404,"Experiment unavailable.")
    return exp,accessible(grants,exp["course"])


def document_owner(db,job):
    return query(db,"SELECT owner FROM documents WHERE job=:j",j=job).scalar()


def snapshot(db,exp):
    figures=[]
    for f in exp["source"].get("figures",[]):
        fig={k:f[k] for k in ("id","page","caption","kind","netlist","attached") if k in f}
        if fig["kind"]=="circuit":
            saved=query(db,"""SELECT n.netlist FROM netlists n JOIN documents d ON n.owner=d.owner
                WHERE d.job=:j AND n.id=:i ORDER BY revision DESC LIMIT 1""",j=exp["job"],
                i=f"jobs-{exp['job']}-artifacts-{f['id']}").scalar()
            if saved:
                fig["netlist"]=saved
        fig["image_url"]=f"/school/experiments/{exp['id']}/images/{f['id']}"
        figures.append(fig)
    return dict(title=exp["title"],content=exp["draft"],figures=figures,share_pdf=exp["share_pdf"])


@router.get("/school/experiments/{key}")
def read_experiment(key:int,u=Depends(user)):
    with engine.connect() as db:
        exp,full=experiment(db,u,key)
        if u["role"]=="student":
            return dict(exp["published"],course=exp["course"],share_pdf=full and exp["published"]["share_pdf"])
        source_owner=document_owner(db,exp["job"]) if exp["job"] else None
        can_review=u["role"]=="admin" or u["id"]==source_owner
        return dict(snapshot(db,exp),course=exp["course"],version=exp["version"],can_review=can_review,
                    published_version=exp["published_version"],job=exp["job"])


@router.get("/school/experiments/{key}/images/{figure}")
def image(key:int,figure:str,u=Depends(user)):
    import main
    with engine.connect() as db:
        exp,_=experiment(db,u,key)
        data=exp["published"] if u["role"]=="student" else exp["source"]
        if not any(f["id"]==figure for f in data.get("figures",[])):
            raise HTTPException(404,"Figure unavailable.")
        return main.artifact(exp["job"],figure)


@router.get("/school/experiments/{key}/pdf")
def pdf(key:int,u=Depends(user)):
    with engine.connect() as db:
        exp,full=experiment(db,u,key)
        if u["role"]=="teacher" and exp["job"]:
            document(db,u,exp["job"])
        if not exp["job"] or not full or (u["role"]=="student" and not exp["published"]["share_pdf"]):
            raise HTTPException(403,"Full manual access required.")
        return FileResponse(jobs.DATA/exp["job"]/"upload.pdf",media_type="application/pdf",
                            headers={"Content-Security-Policy":"sandbox"})


class Edit(BaseModel):
    title:str=Field(min_length=1,max_length=200)
    content:dict
    version:int
    publish:bool=False
    share_pdf:bool=False


@router.put("/school/experiments/{key}")
def edit(key:int,body:Edit,u=Depends(teacher)):
    with engine.begin() as db:
        exp,_=experiment(db,u,key)
        if exp["job"] and body.share_pdf:
            document(db,u,exp["job"])
        saved=query(db,"""UPDATE experiments SET title=:t,draft=cast(:d as jsonb),
            version=version+1,share_pdf=:pdf WHERE id=:i AND version=:v RETURNING *""",
            i=key,v=body.version,t=body.title,d=json.dumps(body.content),pdf=bool(exp["job"] and body.share_pdf)).mappings().first()
        if not saved:
            raise HTTPException(409,"This experiment changed. Reload before saving.")
        if body.publish:
            data=json.dumps(snapshot(db,saved))
            query(db,"UPDATE experiments SET published=cast(:s as jsonb),published_version=version WHERE id=:i",s=data,i=key)
            query(db,"INSERT INTO lesson_history(experiment,version,snapshot) VALUES(:i,:v,cast(:s as jsonb))",i=key,v=saved["version"],s=data)
            audit(db,u,"publish",key)
        return {"version":saved["version"]}


@router.post("/school/experiments/{key}/{action}")
def change(key:int,action:Literal["up","down","unpublish","gemini","groq"],u=Depends(teacher)):
    with engine.begin() as db:
        exp,_=experiment(db,u,key)
        if action=="unpublish":
            query(db,"UPDATE experiments SET published=NULL,published_version=NULL WHERE id=:i",i=key)
            audit(db,u,action,key)
        elif action in ("up","down"):
            order=list(query(db,"SELECT id FROM experiments WHERE course=:c ORDER BY position,id FOR UPDATE",c=exp["course"]).scalars())
            i=order.index(key)
            j=i+(-1 if action=="up" else 1)
            if 0<=j<len(order):
                order[i],order[j]=order[j],order[i]
                for pos,item in enumerate(order):
                    query(db,"UPDATE experiments SET position=:p WHERE id=:i",p=pos,i=item)
        else:
            if exp["job"]:
                document(db,u,exp["job"])
            context={**exp["source"],"title":exp["title"],"figures":snapshot(db,exp)["figures"]}
            context.setdefault("text",exp["title"])
            context.pop("lesson",None)
            try:
                return {"text":lesson_text({"lesson":jobs.generate(context,jobs.model_for(action),action)})}
            except (ValueError,RuntimeError,KeyError,IndexError) as exc:
                raise HTTPException(502,str(exc)) from exc
    return {"ok":True}


@router.delete("/school/experiments/{key}")
def remove(key:int,u=Depends(teacher)):
    with engine.begin() as db:
        experiment(db,u,key)
        query(db,"DELETE FROM experiments WHERE id=:i",i=key)
        audit(db,u,"remove experiment",key)
    return {"ok":True}


@router.get("/circuits/saved")
def library(u=Depends(user)):
    with engine.connect() as db:
        return rows(db,"""SELECT * FROM (SELECT DISTINCT ON (id) id,revision,netlist,samples,saved_at
            FROM netlists WHERE owner=:u ORDER BY id,revision DESC) latest ORDER BY saved_at DESC""",u=u["id"])


@router.get("/circuits/saved/{circuit_id}/netlist")
def download(circuit_id:str=circuits.key,revision:int|None=None,u=Depends(user)):
    with engine.connect() as db:
        net=one(db,"""SELECT netlist FROM netlists WHERE owner=:u AND id=:i
            AND revision=coalesce(:r,revision) ORDER BY revision DESC LIMIT 1""",u=u["id"],i=circuit_id,r=revision)
        return Response(json.dumps(net["netlist"]),media_type="application/json",
                        headers={"Content-Disposition":f'attachment; filename="{circuit_id}.json"'})


def check_revision(db,uid,key,rev):
    query(db,"SELECT pg_advisory_xact_lock(:u,hashtext(:i))",u=uid,i=key)
    latest=query(db,"SELECT max(revision) FROM netlists WHERE owner=:u AND id=:i",u=uid,i=key).scalar() or 0
    if latest!=rev:
        raise HTTPException(409,"The circuit changed. Reload to continue.")


@router.put("/circuits/saved/{circuit_id}")
def save_net(netlist:dict,circuit_id:str=circuits.key,revision:int=Query(ge=0),u=Depends(user)):
    payload=json.dumps(netlist,allow_nan=False)
    samples=circuits.simulate(payload.encode())
    with engine.begin() as db:
        check_revision(db,u["id"],circuit_id,revision)
        return one(db,"""INSERT INTO netlists(owner,id,revision,netlist,samples)
            VALUES(:u,:i,:r,cast(:n as jsonb),:s) RETURNING id,revision,netlist,samples""",
            u=u["id"],i=circuit_id,r=revision+1,n=payload,s=samples)


@router.delete("/circuits/saved/{circuit_id}")
def remove_net(circuit_id:str=circuits.key,revision:int=Query(ge=1),u=Depends(user)):
    with engine.begin() as db:
        check_revision(db,u["id"],circuit_id,revision)
        query(db,"DELETE FROM netlists WHERE owner=:u AND id=:i",u=u["id"],i=circuit_id)
    return {"deleted":circuit_id}


@router.patch("/school/manuals/{job}")
def rename_manual(job:str,body:Named,u=Depends(teacher)):
    with engine.begin() as db:
        document(db,u,job)
        query(db,"UPDATE documents SET name=:n WHERE job=:j",n=body.name,j=job)
    return {"ok":True}


class Models(BaseModel):
    gemini:str=Field(min_length=1,max_length=140,pattern=r"^[a-zA-Z0-9._:/-]+$")
    groq:str=Field(min_length=1,max_length=140,pattern=r"^[a-zA-Z0-9._:/-]+$")


@router.put("/school/models")
def update_models(body:Models,u=Depends(admin)):
    with engine.begin() as db:
        for provider,model in body.model_dump().items():
            query(db,"""INSERT INTO model_settings VALUES(:p,:m)
                ON CONFLICT(provider) DO UPDATE SET model=excluded.model""",p=provider,m=model)
        audit(db,u,"model selection",body.model_dump())
    jobs.models.update(body.model_dump())
    return {"ok":True}


@router.get("/school/admin/netlists/{uid}/{key}")
def admin_netlist(uid:int,key:str=circuits.key,u=Depends(admin)):
    with engine.connect() as db:
        return one(db,"SELECT netlist FROM netlists WHERE owner=:u AND id=:i ORDER BY revision DESC LIMIT 1",u=uid,i=key)["netlist"]


@router.put("/school/owner/{kind}/{key}/{uid}")
def transfer(kind:Literal["courses","classrooms"],key:int,uid:int,u=Depends(admin)):
    with engine.begin() as db:
        one(db,"SELECT id FROM accounts WHERE id=:u AND active AND role IN ('admin','teacher')",u=uid)
        manage(db,u,kind,key)
        query(db,f"UPDATE {kind} SET owner=:u WHERE id=:k",u=uid,k=key)
        audit(db,u,"transfer "+kind,f"{key} to {uid}")
    return {"ok":True}
