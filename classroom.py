"""Authenticated classroom API. The extraction worker keeps its restartable SQLite queue."""
import base64
import hashlib
from io import BytesIO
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
from fastapi import APIRouter, Depends, HTTPException, Request, Response, Query, UploadFile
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
    return query(db,"""SELECT id,name,email,registration,role,
        CASE palette WHEN 'rose' THEN 'ruby' WHEN 'amber' THEN 'copper' ELSE palette END AS palette
        FROM accounts JOIN sessions ON id=account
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
    account_type: Literal["student","teacher"]="student"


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


def limit_attempts(request):
    key=request.client.host if request.client else "local"
    with lock:
        recent=attempts[key]
        while recent and recent[0]<time.monotonic()-60:
            recent.popleft()
        if len(recent)>=30:
            raise HTTPException(429,"Too many attempts. Try again in a minute.")
        recent.append(time.monotonic())


class Profile(BaseModel):
    name: str = Field(max_length=100)
    email: EmailStr
    registration: str = Field(max_length=50)
    palette: Literal["violet","ocean","jade","iris","lagoon","forest","plum","ruby","copper","slate"]
    password: str = Field(default="", max_length=256)


@router.patch("/auth/me")
def update_profile(body: Profile, request: Request, u=Depends(user)):
    name = body.name.strip()
    email = str(body.email).lower()
    if not name:
        raise HTTPException(422, "Enter your name.")
    with engine.begin() as db:
        current = one(db, "SELECT email,password FROM accounts WHERE id=:uid AND active FOR UPDATE", uid=u["id"])
        if email != current["email"]:
            limit_attempts(request)
            try:
                passwords.verify(current["password"], body.password)
            except VerificationError:
                raise HTTPException(403, "Confirm your current password to change your email.")
        try:
            return one(db, """UPDATE accounts SET name=:n,email=:e,registration=:r,palette=:p
                WHERE id=:uid RETURNING id,name,email,registration,role,palette""",
                n=name, e=email, r=body.registration.strip().upper() or None, p=body.palette, uid=u["id"])
        except IntegrityError:
            raise HTTPException(409, "That email or register number is already in use.")


@router.post("/auth/{action}")
def authenticate(action:Literal["login","register","setup"],body:Credentials,request:Request,response:Response):
    limit_attempts(request)
    if getattr(request.state, "quick_tunnel", False):
        if action == "setup" or (action == "register" and body.account_type != "student"):
            raise HTTPException(403, "Register as a student and ask an administrator for teacher access.")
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
            uid=create_account(db,body,"admin" if action=="setup" else body.account_type)
            if action=="setup":
                query(db,"UPDATE documents SET owner=:u WHERE owner IS NULL",u=uid)
                query(db,"UPDATE netlists SET owner=:u WHERE owner=0",u=uid)
        token=secrets.token_urlsafe(36)
        query(db,"DELETE FROM sessions WHERE expires<=now() OR token=:t",t=token_hash(request.cookies.get(cookie,"")))
        query(db,"INSERT INTO sessions(token,account) VALUES(:t,:u)",t=token_hash(token),u=uid)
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
    """Only lightweight navigation data and counters. No directories or file bodies."""
    root=u["role"]=="admin"
    with engine.connect() as db:
        if u["role"]=="student":
            items=rows(db,"""SELECT c.id,c.name,e.id AS experiment,e.published->>'title' AS title
                FROM courses c JOIN experiments e ON e.course=c.id WHERE e.published IS NOT NULL
                AND EXISTS (SELECT 1 FROM grants g WHERE g.course=c.id
                    AND (g.experiment IS NULL OR g.experiment=e.id)
                    AND (g.student=:u OR g.room IN (SELECT room FROM members WHERE student=:u)))
                ORDER BY c.id DESC,e.position,e.id""",u=u["id"])
        else:
            items=rows(db,"""SELECT c.id,c.name,c.owner,e.id AS experiment,e.title,e.version,e.published_version
                FROM courses c LEFT JOIN experiments e ON e.course=c.id
                WHERE :root OR c.owner=:u ORDER BY c.id DESC,e.position,e.id""",root=root,u=u["id"])
        catalog={}
        for item in items:
            course=catalog.setdefault(item["id"],dict(id=item["id"],name=item["name"],owner=item.get("owner"),experiments=[]))
            if item["experiment"]:
                course["experiments"].append(dict(id=item["experiment"],title=item["title"],
                    version=item.get("version"),published_version=item.get("published_version")))
        result={"courses":list(catalog.values())}
        if u["role"]!="student":
            result["counts"]=one(db,"""SELECT
                (SELECT count(*) FROM classrooms WHERE :root OR owner=:u) AS rooms,
                (SELECT count(*) FROM accounts WHERE role='student' AND
                 (:root OR id IN (SELECT m.student FROM members m JOIN classrooms c ON m.room=c.id WHERE c.owner=:u))) AS students""",
                 root=root,u=u["id"])
        return result


def class_code(room):
    # The database primary key is immutable across renames and unique across teachers.
    return f"CL-{room:06d}"


@router.get("/school/details/{view}")
def details(view:Literal["settings","rooms","room","access","pdf","course"],key:int=0,u=Depends(teacher)):
    root=u["role"]=="admin"
    params=dict(root=root,u=u["id"])
    result={"rooms":[],"grants":[],"manuals":[]}
    with engine.connect() as db:
        if view=="settings" and not root:
            raise HTTPException(403,"Admin access required.")
        if view in ("rooms","room","access","settings"):
            result["rooms"]=rows(db,"""SELECT c.id,c.name,c.owner,count(m.student) AS size FROM classrooms c
                LEFT JOIN members m ON m.room=c.id WHERE (:root OR c.owner=:u)
                AND (:all_rooms OR c.id=:r) GROUP BY c.id ORDER BY c.id DESC""",**params,r=key,all_rooms=view!="room")
            for r in result["rooms"]:
                r["code"]=class_code(r["id"])
        if view in ("access","room"):
            manage(db,u,"courses" if view=="access" else "classrooms",key)
            result["grants"]=rows(db,"""SELECT g.*,coalesce(a.name,r.name) AS target FROM grants g
                JOIN courses c ON c.id=g.course LEFT JOIN accounts a ON a.id=g.student
                LEFT JOIN classrooms r ON r.id=g.room WHERE (:root OR c.owner=:u)
                AND (CASE WHEN :course_view THEN g.course ELSE g.room END)=:key ORDER BY g.id DESC""",
                **params,key=key,course_view=view=="access")
        if view in ("pdf","course","settings"):
            result["manuals"]=rows(db,"SELECT job AS id,name FROM documents WHERE kind='pdf' AND (:root OR owner=:u) ORDER BY name",**params)
            with jobs.database() as old:
                states={r["id"]:r["status"] for r in old.execute("SELECT id,status FROM jobs")}
            result["manuals"]=[dict(m,status=states[m["id"]]) for m in result["manuals"] if m["id"] in states]
        if view=="settings":
            result["models"]={p:jobs.model_for(p) for p in ("gemini","groq")}
            result["configured"]={"gemini":bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),"groq":bool(os.getenv("GROQ_API_KEY"))}
        return result


@router.get("/school/search")
def search(q:str=Query("",max_length=120),kind:Literal["people","students","owners","members","circuits"]="people",
           room:int=0,offset:int=Query(0,ge=0),u=Depends(teacher)):
    if kind in ("people","owners","circuits") and u["role"]!="admin":
        raise HTTPException(403,"Admin access required.")
    term=q.strip().lower()
    if not term and kind!="members":
        return {"items":[],"more":False}
    with engine.connect() as db:
        if kind=="circuits":
            found=rows(db,"""SELECT * FROM (SELECT DISTINCT ON(n.owner,n.id) n.id,n.owner,a.name AS creator,
                n.netlist->>'name' AS name,revision FROM netlists n JOIN accounts a ON a.id=n.owner
                ORDER BY n.owner,n.id,revision DESC) latest
                WHERE strpos(lower(concat_ws(' ',name,creator,id)),:term)>0
                ORDER BY name,owner,id LIMIT 16 OFFSET :offset""",term=term,offset=offset)
        else:
            if kind=="members":
                manage(db,u,"classrooms",room)
            found=rows(db,"""SELECT id,name,email,registration,role,active FROM accounts
                WHERE (:kind='people' OR (:kind='students' AND active AND role='student')
                    OR (:kind='owners' AND active AND role IN ('teacher','admin'))
                    OR (:kind='members' AND id IN (SELECT student FROM members WHERE room=:room)))
                AND (strpos(lower(name),:term)>0 OR strpos(lower(email),:term)>0
                     OR strpos(lower(registration),:term)>0)
                ORDER BY (lower(email)=:term OR lower(coalesce(registration,''))=:term) DESC,lower(name),id
                LIMIT 16 OFFSET :offset""",kind=kind,term=term,offset=offset,room=room)
        return {"items":found[:15],"more":len(found)>15}


@router.get("/school/accounts/{uid}/access")
def account_access(uid:int,u=Depends(teacher)):
    with engine.connect() as db:
        return rows(db,"""SELECT g.id,g.course,g.room,c.name AS course_name,e.title,r.name AS classroom
            FROM grants g JOIN courses c ON c.id=g.course
            LEFT JOIN classrooms r ON r.id=g.room LEFT JOIN experiments e ON e.id=g.experiment
            WHERE (:root OR c.owner=:u) AND (g.student=:uid OR g.room IN
                (SELECT room FROM members WHERE student=:uid)) ORDER BY c.name,g.id""",
            root=u["role"]=="admin",u=u["id"],uid=uid)


class Named(BaseModel):
    name: str = Field(min_length=1,max_length=150)


@router.post("/school/groups/{kind}")
def create_group(kind:Literal["courses","classrooms"],body:Named,u=Depends(teacher)):
    with engine.begin() as db:
        if not body.name.strip():
            raise HTTPException(422,"Enter a name.")
        created=one(db,f"INSERT INTO {kind}(owner,name) VALUES(:u,:n) RETURNING id",u=u["id"],n=body.name.strip())
        if kind=="classrooms":
            created["code"]=class_code(created["id"])
        return created


@router.patch("/school/groups/{kind}/{key}")
def rename_group(kind:Literal["courses","classrooms"],key:int,body:Named,u=Depends(teacher)):
    with engine.begin() as db:
        manage(db,u,kind,key)
        query(db,f"UPDATE {kind} SET name=:n WHERE id=:i",n=body.name,i=key)
    return {"ok":True}


def student(db,value):
    return one(db,"""SELECT id,name FROM accounts WHERE active AND role='student'
        AND (email=:e OR registration=:r) ORDER BY (email=:e) DESC""",e=value.strip().lower(),r=value.strip().upper())


@router.post("/school/rooms/{room}/members")
def enroll(room:int,body:Named,u=Depends(teacher)):
    with engine.begin() as db:
        manage(db,u,"classrooms",room)
        target=student(db,body.name)
        query(db,"INSERT INTO members VALUES(:r,:s) ON CONFLICT DO NOTHING",r=room,s=target["id"])
        return target


@router.delete("/school/rooms/{room}/members/{uid}")
def unenroll(room:int,uid:int,u=Depends(teacher)):
    with engine.begin() as db:
        manage(db,u,"classrooms",room)
        query(db,"DELETE FROM members WHERE room=:r AND student=:s",r=room,s=uid)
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
    return {"ok":True}


@router.delete("/school/grants/{key}")
def revoke(key:int,u=Depends(teacher)):
    with engine.begin() as db:
        manage(db,u,"courses",one(db,"SELECT course FROM grants WHERE id=:i",i=key)["course"])
        query(db,"DELETE FROM grants WHERE id=:i",i=key)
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
        if not sources:
            raise HTTPException(409,"No sections available in this manual.")
        lessons=[]
        figures={}
        for item in sources:
            label=item.get("display_name") or (item.get("lesson") or {}).get("title") or item["title"]
            caption=next((f.get("caption") for f in item.get("figures",[]) if f["kind"]=="circuit"),None)
            lessons.append(dict(title=item.get("display_name") or caption or label,text=lesson_text(item),
                                figureIds=[f["id"] for f in item.get("figures",[])]))
            figures.update({f["id"]:f for f in item.get("figures",[])})
        title=(sources[0].get("title") or lessons[0]["title"]) if len(sources)>1 else label
        if not title.strip():
            raise HTTPException(422,"Enter an experiment title.")
        source=sources[0] if len(sources)==1 else dict(lessons=sources,figures=list(figures.values()))
        draft={"text":lessons[0]["text"]} if len(sources)==1 else {"lessons":lessons}
        exp=one(db,"""INSERT INTO experiments(course,title,position,job,source,draft)
            SELECT :c,:t,coalesce(max(position),0)+1,:j,cast(:s as jsonb),cast(:d as jsonb)
            FROM experiments WHERE course=:c RETURNING id""",c=course,t=title,j=body.job,
            s=json.dumps(source),d=json.dumps(draft))
    return {"ids":[exp["id"]]}


@router.delete("/school/courses/{course}")
def delete_course(course:int,u=Depends(teacher)):
    with engine.begin() as db:
        manage(db,u,"courses",course)
        query(db,"DELETE FROM courses WHERE id=:c AND (owner=:u OR :root)",
              c=course,u=u["id"],root=u["role"]=="admin")
    return {"ok":True}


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
    draft=exp["draft"]
    attached={b.get("uploadId") for lesson in draft.get("lessons",[draft])
              for b in lesson.get("blocks",[]) if b.get("uploadId")}
    for f in exp["source"].get("figures",[]):
        if f.get("upload") and f["id"] not in attached:
            continue
        fig={k:f[k] for k in ("id","page","caption","kind","netlist","attached") if k in f}
        if fig["kind"]=="circuit" and not f.get("upload"):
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
        raw=exp["source"].get("_uploads",{}).get(figure)
        if raw:
            return Response(base64.b64decode(raw["bytes"]),media_type=raw["mime"])
        return main.artifact(exp["job"],figure)


@router.post("/school/experiments/{key}/images")
def upload_circuit(key:int,file:UploadFile,u=Depends(teacher)):
    import main
    with engine.connect() as db:
        experiment(db,u,key)
    if file.size and file.size>10*1024*1024:
        raise HTTPException(413,"Choose an image under 10 MB.")
    net=main.circuit_netlist(file,review=True)
    geometry=net.pop("review",None)
    net.pop("circuit_id",None)
    file.file.seek(0)
    raw=file.file.read()
    fid="upload-"+secrets.token_hex(12)
    fig=dict(id=fid,kind="circuit",caption=file.filename or "Circuit",attached=True,
             upload=True,netlist=net,image_url=f"/school/experiments/{key}/images/{fid}")
    with engine.begin() as db:
        query(db,"SELECT id FROM experiments WHERE id=:i FOR UPDATE",i=key)
        exp,_=experiment(db,u,key)
        source=exp["source"]
        source.setdefault("figures",[]).append(dict(fig,review=geometry))
        source.setdefault("_uploads",{})[fid]=dict(bytes=base64.b64encode(raw).decode(),
            mime="image/png" if raw.startswith(b"\x89PNG") else "image/jpeg")
        query(db,"UPDATE experiments SET source=cast(:s as jsonb) WHERE id=:i",i=key,s=json.dumps(source))
    return fig


def uploaded_figure(exp,fid):
    for fig in exp["source"].get("figures",[]):
        if fig.get("upload") and fig["id"]==fid:
            return fig
    raise HTTPException(404,"Uploaded circuit unavailable.")


@router.post("/school/experiments/{key}/images/{fid}/review")
def review_upload(key:int,fid:str,u=Depends(teacher)):
    import main
    with engine.connect() as db:
        exp,_=experiment(db,u,key)
        fig=uploaded_figure(exp,fid)
    review=fig.get("review")
    net=fig.get("trace_netlist",fig["netlist"])
    if not review:
        # Older ribbon uploads retained the original pixels but no review geometry.
        raw=exp["source"]["_uploads"][fid]
        file=UploadFile(file=BytesIO(base64.b64decode(raw["bytes"])),filename=fig["caption"])
        net=main.circuit_netlist(file,review=True)
        review=net.pop("review")
        net.pop("circuit_id",None)
    draft=dict(net.get("candidate") or net)
    if fig.get("items") and fig["netlist"].get("name"):
        draft["name"]=fig["netlist"]["name"]
    return dict(review=review,items=fig.get("items"),draft=draft)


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


class Correction(BaseModel):
    figure:str
    netlist:dict
    review:dict
    items:list[dict]


class Edit(BaseModel):
    correction:Correction|None=None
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
        if body.correction:
            fix=body.correction
            uploaded_figure(exp,fix.figure)
            circuits.simulate(json.dumps(fix.netlist,allow_nan=False).encode())
            # Re-read after locking to preserve any uploads added during simulation.
            query(db,"SELECT id FROM experiments WHERE id=:i FOR UPDATE",i=key)
            exp,_=experiment(db,u,key)
            fig=uploaded_figure(exp,fix.figure)
            # Reassemble edits against the original inferred rails on every review.
            fig.setdefault("trace_netlist",fig["netlist"])
            fig.update(netlist=fix.netlist,review=fix.review,items=fix.items)
            query(db,"UPDATE experiments SET source=cast(:s as jsonb) WHERE id=:i",
                  i=key,s=json.dumps(exp["source"]))
        saved=query(db,"""UPDATE experiments SET title=:t,draft=cast(:d as jsonb),
            version=version+1,share_pdf=:pdf WHERE id=:i AND version=:v RETURNING *""",
            i=key,v=body.version,t=body.title,d=json.dumps(body.content),pdf=bool(exp["job"] and body.share_pdf)).mappings().first()
        if not saved:
            raise HTTPException(409,"This experiment changed. Reload before saving.")
        if body.publish:
            data=json.dumps(snapshot(db,saved))
            query(db,"UPDATE experiments SET published=cast(:s as jsonb),published_version=version WHERE id=:i",s=data,i=key)
            query(db,"INSERT INTO lesson_history(experiment,version,snapshot) VALUES(:i,:v,cast(:s as jsonb))",i=key,v=saved["version"],s=data)
        return {"version":saved["version"]}


@router.post("/school/experiments/{key}/{action}")
def change(key:int,action:Literal["up","down","unpublish","gemini","groq"],lesson:int=Query(0,ge=0),u=Depends(teacher)):
    with engine.begin() as db:
        exp,_=experiment(db,u,key)
        if action=="unpublish":
            query(db,"UPDATE experiments SET published=NULL,published_version=NULL WHERE id=:i",i=key)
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
            entries=exp["source"].get("lessons",[exp["source"]])
            if lesson>=len(entries):
                raise HTTPException(404,"Lesson unavailable.")
            context=dict(entries[lesson])
            context.pop("_uploads",None)
            ids={f["id"] for f in context.get("figures",[])}
            context.update(title=context.get("title") or exp["title"],
                           figures=[f for f in snapshot(db,exp)["figures"] if f["id"] in ids])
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
    return {"ok":True}
