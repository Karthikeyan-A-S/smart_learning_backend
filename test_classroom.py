"""Real PostgreSQL integration in a disposable schema and upload directory."""
import os
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import fitz
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

import classroom
import jobs
import main
from local_pg import local_url


class School(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(jobs,"DATA",Path(self.enterContext(tempfile.TemporaryDirectory()))))
        jobs.initialize()
        url=make_url(os.getenv("CLASSROOM_TEST_URL") or local_url())
        self.server=create_engine(url)
        self.schema="test_"+uuid.uuid4().hex
        with self.server.begin() as db:
            db.execute(text("CREATE SCHEMA "+self.schema))
        self.addCleanup(self.cleanup)
        self.enterContext(patch.object(classroom,"engine",None))
        classroom.initialize(url.update_query_dict({"options":"-csearch_path="+self.schema}))
        classroom.attempts.clear()

    def cleanup(self):
        if classroom.engine:
            classroom.engine.dispose()
        with self.server.begin() as db:
            db.execute(text("DROP SCHEMA "+self.schema+" CASCADE"))
        self.server.dispose()

    def test_access(self):
        def account(name,action="register",**kwargs):
            client=TestClient(main.app)
            response=client.post("/auth/"+action,json=dict(email=name+"@example.com",password="test-pass-123",name=name,**kwargs))
            self.assertEqual(response.status_code,200,response.text)
            return client,response.json()["id"]
        def post(client,path,**data):
            res=client.post("/school/"+path,json=data)
            self.assertEqual(res.status_code,200,res.text)
            return res.json()
        root,_=account("root","setup",code=classroom.setup_file().read_text())
        student,sid=account("learner",registration="ECE105")
        other,_=account("other")
        profile=dict(name=" New Name ",email="updated@example.com",registration="ece106",palette="jade")
        self.assertEqual(other.patch("/auth/me",json=profile).status_code,403)
        profile.update(password="test-pass-123",role="admin",id=sid)
        self.assertEqual(other.patch("/auth/me",json={**profile,"registration":"ECE105"}).status_code,409)
        self.assertEqual(other.patch("/auth/me",json={**profile,"palette":"invalid"}).status_code,422)
        self.assertEqual(other.patch("/auth/me",json=profile).status_code,200)
        saved=other.get("/auth/me").json()["user"]
        self.assertEqual((saved["role"],saved["registration"],saved["name"],saved["palette"],saved["email"]),
                         ("student","ECE106","New Name","jade","updated@example.com"))
        self.assertEqual(student.get("/auth/me").json()["user"]["palette"],"violet")
        for old,new in [("rose","ruby"),("amber","copper")]:
            with classroom.engine.begin() as db:
                classroom.query(db,"UPDATE accounts SET palette=:old WHERE id=:uid",old=old,uid=saved["id"])
            self.assertEqual(other.get("/auth/me").json()["user"]["palette"],new)
        for key in ("violet","ocean","jade","iris","lagoon","forest","plum","ruby","copper","slate"):
            self.assertEqual(other.patch("/auth/me",json={**profile,"palette":key}).json()["palette"],key)
        self.assertEqual(other.patch("/auth/me",json={**profile,"name":"other","email":"other@example.com","registration":""}).status_code,200)
        post(root,"accounts",name="teacher",email="teacher@example.com",password="test-pass-123",role="teacher")
        teacher,_=account("teacher","login")
        room=post(teacher,"groups/classrooms",name="Batch A")["id"]
        course=post(teacher,"groups/courses",name="Electronics")["id"]
        self.assertNotIn("users",root.get("/school").json())
        self.assertNotIn("audit",root.get("/school").json())
        self.assertNotIn("rooms",teacher.get("/school").json())
        self.assertEqual(root.get("/school/search?kind=people").json()["items"],[])
        for term in ("LEARN","learner@example.com","ece105"):
            self.assertEqual(teacher.get("/school/search",params={"kind":"students","q":term}).json()["items"][0]["id"],sid)
        self.assertEqual(student.get("/school/search?q=other").status_code,403)
        self.assertEqual(teacher.get("/school/search?kind=people&q=root").status_code,403)
        code=teacher.get("/school/details/rooms").json()["rooms"][0]["code"]
        self.assertNotEqual(code,post(teacher,"groups/classrooms",name="Batch A")["code"])
        teacher.patch(f"/school/groups/classrooms/{room}",json={"name":"Renamed"})
        self.assertEqual(teacher.get(f"/school/details/room?key={room}").json()["rooms"][0]["code"],code)
        post(teacher,f"rooms/{room}/members",name="learner@example.com")
        self.assertEqual(student.post("/school/groups/courses",json={"name":"Test"}).status_code,403)
        doc=fitz.open()
        doc.new_page().insert_text((30,70),"Experiment 1")
        job=teacher.post("/jobs?provider=none",files={"file":("lesson.pdf",doc.tobytes())}).json()["job_id"]
        jobs.process(job)
        self.assertEqual(teacher.get(f"/jobs/{job}/result").status_code,200)
        self.assertEqual(student.get(f"/jobs/{job}/result").status_code,403)
        self.assertEqual(TestClient(main.app).get(f"/jobs/{job}/pages/1").status_code,401)
        exp=post(teacher,f"courses/{course}/experiments",job=job)["ids"][0]
        url=f"/school/experiments/{exp}"
        edit=dict(title="Transistors",content={"text":"lesson"},version=1,publish=True,share_pdf=True)
        self.assertEqual(teacher.put(url,json=edit).status_code,200)
        self.assertEqual(student.get(url).status_code,404)
        self.assertEqual(student.get("/school").json()["courses"],[])
        post(teacher,"grants",course=course,room=room)
        self.assertEqual(student.get(url+"/pdf").status_code,200)
        self.assertEqual(student.put(url,json=edit).status_code,403)
        self.assertEqual(teacher.put(url,json={**edit,"title":"Private","version":2,"publish":False}).status_code,200)
        self.assertEqual(student.get(url).json()["title"],"Transistors")
        self.assertEqual(teacher.put(url,json=edit).status_code,409)
        future=post(teacher,f"courses/{course}/experiments",title="Future")["ids"][0]
        self.assertEqual(len(student.get("/school").json()["courses"][0]["experiments"]),1)
        self.assertEqual(teacher.put(f"/school/experiments/{future}",json=edit).status_code,200)
        self.assertEqual(len(student.get("/school").json()["courses"][0]["experiments"]),2)
        post(teacher,"grants",course=course,student="other@example.com",experiment=exp)
        self.assertEqual(other.get(url).status_code,200)
        self.assertEqual(other.get(url+"/pdf").status_code,403)
        self.assertEqual(other.get(f"/school/experiments/{future}").status_code,404)
        self.assertEqual(teacher.delete(f"/school/rooms/{room}/members/{sid}").status_code,200)
        self.assertEqual(student.get(url).status_code,404)
        with patch.object(main.circuits,"simulate",return_value=10):
            self.assertEqual(student.put("/circuits/saved/abc?revision=0",json={"name":"mine"}).status_code,200)
            self.assertEqual(other.get("/circuits/saved").json(),[])
            self.assertEqual(other.get("/circuits/saved/abc/netlist").status_code,404)
        self.assertEqual(root.patch(f"/school/accounts/{sid}",json={"role":"student","active":False}).status_code,200)
        self.assertEqual(student.get("/school").status_code,401)
        second,_=account("second",account_type="teacher")
        self.assertEqual(second.delete(f"/school/courses/{course}").status_code,403)
        self.assertEqual(second.put(url,json=edit).status_code,403)
        self.assertEqual(other.delete(f"/school/courses/{course}").status_code,403)
        self.assertEqual(root.post("/auth/register",json=dict(account_type="admin",email="invalid@example.com",password="test-pass-123",name="Invalid")).status_code,422)
        own=post(second,"groups/courses",name="Mine")["id"]
        self.assertEqual(second.delete(f"/school/courses/{own}").status_code,200)
        entries=[dict(title="Zener",figures=[dict(id=f"fig{i}",kind="circuit",caption=f"Bias {i}")],
                      lesson={"content":str(i)}) for i in range(4)]
        with patch.object(classroom,"load_source",return_value={"experiments":entries}):
            imported=post(teacher,f"courses/{course}/experiments",job=job,index=0)["ids"]
        self.assertEqual(len(imported),1)
        link=f"/school/experiments/{imported[0]}"
        payload=teacher.get(link).json()
        self.assertEqual([x["text"] for x in payload["content"]["lessons"]],["0","1","2","3"])
        files={"file":("example.png",b"example")}
        self.assertEqual(second.post(link+"/images",files=files).status_code,403)
        with patch.object(main,"circuit_netlist",return_value={"name":"Demo"}):
            fid=teacher.post(link+"/images",files=files).json()["id"]
        payload["content"]["lessons"][0]["blocks"]=[dict(uploadId=fid)]
        self.assertEqual(teacher.put(link,json={**edit,"content":payload["content"]}).status_code,200)
        post(teacher,"grants",course=course,student="other@example.com",experiment=imported[0])
        self.assertEqual(len(other.get(link).json()["figures"]),5)
        self.assertEqual(other.get(link+"/images/"+fid).content,b"example")
        review_url=link+"/images/"+fid+"/review"
        self.assertEqual(other.post(review_url).status_code,403)
        self.assertEqual(second.post(review_url).status_code,403)
        with patch.object(main,"circuit_netlist",return_value={"name":"Legacy","review":{"size":[1,2]}}):
            self.assertEqual(teacher.post(review_url).json()["review"]["size"],[1,2])
        fix=dict(figure=fid,netlist={"name":"Corrected"},review={"size":[3,4]},items=[])
        body={**edit,"content":payload["content"],"publish":False,"correction":fix,"version":2}
        self.assertEqual(teacher.put(link,json=body).status_code,422)
        with patch.object(main.circuits,"simulate",return_value=10):
            self.assertEqual(teacher.put(link,json=body).status_code,200)
            self.assertEqual(teacher.put(link,json=body).status_code,409)
        self.assertEqual(teacher.get(link).json()["figures"][-1]["netlist"]["name"],"Corrected")
        self.assertEqual(other.get(link).json()["figures"][-1]["netlist"]["name"],"Demo")
        self.assertEqual(root.delete(f"/school/courses/{course}").status_code,200)
        self.assertEqual(other.get(link).status_code,404)
        self.assertEqual(teacher.get(f"/jobs/{job}/result").status_code,200)
        with classroom.engine.connect() as db:
            self.assertEqual(db.scalar(text("SELECT count(*) FROM audit")),0)
