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
        student,sid=account("learner")
        other,_=account("other")
        post(root,"accounts",name="teacher",email="teacher@example.com",password="test-pass-123",role="teacher")
        teacher,_=account("teacher","login")
        room=post(teacher,"groups/classrooms",name="Batch A")["id"]
        course=post(teacher,"groups/courses",name="Electronics")["id"]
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
