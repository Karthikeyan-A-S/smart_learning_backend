"""Exercise only disposable queue data. No model or provider calls."""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import fitz
from fastapi.testclient import TestClient
import jobs
import main
from test_support import test_api


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        root=self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(jobs,"DATA",Path(root)))
        jobs.initialize()
        self.client=TestClient(test_api)

    def test_serial_images(self):
        pix=fitz.Pixmap(fitz.csRGB,fitz.IRect(0,0,8,8),False)
        images=[]
        keys=[]
        for i in range(3):
            pix.clear_with(i)
            images.append(pix.tobytes("png"))
            response=self.client.post("/image-jobs",files={"file":(f"{i}.png",images[-1])})
            self.assertEqual(response.status_code,202,response.text)
            keys.append(response.json()["job_id"])
        self.assertEqual([r["job_id"] for r in self.client.get("/image-jobs").json()],keys)
        stop=threading.Event()
        seen=[]
        def trace(fig,folder,image_path):
            seen.append(folder.name)
            if len(seen)==3:
                stop.set()
            if len(seen)==2:
                raise RuntimeError("invalid test diagram")
            return dict(netlist={"status":"needs_review"},review={"test":folder.name})
        with patch.object(jobs,"trace",trace),patch.object(jobs.logging,"exception"):
            jobs.work(stop)
        self.assertEqual(seen,keys)
        self.assertEqual([r["status"] for r in self.client.get("/image-jobs").json()],["succeeded","failed","succeeded"])
        for i in [0,2]:
            self.assertEqual(self.client.get(f"/image-jobs/{keys[i]}/source").content,images[i])
            self.assertEqual(self.client.get(f"/jobs/{keys[i]}/result").json()["review"]["test"],keys[i])
        self.assertEqual(self.client.post(f"/jobs/{keys[1]}/retry").status_code,202)
        self.assertEqual(self.client.delete(f"/jobs/{keys[1]}").status_code,200)
        self.assertFalse((jobs.DATA/keys[1]).exists())
        self.assertEqual(self.client.post("/image-jobs",files={"file":("bad.png",b"oops")}).status_code,415)

    def test_manage_experiments(self):
        job=self.client.post("/jobs",files={"file":("lab.pdf",b"%PDF-test")}).json()["job_id"]
        path="/jobs/"+job
        data=dict(job_id=job,experiments=[dict(title=t,figures=[]) for t in ["one","two"]])
        with jobs.database() as db:
            db.execute("UPDATE jobs SET status='running' WHERE id=?",(job,))
        self.assertEqual(self.client.delete(path).status_code,409)
        with jobs.database() as db:
            db.execute("UPDATE jobs SET status='succeeded' WHERE id=?",(job,))
            db.execute("INSERT INTO checkpoints VALUES(?,?,?)",(job,"result",json.dumps(data)))
            db.execute("INSERT INTO circuit_versions(id,revision,netlist,samples) VALUES(?,1,'{}',1)",("jobs-"+job+"-artifacts-1",))
        item=path+"/experiments/"
        self.assertEqual(self.client.patch(item+"1?revision=0&name=New").status_code,200)
        self.assertEqual(self.client.delete(item+"0?revision=0").status_code,409)
        self.assertEqual(self.client.delete(item+"0?revision=1").status_code,200)
        remaining=self.client.get(path+"/result").json()["experiments"]
        self.assertEqual([r["display_name"] for r in remaining],["New"])
        self.assertEqual(self.client.delete(path).status_code,200)
        self.assertFalse((jobs.DATA/job).exists())
        with jobs.database() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0],0)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM circuit_versions").fetchone()[0],1)

    def test_manual_diagrams(self):
        pdf = fitz.open()
        page = pdf.new_page()
        page.insert_text((40,40), "Experiment 1")
        page.insert_text((40,95), "Circuit diagram:")
        for x in range(40,241,50):
            page.draw_line((x,100),(x,190))
        for y in (100,120,140,190):
            page.draw_line((40,y),(240,y))
        page.insert_text((50,115),"Forward Bias    Reverse Bias")
        page.insert_text((50,135),"V (volts)   I (mA)")
        for y in (260,440):
            page.insert_text((40,y-10),"Circuit diagram:")
            page.draw_rect((40,y,240,y+90))
            page.draw_circle((140,y+45),18)
        job=self.client.post("/jobs?provider=none",files={"file":("lab.pdf",pdf.tobytes())}).json()["job_id"]
        with patch.object(jobs,"trace",return_value={"netlist":{"status":"needs_review"}}) as trace, \
             patch.object(jobs,"generate") as generate, patch.object(jobs,"model_for") as model:
            jobs.process(job)
            self.assertEqual(trace.call_count,2)
            generate.assert_not_called()
            model.assert_not_called()
        path="/jobs/"+job
        def entries():
            return self.client.get(path+"/result").json()["experiments"]
        self.assertEqual(len(entries()),2)
        self.assertTrue(all("lesson" not in e for e in entries()))
        lesson={"title":"Trial","content":"Aim\nRecord readings"}
        url=path+"/lessons/1?revision="
        self.assertEqual(self.client.put(url+"0",json=lesson).status_code,200)
        self.assertEqual(self.client.put(url+"0",json=lesson).status_code,409)
        lesson["content"]="Updated"
        self.assertEqual(self.client.put(url+"1",json=lesson).status_code,200)
        delete=path+"/experiments/0?revision="
        self.assertEqual(self.client.delete(delete+"2").status_code,200)
        self.assertEqual(entries()[0]["lesson"],lesson)
        self.assertEqual(self.client.delete(delete+"3").status_code,200)
        self.assertEqual(entries(),[])
        self.assertTrue((jobs.DATA/job/"upload.pdf").exists())

    def test_generate_after_manual_import(self):
        job=self.client.post("/jobs?provider=none",files={"file":("lab.pdf",b"%PDF-test")}).json()["job_id"]
        path="/jobs/"+job
        with jobs.database() as db:
            db.execute("UPDATE jobs SET status='failed' WHERE id=?",(job,))
        self.assertEqual(self.client.get(path).json()["provider"],"none")
        self.assertEqual(self.client.post(path+"/retry").status_code,202)
        data=dict(job_id=job,experiments=[dict(title="One",figures=[])])
        with jobs.database() as db:
            db.execute("UPDATE jobs SET status='succeeded' WHERE id=?",(job,))
            db.execute("INSERT INTO checkpoints VALUES(?,?,?)",(job,"result",json.dumps(data)))
        url=path+"/lessons/0?revision=0"
        with patch.object(jobs,"generate",return_value={"title":"Generated"}) as generate:
            response=self.client.post(url+"&provider=gemini")
            self.assertEqual(response.json()["experiments"][0]["lesson"]["title"],"Generated")
            generate.assert_called_once()
        self.assertEqual(self.client.delete(url).status_code,409)


    def test_lab_manual_crops(self):
        samples = Path(__file__).resolve().parents[1] / "experiment pdfs"
        if not all((samples / f"Expt_{n}.pdf").exists() for n in (2,3)):
            self.skipTest("Sample lab PDFs unavailable")

        def figures(n):
            folder = jobs.DATA / str(n)
            folder.mkdir()
            _, experiments = jobs.extract(samples / f"Expt_{n}.pdf", folder)
            return [f for exp in experiments for f in exp["figures"]]

        zener = figures(2)
        self.assertEqual([f["id"] for f in zener if f["kind"]=="circuit"],
                         ["p2-f4","p2-f5","p3-f6","p4-f1"])
        self.assertNotIn("p3-f4", [f["id"] for f in zener])
        bjt = figures(3)
        self.assertEqual([(f["page"],f["kind"],f["caption"]) for f in bjt], [
            (2,"circuit","CIRCUIT DIAGRAM:"),
            (2,"graph","Input Characteristics"),
            (3,"graph","Output Characteristics"),
        ])
        with fitz.open(samples / "Expt_3.pdf") as doc:
            for fig in bjt[1:]:
                text = doc[fig["page"]-1].get_text(clip=fitz.Rect(fig["bbox"]))
                self.assertIn(fig["caption"], text)
                self.assertIn("volts", text)

    def test_worksheet_with_attached_diagram(self):
        pdf=fitz.open()
        pdf.new_page().insert_text((50,70),"Experiment 8")
        pdf.new_page().insert_text((50,70),"CIRCUIT DIAGRAM: Draw the given circuit")
        job=self.client.post("/jobs?provider=none",files={"file":("worksheet.pdf",pdf.tobytes())}).json()["job_id"]
        path="/jobs/"+job
        with patch.object(jobs,"generate",side_effect=AssertionError), patch.object(jobs,"trace",side_effect=AssertionError):
            jobs.process(job)
        section,=self.client.get(path+"/result").json()["experiments"]
        self.assertTrue(section["source_section"])
        self.assertEqual(section["pages"],[1,2])
        self.assertEqual(self.client.get(path+"/pages/3").status_code,404)
        image=self.client.get(path+"/pages/2").content
        self.assertTrue(image.startswith(b"\x89PNG"))
        lesson={"title":"My worksheet","content":"First observation"}
        self.assertEqual(self.client.put(path+"/lessons/0?revision=0",json=lesson).status_code,200)
        attach=path+"/experiments/0/diagrams?revision=1"
        files={"file":("Test.png",image)}
        with patch.object(main,"trace",return_value={"component_count":0}):
            self.assertEqual(self.client.post(attach,files=files).status_code,422)
        with patch.object(main,"trace",return_value={"component_count":3,"netlist":{"status":"needs_review"}}):
            response=self.client.post(attach,files=files)
            self.assertEqual(response.status_code,200,response.text)
            self.assertEqual(self.client.post(attach,files=files).status_code,409)
        original,diagram=self.client.get(path+"/result").json()["experiments"]
        self.assertEqual(original["lesson"],lesson)
        self.assertNotIn("lesson",diagram)
        self.assertEqual(self.client.get(diagram["figures"][0]["image_url"]).content,image)
        self.assertEqual(self.client.delete(path+"/experiments/1?revision=2").status_code,200)
        self.assertEqual(self.client.get(path+"/result").json()["experiments"],[original])
