import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock
from urllib.error import HTTPError

import jobs
import lessons
import main
from test_support import test_api
from fastapi.testclient import TestClient
from smart_pipeline.confidence import MIN_CONFIDENCE, recheck, review_netlist


class ReviewTests(unittest.TestCase):
    def test_junction_dot_spur_cannot_bridge_separate_wires(self):
        from itertools import combinations
        from tracing import crossing_graph
        paths = [dict(id=i, points=[[0,0],pt]) for i,pt in
                 enumerate([[0,-20],[0,20],[-20,0],[20,0],[1,1]])]
        dot = dict(point=[0,0], decision="join", arm_paths=[0,1,2,3],
                   joined_path_pairs=list(combinations(range(5),2)))
        marks, graph = crossing_graph(dict(paths=paths,crossings=[dot],pins=[]),{0:0})
        self.assertEqual(marks[0]["separate"],[(0,1),(2,3)])
        self.assertEqual(graph["links"],[(0,4)])

    def test_isolated_crossing_marks(self):
        from tracing import ambiguous_wiring
        arms=list(range(6))
        g=dict(paths=arms,pins=[])
        a=dict(crossings=[dict(uncertain=True,arm_paths=arms)],pin_groups=[g])
        self.assertFalse(ambiguous_wiring(a))
        g["pins"]=["p0"]
        self.assertTrue(ambiguous_wiring(a))
        g.update(paths=arms+[7],pins=[])
        self.assertTrue(ambiguous_wiring(a))

    def test_review_crossings(self):
        from tracing import review_data
        def mark(arms,uncertain=False):
            return dict(arm_paths=arms,uncertain=uncertain)
        marks=[mark([1,2,3,4]),mark([1,2,3,4],True),mark([1,2,3]),mark([5,6,7,8])]
        data=review_data(dict(simulator_export={},components=[],original_size=[100,100],
            pins=[],paths=[],pin_groups=[dict(id=0,pins=["p"],paths=[1])],crossings=marks))
        self.assertEqual(data["review"]["crossings"],marks[:2])

    def test_orientation_rejects_invalid_input(self):
        client=TestClient(test_api)
        for label in ("unknown","jfet"):
            res=client.post("/circuits/orientation",params={"label":label},files={"file":("crop.png",b"invalid")})
            self.assertEqual(res.status_code,422)

    def test_detection_policy(self):
        schema = json.loads((jobs.ROOT.parent/"phase2/orientation_v3/schema.json").read_text())
        self.assertEqual(set(schema["classes"]), set(MIN_CONFIDENCE))
        def box(score, label="resistor"):
            return dict(id="c1", model_label=label, score=score, box=(0,0,10,10), polygon=[])
        recheck([box(.65)], lambda: self.fail("Unnecessary second inference"))
        c = box(.61)
        recheck([c], lambda: [box(.78)])
        self.assertFalse(c["confidence_check"]["unresolved"])
        for retry in ([], [box(.62)], [box(.91,"capacitor")], [dict(box(.88),box=(12,12,22,22))]):
            c = box(.5)
            recheck([c], lambda: retry)
            net = review_netlist({"version":1}, dict(components=[c], simulator_export={}))
            self.assertEqual(net["status"],"needs_review")
            self.assertEqual(net["candidate"]["version"],1)
            self.assertEqual(net["review_items"][0]["minimum"],.65)

    def test_lesson_word_limits(self):
        lesson = dict.fromkeys(lessons.FIELDS,"Why?")
        lesson["title"] = "Excluded from the total"
        for count in (99,100,151,158,200,201):
            lesson["big_idea"] = ["One.", "word " * (count-len(lessons.FIELDS)+1)]
            with self.subTest(count=count):
                if 100 <= count <= 200:
                    self.assertEqual(lessons.validate(lesson),lesson)
                else:
                    with self.assertRaisesRegex(ValueError,f"has {count} words"):
                        lessons.validate(lesson)

    def test_rate_limit(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b'{"ok":true}'
        def failure(code, delay):
            return HTTPError("https://example.invalid",code,"error",{"Retry-After":delay},None)
        with patch("lessons.time.sleep") as sleep, patch("lessons.urlopen",side_effect=[failure(429,"3"), response]):
            self.assertTrue(lessons.post("https://example.invalid",{}, "fixture","Groq")["ok"])
            sleep.assert_called_once_with(3)
        for code, expected in [(429,"rate limit"),(401,"API key")]:
            with patch("lessons.urlopen",side_effect=failure(code,"90")) as send:
                with self.assertRaisesRegex(RuntimeError,expected):
                    lessons.post("https://example.invalid",{}, "fixture","Groq")
                self.assertEqual(send.call_count,1)

    def test_resume_with_figures(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(jobs,"DATA",Path(tmp)):
            jobs.initialize()
            with jobs.database() as db:
                db.execute("INSERT INTO jobs(id,status) VALUES('test','running')")
            exp = dict(title="Test",figures=[dict(id="p1",page=1,kind="circuit")])
            with patch("jobs.extract",return_value=(1,[exp])), patch("jobs.trace",return_value={"netlist":{"status":"needs_review"}}), patch("jobs.generate",side_effect=RuntimeError("429")):
                with self.assertRaisesRegex(RuntimeError,"429"):
                    jobs.process("test")
            with jobs.database() as db:
                db.execute("UPDATE jobs SET status='failed',error='429'")
            client=TestClient(test_api)
            self.assertEqual(client.get("/jobs/test/figures").json()["experiments"][0]["title"],"Test")
            self.assertEqual(client.post("/jobs/test/retry").status_code,202)
            self.assertEqual(client.post("/jobs/test/retry").status_code,409)
            with patch("jobs.trace",side_effect=AssertionError("Repeated trace")),patch("jobs.generate",return_value={"title":"Recovered"}):
                jobs.process("test")
            self.assertEqual(client.get("/jobs/test/result").json()["experiments"][0]["lesson"]["title"],"Recovered")
    def test_provider_and_empty_diagrams(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(jobs,"DATA",Path(tmp)):
            jobs.initialize()
            client = TestClient(test_api)
            upload = {"file":("test.pdf",b"%PDF-test","application/pdf")}
            self.assertEqual(client.post("/jobs?provider=invalid",files=upload).status_code,422)
            for provider in ("gemini","groq"):
                job = client.post("/jobs?provider="+provider,files=upload).json()["job_id"]
                exp = dict(title="Test",figures=[dict(id="table",kind="circuit",page=1),dict(id="graph",kind="graph",page=1)])
                empty = {"netlist":{"status":"needs_review"},"component_count":0}
                with patch("jobs.extract",return_value=(1,[exp])), patch("jobs.trace",return_value=empty), patch("jobs.generate",return_value={"title":"ok"}) as generate:
                    jobs.process(job)
                    self.assertEqual(generate.call_args.args[2],provider)
                data=client.get("/jobs/"+job+"/result").json()
                self.assertEqual(data["provider"],provider)
                self.assertEqual([f["id"] for f in data["experiments"][0]["figures"]],["graph"])

    def test_diagram_lessons(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(jobs,"DATA",Path(tmp)):
            jobs.initialize()
            client=TestClient(test_api)
            job=client.post("/jobs",files={"file":("lab.pdf",b"%PDF-test","application/pdf")}).json()["job_id"]
            exp=dict(title="Lab",text="Circuit evidence",figures=[dict(id="d"+str(n),kind="circuit",page=n) for n in (1,2)])
            def generate(item, model, provider):
                self.assertEqual(len(item["figures"]),1)
                return {"title":provider+item["figures"][0]["id"]}
            with patch("jobs.extract",return_value=(2,[exp])), patch("jobs.trace",return_value={"netlist":{"status":"needs_review"}}),patch("jobs.generate",side_effect=generate):
                jobs.process(job)
                path="/jobs/"+job+"/lessons"
                data=client.post(path+"/1?provider=groq").json()
                self.assertEqual([e["lesson"]["title"] for e in data["experiments"]],["geminid1","groqd2"])
                data=client.delete(path+"/0").json()
                self.assertNotIn("lesson",data["experiments"][0])
                self.assertEqual(data["experiments"][1]["lesson"]["title"],"groqd2")
                self.assertEqual(client.delete(path).status_code,200)
                data=client.get("/jobs/"+job+"/result").json()
                self.assertTrue(all("lesson" not in e and e["figures"] for e in data["experiments"]))
                self.assertEqual(client.post(path+"/0?provider=gemini").status_code,200)
