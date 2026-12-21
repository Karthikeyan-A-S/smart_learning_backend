"""Run with a sample PDF path. External provider responses are local fixtures."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

from fastapi.testclient import TestClient
import jobs
import main
from test_support import test_api

LESSON = {
    "title":"Forward bias",
    "opening_question":"How does the current through a diode change as its voltage rises?",
    "big_idea":["A diode carries current more easily in one direction.",
                "Current is the amount of electric charge passing a point each second."],
    "action":"Follow the voltage axis of the model graph from left to right.",
    "watch_for":"Watch where the curve bends upward and current starts increasing more quickly.",
    "why_it_happens":"Applying voltage in the forward direction lowers a barrier inside the diode and lets more charge pass through it.",
    "prediction_question":"What change in current would you expect if you moved back toward the start of the curve?",
    "where_its_used":"A charger uses a rectifier circuit. Its diodes allow current to pass in one direction as the input voltage alternates."
}


def sibling_snapshot():
    hashes = {}
    for root in jobs.ROOT.parent.iterdir():
        if root == jobs.ROOT:
            continue
        digest = hashlib.sha256()
        if root.is_file():
            digest.update(str(root.stat().st_mtime_ns).encode())
        for path, dirs, files in os.walk(root):
            dirs.sort()
            for name in sorted(files):
                file = Path(path)/name
                stat = file.stat()
                digest.update(f"{file}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
        hashes[root.name] = digest.hexdigest()
    return hashes


def check(pdf):
    from tracing import ambiguous_wiring
    mark = {"crossings":[{"uncertain":True, "arm_paths":[1,2,3,4]}],
            "pin_groups":[{"paths":[1,3],"pins":[]},{"paths":[2,4],"pins":[]}]}
    assert not ambiguous_wiring(mark)
    mark["pin_groups"][0]["pins"].append("p1")
    assert ambiguous_wiring(mark)
    before = sibling_snapshot()
    jobs.DATA.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=jobs.DATA) as tmp:
        jobs.DATA = Path(tmp)
        jobs.initialize()
        client = TestClient(test_api)
        assert client.get("/jobs/missing/result").status_code == 404
        with pdf.open("rb") as stream:
            response = client.post("/jobs?provider=groq", files={"file":("sample.pdf",stream,"application/pdf")})
        assert response.status_code == 202
        job = response.json()["job_id"]
        base = f"/jobs/{job}"
        assert client.get(base+"/result").status_code == 202
        crash = """import jobs,os,sys,threading
from pathlib import Path
jobs.DATA=Path(sys.argv[1])
jobs.generate=lambda context,model,provider:os._exit(17)
jobs.work(threading.Event())"""
        worker = subprocess.run([sys.executable,"-B","-c",crash,tmp],cwd=jobs.ROOT,timeout=700)
        assert worker.returncode == 17
        assert client.get(base).json()["stage"] == "generating_lessons"
        def provider(url,body,key,service):
            assert service == "Groq"
            assert url == "https://api.groq.com/openai/v1/chat/completions"
            evidence = json.loads(body["messages"][1]["content"])
            assert evidence["web_sources"] == [] and evidence["search_status"] == "disabled"
            assert evidence["observation_source"] == "simulator" and evidence["available_controls"]
            return {"choices":[{"message":{"content":json.dumps(LESSON)}}]}
        with patch.object(jobs,"trace",side_effect=AssertionError("Repeated trace")), \
             patch.dict(os.environ,{"GROQ_API_KEY":"fixture","TAVILY_API_KEY":"unused"}),patch("lessons.post",side_effect=provider), \
             TestClient(test_api) as restarted:
            for _ in range(150):
                reply = restarted.get(base+"/result")
                if reply.status_code != 202:
                    break
                time.sleep(0.1)
            assert reply.status_code == 200, reply.text
            data = reply.json()
            assert data["job_id"] == job and len(data["experiments"]) == 1
            exp = data["experiments"][0]
            circuit, graph = exp["figures"]
            assert circuit["netlist"]["version"] == 1
            assert exp["figure_ref"] == circuit["id"] and graph["page"] == 2
            for url in [circuit["image_url"],circuit["overlay_url"],graph["image_url"]]:
                assert restarted.get(url).content.startswith(b'\x89PNG')
            print("Recovered same job; retrieved lesson, netlist, two figures and overlay.")
            with patch("jobs.generate",side_effect=RuntimeError("Groq unavailable")), \
                 patch("jobs.trace",return_value={"netlist":{"status":"needs_review"}}):
                with pdf.open("rb") as stream:
                    second = restarted.post("/jobs?provider=groq",files={"file":("sample.pdf",stream)}).json()
                for _ in range(150):
                    failure = restarted.get(second["result_url"])
                    if failure.status_code != 202:
                        break
                    time.sleep(0.1)
                assert failure.status_code == 409 and failure.json()["error"] == "Groq unavailable"
    after = sibling_snapshot()
    changed = [k for k in before.keys() | after.keys() if before.get(k)!=after.get(k)]
    assert not changed, changed
    print(f"Provider failure returned 409; {len(after)} sibling entries unchanged.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf",type=Path)
    check(parser.parse_args().pdf)

