"""Store simulator-checked circuits independently of the extraction checkpoints."""
import json
import subprocess
import threading

from fastapi import APIRouter, HTTPException, Path, Query
from fastapi.responses import Response

import jobs

router = APIRouter(prefix="/circuits/saved")
checker = jobs.ROOT.parent / "frontend/scripts/check-circuit.mjs"
slots = threading.BoundedSemaphore(2)
key = Path(pattern=r"^[a-zA-Z0-9_-]{1,160}$")


def simulate(payload):
    if len(payload) > 1_000_000:
        raise HTTPException(413, "Circuit exceeds the 1 MB limit.")
    with slots:
        try:
            result = subprocess.run(["node", str(checker)], input=payload, capture_output=True,
                                    cwd=checker.parent, timeout=25, check=True)
            report = json.loads(result.stdout)
        except subprocess.TimeoutExpired:
            raise HTTPException(422, "Simulation timed out. Check the values and wiring.")
        except (OSError, subprocess.CalledProcessError, ValueError):
            raise HTTPException(503, "Simulation is unavailable. Check Node.js and frontend dependencies.")
    if report.get("error"):
        raise HTTPException(422, report["error"])
    if not report.get("samples"):
        raise HTTPException(422, "Simulation produced no samples.")
    return report["samples"]


@router.get("")
def saved_circuits():
    with jobs.database() as db:
        rows = db.execute("""SELECT * FROM circuit_versions v WHERE revision =
            (SELECT max(revision) FROM circuit_versions WHERE id=v.id) ORDER BY rowid DESC""")
        return [dict(dict(row), netlist=json.loads(row["netlist"])) for row in rows]


@router.get("/{circuit_id}/netlist")
def download(circuit_id: str = key, revision: int | None = Query(None, ge=1)):
    with jobs.database() as db:
        row = db.execute("""SELECT netlist FROM circuit_versions WHERE id=? AND
            (? IS NULL OR revision=?) ORDER BY revision DESC LIMIT 1""",
            (circuit_id,revision,revision)).fetchone()
    if not row:
        raise HTTPException(404, "Circuit version not found.")
    return Response(row[0], media_type="application/json",
                    headers={"Content-Disposition":f'attachment; filename="{circuit_id}.json"'})


@router.put("/{circuit_id}")
def submit(netlist: dict, circuit_id: str = key, revision: int = Query(ge=0)):
    payload = json.dumps(netlist, allow_nan=False)
    samples = simulate(payload.encode())
    with jobs.database() as db:
        db.execute("BEGIN IMMEDIATE")
        latest = db.execute("SELECT coalesce(max(revision),0) FROM circuit_versions WHERE id=?",
                            (circuit_id,)).fetchone()[0]
        if latest != revision:
            raise HTTPException(409, "A newer version exists. Reopen the saved circuit before editing.")
        db.execute("INSERT INTO circuit_versions(id,revision,netlist,samples) VALUES(?,?,?,?)",
                   (circuit_id,revision+1,payload,samples))
    return dict(id=circuit_id,revision=revision+1,samples=samples,netlist=netlist)


@router.delete("/{circuit_id}")
def delete_saved(circuit_id: str = key, revision: int = Query(ge=1)):
    with jobs.database() as db:
        db.execute("BEGIN IMMEDIATE")
        latest=db.execute("SELECT max(revision) FROM circuit_versions WHERE id=?",(circuit_id,)).fetchone()[0]
        if latest is None:
            raise HTTPException(404,"Circuit not found.")
        if latest!=revision:
            raise HTTPException(409,"This circuit changed. Reload before deleting it.")
        db.execute("DELETE FROM circuit_versions WHERE id=?",(circuit_id,))
    return {"deleted":circuit_id}
