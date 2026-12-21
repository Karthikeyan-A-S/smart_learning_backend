"""Read-only adapter for the bundled tracing pipeline."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import mkdtemp

from smart_pipeline.model_paths import DETECTOR, ORIENTATION

ROOT = Path(__file__).resolve().parent


def ambiguous_wiring(analysis):
    """Ignore isolated marks whose paths reach no other path or pin."""
    groups = analysis.get("pin_groups", [])
    for crossing in analysis["crossings"]:
        if not crossing.get("uncertain"):
            continue
        arms = set(crossing.get("arm_paths", []))
        touched = [g for g in groups if arms.intersection(g["paths"])]
        connected = {path for g in touched for path in g["paths"]}
        if len(arms) < 4 or connected != arms or any(g["pins"] for g in touched):
            return True
    return False


def trace(figure, folder, *, image_path=None):
    pipeline = ROOT / "smart_pipeline"
    python = pipeline / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    required = [
        python, pipeline / "pipeline.py", pipeline / ".runtime/parseq/strhub",
        pipeline / ".runtime/parseq-bb5792a6.pt", pipeline / ".runtime/craft/craft_mlt_25k.pth",
        DETECTOR, ORIENTATION,
    ]
    missing = next((p for p in required if not p.exists()), None)
    if missing:
        raise RuntimeError(f"Missing prepared pipeline dependency: {missing}")
    cache = ROOT / "data/cache"
    env = os.environ.copy()
    for key in ("TMP", "TEMP", "TMPDIR", "YOLO_CONFIG_DIR", "HF_HOME", "TORCH_HOME",
                "MPLCONFIGDIR", "XDG_CACHE_HOME", "NUMBA_CACHE_DIR"):
        directory = cache / key.lower()
        directory.mkdir(parents=True, exist_ok=True)
        env[key] = str(directory)
    env.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", YOLO_AUTOINSTALL="false")
    # A child left running by an interrupted worker cannot overwrite the next attempt.
    attempt = Path(mkdtemp(prefix=figure["id"]+"-", dir=folder))
    with (attempt / "trace.log").open("wb") as log:
        source = image_path if image_path is not None else folder/(figure["id"]+".png")
        subprocess.run([python, "-B", pipeline/"pipeline.py", source,
                        "--out", attempt, "--detector", str(DETECTOR),
                        "--orientation", str(ORIENTATION)], cwd=attempt, env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True, timeout=600)
    net = json.loads((attempt/"netlist.json").read_text(encoding="utf8"))
    analysis = json.loads((attempt/"result.json").read_text(encoding="utf8"))
    return traced_result(net,analysis,str((attempt/"overlay.png").relative_to(folder)))


def traced_result(net,analysis,overlay):
    export = analysis["simulator_export"]
    reason = net.get("reason") if net.get("status") == "needs_review" else None
    gaps = [x for x in analysis["crossings"] if x["decision"]=="small_gap"]
    others = [x for x in analysis["crossings"] if x["decision"]!="small_gap"]
    warnings = []
    if gaps:
        warnings.append(f"Check {len(gaps)} inferred wire connection(s) across small gaps.")
    if ambiguous_wiring(dict(analysis,crossings=others)):
        warnings.append("Ambiguous wire crossing.")
    if warnings:
        reason = " ".join(([reason] if reason else [])+warnings)
        if net.get("status")=="needs_review":
            net["reason"]=reason
    if not reason and (not net.get("parts") or not net.get("wires")):
        reason = "No connected circuit was recovered."
    if reason and net.get("status") != "needs_review":
        net = {"status":"needs_review", "reason":reason, "candidate":net}
    return {"netlist":net, **review_data(analysis), "assumptions":export.get("assumptions", []),
            "component_labels":{p["id"]:p["label"] for p in export.get("parts", {}).values()},
            "overlay_path":overlay}


def crossing_graph(analysis, paths):
    """Expose path connectivity so a junction can be changed without guessing from colors."""
    import math
    by_id={p["id"]:p for p in analysis["paths"]}
    links=[]
    crossings=[]
    for x in analysis["crossings"]:
        arms=x.get("arm_paths",[])
        pairs=x.get("joined_path_pairs",[])
        if not (x.get("uncertain") or len(arms)>=4) or not (x.get("inferred_gap") or any(k in paths for k in arms)):
            links.extend(pairs)
            continue
        if len(arms)!=4 or len(set(arms))!=4 or not all(i in by_id for i in arms):
            links.extend(pairs)
            crossings.append(x)
            continue
        def vector(i):
            pts=by_id[i]["points"]
            center=x["point"]
            if math.dist(pts[-1],center)<math.dist(pts[0],center):
                pts=pts[::-1]
            px,py=pts[min(12,len(pts)-1)]
            length=max(1,math.dist((px,py),center))
            return ((px-center[0])/length,(py-center[1])/length)
        vectors={i:vector(i) for i in arms}
        options=[[(arms[0],i),tuple(j for j in arms[1:] if j!=i)] for i in arms[1:]]
        separate=pairs if x["decision"]=="pass_through" else min(options,key=lambda opt:sum(
            sum(u*v for u,v in zip(vectors[a],vectors[b])) for a,b in opt))
        crossings.append(dict(x,separate=separate))
        # Thinning a junction dot can leave tiny dead ends. They belong to
        # the ink of one arm and must never short both pass-through pairs.
        spurs = {i for pair in pairs for i in pair} - set(arms)
        links.extend((arms[0], i) for i in sorted(spurs))
    pins={}
    for pin in analysis["pins"]:
        if "path_id" in pin:
            pins[pin["id"]]=pin["path_id"]
        elif pin.get("attached"):
            near=[i for i,g in paths.items() if g==pin["group"]]
            if near:
                pins[pin["id"]]=min(near,key=lambda i:min(math.dist(pin["point"],pt) for pt in by_id[i]["points"]))
    return crossings,dict(links=links,pins=pins)


def review_data(analysis):
    export = analysis["simulator_export"]
    # Only expose geometry in the opt-in review response, never local file paths.
    groups = {g["id"]:g for g in analysis["pin_groups"] if g["pins"]}
    paths = {i:g["id"] for g in groups.values() for i in g["paths"]}
    crossings,graph=crossing_graph(analysis,paths)
    # A wire between two editable crossings can initially have no pins.
    arms = {i for x in crossings if x.get("separate") for i in x["arm_paths"]}
    for g in analysis["pin_groups"]:
        if not g["pins"] and arms.intersection(g["paths"]):
            paths.update({i:g["id"] for i in g["paths"]})
    review = dict(size=analysis["original_size"], pins=analysis["pins"],
                  components=analysis["components"], mapping=export.get("parts", {}),
                  crossings=crossings,graph=graph,
                  paths=[dict(id=p["id"],group=paths[p["id"]], points=p["points"]) for p in analysis["paths"]
                         if p["id"] in paths])
    return {"review":review, "component_count":sum(
        c["class"] not in {"cross-line-curved","port"} for c in analysis["components"])}
