"""Recover text, symbols, wire geometry and electrical groups from a schematic."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
from typing import TypedDict

import cv2
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph
import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR
import torch

from confidence import recheck, review_netlist
from topology import topology
from vision import reconcile_contacts, side_contact, cut_symbols, ink, prepare, recover_small_labels, remove_text, resolve_output_ports
from values import unit_readings
from instruments import resolve_instruments
from diodes import resolve_zener
from reconcile import arbitrate

HERE = Path(__file__).resolve().parent
from model_paths import WORKSPACE, DETECTOR, ORIENTATION

sys.path.insert(0, str(WORKSPACE))
from orientation_check import classify, OrientationNet


def predict_orientation(frame, component, model, schema, *, rotated=False):
    # Match the V3 training crops, retaining lead context at the image edges.
    x, y, u, v = component["box"]
    side = math.ceil(1.55 * max(u-x, v-y))
    left, top = round((x+u-side)/2), round((y+v-side)/2)
    crop = Image.new("RGB", (side, side), "white")
    crop.paste(frame, (-left, -top))
    crop = crop.resize((224, 224), Image.Resampling.LANCZOS)
    if rotated:
        crop = crop.transpose(Image.Transpose.ROTATE_180)
    return classify(crop, component["class"], model, schema)[0]


class State(TypedDict, total=False):
    source: Path
    original: np.ndarray
    gray: np.ndarray
    matrix: np.ndarray
    changes: list
    texts: list
    clean: np.ndarray
    text_mask: np.ndarray
    components: list
    detections: list
    wires: np.ndarray
    skeleton: np.ndarray
    pins: list
    result: dict
    netlist: dict
    ocr_engine: str


def preprocess(s):
    gray, matrix, changes = prepare(cv2.cvtColor(s["original"], cv2.COLOR_BGR2GRAY))
    return dict(gray=gray, matrix=matrix, changes=changes)


def read_text(s, reader, unit_reader):
    if s["ocr_engine"] == "craft-parseq":
        texts = unit_readings(s["gray"], reader(s["gray"]), unit_reader)
        clean, mask, texts = recover_small_labels(*remove_text(s["gray"], texts),unit_reader)
        return dict(texts=texts, clean=clean, text_mask=mask)
    rows, _ = reader(s["gray"], use_cls=False)
    texts = [dict(text=t, confidence=float(score), polygon=poly) for poly, t, score in rows or []]
    clean, mask, texts = remove_text(s["gray"], texts)
    for item in texts:
        item["uncertain"] = item["confidence"] < .85
        if not item["uncertain"]:
            continue
        # Deskew the detected word separately. A high-contrast second read
        # can recover faint manuscript strokes lost during page resizing.
        quad = np.asarray(item["polygon"], np.float32)
        width = max(2, int(np.linalg.norm(quad[1]-quad[0])))
        height = max(2, int(np.linalg.norm(quad[3]-quad[0])))
        target = np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]])
        warp = cv2.getPerspectiveTransform(quad, target)
        crop = cv2.warpPerspective(s["gray"], warp, (width,height), borderValue=255)
        variants = [cv2.cvtColor(v, cv2.COLOR_GRAY2BGR) for v in
                    [255-ink(crop), cv2.normalize(crop,None,0,255,cv2.NORM_MINMAX)]]
        readings, _ = reader.text_rec(variants)
        scores = {item["text"]:item["confidence"]}
        for value, confidence in readings:
            if value:
                scores[value] = max(scores.get(value,0), float(confidence))
        item["text"] = max(scores, key=scores.get)
        item["confidence"] = scores[item["text"]]
        item["alternatives"] = scores
        item["uncertain"] = len(scores) > 1 or item["confidence"] < .85
    texts = unit_readings(s["gray"],texts,unit_reader)
    clean, mask, texts = recover_small_labels(*remove_text(s["gray"],texts),unit_reader)
    return dict(texts=texts, clean=clean, text_mask=mask)


@torch.inference_mode()
def detect_components(s, detector, size=960):
    frame = s["gray"]
    detection = detector.predict(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), device="cpu",
                                 imgsz=size, conf=.25, verbose=False)[0]
    components = []
    h,w = frame.shape
    for box in detection.boxes:
        l,t,r,b = box.xyxy[0].tolist()
        x,y = max(0, int(np.floor(l))), max(0, int(np.floor(t)))
        u,v = min(w, int(np.ceil(r))), min(h, int(np.ceil(b)))
        if x >= u or y >= v:
            continue
        # YOLO class-wise NMS can emit two different labels for virtually
        # identical ink. Keep its higher-scoring detection for that body.
        duplicate = False
        for other in components:
            a,b,c,d = other["box"]
            overlap = max(0,min(c,u)-max(a,x)) * max(0,min(d,v)-max(b,y))
            union = (u-x)*(v-y) + (c-a)*(d-b) - overlap
            if overlap / union > .85:
                duplicate = True
                break
        if duplicate:
            continue
        label = detection.names[int(box.cls.item())]
        components.append(dict(id=f"c{len(components)}", box=(x,y,u,v),
                               **{"class": label}, score=box.conf.item(), model_label=label))
    return dict(detections=components)


@torch.inference_mode()
def reconcile(s, detector, orientation, config, unit_reader):
    components = [dict(c) for c in s["detections"]]
    protected = resolve_instruments(s["gray"],components,s["texts"],unit_reader)!=0
    components = resolve_output_ports(s["clean"],components,s["texts"])
    components,texts,mask = arbitrate(s["gray"],s["text_mask"],components,s["texts"])
    mask[protected] = 0
    frame = s["gray"].copy()
    frame[mask!=0] = 255
    # Detection, confidence retries and V3 use the same grayscale drawing.
    # Text removal is for tracing only. It can erase parts of a symbol.
    for i,c in enumerate(components):
        c["id"] = f"c{i}"
    recheck(components, lambda: detect_components(s, detector, 1280)["detections"])
    rgb = Image.fromarray(s["gray"]).convert("RGB")
    for c in components:
        heads = predict_orientation(rgb, c, orientation, config["schema"])
        c["raw_orientation"] = heads
        if c["class"] in {"dc_source_round", "battery_plates", "rps_adjustable"}:
            c["detector_class"], c["class"] = c["class"], "voltage"
        if c["class"] in {"ammeter", "voltmeter"} and heads["direction"]["label"]:
            c.setdefault("positive_direction", heads["direction"]["label"])
        resolve_zener(s["gray"],c)
    return dict(components=components,texts=texts,clean=frame,text_mask=mask)


@torch.inference_mode()
def extract_wires(s, orientation, schema):
    binary = ink(s["gray"])
    binary[s["text_mask"] != 0] = 0
    wires, skeleton, pins = cut_symbols(binary, s["components"])
    components = [dict(c) for c in s["components"]]
    for c in components:
        if c["class"] != "ujt":
            continue
        points = [p["point"] for p in pins if p["component"]==c["id"]]
        side = side_contact(c["box"], points)
        first = c["raw_orientation"]
        if not side or first["direction"]["label"]==side:
            continue
        # A half turn preserves the mirror state. Accept a retry only when
        # its predicted emitter points to the measured side contact.
        retry = predict_orientation(Image.fromarray(s["gray"]).convert("RGB"), c,
                                    orientation, schema, rotated=True)
        opposite = {"left":"right","right":"left","up":"down","down":"up"}
        if retry["direction"]["label"] == opposite[side] and retry["direction"]["score"] >= .7:
            retry["direction"]["label"] = side
            c["initial_orientation"] = first
            c["raw_orientation"] = retry
        else:
            c["review_reason"] = "Check emitter orientation against the measured contacts."
    return dict(wires=wires, skeleton=skeleton, pins=pins, components=components)


def assemble(s):
    inverse = cv2.invertAffineTransform(s["matrix"])
    def original(points):
        array = np.asarray(points, dtype=float)
        return np.round(array @ inverse[:, :2].T + inverse[:, 2], 3).tolist()
    pins = [dict(p) for p in s["pins"]]
    paths, groups, crossings = topology(s["skeleton"], ink(s["gray"]), s["wires"], pins,
        [c["box"] for c in s["components"] if c["class"] == "cross-line-curved"])
    components_in=[dict(c) for c in s["components"]]
    reconcile_contacts(components_in,pins,groups,paths)
    for p in pins + crossings:
        p["point"] = original([p["point"]])[0]
        if "inferred_gap" in p:
            p["inferred_gap"] = original(p["inferred_gap"])
    for path in paths:
        path["points"] = original(path["points"])
    components = []
    for comp in components_in:
        x,y,u,v = comp["box"]
        record = {k: val for k,val in comp.items() if k != "box"}
        if "meter_center" in record:
            record["meter_center"] = original([record["meter_center"]])[0]
        record["polygon"] = original([[x,y],[u,y],[u,v],[x,v]])
        record["pins"] = [p["id"] for p in pins if p["component"] == comp["id"]]
        if comp["class"] in {"resistor","inductor","capacitor"} and len(record["pins"]) == 2:
            a,b = [p["point"] for p in pins if p["component"] == comp["id"]]
            record["terminal_axis_degrees"] = round(float(np.degrees(np.arctan2(b[1]-a[1], b[0]-a[0]))%180),2)
        components.append(record)
    text_records = []
    for item in s["texts"]:
        quad = np.asarray(original(item["polygon"]))
        bbox = np.concatenate([quad.min(axis=0), quad.max(axis=0)]).tolist()
        text_records.append(dict(item, polygon=quad.tolist(), bbox=bbox))
    return dict(result=dict(schema_version=1, source=str(s["source"]), coordinates="original image pixels, x/y",
        original_size=list(s["original"].shape[1::-1]), working_size=list(s["gray"].shape[::-1]),
        original_to_working=s["matrix"].tolist(), preprocessing=s["changes"],
        ocr_engine=s["ocr_engine"], texts=text_records, components=components,
        pins=pins, paths=paths, pin_groups=groups, crossings=crossings))


def finalize(s):
    from simulator_export import export
    result = dict(s["result"])
    try:
        netlist, mapping, assumptions = export(result,s["original"])
        result["simulator_export"] = dict(parts=mapping, assumptions=assumptions)
    except ValueError as exc:
        for c in result["components"]:
            if str(exc).startswith(c["id"]+" ") or str(exc).endswith("("+c["id"]+")"):
                c["review_reason"] = str(exc)
        netlist = dict(status="needs_review", reason=str(exc))
        result["simulator_export"] = netlist
    return dict(result=result, netlist=review_netlist(netlist, result))


def build(detector_file, orientation_file, engine="craft-parseq"):
    from ultralytics import YOLO
    cv2.setNumThreads(1)
    torch.manual_seed(0)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    unit_reader = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    if engine == "craft-parseq":
        from reference_ocr import CraftParseq
        reader = CraftParseq(HERE/".runtime")
    else:
        reader = unit_reader
    detector = YOLO(detector_file)
    config = torch.load(orientation_file, map_location="cpu", weights_only=True, mmap=True)
    if list(detector.names.values()) != config["schema"]["classes"]:
        raise ValueError("Detector classes do not match the orientation checkpoint")
    orientation = OrientationNet(config["schema"]).eval()
    orientation.load_state_dict(config["model"], strict=True)
    graph = StateGraph(State)
    stages = [("preprocess", lambda s: dict(preprocess(s), ocr_engine=engine)), ("ocr", lambda s: read_text(s, reader, unit_reader)),
              ("component_detection", lambda s: detect_components(s, detector)),
              ("reconcile", lambda s: reconcile(s, detector, orientation, config, unit_reader)),
              ("pins_and_wires", lambda s: extract_wires(s,orientation,config["schema"])), ("wire_topology", assemble), ("simulator_netlist", finalize)]
    for name, func in stages:
        graph.add_node(name, RunnableLambda(func))
    graph.add_edge(START,"preprocess")
    graph.add_edge("preprocess","ocr")
    graph.add_edge("preprocess","component_detection")
    graph.add_edge(["ocr","component_detection"],"reconcile")
    graph.add_edge("reconcile","pins_and_wires")
    graph.add_edge("pins_and_wires","wire_topology")
    graph.add_edge("wire_topology","simulator_netlist")
    graph.add_edge("simulator_netlist",END)
    return graph.compile()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ocr", choices=["craft-parseq","rapidocr"], default="craft-parseq")
    parser.add_argument("--detector", type=Path, default=DETECTOR)
    parser.add_argument("--orientation", type=Path, default=ORIENTATION)
    args = parser.parse_args()
    generated = ["gray.png", "text_mask.png", "clean.png", "wires.png", "skeleton.png", "result.json", "overlay.png", "netlist.json"]
    if any((args.out/name).resolve() == args.image.resolve() for name in generated):
        parser.error("Choose a separate output directory to preserve the input image")
    image = cv2.imdecode(np.fromfile(args.image, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        parser.error("Cannot decode the supplied image")
    args.out.mkdir(parents=True, exist_ok=True)
    (HERE/".runtime").mkdir(exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(HERE/".runtime"))
    state = build(args.detector, args.orientation, args.ocr).invoke(dict(source=args.image.resolve(), original=image))
    dest = args.out/("original"+args.image.suffix)
    if dest.resolve() != args.image.resolve():
        shutil.copyfile(args.image, dest)
    for key in ["gray", "text_mask", "clean", "wires", "skeleton"]:
        cv2.imencode(".png", state[key])[1].tofile(args.out/(key+".png"))
    result = state["result"]
    from overlay import render
    netlist = state["netlist"]
    mapping = result["simulator_export"].get("parts",{})
    render(image,result,mapping).save(args.out/"overlay.png")
    (args.out/"netlist.json").write_text(json.dumps(netlist, indent=2),encoding="utf8")
    (args.out/"result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps(netlist, indent=2))


if __name__ == "__main__":
    main()

