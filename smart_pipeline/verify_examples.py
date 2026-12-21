"""Audit saved inference results against the diagrams and the HCD annotations."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def overlap(a,b):
    a,b = np.asarray(a),np.asarray(b)
    inter = np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])))
    return inter / max(1,np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter)


def audit(folder):
    r = json.loads((folder/"result.json").read_text(encoding="utf8"))
    digest = lambda p: hashlib.sha256(p.read_bytes()).digest()
    src = Path(r["source"])
    assert digest(src) == digest(folder/("original"+src.suffix))
    for name in ["wires","skeleton"]:
        mask = cv2.imread(str(folder/(name+".png")),0)
        assert set(np.unique(mask)) <= {0,255}
    assert sorted(k for g in r["pin_groups"] for k in g["paths"]) == list(range(len(r["paths"])))
    owner = {p:g["id"] for g in r["pin_groups"] for p in g["paths"]}
    assert Counter(p for g in r["pin_groups"] for p in g["pins"]) == Counter(p["id"] for p in r["pins"])
    for c in r["crossings"]:
        for a,b in c["joined_path_pairs"]:
            assert owner[a] == owner[b]
    return r


def check_filter(result):
    assert sorted(t["text"] for t in result["texts"]) == sorted(["L1","L3","R4","C2","Vin","Vout"])
    components = {c["id"]:c for c in result["components"]}
    labels = {}
    for pin in result["pins"]:
        c = components[pin["component"]]
        label = c["class"]
        if label in ["inductor","port"]:
            label += "L" if c["polygon"][0][0] < 465 else "R"
        labels[pin["id"]] = label
    actual = sorted(sorted(labels[p] for p in g["pins"]) for g in result["pin_groups"])
    expected = [["portL","inductorL","voltage"],["inductorL","inductorR","capacitor"],
                ["portR","inductorR","resistor"],["voltage","capacitor","resistor","gnd"]]
    assert actual == sorted(sorted(g) for g in expected)
    assert all(p["attached"] for p in result["pins"])


def check_hand(result):
    with zipfile.ZipFile(ROOT/"phase1-data/raw/Digitize-HCD-v2.zip") as archive:
        records = json.loads(archive.read(next(p for p in archive.namelist() if p.endswith("text_annotations.json"))))
    gold = next(row["instances"] for row in records["data_list"] if row["file_name"] == "circuit_122.jpg")
    pred = result["texts"]
    ious = np.array([[overlap(a["bbox"], b["bbox"]) for b in pred] for a in gold])
    pairs = [(i,j) for i,j in zip(*linear_sum_assignment(-ious)) if ious[i,j]>=.5]
    exact = sum(gold[i]["text"] == pred[j]["text"] for i,j in pairs)
    class_names = json.loads((ROOT/"component detection model/phase1-expanded19.yaml").read_text())["names"]
    truth = np.loadtxt(ROOT/"phase1-data/prepared/detection/labels/test/hcd_circuit_122.txt")
    size = np.array(result["original_size"])
    component_scores = []
    for idx,x,y,w,h in truth:
        box = np.r_[(np.array([x,y])-np.array([w,h])/2)*size,(np.array([x,y])+np.array([w,h])/2)*size]
        component_scores.append([overlap(box,np.array(c["polygon"])[[0,2]].ravel())
                                 if c["class"] == class_names[int(idx)] else 0 for c in result["components"]])
    assigned = linear_sum_assignment(-np.array(component_scores))
    print(f'{result["ocr_engine"]}: {len(pred)} OCR outputs, {len(pairs)}/{len(gold)} localized at IoU >= .5, '
          f'{exact}/{len(gold)} exact transcriptions, '
          f'{sum(np.array(component_scores)[assigned]>=.5)}/{len(truth)} matching component detections')


if __name__ == "__main__":
    for prefix in ["", "reference-"]:
        check_filter(audit(HERE/"examples"/(prefix+"lowpass")))
        check_hand(audit(HERE/"examples"/(prefix+"handdrawn")))
        r1 = audit(HERE/"examples"/(prefix+"r1"))
        assert [t["text"] for t in r1["texts"]] == ["R1"]
        assert not r1["paths"]
    print("Both engines passed the printed net, R1, mask, original and connectivity checks.")

