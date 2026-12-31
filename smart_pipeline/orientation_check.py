"""Orientation V3 inference shared by tracing and interactive crop comparisons."""
import base64
import io
import json
import sys
import zipfile

import numpy as np
from PIL import Image, ImageOps
import torch

from model_paths import MODELS, ORIENTATION
from orientation_net import OrientationNet


def classify(crop, family, model, schema):
    image = torch.from_numpy(np.asarray(crop, dtype=np.float32) / 255).permute(2, 0, 1)
    # OCR can identify a plate cell before orientation runs.
    class_id = schema["classes"].index("battery_plates" if family == "voltage" else family)
    states = schema["states_by_class_id"][str(class_id)]
    logits = model(image.unsqueeze(0), torch.tensor([class_id]))
    probs = logits[0, :len(states)].softmax(0)
    state = states[probs.argmax().item()]
    heads = {}
    for i, field in enumerate(schema["state_fields"]):
        # Marginal confidence for this field across compatible joint states.
        score = sum(p for p, row in zip(probs.tolist(), states) if row[i] == state[i])
        heads[field] = dict(label=state[i], score=min(score, 1.) if state[i] else 0.)
    return heads, int(probs.argmax()), float(probs.max())


def preview(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64,"+base64.b64encode(buffer.getvalue()).decode("ascii")


def references(family, states):
    matches = {}
    try:
        with zipfile.ZipFile(MODELS / "references.zip") as archive:
            for state in states:
                name = f"{family}/{state}.png"
                if name in archive.namelist():
                    with Image.open(io.BytesIO(archive.read(name))) as image:
                        matches[state] = preview(image.convert("RGB"))
    except (OSError, zipfile.BadZipFile):
        return {}
    return matches


@torch.inference_mode()
def check(family, mode, payload):
    torch.set_num_threads(2)
    with Image.open(io.BytesIO(payload),formats=["PNG"]) as im:
        if im.width!=im.height or im.width>1536:
            raise ValueError("Expected a square PNG crop")
        gray=im.convert("L")
    config=torch.load(ORIENTATION,map_location="cpu",weights_only=True,mmap=True)
    schema=config["schema"]
    model=OrientationNet(schema).eval()
    model.load_state_dict(config["model"])
    if mode=="contrast":
        gray=ImageOps.autocontrast(gray,cutoff=1)
    elif mode=="binary":
        import cv2
        gray=Image.fromarray(cv2.threshold(np.asarray(gray),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1])
    results=[]
    for size in (160,224,320):
        crop=gray.resize((size,size),Image.Resampling.LANCZOS).convert("RGB")
        heads,state,score=classify(crop,family,model,schema)
        results.append(dict(size=size,heads=heads,state=state,score=score,image=preview(crop)))
    return dict(results=results,references=references(family,{r["state"] for r in results}))


if __name__=="__main__":
    print(json.dumps(check(sys.argv[1],sys.argv[2],sys.stdin.buffer.read())))
