"""Read explicit electrical units and match each reading to one nearby body."""
import re
from diodes import zener_value
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def quantity(text):
    match = re.fullmatch(r"((?:\d*\.)?\d+)\s*([pPnNµμuUmkKM]?)\s*(Ω|Ω|[Oo]hms?|[VvFfHh])",text.strip())
    if not match:
        return None
    number,prefix,unit = match.groups()
    factor = {"":1,"k":1e3,"M":1e6,"m":1e-3,"µ":1e-6,"μ":1e-6,"u":1e-6,"n":1e-9,"p":1e-12}
    family={"v":"voltage","f":"capacitor","h":"inductor"}.get(unit.lower(),"resistor")
    return family,float(number)*factor[prefix if prefix=="M" else prefix.lower()]


def unit_readings(gray, texts, reader):
    # PARSeq's alphabet lacks omega. Accept explicit unit-bearing secondary
    # readings, preserving their positions and the primary transcription.
    padded = cv2.copyMakeBorder(gray,15,15,15,15,cv2.BORDER_CONSTANT,value=255)
    rows,_ = reader(padded,use_cls=False)
    for poly,text,score in rows or []:
        if not quantity(text) or score < .65:
            continue
        quad = np.clip(np.array(poly)-15,[0,0],[gray.shape[1]-1,gray.shape[0]-1])
        a,b = quad.min(axis=0),quad.max(axis=0)
        keep = []
        previous = []
        for t in texts:
            points = np.array(t["polygon"])
            lo,hi = points.min(axis=0),points.max(axis=0)
            overlap = np.maximum(0,np.minimum(b,hi)-np.maximum(a,lo)).prod()
            if overlap > .5*min((hi-lo).prod(),(b-a).prod()):
                previous.append(t["text"])
            else:
                keep.append(t)
        texts = keep+[dict(text=text,polygon=quad.tolist(),confidence=float(score),
                           uncertain=score<.85,reader="PP-OCRv4",primary_text=previous)]
    return texts


def match_values(comps,texts):
    matches = {}
    # OCR can split "1 kΩ" into two words. Require a close horizontal
    # neighbor on the same baseline and retain the combined source box.
    joined = []
    for unit in texts:
        if not re.fullmatch(r"(?:[pPnNµμuUmkKM]?[ΩΩQFfHh]|HF)",unit["text"]):
            continue
        l,t,r,b = unit["bbox"]
        numbers = [n for n in texts if re.fullmatch(r"\d+(?:\.\d+)?",n["text"])
                   and -1<=l-n["bbox"][2]<=b-t
                   and abs((n["bbox"][1]+n["bbox"][3]-t-b)/2)<.4*(b-t)]
        if len(numbers)==1:
            n = numbers[0]
            box = [n["bbox"][0],min(t,n["bbox"][1]),r,max(b,n["bbox"][3])]
            x,y,u,v = box
            joined.append(dict(text=n["text"]+unit["text"],bbox=box,polygon=[[x,y],[u,y],[u,v],[x,v]]))
    for family in ("resistor","capacitor","inductor","voltage","zener_diode"):
        bodies = [c for c in comps if c["class"]==family or (family=="resistor" and c["class"]=="variable_resistor")]
        labels = []
        for t in texts+joined:
            token = t["text"]
            # PARSeq's ASCII alphabet can render the ohm sign as Q. Only
            # resolve it after a numeric SI prefix in a resistor value field.
            if family=="resistor" and re.fullmatch(r"\d+(?:\.\d+)?\s*[kKM]Q",token):
                token = token[:-1]+"Ω"
            # A micro sign misread as H is ambiguous. Surface the
            # interpretation in review instead of silently using it.
            if family=="capacitor" and token.endswith("HF"):
                token=token[:-2]+"µF"
            q = quantity(token)
            if family=="zener_diode" and (volts:=zener_value(token)) is not None:
                q = (family,volts)
            if q and q[0]==family and (q[1]>0 or family=="voltage"):
                labels.append((t,q[1],token))
        if not bodies or not labels:
            continue
        cost = np.zeros((len(bodies),len(labels)+len(bodies))) + 1.0
        for i,c in enumerate(bodies):
            poly = np.array(c["polygon"])
            length = max(np.ptp(poly,axis=0).max(),10)
            for j,(t,_,_) in enumerate(labels):
                d = np.linalg.norm(np.mean(t["polygon"],axis=0)-poly.mean(axis=0))
                if family in ("capacitor","inductor","resistor"):
                    x,y,u,v=t["bbox"]
                    near=np.linalg.norm(np.maximum(0,np.maximum(poly.min(axis=0)-[u,v],[x,y]-poly.max(axis=0))))
                    cost[i,j]=(near+.3*d)/max(length,2*(v-y))
                else:
                    cost[i,j] = d/(length*(2 if family=="zener_diode" else 1))
        for i,j in zip(*linear_sum_assignment(cost)):
            if j<len(labels) and cost[i,j]<1:
                t,value,token = labels[j]
                matches[bodies[i]["id"]] = dict(value=value,text=token,raw_text=t["text"],bbox=t["bbox"])
    return matches
