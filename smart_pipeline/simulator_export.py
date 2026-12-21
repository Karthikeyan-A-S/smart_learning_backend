"""Translate measured contacts into the Circuit v1 document used by circuit-simulator."""
from collections import defaultdict
import math
from pathlib import Path
import re
from values import match_values

import cv2
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree

# kind, ID prefix, simulator default
KINDS = {"resistor":("R","R",1000), "capacitor":("C","C",1e-6),
         "npn":("NPN","Q",100), "pnp":("PNP","Q",100), "gnd":("G","G",0),
         "voltage":("V","V",5), "nmos":("NMOS","M",2), "pmos":("PMOS","M",2),
         "diode":("Silicon","D",1), "zener_diode":("Zener","D",5.1),
         "ammeter":("AM","AM",0), "voltmeter":("VM","VM",0),
         "ac_source_round":("V","V",1), "function_generator":("V","V",1),
         "jfet":("JFET","JF",2), "ujt":("UJT","U",7000),
         "amplifier":("OpAmp","E",10000), "inductor":("L","L",.001),
         "current":("I","I",.001), "switch":("Switch","SW",0),
         "source_round_plain":("V","V",0), "variable_resistor":("Rheostat","RV",1000), "cro_round":("VM","VM",0),
         "scr":("SCR","X",1000)}
REVIEW_DEFAULTS = {
    "jfet":"Confirm N-channel JFET, drain/source and 2 V pinch-off magnitude.",
    "ujt":"Confirm B1, B2 and 7 kOhm interbase resistance for the simplified UJT model.",
    "current":"Confirm 1 mA and current direction.",
    "inductor":"Confirm the 1 mH starting inductance.",
    "switch":"Confirm the switch starts open.",
    "amplifier":"Confirm the ideal amplifier inputs and gain of 10000.",
    "source_round_plain":"Choose source type, polarity and voltage. The draft starts at 0 V.",
}
VECTORS = {"left":(-1,0),"right":(1,0),"up":(0,-1),"down":(0,1)}


def center(c):
    return np.mean(c["polygon"],axis=0)


def labels_for(components,texts):
    choices = []
    for c in components:
        family = c["class"]
        if family == "port" or family == "vdd":
            pattern = r"V(?:cc|dd)"
        elif family in KINDS and family != "gnd":
            pattern = KINDS[family][1] + r"(?:[1-9]\d*|[A-Za-z]{1,2})"
        else:
            continue
        for i,t in enumerate(texts):
            if t["text"].strip().upper()=="RPS":
                if c.get("detector_class")!="rps_adjustable" and not c.get("supply_range"):
                    continue
            elif not re.fullmatch(pattern,t["text"],re.I):
                continue
            span = np.ptp(c["polygon"],axis=0)
            distance = np.linalg.norm((center(t)-center(c))/np.maximum(span,10))
            if distance < 2.6:
                choices.append((distance,c["id"],i))
    used, labels = set(), {}
    for _,key,i in sorted(choices):
        if key not in labels and i not in used:
            labels[key] = texts[i]["text"]
            used.add(i)
    return labels


def roles(c, contacts, gray):
    family = c["class"]
    if family=="port" and c.get("measurement") and contacts:
        return ["a"]*len(contacts),0
    if family in ("port","vdd","gnd"):
        if len(contacts)!=1:
            raise ValueError(f"{c['id']} needs one rail or ground contact")
        return ["a"],0
    pose = c["raw_orientation"]
    measured = c.get("contact_pose",{})
    direction = measured.get("direction",c.get("positive_direction",pose["direction"]["label"]))
    axis = np.array(VECTORS.get(direction,(0,-1)))
    points = np.array([p["point"] for p in contacts])-center(c)
    if family == "scr":
        if len(points) != 3:
            raise ValueError(f"{c['id']} needs three SCR contacts")
        mirror = pose["mirror"]
        across = points @ np.array([axis[1], -axis[0]])
        gate = int(np.argmax(across if measured.get("mirror",mirror["label"]) == "normal" else -across))
        cathode = max((i for i in range(3) if i != gate), key=lambda i: points[i] @ axis)
        if not measured and mirror["score"] < .7:
            c["review_reason"] = "Confirm SCR gate and cathode."
        names = ["g" if i == gate else "k" if i == cathode else "a" for i in range(3)]
        return names, {"down":0,"left":90,"up":180,"right":270}[direction]
    if family in ("npn","pnp","nmos","pmos","jfet","ujt","amplifier"):
        if len(points)!=3:
            raise ValueError(f"{c['id']} needs three measured contacts")
        base = int(np.argmax(points @ axis))
        ends = [i for i in range(3) if i!=base]
        perpendicular = np.array([axis[1],-axis[0]])
        ends.sort(key=lambda i:points[i] @ perpendicular)
        if family in ("npn","pnp"):
            # The emitter carries the arrowhead. Measure stroke thickness on
            # the two branches, away from the base bar and center junction.
            x,y,w,h = cv2.boundingRect(np.float32(c["polygon"]))
            region = gray[y:y+h,x:x+w]
            ink = cv2.threshold(region,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)[1]
            radius = cv2.distanceTransform(ink,cv2.DIST_L2,5)
            yy,xx = np.indices(ink.shape)
            offsets = np.stack([xx+x-center(c)[0],yy+y-center(c)[1]],axis=-1)
            across = offsets @ perpendicular
            # Ignore the crop boundary where the case outline meets a lead.
            interior = (np.abs(offsets[...,0]) < .41*w) & (np.abs(offsets[...,1]) < .41*h)
            branch = (offsets @ axis < 0) & interior
            scores = [float(radius[branch & (sign*across>2)].max(initial=0)) for sign in (-1,1)]
            # V3 defines normal as emitter above for both base-left BJTs.
            mirror = pose["mirror"]
            if max(scores) >= 1.7*max(1,min(scores)) and abs(scores[1]-scores[0]) >= 1:
                emitter = ends[int(np.argmax(scores))]
            elif mirror["label"] in ("normal","mirrored") and mirror["score"] >= .7:
                emitter_below = mirror["label"]=="mirrored"
                emitter = ends[int(emitter_below)]
            else:
                raise ValueError(f"{c['id']} emitter arrow and mirror state are ambiguous")
            names = ["e" if i==emitter else "b" if i==base else "c" for i in range(3)]
        else:
            mirror = pose["mirror"]
            drain = ends[int(mirror["label"] == "mirrored")]
            side, top, bottom = {"ujt":("e","b2","b1"),"amplifier":("out","plus","minus")}.get(family,("g","d","s"))
            names = [side if i==base else top if i==drain else bottom for i in range(3)]
            if mirror["score"] < .7:
                c["review_reason"] = "Confirm MOSFET drain and source."
        angle = {"left":0,"up":90,"right":180,"down":270}.get(direction,0)
        return names,angle
    if len(points)!=2:
        raise ValueError(f"{c['id']} needs two measured contacts")
    delta = points[1]-points[0]
    horizontal = abs(delta[0]) >= abs(delta[1])
    first = int(np.argmin(points[:,0 if horizontal else 1]))
    if family=="current":
        first = int(np.argmin(points @ axis))
    if family in ("diode","zener_diode","voltage","ac_source_round","cro_round") or (family in ("ammeter","voltmeter") and "positive_direction" in c):
        positive = int(np.argmax(points @ axis))
        first = 1-positive if family in ("diode","zener_diode") else positive
    names = ["a" if i==first else ("k" if family in ("diode","zener_diode") else "b") for i in range(2)]
    delta = points[1-first]-points[first]
    angle = round(math.degrees(math.atan2(delta[1],delta[0]))/90)*90
    return names,(angle-(0 if family=="resistor" else 90))%360


def mirrored_symbol(kind, terminals, contacts, angle):
    """Compare measured pin order with the simulator's unrotated symbol."""
    if len(terminals)!=3:
        return False
    points={role:np.array(pin["point"]) for role,pin in zip(terminals,contacts)}
    x,y=[(1,0),(0,1),(-1,0),(0,-1)][angle//90]
    if kind=="SCR":
        return bool((points["g"]-(points["a"]+points["k"])/2) @ (x,y)>0)
    top,low={"NPN":("c","e"),"PNP":("c","e"),"UJT":("b2","b1"),
             "OpAmp":("minus","plus")}.get(kind,("d","s"))
    return bool((points[top]-points[low]) @ (-y,x)>0)


def export(result,image):
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    comps = [c for c in result["components"] if c["class"]!="cross-line-curved"]
    labels = labels_for(comps,result["texts"])
    values = match_values(comps,result["texts"])
    for c in comps:
        if c["id"] in values and c["class"] in ("resistor","variable_resistor","capacitor","inductor"):
            c["value_label"]=values[c["id"]]
            if c["value_label"]["raw_text"].endswith("HF"):
                c["review_reason"]="Check capacitor units. OCR read HF, interpreted as µF."
    pin_by_id = {p["id"]:p for p in result["pins"]}
    ground_nets = {pin_by_id[k]["group"] for c in comps if c["class"]=="gnd" for k in c["pins"]}
    positions = np.array([center(c) for c in comps])
    if not len(positions):
        raise ValueError("No circuit components detected")
    low = positions.min(axis=0)
    span = np.maximum(np.ptp(positions,axis=0),1)
    used, reserved = set(),set(labels.values())
    circuit = dict(version=1,name=Path(result["source"]).stem,parts=[],wires=[],junctions=[],probe="",duration=.005)
    nets = defaultdict(list)
    location = {}
    mapping = {}
    assumptions = []
    ground, rails = [], []
    output_ports = {}
    meter_probes = {}
    for c in comps:
        key, family = c["id"], c["class"]
        label = labels.get(key,"")
        if family in {"port","vdd"} and not label:
            label = next((m["text"] for m in c.get("markings",[]) if m["text"].lower() in {"vcc","vdd"}),"")
        rail = family=="vdd" or (family=="port" and label.lower() in ("vcc","vdd"))
        port = family=="port" and not rail
        spec = ("V","V",5) if rail else ("J","J",0) if port else KINDS.get(family)
        if not spec:
            raise ValueError(f"Simulator has no supported export for {family} ({key})")
        kind,prefix,value = spec
        part = label if re.fullmatch(prefix+r"[1-9]\d{0,4}",label) and label not in used else ""
        if not part:
            n = 1
            while prefix+str(n) in used|reserved:
                n+=1
            part = prefix+str(n)
        used.add(part)
        pins = [pin_by_id[k] for k in c["pins"]]
        if any(not p["attached"] for p in pins):
            raise ValueError(f"{key} has an unattached contact")
        terminals,rotation = roles(c,pins,gray)
        x,y = np.rint([105,40]+(center(c)-low)/span*[405,220]).astype(int).tolist()
        if port:
            circuit["junctions"].append(dict(id=part,x=x,y=y))
        else:
            record = dict(id=part,k=kind,value=value,rotation=rotation,x=x,y=y)
            if mirrored_symbol(kind,terminals,pins,rotation):
                record["mirrored"]=True
            if rail:
                record.update(value=0,bias=5,x=min(610,x+85),y=y+40)
                rails.append(part)
                assumptions.append(f"{label or family} represented by {part}, 5 V DC relative to ground.")
            elif family=="ammeter":
                assumptions.append(f"{part} is an ideal two-terminal ammeter.")
            elif family in ("ac_source_round","function_generator"):
                record.update(drive="sine", bias=0, frequency=100)
                circuit["acSource"] = part
                c["review_reason"] = "Confirm waveform, polarity, 1 V peak and 100 Hz."
                assumptions.append(f"{part} starts as a 1 V peak sine wave at 100 Hz.")
            elif "value_label" in c:
                record["value"]=c["value_label"]["value"]
            elif family in REVIEW_DEFAULTS:
                c["review_reason"] = (c.get("review_reason","")+" "+REVIEW_DEFAULTS[family]).strip()
                assumptions.append(f"{part}: {REVIEW_DEFAULTS[family]}")
                if family=="source_round_plain":
                    record["bias"]=0
            elif family=="variable_resistor":
                c["review_reason"] = "Confirm the two-terminal resistance setting."
                assumptions.append(f"{part} represents an adjustable resistor at 1 kOhm.")
            elif family in ("voltmeter","cro_round"):
                signal = [p for p in pins if p["group"] not in ground_nets]
                if len(signal)==1:
                    meter_probes[key] = signal[0]["group"]
                assumptions.append(f"{part} is an ideal two-terminal voltage probe for {family}.")
            elif c.get("supply_range"):
                bounds = re.findall(r"\d+",c["supply_range"])
                record.update(value=0,bias=float(bounds[0]))
                assumptions.append(f"{part} adjustable supply {c['supply_range']}, initialized at its lower limit.")
                circuit.setdefault("dcSource", part)
                circuit.setdefault("acSource", part)
            elif family=="voltage" and c.get("detector_class")=="rps_adjustable":
                record.update(value=0, bias=0)
                circuit.setdefault("dcSource", part)
                assumptions.append(f"{part} adjustable DC supply starts at 0 V.")
            elif family!="gnd":
                if key in values:
                    if family=="voltage":
                        record.update(value=0,bias=values[key]["value"])
                    else:
                        record["value"] = values[key]["value"]
                else:
                    if family=="voltage":
                        record.update(value=0, bias=value)
                    assumptions.append(f"{part} uses simulator default value {value}.")
            circuit["parts"].append(record)
        mapping[key] = dict(id=part,label=label or part,pins={})
        if key in values:
            mapping[key]["value_label"] = values[key]
        for pin,t in zip(pins,terminals):
            endpoint = part if port else part+"."+t
            mapping[key]["pins"][pin["id"]] = endpoint
            if endpoint not in nets[pin["group"]]:
                nets[pin["group"]].append(endpoint)
            if c.get("measurement")=="Vout":
                output_ports.setdefault(part,set()).add(pin["group"])
            location[endpoint] = pin["point"]
            if family=="gnd":
                ground.append(endpoint)
            if family in ("npn","pnp") and t=="c" and not circuit["probe"]:
                circuit["probe"] = endpoint
    sources = [p for p in circuit["parts"] if p["k"]=="V" and p["id"] not in rails]
    if not ground and len(sources)==1:
        source = sources[0]
        circuit["parts"].append(dict(id="G1",k="G",value=0,rotation=0,x=source["x"],y=source["y"]+60))
        circuit["wires"].append([source["id"]+".b","G1.a"])
        assumptions.append("Use the negative supply terminal as the simulator zero-volt reference.")
    for members in nets.values():
        if len(members)>1:
            pts = [location[m] for m in members]
            distances = cdist(pts,pts)
            distances[distances==0] = .001
            np.fill_diagonal(distances,0)
            for a,b in zip(*minimum_spanning_tree(distances).nonzero()):
                circuit["wires"].append([members[a],members[b]])
    for rail in rails:
        if not ground:
            raise ValueError("Supply reference requires a measured ground symbol")
        circuit["wires"].append([rail+".b",ground[-1]])
    for t in result["texts"]:
        if t["text"]=="A" and location:
            pos = center(t)
            nearest = min(location,key=lambda k:np.linalg.norm(pos-location[k]))
            if np.linalg.norm(pos-location[nearest]) < 3*max(np.ptp(t["polygon"],axis=0)):
                circuit["probe"] = nearest
    ground_groups = {group for group,members in nets.items() if any(g in members for g in ground)}
    if len(output_ports)==2:
        signal = [port for port,groups in output_ports.items() if groups.isdisjoint(ground_groups)]
        if len(signal)==1:
            circuit["probe"] = signal[0]
            for info in mapping.values():
                if info["id"] in output_ports:
                    info["label"] = "Vout" if info["id"]==signal[0] else "Vout return"
    if not circuit["probe"]:
        circuit["probe"] = next(
            (m for m in location if "." in m and not m.startswith(("G", "VM", "AM"))),
            next((m for m in location if "." in m and not m.startswith("G")), ""),
        )
    for key,group in meter_probes.items():
        terminals = [t for t in nets[group] if not t.startswith(("G", "VM", "AM"))] or nets[group]
        if terminals:
            terminal = next((t for t in terminals if t.endswith((".c",".b")) and t.startswith("Q")),terminals[0])
            mapping[key]["probe_terminal"] = terminal
    if meter_probes:
        probes = [mapping[key]["probe_terminal"] for key in meter_probes if "probe_terminal" in mapping[key]]
        if probes:
            circuit["probe"] = next((t for t in probes if t.startswith("Q") and t.endswith(".c")),probes[0])
    return circuit,mapping,assumptions
