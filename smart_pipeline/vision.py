"""Raster operations in working-image coordinates (x, y)."""
import re

import cv2
import numpy as np
from skimage.morphology import skeletonize


def ink(gray):
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]


def prepare(gray):
    h, w = gray.shape
    lo, hi = np.percentile(gray, [1, 99])
    changes = []
    if 10 < hi - lo < 135:
        gray = np.uint8(np.clip((gray.astype(float) - lo) * 255 / (hi - lo), 0, 255))
        changes.append("contrast")
    binary = ink(gray)
    # Isolated one-pixel flecks are safe to remove even beside thin conductors.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    isolated = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] == 1) + 1
    if len(isolated) > max(15, gray.size / 20000):
        gray = gray.copy()
        gray[np.isin(labels, isolated)] = 255
        changes.append("speckle")
    lines = cv2.HoughLinesP(ink(gray), 1, np.pi / 360, 30,
                            minLineLength=max(25, min(h, w) // 9), maxLineGap=3)
    angle = 0.
    if lines is not None:
        lines = lines.reshape(-1, 4)
        delta = lines[:, 2:] - lines[:, :2]
        angles = (np.degrees(np.arctan2(delta[:, 1], delta[:, 0])) + 45) % 90 - 45
        nearby = angles[np.abs(angles) < 12]
        if len(nearby) >= 4:
            median = float(np.median(nearby))
            if .45 < abs(median) and np.mean(np.abs(nearby - median) < 1.25) >= .65:
                angle = median
                changes.append("deskew")
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    bounds = np.ceil(np.abs(matrix[:, :2]) @ [w, h]).astype(int)
    matrix[:, 2] += (bounds - [w, h]) / 2
    gray = cv2.warpAffine(gray, matrix, tuple(bounds), borderValue=255)
    return gray, matrix, changes


def remove_text(gray, texts):
    binary = ink(gray)
    radius = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    mask = np.zeros_like(gray)
    accepted = []
    for item in texts:
        poly = np.rint(item["polygon"]).astype(np.int32)
        region = np.zeros_like(gray)
        cv2.fillConvexPoly(region, poly, 255)
        ids, counts = np.unique(labels[(region != 0) & (binary != 0)], return_counts=True)
        glyphs = ids[(counts >= 2) & (counts >= .72 * stats[ids, cv2.CC_STAT_AREA])]
        # Coils and transistor arrows often look like characters to OCR.
        # Require some independent ink in the proposed word before erasing.
        if not len(glyphs) or counts[np.isin(ids,glyphs)].sum() < .25 * counts.sum():
            continue
        accepted.append(item)
        glyph_mask = np.uint8(np.isin(labels, glyphs)) * 255
        x, y, w, h = cv2.boundingRect(poly)
        # Restore long straight strokes only with line support outside both
        # ends of the text region. This also handles oblique conductors.
        margin = max(8, min(w, h))
        left, top = max(0, x-margin), max(0, y-margin)
        box = np.s_[top:y+h+margin, left:x+w+margin]
        local, inside = binary[box], region[box]
        lines = cv2.HoughLinesP(local, 1, np.pi/180, max(10, margin),
                                minLineLength=margin*2, maxLineGap=1)
        keep = np.zeros_like(local)
        for x1, y1, x2, y2 in ([] if lines is None else lines.reshape(-1, 4)):
            if not inside[y1, x1] and not inside[y2, x2]:
                mid_radius = radius[top+(y1+y2)//2, left+(x1+x2)//2]
                cv2.line(keep, (x1, y1), (x2, y2), 255,
                         max(3, 2*int(np.ceil(mid_radius))+2))
        inside[keep != 0] = 0
        # Preserve any stroke entering the box on a bend or ending inside
        # it. Only independent glyphs or ink on a supported straight-line
        # component can be removed with this evidence.
        supported = np.unique(labels[box][keep.astype(bool) & (local != 0)])
        touching = region & binary & (np.isin(labels, supported).astype(np.uint8)*255)
        erased = cv2.dilate(touching | glyph_mask, np.ones((3,3), np.uint8))
        erased[box][(keep != 0) & (glyph_mask[box] == 0)] = 0
        mask |= erased
    clean = gray.copy()
    clean[mask != 0] = 255
    return clean, mask, accepted


def recover_small_labels(clean, mask, texts, reader):
    """Read isolated glyph clusters at crop scale after the page OCR pass."""
    binary = ink(clean)
    _, ids, stats, _ = cv2.connectedComponentsWithStats(binary)
    width, height, area = stats[:,2:].T
    eligible = (width <= 24) & (height <= 24) & (area >= 2)
    eligible[0] = False
    glyphs = eligible[ids].astype(np.uint8)
    grouped = cv2.dilate(glyphs, np.ones((3,5), np.uint8))
    count, groups, boxes, _ = cv2.connectedComponentsWithStats(grouped)
    crops, candidates = [], []
    for i in range(1,count):
        x,y,w,h = boxes[i,:4]
        if not (7 <= w <= 80 and 6 <= h <= 30):
            continue
        region = np.s_[y:y+h,x:x+w]
        selected = (groups[region]==i) & (glyphs[region]!=0)
        if np.unique(ids[region][selected]).size < 2:
            continue
        dx,dy,gw,gh = cv2.boundingRect(selected.astype(np.uint8))
        # Strip neighboring circuit ink before enlarging the OCR crop.
        patch = np.where(selected,clean[region],255)[dy:dy+gh,dx:dx+gw]
        patch = cv2.copyMakeBorder(patch,1,1,1,1,cv2.BORDER_CONSTANT,value=255)
        patch = cv2.resize(patch,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)
        crops.append(cv2.cvtColor(patch,cv2.COLOR_GRAY2BGR))
        candidates.append((region,selected,(x+dx,y+dy,gw,gh)))
    if crops:
        readings,_ = reader.text_rec(crops)
        for (word,score),(region,selected,box) in zip(readings,candidates):
            if score < .72 or not re.fullmatch(r"[RCLQVDIM][A-Za-z0-9]{1,4}",word,re.I):
                continue
            x,y,w,h = box
            # Dilate only into background so even an adjacent one-pixel lead survives.
            halo = cv2.dilate(selected.astype(np.uint8),np.ones((3,3),np.uint8))!=0
            erase = selected | (halo & (binary[region]==0))
            clean[region][erase] = 255
            mask[region][erase] = 255
            texts.append(dict(text=word,confidence=float(score),uncertain=score<.85,
                              polygon=[[x,y],[x+w,y],[x+w,y+h],[x,y+h]],reader="PP-OCRv4 glyph crop"))
    return clean,mask,texts


def resolve_output_ports(gray, components, texts):
    """Reject a switch proposal on the empty Vout gap between two terminal markers."""
    ports = [c for c in components if c["class"] == "port"]
    ignored = set()
    for c in components:
        if c["class"] != "switch":
            continue
        x,y,r,b = c["box"]
        if not any(t["text"].strip().lower() in {"out","vout"} and
                   cv2.pointPolygonTest(np.float32(t["polygon"]),
                                        ((x+r)/2,(y+b)/2),True) >= -min(r-x,b-y)
                   for t in texts):
            continue
        vertical = b-y >= r-x
        patch = ink(gray)[y:b,x:r]
        if not vertical:
            patch = patch.T
        rows,cols = np.nonzero(patch)
        if not len(rows) or np.ptp(cols)>max(2,.12*patch.shape[1]):
            continue  # An angled blade or other symbol ink is present.
        occupied = np.unique(rows)
        bands = np.split(occupied,np.where(np.diff(occupied)>1)[0]+1)
        if len(bands)!=2 or occupied[0]!=0 or occupied[-1]!=patch.shape[0]-1:
            continue
        transverse = (x if vertical else y)+np.median(cols)
        ends = [[],[]]
        for port in ports:
            l,t,u,v = port["box"]
            across,along = ((l+u)/2,(t+v)/2) if vertical else ((t+v)/2,(l+u)/2)
            if abs(across-transverse)>max(3,min(u-l,v-t)/2):
                continue
            start,stop = (y,b) if vertical else (x,r)
            if along < start:
                ends[0].append((start-along,port))
            elif along > stop:
                ends[1].append((along-stop,port))
        if all(ends):
            for side in ends:
                port = min(side,key=lambda e:e[0])[1]
                port["measurement"] = "Vout"
                port["rejected_gap_detection"] = dict(id=c["id"], score=c["score"], label="switch")
            ignored.add(c["id"])
    return [c for c in components if c["id"] not in ignored]


def side_contact(box, points):
    """Locate a third lead when the other two enter opposite box edges."""
    if len(points)!=3:
        return None
    x,y,u,v = box
    edges = set()
    for px,py in points:
        sides = [k for k,on in (("left",px==x-1),("right",px==u),
                                 ("up",py==y-1),("down",py==v)) if on]
        if len(sides)!=1:
            return None
        edges.add(sides[0])
    if len(edges)==3:
        return next(iter(edges-({"left","right"} if {"left","right"}<=edges else {"up","down"})))


def cut_symbols(binary, components):
    """Find contiguous ink contacts just outside each symbol before erasure."""
    h, w = binary.shape
    wires = binary.copy()
    pins = []
    for comp in components:
        if comp["class"] == "cross-line-curved":
            continue
        x, y, u, v = comp["box"]
        border = []
        if y > 0:
            border.extend((i, y-1) for i in range(x, u))
        if u < w:
            border.extend((u, i) for i in range(y, v))
        if v < h:
            border.extend((i, v) for i in reversed(range(x, u)))
        if x > 0:
            border.extend((x-1, i) for i in reversed(range(y, v)))
        groups = []
        for p in border:
            if binary[p[1], p[0]]:
                if not groups or groups[-1] is None:
                    groups.append([])
                groups[-1].append(p)
            elif groups and groups[-1] is not None:
                groups.append(None)
        if border and len(groups) > 1 and groups[-1] and binary[border[0][1], border[0][0]]:
            groups[0] = groups.pop() + groups[0]
        if comp["class"] in {"ammeter","voltmeter"} and not comp.get("meter_axis"):
            # A printed polarity mark can touch a round meter's bounding box.
            # Remove off-axis contacts only if two opposing leads are present.
            contacts = list(filter(None,groups))
            if len(contacts)>2:
                for axis,mid,edges in [(0,(x+u)/2,{y-1,v}),(1,(y+v)/2,{x-1,u})]:
                    leads = [g for g in contacts if abs(g[len(g)//2][axis]-mid)<=.13*min(u-x,v-y)]
                    if len(leads)==2 and {g[len(g)//2][1-axis] for g in leads}==edges:
                        groups = leads
                        break
        if comp["class"]=="jfet":
            # Nearby gate lettering can touch the crop. Keep the central lead
            # only when two other sides already account for drain and source.
            direction = comp["raw_orientation"]["direction"]["label"]
            groups = list(filter(None, groups))
            axis = 0 if direction in ("left","right") else 1
            edge = {"left":x-1, "right":u, "up":y-1, "down":v}[direction]
            gate = [g for g in groups if g[len(g)//2][axis]==edge]
            if len(gate)>1 and len(groups)-len(gate)==2:
                mid = (y+v)/2 if axis==0 else (x+u)/2
                lead = min(gate,key=lambda g:abs(g[len(g)//2][1-axis]-mid))
                # A printed G may be thicker than the actual gate wire.
                # Require a straight run outside the crop on the center line.
                px,py=lead[len(lead)//2]
                dx,dy={"left":(-1,0),"right":(1,0),"up":(0,-1),"down":(0,1)}[direction]
                span=max(7,round(.28*min(u-x,v-y)))
                continuous=all(0<=px+dx*d<w and 0<=py+dy*d<h and
                    binary[py+dy*d,px+dx*d] for d in range(span))
                if abs(lead[len(lead)//2][1-axis]-mid)<.1*min(u-x,v-y) and (
                        continuous or all(len(g)<len(lead) for g in gate if g is not lead)):
                    groups = [g for g in groups if g not in gate or g is lead]
        for group in filter(None, groups):
            if comp.get("detector_class") == "rps_adjustable":
                # The diagonal adjustment arrow can also intersect the box.
                px, py = group[len(group)//2]
                vertical = comp["raw_orientation"]["direction"]["label"] in ("up", "down")
                offset = abs(px-(x+u)/2) if vertical else abs(py-(y+v)/2)
                if offset > max(3, .2 * (u-x if vertical else v-y)):
                    continue
            if comp.get("meter_axis"):
                # Round panel-meter leads enter at opposite ends of a diameter.
                px,py = group[len(group)//2]
                cx,cy = comp["meter_center"]
                horiz = comp["meter_axis"]=="horizontal"
                if abs((py-cy) if horiz else (px-cx)) > max(3,.13*min(u-x,v-y)):
                    continue
            # A nearby trace can graze the outside of the rectangle. Count
            # only contacts that actually continue into the detected body.
            if not any(binary[max(y,py-1):min(v,py+2), max(x,px-1):min(u,px+2)].any()
                       for px, py in group):
                continue
            pins.append({"id": f"p{len(pins)}", "component": comp["id"],
                         "point": group[len(group)//2], "contact_width": len(group)})
    for comp in components:
        if comp["class"] != "cross-line-curved":
            x, y, u, v = comp["box"]
            wires[y:v, x:u] = 0
    return wires, (skeletonize(wires > 0).astype(np.uint8) * 255), pins



def reconcile_contacts(components, pins, groups, paths):
    """Ignore clipped meter rims and isolated ink touching the SCR box."""
    drop=set()
    owners={p["id"]:p["component"] for p in pins}
    by_group={g["id"]:g for g in groups}
    for c in components:
        contacts=[p for p in pins if p["component"]==c["id"]]
        x,y,u,v=c["box"]
        if c["class"] in {"ammeter","voltmeter"} and len(contacts)==3:
            for a,b in [(0,1),(1,2),(2,0)]:
                first,second=contacts[a],contacts[b]
                other=contacts[3-a-b]
                if not (first["attached"] and first["group"]==second["group"]!=other["group"]):
                    continue
                p,q=first["point"],second["point"]
                if np.linalg.norm(np.subtract(p,q))>.22*min(u-x,v-y):
                    continue
                for axis,edges in [(0,{x-1,u}),(1,{y-1,v})]:
                    if p[axis]==q[axis] and {p[axis],other["point"][axis]}==edges:
                        first["point"]=tuple(round((i+j)/2) for i,j in zip(p,q))
                        drop.add(second["id"])
                        break
                if second["id"] in drop:
                    break
        if c["class"] in {"npn","pnp"} and len(contacts)==4:
            # A clipped circular outline can yield two hits on the same lead.
            for i,a in enumerate(contacts):
                for b in contacts[i+1:]:
                    if not a["attached"] or a["group"]!=b["group"]:
                        continue
                    pa,pb=a["point"],b["point"]
                    if np.linalg.norm(np.subtract(pa,pb))>.24*min(u-x,v-y):
                        continue
                    mid=tuple(round((i+j)/2) for i,j in zip(pa,pb))
                    if side_contact(c["box"],[mid]+[k["point"] for k in contacts if k not in (a,b)]):
                        a["point"]=mid
                        drop.add(b["id"])
                        break
                if any(k["id"] in drop for k in contacts):
                    break
        if c["class"]!="scr":
            continue
        def stray(pin):
            group=by_group[pin["group"]]
            return (len(group["pins"])>=2 and all(owners[k]==c["id"] for k in group["pins"])
                    and all(len(paths[k]["points"])<.4*min(u-x,v-y) for k in group["paths"]))
        leads=[p for p in contacts if not stray(p)]
        side=side_contact(c["box"],[p["point"] for p in leads])
        if not side or len({p["group"] for p in leads})!=3 or not all(p["attached"] for p in leads):
            continue
        drop.update(p["id"] for p in contacts if p not in leads)
        # The gate approaches the cathode end. Use a clear offset only if
        # the measured gate side disagrees with the predicted geometry.
        axis,edge={"right":(0,u),"left":(0,x-1),"down":(1,v),"up":(1,y-1)}[side]
        gate=next(p for p in leads if p["point"][axis]==edge)
        offset=gate["point"][1-axis]-((y+v)/2 if axis==0 else (x+u)/2)
        if abs(offset)<.18*(v-y if axis==0 else u-x):
            continue
        direction=("down" if offset>0 else "up") if axis==0 else ("right" if offset>0 else "left")
        normal={"down":"right","right":"up","up":"left","left":"down"}[direction]
        mirror="normal" if side==normal else "mirrored"
        pose=c["raw_orientation"]
        if (direction,mirror)!=(pose["direction"]["label"],pose["mirror"]["label"]):
            c["contact_pose"]=dict(direction=direction,mirror=mirror)
            c["review_reason"]="Check SCR gate and cathode. The wire contacts disagree with the orientation model."
    if drop:
        pins[:]=[p for p in pins if p["id"] not in drop]
        for group in groups:
            group["pins"]=[k for k in group["pins"] if k not in drop]
