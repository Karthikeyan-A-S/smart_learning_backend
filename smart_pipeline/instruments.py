"""Disambiguate instrument symbols using ink and labels from the source page."""
import re

import cv2
import numpy as np


def resolve_instruments(gray, components, texts, reader):
    protected = np.zeros_like(gray)
    height,width = gray.shape
    for c in components:
        x,y,r,b = c["box"]
        w,h = r-x,b-y
        if c["class"] in {"ammeter","voltmeter"} and .75 <= w/h <= 1.33:
            patch = gray[y:b,x:r]
            circles = cv2.HoughCircles(patch,cv2.HOUGH_GRADIENT,1,max(w,h),
                param1=80,param2=18,minRadius=max(4,int(.33*min(w,h))),maxRadius=int(.51*min(w,h)))
            if circles is None:
                continue
            cx,cy,rad = np.rint(circles[0,0]).astype(int)
            if abs(cx-w/2)>.15*w or abs(cy-h/2)>.15*h:
                continue
            d = int(.58*rad)
            glyph = patch[cy-d:cy+d+1,cx-d:cx+d+1]
            rgb = cv2.cvtColor(cv2.resize(glyph,(72,72)),cv2.COLOR_GRAY2BGR)
            (word,score) = reader.text_rec([rgb])[0][0]
            # A small, blurred V may score poorly even inside a clear ring.
            # Require agreement on a second crop and a nearby matching range.
            if word in {"A","V"} and .6 <= score < .85:
                unit = "V" if word=="V" else "[mµμuH]?A"
                nearby_range = any(re.fullmatch(r"\(?\d+[-–]\d+\)?"+unit,t["text"].replace(" ","")) and
                    np.linalg.norm(np.mean(t["polygon"],axis=0)-[x+cx,y+cy])<1.7*w for t in texts)
                d = int(.64*rad)
                alt = cv2.cvtColor(cv2.resize(patch[cy-d:cy+d+1,cx-d:cx+d+1],(72,72)),cv2.COLOR_GRAY2BGR)
                second,conf = reader.text_rec([alt])[0][0]
                reinforced = nearby_range and second==word and conf>=.6
            else:
                reinforced = False
            if word not in {"A","V"} or (score<.85 and not reinforced):
                continue
            if c["class"] != {"A":"ammeter","V":"voltmeter"}[word]:
                c["review_reason"] = "Check the meter type against its marking."
            c["instrument_marking"] = dict(text=word,confidence=float(score))
            cx,cy = x+cx,y+cy
            cv2.circle(protected,(cx,cy),rad+2,255,-1)
            # Find the lead axis outside the ring. Add clearance across that
            # axis so a residual arc cannot be mistaken for a third contact.
            def lead(dx,dy):
                xx = np.clip(cx+dx+np.arange(-3,4),0,width-1)
                yy = np.clip(cy+dy+np.arange(-3,4),0,height-1)
                return np.count_nonzero(gray[np.ix_(yy,xx)]<128)
            step = rad+7
            horizontal = min(lead(step,0),lead(-step,0)) > min(lead(0,step),lead(0,-step))
            c["meter_axis"] = "horizontal" if horizontal else "vertical"
            c["meter_center"] = (cx,cy)
            # Look outside the ring for a compact plus with crossing strokes.
            margin = 2*rad+2
            lx,ty = max(0,cx-margin),max(0,cy-margin)
            roi = gray[ty:cy+margin+1,lx:cx+margin+1]
            _,ids,stats,_ = cv2.connectedComponentsWithStats((roi<160).astype(np.uint8))
            signs = set()
            for idx,(sx,sy,sw,sh,area) in enumerate(stats[1:],1):
                if not (4<=sw<=rad and 4<=sh<=rad and .7<sw/sh<1.4):
                    continue
                dx,dy = lx+sx+sw/2-cx,ty+sy+sh/2-cy
                along,across = (dx,dy) if horizontal else (dy,dx)
                glyph = ids[sy:sy+sh,sx:sx+sw]==idx
                if (rad*.9<abs(along)<2*rad and abs(across)<rad and
                    glyph.sum(axis=0).max()>=.85*sh and glyph.sum(axis=1).max()>=.85*sw and
                    area<.55*sw*sh):
                    signs.add(("right" if along>0 else "left") if horizontal else ("down" if along>0 else "up"))
            if len(signs)==1:
                c["positive_direction"] = signs.pop()
            px,py = (1,4) if horizontal else (1,1)
            c["box"] = (max(0,cx-rad-px),max(0,cy-rad-py),
                        min(width,cx+rad+px+1),min(height,cy+rad+py+1))
        elif c["class"]=="rps_adjustable":
            middle = np.array([(x+r)/2,(y+b)/2])
            for t in texts:
                if (re.fullmatch(r"\(?\d+\s*[-–]\s*\d+\)?\s*V",t["text"],re.I)
                        and np.linalg.norm(np.mean(t["polygon"],axis=0)-middle)<2*max(w,h)):
                    c["supply_range"] = t["text"]
                    break
    return protected
