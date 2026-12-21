"""Check diode proposals for the two opposed hooks on a Zener cathode."""
import re

import cv2
import numpy as np


def hooked_cathode(gray, box, direction):
    turns = {"down":0, "left":1, "up":2, "right":3}
    if direction not in turns:
        return False
    x,y,r,b = box
    pad = max(3,round(.3*max(r-x,b-y)))
    # A detector box can end in the middle of the hooks. Preserve the
    # proposal center even at the page boundary.
    padded = cv2.copyMakeBorder(gray,pad,pad,pad,pad,cv2.BORDER_CONSTANT,value=255)
    patch = np.rot90(padded[y:b+2*pad,x:r+2*pad],turns[direction])
    mask = cv2.threshold(patch,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)[1]
    h,w = mask.shape
    mid = w//2
    # A bar crosses the lead axis, on the cathode side of the body.
    for row in range(h//2,h-pad):
        xs = np.flatnonzero(mask[row])
        for run in np.split(xs,np.where(np.diff(xs)>1)[0]+1):
            length = len(run)
            if length < max(6,.4*(w-2*pad)) or not run[0]<mid<run[-1]:
                continue
            depth = max(3,round(.22*length))
            if row-depth<0 or row+depth>=h:
                continue
            def hook(edge,side,step):
                last = edge
                for dy in range(1,depth+1):
                    nearby = np.flatnonzero(mask[row+step*dy,max(0,last-2):last+3])+max(0,last-2)
                    if not len(nearby):
                        return False
                    last = nearby[0] if side<0 else nearby[-1]
                return (last-edge)*side >= 1
            for step in (-1,1):
                if hook(run[0],-1,step) and hook(run[-1],1,-step):
                    return True
    return False


def resolve_zener(gray, component):
    if component["class"]!="diode":
        return
    direction = component["raw_orientation"]["direction"]["label"]
    if hooked_cathode(gray,component["box"],direction):
        component.update(detector_class="diode",classification_evidence="opposed cathode hooks")
        component["class"] = "zener_diode"


def zener_value(text):
    match = re.fullmatch(r"(?:FZ|V[Zz]|Zener)\s*[:=]?\s*(\d+(?:\.\d+)?)\s*V?",text,re.I)
    return float(match[1]) if match and float(match[1])>0 else None
