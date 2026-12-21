"""Resolve overlapping OCR and symbol proposals in working-image coordinates."""
import cv2
import numpy as np

from vision import ink


def arbitrate(gray, mask, components, texts):
    binary = ink(gray)
    retained = []
    for c in components:
        x,y,r,b = c["box"]
        body = binary[y:b,x:r] != 0
        removed = mask[y:b,x:r] != 0
        total = np.count_nonzero(body)
        if total and np.count_nonzero(body & removed) >= .9*total:
            continue
        retained.append(c)

    labels = []
    mask = mask.copy()
    for t in texts:
        polygon = np.float32(t["polygon"])
        lo,hi = polygon.min(axis=0),polygon.max(axis=0)
        for c in retained:
            x,y,r,b = c["box"]
            if not (x <= lo[0] and y <= lo[1] and hi[0] <= r and hi[1] <= b):
                continue
            # Require symbol ink around the marking. A loose detector box
            # alone can include an adjacent reference designator.
            clean_body = binary[y:b,x:r].copy()
            clean_body[mask[y:b,x:r]!=0] = 0
            contours,_ = cv2.findContours(clean_body,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            corners = polygon - [x,y]
            if not any(all(cv2.pointPolygonTest(contour,tuple(p),False)>=0 for p in corners)
                       for contour in contours) and not (
                           c.get("instrument_marking",{}).get("text")==t["text"]
                           and np.linalg.norm(polygon.mean(axis=0)-[(x+r)/2,(y+b)/2]) < .25*min(r-x,b-y)):
                continue
            c.setdefault("markings",[]).append(dict(text=t["text"],confidence=t["confidence"]))
            region = np.zeros_like(clean_body)
            cv2.fillConvexPoly(region,np.rint(corners).astype(np.int32),255)
            mask[y:b,x:r][cv2.dilate(region,np.ones((3,3),np.uint8))!=0] = 0
            break
        else:
            labels.append(t)
    return retained, labels, mask
