"""Render traced nets, component boxes, contact dots and a keyed orientation legend."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def render(image, result, mapping):
    h,w = image.shape[:2]
    scale = min(3.,max(1.,1000/w))
    def xy(p):
        return tuple(round(x*scale) for x in p)
    base = Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)).resize(xy((w,h)),Image.Resampling.LANCZOS)
    panel = 490
    comps = result["components"]
    out = Image.new("RGB",(base.width+panel,max(base.height,90+60*len(comps))),"white")
    out.paste(base)
    draw = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("arial.ttf",16)
        title = ImageFont.truetype("arialbd.ttf",21)
    except OSError:
        font,title = ImageFont.load_default(size=16),ImageFont.load_default(size=21)
    palette = ["#007d83","#c65019","#6655c3","#ad3068","#0075bd","#69821a","#963ea7"]
    paths = {p["id"]:p for p in result["paths"]}
    for i,net in enumerate(g for g in result["pin_groups"] if g["pins"]):
        for k in net["paths"]:
            points = [xy(p) for p in paths[k]["points"]]
            if len(points)>1:
                draw.line(points,fill=palette[i%len(palette)],width=max(3,round(2*scale)))
    x = base.width+18
    draw.text((x,16),"Wire trace and component pins",font=title,fill="#172d39")
    draw.text((x,48),"Colored lines = nets    •    Gold dots = measured pins",font=font,fill="#485c65")
    pins = {p["id"]:p for p in result["pins"]}
    for i,c in enumerate(comps):
        coords = [xy(p) for p in c["polygon"]]
        draw.line(coords+[coords[0]],fill="#176445",width=2)
        n = str(i+1)
        left,top = min(p[0] for p in coords), min(p[1] for p in coords)
        badge = left-29 if left>=29 else left+3
        draw.rounded_rectangle((badge,top,badge+26,top+21),radius=4,fill="#194f42")
        draw.text((badge+3,top),n,font=font,fill="white")
        row = 80+i*60
        info = mapping.get(c["id"],{})
        label = info.get("label",c["id"])
        if "value_label" in info:
            label += "  "+info["value_label"]["text"]
        model = c["raw_orientation"]
        orientation = c.get("positive_direction",model["direction"]["label"] or model["axis"]["label"])
        if "terminal_axis_degrees" in c:
            orientation = f"axis {c['terminal_axis_degrees']:.0f}°"
        elif c["class"] in ("npn","pnp","nmos","pmos"):
            orientation += " / "+model["mirror"]["label"]
        draw.text((x,row),f"{n}.  {label}   ·   {c['class']}   ·   {orientation}",font=font,fill="#173b35")
        endpoints = []
        for k in c["pins"]:
            px,py = xy(pins[k]["point"])
            draw.ellipse((px-5,py-5,px+5,py+5),fill="#ffce47",outline="#352b17",width=2)
            endpoint = info.get("pins",{}).get(k,k)
            endpoints.append(endpoint)
            suffix = endpoint.rsplit(".",1)[-1]
            draw.text((px+7,py-9),suffix,font=font,fill="#342100",stroke_width=2,stroke_fill="white")
        draw.text((x+24,row+23),"  /  ".join(endpoints),font=font,fill="#50636e")
    return out

