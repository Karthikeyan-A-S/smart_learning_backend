"""Extract experiments and render labelled figures in PDF page coordinates."""
import re

import fitz


EXPERIMENT = re.compile(r"^(?:experiment|expt\.?)\s*(?:no\.?\s*)?[:.\-–]?\s*(\d+)\b", re.I)
GRAPH = re.compile(r"\b(graph|plot|waveforms?)\b", re.I)
FIGURE = re.compile(r"\b(fig(?:ure)?\.?\s*\d+|circuit diagram|schematic|model graph|waveforms?)\b", re.I)


def separate_regions(boxes):
    regions = []
    for box in boxes:
        region = fitz.Rect(box)
        if region.is_empty:
            continue
        while True:
            nearby = next((r for r in regions if (region + (-3, -3, 3, 3)).intersects(r)), None)
            if nearby is None:
                break
            regions.remove(nearby)
            region |= nearby
        regions.append(region)
    return sorted(regions, key=lambda r: (r.y0, r.x0))


def observation_table(page, clip):
    """Detect ruled tables even when the closest caption belongs to a circuit."""
    pix = page.get_pixmap(clip=clip, dpi=144, colorspace=fitz.csGRAY, alpha=False)
    w, h = pix.width, pix.height
    ink = pix.samples.translate(bytes(int(i < 185) for i in range(256)))

    def rules(length, span, stride):
        lines = []
        for i in range(length):
            pixels = ink[i::stride] if stride > 1 else ink[i*span:(i+1)*span]
            if pixels.count(1) >= .84 * span and (not lines or i-lines[-1] > 8):
                lines.append(i)
        return lines

    rows = rules(h, w, 1)
    if len(rows) < 3:
        return False
    cols = rules(w, h, w)
    if len(cols) < 3:
        return False
    headers = page.get_text(clip=clip)
    measurement = re.search(r"\b(volts?|mA|amps?|current|voltage|readings?)\b", headers, re.I)
    # Raster-only tables may have no searchable headers. Require a complete frame.
    framed = (rows[0] < h*.1 and rows[-1] > h*.9 and cols[0] < w*.1 and cols[-1] > w*.9)
    return bool(measurement or (framed and max(len(rows), len(cols)) >= 4))


def extract(pdf_path, output):
    experiments = []
    with fitz.open(pdf_path) as pdf:
        if not any(page.get_text().strip() for page in pdf):
            raise ValueError("This PDF has no selectable text. OCR it before upload.")
        current = None
        for page in pdf:
            blocks = sorted([(fitz.Rect(b[:4]), b[4].strip()) for b in page.get_text("blocks")
                             if b[6] == 0 and b[4].strip()], key=lambda b: (b[0].y0, b[0].x0))
            if not blocks:
                if not current or not page.get_image_info():
                    continue
                blocks = [(page.rect, "Illustration")]
            # Split at explicit experiment headings, including changes within a page.
            starts = [i for i, (_, t) in enumerate(blocks) if EXPERIMENT.match(t)]
            # Keep cover material with the first numbered experiment.
            if current is None and starts and starts[0]:
                blocks = blocks[starts[0]:]
                starts = [i - starts[0] for i in starts]
            aim = any(re.match(r"^aim\s*:", t, re.I) for _, t in blocks)
            images = [fitz.Rect(i["bbox"]) for i in page.get_image_info()]
            vectors = [fitz.Rect(d["rect"]) + (-1,-1,1,1) for d in page.get_drawings()]
            regions = separate_regions(images + vectors)
            for start, end in zip(sorted(set([0, *starts])), [*sorted(set(starts) - {0}), len(blocks)]):
                section = blocks[start:end]
                heading = section[0][1].splitlines()[0]
                marker = EXPERIMENT.match(heading)
                new = current is None or (marker and marker[1] != current["number"])
                if not starts and aim and current and current["has_aim"]:
                    new = True
                if new:
                    current = dict(title=heading, number=marker[1] if marker else None, has_aim=False,
                                   pages=[], text="", figures=[])
                    experiments.append(current)
                n = page.number + 1
                if n not in current["pages"]:
                    current["pages"].append(n)
                current["has_aim"] |= any(re.match(r"^aim\s*:", t, re.I) is not None for _, t in section)
                current["text"] += f"\n[Page {n}]\n" + "\n".join(t for _, t in section)
                labels = [(r,t) for r,t in section if len(t)<120 and FIGURE.search(t)
                          and (t.rstrip().endswith(":") or re.match(r"^(fig|schematic|circuit diagram|model graph|waveform)",t,re.I))]
                for j, box in enumerate(regions, 1):
                    if box.width < 45 or box.height < 24:
                        continue
                    if start and box.y0 < section[0][0].y0 or end < len(blocks) and box.y0 >= blocks[end][0].y0:
                        continue
                    def distance(label):
                        r = label[0]
                        return max(r.y0-box.y1,box.y0-r.y1,0) + max(r.x0-box.x1,box.x0-r.x1,0)
                    # Section headings introduce the figure below. A closer heading
                    # underneath often starts the next section (e.g. MODEL GRAPH).
                    candidates = [l for l in labels if distance(l) <= 65]
                    above = [l for l in candidates if l[0].y1 <= box.y0+2]
                    numbered = [l for l in candidates if re.match(r"^fig", l[1], re.I)]
                    label = min(numbered or above or candidates, key=distance, default=None)
                    # Uncaptioned raster figures can still be traced. Unlabelled vector tables cannot.
                    if not label or distance(label)>65:
                        if not any(box.intersects(i) for i in images):
                            continue
                        caption = "PDF figure"
                    else:
                        caption = label[1]
                    # A characteristic plot can continue on the next page without
                    # another MODEL GRAPH heading. Its axis and side labels are text
                    # objects outside the actual paths, so include them in the crop.
                    plot_label = next(((r,t) for r,t in section
                        if re.fullmatch(r"(input|output|transfer|drain) characteristics", t, re.I)
                        and box.y0 < r.y0 < box.y1 and distance((r,t)) < 30), None)
                    graph = bool(GRAPH.search(caption))
                    if plot_label and (graph or caption == "PDF figure"):
                        caption = plot_label[1]
                        graph = True
                        bounds = box + (-30, -5, 30, 5)
                        box = box | plot_label[0]
                        for r,t in section:
                            if len(t) < 45 and bounds.intersects(r) and not FIGURE.search(t):
                                box |= r
                    key = f"p{n}-f{j}"
                    clip = (box + (-2,-2,2,2)) & page.rect
                    if not graph and observation_table(page, clip):
                        continue
                    page.get_pixmap(clip=clip, dpi=180, alpha=False).save(output / (key+".png"))
                    current["figures"].append(dict(id=key, page=n, bbox=list(clip), caption=caption,
                        kind="graph" if graph else "circuit"))
        for experiment in experiments:
            del experiment["number"], experiment["has_aim"]
        return len(pdf), experiments
