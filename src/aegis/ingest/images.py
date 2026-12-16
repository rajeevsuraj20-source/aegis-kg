"""Raster images: HMI screenshots and the electrical schematic PNG.

Everything here that reads characters is model-based (Tesseract LSTM) and carries
a confidence; everything that finds geometry (panels, boxes, lines) is
deterministic OpenCV.

HMI screenshots (dark theme)
  * panels = large rectangles found with Canny + external contours;
  * OCR the whole frame inverted and contrast-stretched at 2x (--psm 11, sparse);
  * any word under OCR_RETRY_CONF is re-read from its own crop at 3x with Otsu
    thresholding (--psm 7); the better reading wins and the retry is recorded;
  * words are assigned to the panel that contains them (or the nearest panel
    within 30 px: one summary row overflows its panel border), clustered into
    rows by y (labels sit ~10 px below their right-aligned values), and split into
    cells at horizontal gaps > 30 px;
  * a row of >= 3 upper-case cells is a table header; later rows in that panel map
    cells to the nearest header column.

Electrical schematic (white background)
  * boxes = connected regions of the box fill colour; label = OCR of the box
    interior (inset 8 px so the rounded border is not read as glyphs);
  * remaining ink outside boxes is split into connected components: thin long
    components (length >= 30 px, mean thickness <= 6 px) are wires, the rest is text;
  * a wire component touching exactly two boxes is an edge; more than two means
    crossing lines -> pairwise edges with low confidence and a flag;
  * text components are merged into blobs; each blob's angle is found with the same
    projection-profile search used for the scan (+-15 deg), rotated level, then OCR'd.
    This recovers the rotated low-contrast "TB-7 REF: PRESSURE XDCR LOOP" label.
"""
from __future__ import annotations

import math
import re

import cv2
import numpy as np
import pytesseract

from ..common import RAW, SegCounter, clean_text
from ..schema import Document, Segment

OCR_RETRY_CONF = 60


# --------------------------------------------------------------------------- helpers
def _skew(mask: np.ndarray, span: float, step: float) -> float:
    mask = cv2.copyMakeBorder(mask, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=0)
    h, w = mask.shape
    best = (-1.0, 0.0)
    for a in np.arange(-span, span + 1e-9, step):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), float(a), 1.0)
        r = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST)
        sc = float(np.var(r.sum(axis=1).astype(np.float64)))
        if sc > best[0]:
            best = (sc, float(a))
    return best[1]


def _ocr_words(img: np.ndarray, psm: int) -> list[dict]:
    d = pytesseract.image_to_data(img, config=f"--psm {psm}", output_type=pytesseract.Output.DICT)
    out = []
    for i, w in enumerate(d["text"]):
        if w.strip():
            out.append({"text": w, "conf": float(d["conf"][i]), "x": d["left"][i], "y": d["top"][i],
                        "w": d["width"][i], "h": d["height"][i]})
    return out


def _retry_word(gray: np.ndarray, x, y, w, h) -> tuple[str, float]:
    pad = 6
    crop = gray[max(0, y - pad): y + h + pad, max(0, x - pad): x + w + pad]
    if crop.size == 0:
        return "", 0.0
    if crop.mean() < 128:
        crop = 255 - crop
    c = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    c = cv2.threshold(c, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    c = cv2.copyMakeBorder(c, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    ws = _ocr_words(c, 7)
    if not ws:
        return "", 0.0
    return " ".join(w["text"] for w in ws), min(w["conf"] for w in ws)


# --------------------------------------------------------------------------- screenshots
def ingest_screen(doc: Document) -> list[Segment]:
    ids = SegCounter(doc.doc_id)
    img = cv2.imread(str(RAW / doc.path))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape

    edges = cv2.Canny(gray, 20, 60)
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    panels = sorted([cv2.boundingRect(c) for c in cnts
                     if cv2.boundingRect(c)[2] > 300 and cv2.boundingRect(c)[3] > 80], key=lambda r: (r[1], r[0]))

    inv = cv2.normalize(255 - gray, None, 0, 255, cv2.NORM_MINMAX)
    big = cv2.resize(inv, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    words = []
    for w in _ocr_words(big, 11):
        w = {**w, "x": w["x"] // 2, "y": w["y"] // 2, "w": w["w"] // 2, "h": w["h"] // 2, "retried": False}
        if w["conf"] < OCR_RETRY_CONF:
            t2, c2 = _retry_word(gray, w["x"], w["y"], w["w"], w["h"])
            if t2 and c2 > w["conf"]:
                w.update(text=t2, conf=c2, retried=True, first_read=w["text"])
        words.append(w)

    def panel_of(w):
        cx, cy = w["x"] + w["w"] / 2, w["y"] + w["h"] / 2
        for i, (x, y, pw, ph) in enumerate(panels):
            if x <= cx <= x + pw and y <= cy <= y + ph:
                return i
        best = min(range(len(panels)), key=lambda i: abs(cy - (panels[i][1] + panels[i][3])), default=None)
        if best is not None:
            x, y, pw, ph = panels[best]
            if x <= cx <= x + pw and 0 <= cy - (y + ph) <= 30:
                return best
        return "top" if cy < (panels[0][1] if panels else H / 2) else "bottom"

    groups: dict = {}
    for w in words:
        groups.setdefault(panel_of(w), []).append(w)

    segs: list[Segment] = []
    order = ["top"] + list(range(len(panels))) + ["bottom"]
    for key in order:
        ws = groups.get(key, [])
        if not ws:
            continue
        rows = _rows(ws)
        panel_title, header = None, None
        for r_i, cells in enumerate(rows):
            texts = [c["text"] for c in cells]
            conf = min(c["conf"] for c in cells) / 100
            retried = [c for c in cells if c.get("retries")]
            bbox = [min(c["x0"] for c in cells), min(c["y0"] for c in cells),
                    max(c["x1"] for c in cells), max(c["y1"] for c in cells)]
            loc = {"panel": key if isinstance(key, str) else panels[key], "bbox_px": bbox}
            if panel_title:
                loc["panel_title"] = panel_title
            joined = " | ".join(texts)
            fields: dict = {"cells": texts}
            if retried:
                fields["ocr_retries"] = [r for c in retried for r in c["retries"]]
            if key == "top":
                fields.update({"screen_title": texts[0], "header_right": texts[-1] if len(texts) > 1 else None})
                segs.append(Segment(ids.next(), doc.doc_id, loc, "title", joined, "ocr", round(conf, 3), fields))
                continue
            if r_i == 0 and len(cells) == 1 and texts[0].isupper() and key != "bottom":
                panel_title = texts[0]
                segs.append(Segment(ids.next(), doc.doc_id, loc, "heading", joined, "ocr", round(conf, 3), fields))
                continue
            if header is None and len(cells) >= 3 and all(t.replace("#", "").isupper() or t == "#" for t in texts):
                header = cells
                segs.append(Segment(ids.next(), doc.doc_id, loc, "table_header", joined, "ocr", round(conf, 3), fields))
                continue
            if len(cells) == 2 and re.fullmatch(r"-?\d+(\.\d+)?", texts[0]) and re.fullmatch(r"[A-Za-z%°]{1,4}", texts[1]):
                fields.update({"value": texts[0], "unit": texts[1], "quantity": panel_title})
                segs.append(Segment(ids.next(), doc.doc_id, loc, "measurement", f"{texts[0]} {texts[1]}", "ocr",
                                    round(conf, 3), fields))
                continue
            if header and len(cells) >= 2:
                cols = {}
                for c in cells:
                    h = min(header, key=lambda hc: abs(hc["x0"] - c["x0"]))
                    cols[h["text"]] = (cols.get(h["text"], "") + " " + c["text"]).strip()
                fields["columns"] = cols
                text = " | ".join(f"{k}: {v}" for k, v in cols.items())
                segs.append(Segment(ids.next(), doc.doc_id, loc, "table_row", text, "ocr", round(conf, 3), fields))
                continue
            if len(cells) >= 2:
                fields.update({"label": texts[0], "value": texts[-1]})
                if len(cells) == 3:
                    fields["description"] = texts[1]
                segs.append(Segment(ids.next(), doc.doc_id, loc, "kv", joined, "ocr", round(conf, 3), fields))
            else:
                segs.append(Segment(ids.next(), doc.doc_id, loc, "paragraph", joined, "ocr", round(conf, 3), fields))
    return segs


def _rows(words: list[dict], ytol: int = 14, xgap: int = 30) -> list[list[dict]]:
    ws = sorted(words, key=lambda w: w["y"] + w["h"] / 2)
    rows: list[list[dict]] = []
    for w in ws:
        cy = w["y"] + w["h"] / 2
        if rows and abs(cy - np.mean([v["y"] + v["h"] / 2 for v in rows[-1]])) <= ytol:
            rows[-1].append(w)
        else:
            rows.append([w])
    out = []
    for r in rows:
        r = sorted(r, key=lambda w: w["x"])
        cells, cur = [], [r[0]]
        for w in r[1:]:
            prev = cur[-1]
            if w["x"] - (prev["x"] + prev["w"]) > xgap:
                cells.append(cur)
                cur = [w]
            else:
                cur.append(w)
        cells.append(cur)
        out.append([{
            "text": clean_text(" ".join(w["text"] for w in c)),
            "conf": min(w["conf"] for w in c),
            "x0": min(w["x"] for w in c), "y0": min(w["y"] for w in c),
            "x1": max(w["x"] + w["w"] for w in c), "y1": max(w["y"] + w["h"] for w in c),
            "retries": [{"first_read": w["first_read"], "final": w["text"]} for w in c if w.get("retried")],
        } for c in cells])
    return out


# --------------------------------------------------------------------------- electrical schematic
def _box_label(gray, x, y, w, h) -> tuple[str, float]:
    inset = 8
    crop = cv2.resize(gray[y + inset:y + h - inset, x + inset:x + w - inset], None, fx=2, fy=2,
                      interpolation=cv2.INTER_CUBIC)
    ws = [w_ for w_ in _ocr_words(crop, 6) if not (w_["conf"] < 30 and len(w_["text"]) <= 2)]
    if not ws:
        return "", 0.0
    lines: dict = {}
    for w_ in ws:
        lines.setdefault(round(w_["y"] / 20), []).append(w_)
    text = " ".join(" ".join(v["text"] for v in sorted(l, key=lambda v: v["x"])) for _, l in sorted(lines.items()))
    return clean_text(text), min(w_["conf"] for w_ in ws) / 100


def ingest_diagram(doc: Document) -> list[Segment]:
    ids = SegCounter(doc.doc_id)
    img = cv2.imread(str(RAW / doc.path))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape

    # box fill colour = the most common non-white colour inside large uniform regions
    px = img.reshape(-1, 3)
    nonwhite = px[(px.astype(int).sum(axis=1) < 3 * 250) & (px.astype(int).sum(axis=1) > 3 * 200)]
    colors, counts = np.unique(nonwhite, axis=0, return_counts=True)
    fill = colors[counts.argmax()].astype(int)
    mask = (np.abs(img.astype(int) - fill).sum(axis=2) < 12).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = sorted([cv2.boundingRect(c) for c in cnts if cv2.contourArea(c) > 3000], key=lambda b: (b[1], b[0]))

    segs: list[Segment] = []
    node_seg = []
    for (x, y, w, h) in boxes:
        label, conf = _box_label(gray, x, y, w, h)
        sid = ids.next()
        node_seg.append((sid, label))
        segs.append(Segment(sid, doc.doc_id, {"bbox_px": [x, y, x + w, y + h]}, "node", label, "ocr", round(conf, 3)))

    PAD = 5
    ink = (gray < 215).astype(np.uint8)
    for (x, y, w, h) in boxes:
        ink[max(0, y - PAD):y + h + PAD, max(0, x - PAD):x + w + PAD] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    textmask = np.zeros_like(ink)

    def dist(px_, py_, b):
        x, y, w, h = b
        return math.hypot(max(x - px_, 0, px_ - (x + w)), max(y - py_, 0, py_ - (y + h)))

    seen_pairs = set()
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if x == 0 or y == 0 or x + w >= W or y + h >= H:
            continue  # page frame
        if max(w, h) >= 30 and a / max(w, h) <= 6:
            ys, xs = np.where(lab == i)
            touch = sorted({bi for bi, b in enumerate(boxes)
                            if min(dist(p, q, b) for p, q in zip(xs[::3], ys[::3])) <= PAD + 4})
            pairs = [(touch[0], touch[1])] if len(touch) == 2 else \
                [(touch[p], touch[q]) for p in range(len(touch)) for q in range(p + 1, len(touch))]
            conf = 0.9 if len(touch) == 2 else (0.4 if len(touch) > 2 else 0.3)
            for (p, q) in pairs or [(touch[0], None)] if touch else []:
                key_ = (p, q)
                if key_ in seen_pairs:
                    continue
                seen_pairs.add(key_)
                l1 = node_seg[p][1]
                l2 = node_seg[q][1] if q is not None else "<unattached end>"
                segs.append(Segment(ids.next(), doc.doc_id, {"component_bbox_px": [int(x), int(y), int(x + w), int(y + h)]},
                                    "edge", f"{l1} —[line: electrical connection]— {l2}", "vector_geometry", conf,
                                    {"from_label": l1, "to_label": l2, "from_seg": node_seg[p][0],
                                     "to_seg": node_seg[q][0] if q is not None else None,
                                     "edge_type": "electrical connection (no legend on drawing)",
                                     "boxes_touched": len(touch),
                                     "flag": "crossing lines; pairing ambiguous" if len(touch) > 2 else None}))
        else:
            textmask[lab == i] = 255

    blobs = cv2.dilate(textmask, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 9)))
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(blobs, 8)
    for i in sorted(range(1, n2), key=lambda k: (st2[k][1], st2[k][0])):
        x, y, w, h, _a = st2[i]
        sub = ((lab2[y:y + h, x:x + w] == i) & (textmask[y:y + h, x:x + w] > 0)).astype(np.uint8) * 255
        ang = _skew(sub, 15, 0.5)
        pad = 12
        x0, y0 = max(0, x - pad), max(0, y - pad)
        crop = gray[y0:y + h + pad, x0:x + w + pad]
        M = cv2.getRotationMatrix2D((crop.shape[1] / 2, crop.shape[0] / 2), ang, 1.0)
        rot = cv2.warpAffine(crop, M, (crop.shape[1], crop.shape[0]), flags=cv2.INTER_CUBIC, borderValue=255)
        rot = cv2.resize(rot, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        rot = cv2.normalize(rot, None, 0, 255, cv2.NORM_MINMAX)
        rot = cv2.copyMakeBorder(rot, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
        ws = _ocr_words(rot, 6)
        if not ws:
            continue
        text = clean_text(" ".join(w_["text"] for w_ in ws))
        conf = min(w_["conf"] for w_ in ws) / 100
        kind = "title" if h > 28 and y < 60 else ("label" if abs(ang) > 1 else "paragraph")
        segs.append(Segment(ids.next(), doc.doc_id, {"bbox_px": [int(x), int(y), int(x + w), int(y + h)],
                                                     "rotation_deg": round(-ang, 1)},
                            kind, text, "ocr", round(conf, 3), {"rotated_text": abs(ang) > 1}))
    return segs
