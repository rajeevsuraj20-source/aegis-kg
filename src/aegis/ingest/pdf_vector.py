"""Vector drawings (hydraulic schematic AEG-DWG-H01, wiring diagram AEG-DWG-W03).

The text layer of these PDFs only says which labels exist; connectivity exists
only as drawn lines. We read the drawing operators directly (deterministic):

  nodes   = filled shapes (pdfplumber `curves` with fill / `rects`);
            label = the words whose centre falls inside the shape. Words, not
            text lines, because pdfplumber merges "PS-04A" and "IV-21" into one
            line when two boxes share a baseline.
  edges   = stroked `lines`; each end point is snapped to the nearest node
            outline within SNAP_TOL points. An end that snaps to nothing is kept
            as a dangling edge with lower confidence instead of being dropped.
  legend  = text lines beginning with an em-dash. The legend text is printed in
            the same colour as the lines it describes, so line colour -> meaning
            is matched by exact RGB, with a colour-name fallback.
"""
from __future__ import annotations

import math
import re

import pdfplumber

from ..common import RAW, SegCounter, clean_text
from ..schema import Document, Segment

SNAP_TOL = 4.0
NAMED = {"purple": (0.54, 0.29, 0.61), "grey": (0.33, 0.33, 0.33), "gray": (0.33, 0.33, 0.33),
         "tan": (0.69, 0.54, 0.31), "black": (0, 0, 0)}


def _rgb(c):
    if c is None:
        return None
    c = tuple(float(v) for v in c)
    if len(c) == 1:
        return (c[0],) * 3
    return c[:3]


def _close(a, b, tol=0.03):
    return a is not None and b is not None and all(abs(x - y) <= tol for x, y in zip(a, b))


def _dist_to_box(p, b):
    px, py = p
    dx = max(b["x0"] - px, 0, px - b["x1"])
    dy = max(b["top"] - py, 0, py - b["bottom"])
    return math.hypot(dx, dy)


def ingest(doc: Document) -> list[Segment]:
    ids = SegCounter(doc.doc_id)
    segs: list[Segment] = []
    with pdfplumber.open(RAW / doc.path) as pdf:
        page = pdf.pages[0]
        shapes = [o for o in page.curves + page.rects if o.get("fill")]
        boxes = []
        for s in shapes:
            boxes.append({"x0": s["x0"], "x1": s["x1"], "top": s["top"], "bottom": s["bottom"],
                          "fill": _rgb(s.get("non_stroking_color")), "words": []})
        words = page.extract_words(extra_attrs=["fontname", "size"])
        loose = []
        for w in words:
            cx, cy = (w["x0"] + w["x1"]) / 2, (w["top"] + w["bottom"]) / 2
            home = next((b for b in boxes if b["x0"] <= cx <= b["x1"] and b["top"] <= cy <= b["bottom"]), None)
            (home["words"] if home else loose).append(w)

        # ---- nodes
        for b in boxes:
            ws = sorted(b["words"], key=lambda w: (round(w["top"]), w["x0"]))
            b["label"] = clean_text(" ".join(w["text"] for w in ws))
            b["seg"] = ids.next()
            segs.append(Segment(b["seg"], doc.doc_id,
                                {"page": 1, "bbox": [round(b["x0"]), round(b["top"]), round(b["x1"]), round(b["bottom"])]},
                                "node", b["label"], "vector_geometry", 1.0,
                                {"fill_rgb": b["fill"]}))

        # ---- free text (title, legend, notes): group loose words into lines, lines into blocks
        def in_box(c):
            cx, cy = (c["x0"] + c["x1"]) / 2, (c["top"] + c["bottom"]) / 2
            return any(b["x0"] <= cx <= b["x1"] and b["top"] <= cy <= b["bottom"] for b in boxes)

        # keep a text line only if most of its characters lie outside every node
        # (a line can span two boxes, so its centre alone is not a safe test)
        lines = []
        for ln in page.extract_text_lines(return_chars=True):
            chars = [c for c in ln["chars"] if c["text"].strip()]
            if chars and sum(not in_box(c) for c in chars) / len(chars) > 0.5:
                lines.append(ln)
        legend = []
        block, last = None, None
        text_blocks = []
        for ln in lines:
            t = clean_text(ln["text"])
            color = _rgb(ln["chars"][0].get("non_stroking_color"))
            if t.startswith("—") or t.startswith("-"):
                m = re.match(r"^[—-]+\s*(\w+)\s+lines?:\s*(.+)$", t)
                if m:
                    legend.append({"name": m.group(1).lower(), "meaning": m.group(2).strip(), "rgb": color, "text": t,
                                   "bbox": [round(ln["x0"]), round(ln["top"]), round(ln["x1"]), round(ln["bottom"])]})
                    continue
            if block and last is not None and ln["top"] - last["bottom"] < 6 and abs(ln["chars"][0]["size"] - last["chars"][0]["size"]) < 0.5:
                block["text"] += " " + t
                block["bbox"][3] = round(ln["bottom"])
            else:
                block = {"text": t, "bbox": [round(ln["x0"]), round(ln["top"]), round(ln["x1"]), round(ln["bottom"])],
                         "size": ln["chars"][0]["size"]}
                text_blocks.append(block)
            last = ln
        for tb in text_blocks:
            kind = "title" if tb["size"] >= 12 else ("note" if tb["text"].lower().startswith("note") else "paragraph")
            segs.append(Segment(ids.next(), doc.doc_id, {"page": 1, "bbox": tb["bbox"]}, kind, tb["text"],
                                "native_text", 1.0))
        for lg in legend:
            segs.append(Segment(ids.next(), doc.doc_id, {"page": 1, "bbox": lg["bbox"]}, "legend", lg["text"],
                                "native_text", 1.0, {"color_name": lg["name"], "meaning": lg["meaning"], "rgb": lg["rgb"]}))

        # ---- edges
        for ln in page.lines:
            pts = [tuple(p) for p in ln["pts"]]
            a, z = pts[0], pts[-1]
            ends = []
            for p in (a, z):
                best = min(boxes, key=lambda b: _dist_to_box(p, b))
                d = _dist_to_box(p, best)
                ends.append((best if d <= SNAP_TOL else None, d))
            rgb = _rgb(ln.get("stroking_color"))
            lg = next((g for g in legend if _close(g["rgb"], rgb)), None)
            if lg is None:  # colour-name fallback
                lg = next((g for g in legend if g["name"] in NAMED and _close(NAMED[g["name"]], rgb, 0.05)), None)
            etype = lg["meaning"] if lg else "connection (no legend on drawing)"
            (b1, d1), (b2, d2) = ends
            conf = 1.0 if (b1 and b2) else 0.5
            l1 = b1["label"] if b1 else f"<unattached end at {tuple(round(v) for v in a)}>"
            l2 = b2["label"] if b2 else f"<unattached end at {tuple(round(v) for v in z)}>"
            color_name = lg["name"] if lg else _nearest_name(rgb)
            text = f"{l1} —[{color_name} line: {etype}]— {l2}"
            segs.append(Segment(ids.next(), doc.doc_id,
                                {"page": 1, "line_from": [round(a[0]), round(a[1])], "line_to": [round(z[0]), round(z[1])]},
                                "edge", text, "vector_geometry", conf,
                                {"from_label": l1, "to_label": l2, "from_seg": b1["seg"] if b1 else None,
                                 "to_seg": b2["seg"] if b2 else None, "color_name": color_name, "rgb": rgb,
                                 "edge_type": etype, "legend_matched": lg is not None,
                                 "snap_distance": [round(d1, 2), round(d2, 2)]}))
    return segs


def _nearest_name(rgb):
    if rgb is None:
        return "unknown"
    return min(NAMED, key=lambda n: sum((x - y) ** 2 for x, y in zip(NAMED[n], rgb)))
