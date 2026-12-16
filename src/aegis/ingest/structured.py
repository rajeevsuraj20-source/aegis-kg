"""Structured / semi-structured formats: HTML, XLSX, DOCX, PPTX, JSON.

All deterministic: each library exposes the document's own structure (DOM, cells,
runs, shapes, keys), so the locator is exact (CSS path, sheet!row, paragraph
index, slide/shape, JSON path) and confidence is 1.0.
"""
from __future__ import annotations

import json
import re

import docx
import openpyxl
from bs4 import BeautifulSoup
from pptx import Presentation

from ..common import RAW, SegCounter, clean_text
from ..schema import Document, Segment

HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+(.+)$")


# --------------------------------------------------------------------------- HTML
def ingest_html(doc: Document) -> list[Segment]:
    ids = SegCounter(doc.doc_id)
    soup = BeautifulSoup((RAW / doc.path).read_text(encoding="utf-8"), "lxml")
    segs: list[Segment] = []
    section, section_title = None, None

    def loc(el, **extra):
        path = []
        node = el
        while node is not None and node.name not in (None, "[document]", "html"):
            sib = 1 + sum(1 for s in node.find_previous_siblings(node.name))
            path.append(f"{node.name}[{sib}]")
            node = node.parent
        d = {"dom_path": "/".join(reversed(path))}
        if section:
            d.update(section=section, section_title=section_title)
        d.update(extra)
        return d

    for el in soup.body.find_all(["div", "h1", "h2", "h3", "p", "li", "tr"], recursive=True):
        text = clean_text(el.get_text(" ", strip=True))
        if not text:
            continue
        classes = el.get("class") or []
        if el.name in ("h1", "h2", "h3"):
            m = HEADING_RE.match(text)
            if m:
                section, section_title = m.group(1), m.group(2)
            segs.append(Segment(ids.next(), doc.doc_id, loc(el), "heading" if m else "title", text, "structured"))
        elif el.name == "div":
            kind = "banner" if "banner" in classes else ("warning" if "warn" in classes else None)
            if kind:
                segs.append(Segment(ids.next(), doc.doc_id, loc(el), kind, text, "structured"))
        elif el.name == "p":
            kind = "meta" if "meta" in classes else "paragraph"
            segs.append(Segment(ids.next(), doc.doc_id, loc(el), kind, text, "structured"))
        elif el.name == "li":
            kind = "step" if el.parent.name == "ol" else "bullet"
            n = 1 + sum(1 for _ in el.find_previous_siblings("li"))
            segs.append(Segment(ids.next(), doc.doc_id, loc(el, item=n), kind, text, "structured"))
        elif el.name == "tr":
            if el.find("th"):
                continue
            table = el.find_parent("table")
            header = [clean_text(th.get_text(" ", strip=True)) for th in table.find_all("th")]
            cells = [clean_text(td.get_text(" ", strip=True)) for td in el.find_all("td")]
            fields = dict(zip(header, cells))
            segs.append(Segment(ids.next(), doc.doc_id, loc(el), "table_row",
                                " | ".join(f"{k}: {v}" for k, v in fields.items()), "structured", 1.0, fields))
    return segs


# --------------------------------------------------------------------------- XLSX
def ingest_xlsx(doc: Document) -> list[Segment]:
    ids = SegCounter(doc.doc_id)
    wb = openpyxl.load_workbook(RAW / doc.path, data_only=True)
    segs: list[Segment] = []
    for ws in wb.worksheets:
        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            continue
        header = [clean_text(str(h)) if h is not None else f"col{j}" for j, h in enumerate(rows[0])]
        for r_i, row in enumerate(rows[1:], start=2):
            if all(v is None for v in row):
                continue
            fields = {header[j]: (clean_text(str(v)) if v is not None else "") for j, v in enumerate(row)}
            text = " | ".join(f"{k}: {v}" for k, v in fields.items())
            segs.append(Segment(ids.next(), doc.doc_id, {"sheet": ws.title, "row": r_i}, "table_row", text,
                                "structured", 1.0, fields))
    return segs


# --------------------------------------------------------------------------- DOCX
def ingest_docx(doc: Document) -> list[Segment]:
    ids = SegCounter(doc.doc_id)
    d = docx.Document(RAW / doc.path)
    segs: list[Segment] = []
    for p_i, p in enumerate(d.paragraphs, start=1):
        text = clean_text(p.text)
        if not text:
            continue
        style = p.style.name if p.style is not None else ""   # some paragraphs carry no style
        kind = "title" if (style.lower().startswith(("title", "heading")) or p_i == 1) else "paragraph"
        if text.lower().startswith("note"):
            kind = "note"
        segs.append(Segment(ids.next(), doc.doc_id, {"paragraph": p_i}, kind, text, "structured"))
    for t_i, t in enumerate(d.tables, start=1):
        rows = [[clean_text(c.text) for c in r.cells] for r in t.rows]
        header = rows[0]
        for r_i, row in enumerate(rows[1:], start=2):
            fields = dict(zip(header, row))
            segs.append(Segment(ids.next(), doc.doc_id, {"table": t_i, "row": r_i}, "table_row",
                                " | ".join(f"{k}: {v}" for k, v in fields.items()), "structured", 1.0, fields))
    return segs


# --------------------------------------------------------------------------- PPTX
def ingest_pptx(doc: Document) -> list[Segment]:
    ids = SegCounter(doc.doc_id)
    prs = Presentation(RAW / doc.path)
    segs: list[Segment] = []
    for s_i, slide in enumerate(prs.slides, start=1):
        title_shape = slide.shapes.title
        slide_title = clean_text(title_shape.text_frame.text) if title_shape is not None and title_shape.has_text_frame else None
        for sh_i, shape in enumerate(slide.shapes, start=1):
            base = {"slide": s_i, "shape": sh_i, "shape_name": shape.name}
            if slide_title:
                base["slide_title"] = slide_title
            if shape.has_text_frame:
                is_title = title_shape is not None and shape.shape_id == title_shape.shape_id
                for p_i, para in enumerate(shape.text_frame.paragraphs, start=1):
                    text = clean_text("".join(r.text for r in para.runs))
                    if not text:
                        continue
                    kind = "title" if is_title or (s_i == 1 and sh_i == 1) else (
                        "note" if text.lower().startswith("note") else "paragraph")
                    segs.append(Segment(ids.next(), doc.doc_id, {**base, "paragraph": p_i}, kind, text, "structured"))
            if getattr(shape, "has_table", False) and shape.has_table:
                rows = [[clean_text(c.text) for c in r.cells] for r in shape.table.rows]
                header = rows[0]
                for r_i, row in enumerate(rows[1:], start=2):
                    fields = dict(zip(header, row))
                    segs.append(Segment(ids.next(), doc.doc_id, {**base, "table_row": r_i}, "table_row",
                                        " | ".join(f"{k}: {v}" for k, v in fields.items()), "structured", 1.0, fields))
        if slide.has_notes_slide:
            notes = clean_text(slide.notes_slide.notes_text_frame.text)
            if notes:
                segs.append(Segment(ids.next(), doc.doc_id, {"slide": s_i, "speaker_notes": True}, "note", notes,
                                    "structured"))
    return segs


# --------------------------------------------------------------------------- JSON
def ingest_json(doc: Document) -> list[Segment]:
    ids = SegCounter(doc.doc_id)
    data = json.loads((RAW / doc.path).read_text(encoding="utf-8"))
    segs: list[Segment] = []

    def walk(node, path):
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{path}.{k}" if path else k)
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{path}[{i}]")
        else:
            segs.append(Segment(ids.next(), doc.doc_id, {"json_path": path}, "kv",
                                f"{path} = {json.dumps(node)}", "structured", 1.0,
                                {"key": path.split(".")[-1], "path": path, "value": node}))
    walk(data, "")
    return segs
