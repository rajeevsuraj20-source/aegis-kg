"""Born-digital PDFs (manuals, ECNs, alarm reference, SDS).

Deterministic: pdfplumber gives exact characters, fonts and coordinates, so no
model is needed. Layout rules:
  * running header/footer bands are dropped (top < 40pt or top > 740pt);
  * ruled tables are taken from pdfplumber's table finder, one segment per row,
    with the header row as field names; text inside a table bbox is not re-read;
  * a line in bold >= 12pt is a heading; "N.N Title" headings set the section;
  * "Label: value" lines whose label is bold are header key/value fields (ECNs);
  * blocks break on a vertical gap > 1.5 line heights, a bullet, a numbered step,
    or a font-size change; a paragraph cut by a page break is re-joined when the
    next page continues in lower case (locator then records both pages).
"""
from __future__ import annotations

import re

import pdfplumber

from ..common import RAW, SegCounter, clean_text
from ..schema import Document, Segment

HEADER_BAND = 40
FOOTER_BAND = 740
HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+(.+)$")
STEP_RE = re.compile(r"^(\d+)\s+[A-Z]")
KV_RE = re.compile(r"^([A-Z][A-Za-z ]{1,30}):\s+(.+)$")


def _line_style(line) -> tuple[bool, float]:
    chars = [c for c in line["chars"] if c["text"].strip()]
    if not chars:
        return False, 0.0
    bold_ratio = sum("Bold" in c["fontname"] for c in chars) / len(chars)
    size = max(round(c["size"], 1) for c in chars)
    return bold_ratio > 0.9, size


def _label_is_bold(line) -> bool:
    chars = line["chars"]
    colon = line["text"].find(":")
    if colon <= 0:
        return False
    head = [c for c in chars[:colon] if c["text"].strip()]
    return bool(head) and all("Bold" in c["fontname"] for c in head)


# Glyphs drawn in the Type-1 "Symbol" font decode to the wrong Unicode code point
# (ReportLab's arrow 0xAE comes back as the 'ﬁ' ligature). Repair by font, not by
# blind string replacement, so a real 'ﬁ' elsewhere is untouched.
SYMBOL_MAP = {"ﬁ": "→"}


def _repair_symbols(line) -> str:
    text = line["text"]
    for c in line["chars"]:
        if "Symbol" in c["fontname"] and c["text"] in SYMBOL_MAP:
            # pdfplumber expands ligatures in line text ('ﬁ' -> 'fi'), so replace the expanded,
            # space-delimited form, and only on lines that really contain the Symbol glyph
            text = text.replace(c["text"], SYMBOL_MAP[c["text"]])
            text = text.replace(" fi ", f" {SYMBOL_MAP[c['text']]} ", 1)
    return text


def _inside(obj, bbox) -> bool:
    x0, top, x1, bottom = bbox
    return obj["x0"] >= x0 - 1 and obj["x1"] <= x1 + 1 and obj["top"] >= top - 1 and obj["bottom"] <= bottom + 1


def ingest(doc: Document) -> list[Segment]:
    segs: list[Segment] = []
    ids = SegCounter(doc.doc_id)
    section, section_title = None, None
    seen_heading = False
    pending = None  # open text block: dict(text, page, top, size, x0, kind, pages)

    def flush():
        nonlocal pending
        if pending and pending["text"].strip():
            pages = sorted(set(pending["pages"]))
            loc = {"page": pages[0] if len(pages) == 1 else pages}
            if section:
                loc["section"] = section
                loc["section_title"] = section_title
            segs.append(Segment(ids.next(), doc.doc_id, loc, pending["kind"], clean_text(pending["text"]),
                                "native_text", 1.0))
        pending = None

    with pdfplumber.open(RAW / doc.path) as pdf:
        for pno, page in enumerate(pdf.pages, start=1):
            tables = page.find_tables()
            table_bboxes = [t.bbox for t in tables]
            body = page.filter(lambda o: not any(_inside(o, b) for b in table_bboxes)) if table_bboxes else page
            lines = [ln for ln in body.extract_text_lines(return_chars=True)
                     if HEADER_BAND <= ln["top"] <= FOOTER_BAND]
            table_queue = sorted(tables, key=lambda t: t.bbox[1])
            prev_bottom = None

            for i, ln in enumerate(lines):
                # emit any table that sits above this line, in reading order
                while table_queue and table_queue[0].bbox[1] < ln["top"]:
                    flush()
                    _emit_table(table_queue.pop(0), doc, pno, section, section_title, ids, segs)
                    prev_bottom = None
                text = clean_text(_repair_symbols(ln))
                bold, size = _line_style(ln)
                gap = (ln["top"] - prev_bottom) if prev_bottom is not None else 999
                prev_bottom = ln["bottom"]

                # cross-page continuation of the previous page's last paragraph
                if i == 0 and pending and pending["kind"] == "paragraph" and text[:1].islower():
                    pending["text"] += " " + text
                    pending["pages"].append(pno)
                    continue

                if bold and size >= 12:
                    flush()
                    m = HEADING_RE.match(text)
                    if m:
                        section, section_title = m.group(1), m.group(2)
                        seen_heading = True
                        kind = "heading"
                    else:
                        kind = "heading" if seen_heading else "title"
                    pending = dict(text=text, kind=kind, size=size, x0=ln["x0"], pages=[pno])
                    flush()
                    continue

                kv = KV_RE.match(text)
                if kv and _label_is_bold(ln) and not text.upper().startswith(("WARNING", "NOTE", "CAUTION")):
                    flush()
                    loc = {"page": pno, "field": kv.group(1)}
                    segs.append(Segment(ids.next(), doc.doc_id, loc, "kv", text, "native_text", 1.0,
                                        {"key": kv.group(1).strip(), "value": kv.group(2).strip()}))
                    continue

                is_bullet = text.startswith("•")
                is_step = bool(STEP_RE.match(text)) and size >= 11
                new_block = (pending is None or gap > 1.5 * max(size, 8) or is_bullet or is_step
                             or (abs(size - pending["size"]) > 0.6 and not ln["x0"] > pending["x0"] + 5))
                if new_block:
                    flush()
                    kind = "bullet" if is_bullet else ("step" if is_step else
                                                       ("note" if text.lower().startswith(("note", "*")) else "paragraph"))
                    if text.upper().startswith("WARNING"):
                        kind = "warning"
                    pending = dict(text=text, kind=kind, size=size, x0=ln["x0"], pages=[pno])
                else:
                    pending["text"] += " " + text
                    pending["pages"].append(pno)
            while table_queue:
                flush()
                _emit_table(table_queue.pop(0), doc, pno, section, section_title, ids, segs)
            # keep `pending` open across the page break; it is flushed by the next
            # page's first line unless that line continues it.
        flush()
    return segs


def _emit_table(table, doc, pno, section, section_title, ids, segs):
    rows = table.extract()
    if not rows:
        return
    header = [clean_text((h or "").replace("\n", " ")) for h in rows[0]]
    for r_i, row in enumerate(rows[1:], start=1):
        cells = [(c or "").strip() for c in row]
        fields = {header[j]: cells[j] for j in range(len(header))}
        text = " | ".join(f"{header[j]}: {clean_text(cells[j].replace(chr(10), ' '))}" for j in range(len(header)))
        loc = {"page": pno, "table_row": r_i}
        if section:
            loc["section"] = section
            loc["section_title"] = section_title
        segs.append(Segment(ids.next(), doc.doc_id, loc, "table_row", text, "native_text", 1.0, fields))
