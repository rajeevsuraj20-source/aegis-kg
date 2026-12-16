"""Scanned PDF (calibration record).

Pipeline:
  1. pull the embedded page image losslessly with `pdfimages` (no re-render);
  2. deskew (deterministic): rotate a 1/4-size Otsu-binarised copy through
     -4..+4 deg in 0.1 deg steps and keep the angle that maximises the variance of
     the row-sum profile (text lines become sharp peaks when horizontal);
  3. upscale to ~300 dpi and run Tesseract LSTM (model-based) with --psm 4;
  4. group words by Tesseract's (block, paragraph, line) ids; each paragraph is one
     segment whose confidence is the MINIMUM word confidence in it, so one bad
     word is never hidden by a good average;
  5. lines that look like the calibration table rows are also parsed into fields.

The measured effect of step 2 is reported by eval/component_tests.py.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytesseract

from ..common import RAW, SegCounter, clean_text
from ..schema import Document, Segment

ROW_RE = re.compile(r"^(Zero|Mid|Span)\s*\((\d+)%\)\s+([\d.]+)\s*bar\s+([\d.]+)\s*bar\s+(PASS|FAIL)", re.I)


def extract_page_image(pdf_path: Path) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["pdfimages", "-png", str(pdf_path), f"{td}/img"], check=True)
        imgs = sorted(Path(td).glob("img-*.png"))
        if imgs:
            return cv2.imread(str(imgs[0]), cv2.IMREAD_GRAYSCALE)
        subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", str(pdf_path), f"{td}/page"], check=True)
        return cv2.imread(f"{td}/page.png", cv2.IMREAD_GRAYSCALE)


def estimate_skew(gray: np.ndarray, span: float = 4.0, step: float = 0.1) -> float:
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    h, w = bw.shape
    best_angle, best_score = 0.0, -1.0
    for a in np.arange(-span, span + 1e-9, step):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), float(a), 1.0)
        r = cv2.warpAffine(bw, M, (w, h), flags=cv2.INTER_NEAREST)
        score = float(np.var(r.sum(axis=1).astype(np.float64)))
        if score > best_score:
            best_angle, best_score = float(a), score
    return round(best_angle, 2)


def preprocess(gray: np.ndarray, deskew: bool = True, target_width: int = 2300) -> tuple[np.ndarray, float]:
    angle = estimate_skew(gray) if deskew else 0.0
    if angle:
        H, W = gray.shape
        M = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1.0)
        gray = cv2.warpAffine(gray, M, (W, H), flags=cv2.INTER_CUBIC, borderValue=255)
    scale = target_width / gray.shape[1]
    if abs(scale - 1) > 0.05:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return gray, angle


def ocr_paragraphs(img: np.ndarray) -> list[dict]:
    d = pytesseract.image_to_data(img, config="--psm 4", output_type=pytesseract.Output.DICT)
    paras: dict = {}
    for i, word in enumerate(d["text"]):
        if not word.strip():
            continue
        key = (d["block_num"][i], d["par_num"][i])
        lkey = key + (d["line_num"][i],)
        p = paras.setdefault(key, {"lines": {}, "confs": [], "bbox": [10**9, 10**9, 0, 0]})
        p["lines"].setdefault(lkey, []).append(word)
        p["confs"].append(float(d["conf"][i]))
        x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
        b = p["bbox"]
        b[0], b[1], b[2], b[3] = min(b[0], x), min(b[1], y), max(b[2], x + w), max(b[3], y + h)
    out = []
    for key in sorted(paras, key=lambda k: paras[k]["bbox"][1]):
        p = paras[key]
        lines = [" ".join(ws) for _, ws in sorted(p["lines"].items())]
        out.append({"lines": lines, "text": clean_text(" ".join(lines)),
                    "min_conf": min(p["confs"]) / 100, "mean_conf": sum(p["confs"]) / len(p["confs"]) / 100,
                    "bbox": p["bbox"]})
    return out


def ingest(doc: Document) -> list[Segment]:
    ids = SegCounter(doc.doc_id)
    gray = extract_page_image(RAW / doc.path)
    img, angle = preprocess(gray, deskew=True)
    segs: list[Segment] = []
    for p in ocr_paragraphs(img):
        text = p["text"]
        if not text or re.fullmatch(r"[\W_e]+", text.replace(" ", "")):
            continue  # rule-line noise such as "ee eee eee"
        loc = {"page": 1, "bbox_px": p["bbox"], "deskew_deg": angle}
        rows = [ROW_RE.match(l) for l in p["lines"]]
        if any(rows):
            for line, m in zip(p["lines"], rows):
                if m:
                    segs.append(Segment(ids.next(), doc.doc_id, dict(loc), "table_row", clean_text(line), "ocr",
                                        round(p["min_conf"], 3),
                                        {"Point": f"{m.group(1)} ({m.group(2)}%)", "Reference": f"{m.group(3)} bar",
                                         "Reading": f"{m.group(4)} bar", "Result": m.group(5).upper()}))
                else:
                    segs.append(Segment(ids.next(), doc.doc_id, dict(loc), "paragraph", clean_text(line), "ocr",
                                        round(p["min_conf"], 3)))
            continue
        kind = "kv" if re.match(r"^[A-Z][A-Za-z ]+:\s+\S", text) and len(p["lines"]) == 1 else "paragraph"
        fields = {}
        if kind == "kv":
            k, v = text.split(":", 1)
            fields = {"key": k.strip(), "value": v.strip()}
        if len(p["lines"]) > 1 and all(re.match(r"^[A-Z][A-Za-z ]+:\s+\S", l) for l in p["lines"]):
            for l in p["lines"]:
                k, v = l.split(":", 1)
                segs.append(Segment(ids.next(), doc.doc_id, dict(loc), "kv", clean_text(l), "ocr",
                                    round(p["min_conf"], 3), {"key": k.strip(), "value": v.strip()}))
            continue
        segs.append(Segment(ids.next(), doc.doc_id, loc, kind, text, "ocr", round(p["min_conf"], 3), fields))
    return segs
