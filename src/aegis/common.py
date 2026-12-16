"""Shared paths, manifest loading and small text helpers."""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from .schema import Document

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "aegis-dataset"
CURATED = ROOT / "data" / "curated"
OUT = ROOT / "out"


def load_manifest() -> dict[str, Document]:
    data = yaml.safe_load((CURATED / "manifest.yaml").read_text(encoding="utf-8"))
    docs = {}
    for d in data["documents"]:
        docs[d["doc_id"]] = Document(
            doc_id=d["doc_id"], path=d["path"], format=d["format"], title=d["title"],
            doc_number=d.get("doc_number"), revision=d.get("revision"),
            applies_to=d.get("applies_to") or {}, status=d["status"],
            trust_tier=int(d["trust_tier"]), role=d["role"],
            superseded_by=d.get("superseded_by"), known_gaps=d.get("known_gaps"),
        )
    return docs


def clean_text(s: str) -> str:
    """Normalise extraction artefacts without changing meaning."""
    s = s.replace("(cid:127)", "•").replace(" ", " ")
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s+([.,;:])(\s|$)", r"\1\2", s)   # "180 bar ." (HTML <b> boundary) -> "180 bar."
    return s.strip()


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class SegCounter:
    """Stable, human-readable segment ids: <doc_id>#<n>."""

    def __init__(self, doc_id: str):
        self.doc_id = doc_id
        self.n = 0

    def next(self) -> str:
        self.n += 1
        return f"{self.doc_id}#{self.n:03d}"
