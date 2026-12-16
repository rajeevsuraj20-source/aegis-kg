"""Step 2 entry point: read every file in the manifest into segments.

    python -m aegis.ingest.run      ->  out/documents.json, out/segments.jsonl,
                                        out/ingest_report.json
"""
from __future__ import annotations

import json
import time
from collections import Counter

from ..common import OUT, RAW, load_manifest, write_jsonl
from . import images, pdf_scan, pdf_text, pdf_vector, structured

DISPATCH = {
    "pdf_text": pdf_text.ingest,
    "pdf_scan": pdf_scan.ingest,
    "pdf_vector": pdf_vector.ingest,
    "html": structured.ingest_html,
    "xlsx": structured.ingest_xlsx,
    "docx": structured.ingest_docx,
    "pptx": structured.ingest_pptx,
    "json": structured.ingest_json,
    "png_screen": images.ingest_screen,
    "png_diagram": images.ingest_diagram,
}


def main() -> None:
    docs = load_manifest()
    on_disk = {str(p.relative_to(RAW)) for p in RAW.rglob("*") if p.is_file()}
    missing = on_disk - {d.path for d in docs.values()}
    if missing:
        raise SystemExit(f"Files present but not in manifest: {sorted(missing)}")

    all_segs, report = [], {}
    for doc in docs.values():
        t0 = time.time()
        segs = DISPATCH[doc.format](doc)
        dt = time.time() - t0
        text = " ".join(s.text for s in segs)
        report[doc.doc_id] = {
            "path": doc.path, "format": doc.format, "segments": len(segs),
            "kinds": dict(Counter(s.kind for s in segs)),
            "methods": dict(Counter(s.method for s in segs)),
            "min_confidence": round(min((s.confidence for s in segs), default=0), 3),
            "mean_confidence": round(sum(s.confidence for s in segs) / max(len(segs), 1), 3),
            # cross-check the hand-written manifest against what was actually read
            "doc_number_found_in_text": (doc.doc_number in text) if doc.doc_number else None,
            "seconds": round(dt, 2),
        }
        all_segs.extend(segs)
        print(f"  {doc.doc_id:<11} {doc.format:<11} {len(segs):>3} segments  "
              f"min conf {report[doc.doc_id]['min_confidence']:.2f}  ({dt:.1f}s)")

    OUT.mkdir(exist_ok=True)
    (OUT / "documents.json").write_text(json.dumps([d.to_dict() for d in docs.values()], indent=2), encoding="utf-8")
    write_jsonl(OUT / "segments.jsonl", [s.to_dict() for s in all_segs])
    (OUT / "ingest_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    bad = [k for k, v in report.items() if v["doc_number_found_in_text"] is False]
    print(f"{len(all_segs)} segments from {len(docs)} documents -> out/segments.jsonl")
    if bad:
        print(f"  WARNING: manifest doc_number not found in extracted text for: {bad}")


if __name__ == "__main__":
    main()
