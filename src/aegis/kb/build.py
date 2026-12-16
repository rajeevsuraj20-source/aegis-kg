"""Steps 3-6 entry point: segments -> entities, claims, conflicts.

    python -m aegis.kb.build   ->  out/kb.json            (the knowledge base)
                                   out/claims.jsonl       (one claim per line, for grepping)
                                   out/alias_decisions.json
                                   out/kb_stats.json
"""
from __future__ import annotations

import json
from collections import Counter

from ..common import OUT, load_manifest, read_jsonl, write_jsonl
from ..extract.rules import Extractor
from ..resolve.registry import build_registry
from .conflicts import detect


def verify_grounding(claims, seg_by_id) -> list[str]:
    """Every evidence quote must be a verbatim substring of its segment."""
    bad = []
    for c in claims:
        for e in c["evidence"]:
            if e["quote"] not in seg_by_id[e["seg_id"]]["text"]:
                bad.append(c["claim_id"])
    return bad


def main() -> None:
    docs = load_manifest()
    segs = read_jsonl(OUT / "segments.jsonl")
    reg = build_registry(docs, segs)
    ex = Extractor(docs, segs, reg)
    claims = [c.to_dict() for c in ex.run()]
    seg_by_id = {s["seg_id"]: s for s in segs}
    bad = verify_grounding(claims, seg_by_id)
    if bad:
        raise SystemExit(f"ungrounded claims: {bad}")
    conflicts = [x.to_dict() for x in detect(claims, docs)]

    # an entity mentioned nowhere and with no claims is noise from curation; keep but mark
    mentioned = {m["entity"] for ms in ex.mentions.values() for m in ms} | {c["subject"] for c in claims}
    for e in reg.entities.values():
        e.attrs["mentioned"] = e.entity_id in mentioned

    kb = {
        "documents": [d.to_dict() for d in docs.values()],
        "entities": [e.to_dict() for e in reg.entities.values()],
        "claims": claims,
        "conflicts": conflicts,
        "mentions": ex.mentions,
        "node_entity": {sg["seg_id"]: sg["fields"]["entity"] for sg in segs
                        if sg["kind"] == "node" and sg.get("fields", {}).get("entity")},
        "not_same": reg.not_same,
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "kb.json").write_text(json.dumps(kb, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    write_jsonl(OUT / "claims.jsonl", claims)
    (OUT / "alias_decisions.json").write_text(json.dumps(reg.decisions, indent=1, ensure_ascii=False), encoding="utf-8")
    stats = {
        "segments": len(segs), "entities": len(reg.entities), "claims": len(claims), "conflicts": len(conflicts),
        "claims_by_rule_family": dict(Counter(c["rule"].split("-")[0] for c in claims)),
        "claims_by_status": dict(Counter(c["status"] for c in claims)),
        "claims_by_trust_tier": dict(sorted(Counter(c["trust_tier"] for c in claims).items())),
        "conflicts_by_kind": dict(Counter(x["kind"] for x in conflicts)),
        "entities_by_type": dict(Counter(e.etype for e in reg.entities.values())),
        "alias_decisions": dict(Counter(d["decision"] for d in reg.decisions)),
        "claims_from_ocr": sum(1 for c in claims if c["evidence"][0]["method"] == "ocr"),
        "grounding_failures": 0,
    }
    (OUT / "kb_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"{len(reg.entities)} entities, {len(claims)} claims, {len(conflicts)} conflict records -> out/kb.json")
    print("  conflicts:", stats["conflicts_by_kind"])


if __name__ == "__main__":
    main()
