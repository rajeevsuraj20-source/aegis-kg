"""Fast regression tests over the built knowledge base (run ./run_all.sh first)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aegis.common import OUT, load_manifest, read_jsonl  # noqa: E402
from aegis.resolve.registry import registry_from_kb  # noqa: E402


@pytest.fixture(scope="module")
def kb():
    return json.loads((OUT / "kb.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def reg(kb):
    return registry_from_kb(kb, load_manifest())


@pytest.fixture(scope="module")
def engine():
    from aegis.query.engine import Engine
    return Engine()


def test_every_file_ingested():
    segs = read_jsonl(OUT / "segments.jsonl")
    assert {s["doc_id"] for s in segs} == set(load_manifest())


def test_every_claim_is_grounded(kb):
    segs = {s["seg_id"]: s for s in read_jsonl(OUT / "segments.jsonl")}
    for c in kb["claims"]:
        assert c["evidence"], c["claim_id"]
        for e in c["evidence"]:
            assert e["quote"] in segs[e["seg_id"]]["text"], c["claim_id"]


@pytest.mark.parametrize("a,b", [("PS-04", "PS-40"), ("PS04", "PS40"), ("PS-04", "PS-04A"), ("PS-04A", "PS-40")])
def test_lookalike_ids_never_merge(reg, a, b):
    ea, eb = reg.link(a)[0]["entity"], reg.link(b)[0]["entity"]
    assert ea != eb


@pytest.mark.parametrize("text,ent", [("P.S.04-A", "PS-04A"), ("Hydraulic Power Pack", "HPU"), ("HP unit", "HPU"),
                                      ("PRESSURE XDCR", "PS-04A"), ("Aegis Controller", "PLC-03")])
def test_aliases_resolve(reg, text, ent):
    assert reg.link(text)[0]["entity"] == ent


def test_ocr_repair_only_on_ocr_text(reg):
    assert reg.link("Al7", ocr=True)[0]["entity"] == "A17"
    assert reg.link("Al7", ocr=False) == []


def test_version_scoped_pressure_is_not_a_contradiction(kb):
    kinds = {x["kind"] for x in kb["conflicts"] if x["predicate"] == "normal_operating_pressure"}
    assert "version_scoped" in kinds and "contradiction" not in kinds


def test_field_notes_never_override(engine):
    a = engine.ask("What is the current normal operating pressure for the HPU?")
    assert a["answer"].startswith("The current normal HPU discharge pressure is 200 bar")
    assert "175" in a["answer"] and "Unverified" in a["answer"]


@pytest.mark.parametrize("q", ["What is the maximum continuous operating temperature of PS-04A?",
                               "Who approved engineering bulletin ECN-1058?",
                               "What is the mean time between failures for the isolation valve IV-21?"])
def test_unanswerable_questions_abstain(engine, q):
    assert engine.ask(q)["status"] in ("not_found", "not_determinable", "false_premise")


def test_noise_document_not_used(engine):
    a = engine.ask("What is the flash point of the hydraulic fluid?")
    assert a["status"] == "out_of_scope" and not a["evidence"]
