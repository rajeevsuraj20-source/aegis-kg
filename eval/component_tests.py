"""Component-level measurements (extraction quality, not answer quality).

Each test compares one pipeline stage against a hand-made reference:
  ocr_scan          character error rate on the scanned page, with and without deskew
  hmi_fields        label/value pairs read from the three HMI screenshots
  alarm_table       cell-level accuracy of the multi-line alarm table
  drawing_edges     precision/recall of extracted connections on all three drawings
  id_resolution     identifier / alias resolution incl. negative cases (must NOT merge)
  claim_audit       precision of a random sample of claims, judged by hand (claim_audit.yaml)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytesseract
import yaml

from aegis.common import OUT, RAW, load_manifest, read_jsonl
from aegis.ingest import pdf_scan
from aegis.resolve.registry import registry_from_kb

HERE = Path(__file__).parent


def lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def ws(s):
    return re.sub(r"\s+", " ", s).strip()


def ocr_scan():
    gt = ws((HERE / "ground_truth" / "calrec.txt").read_text(encoding="utf-8"))
    gray = pdf_scan.extract_page_image(RAW / "scans/scanned_appendix_calibration.pdf")
    out = {}
    for name, desk in (("no_deskew", False), ("deskew", True)):
        img, ang = pdf_scan.preprocess(gray, deskew=desk)
        txt = ws(pytesseract.image_to_string(img, config="--psm 4"))
        txt = re.sub(r"(?:\s|^)(?:ee\s*)+(?=\s)", " ", txt)  # drop rule-line artefacts like the pipeline does
        out[name] = {"angle_deg": ang, "cer": round(lev(txt, gt) / len(gt), 4),
                     "id_PS-04A_exact": txt.count("PS-04A"), "expected_PS-04A": gt.count("PS-04A")}
    return out


EXPECTED_HMI = {
    "HMI-DIAG": {"Tag": "P.S.04-A", "Signal Type": "4-20 mA", "Raw Reading": "14.8 mA", "Scaled Value": "200.3 bar",
                 "Calibration Status": "WITHIN TOLERANCE", "Last Calibrated": "2026-01-09", "Firmware Rev.": "3.2.1"},
    "HMI-HOME": {"IV-21 (Isolation Valve)": "OPEN", "Emergency Stop": "RESET", "Maintenance Panel": "CLOSED",
                 "Hydraulic Fluid Level": "NORMAL", "HP unit": "RUNNING", "PS-04A": "OK", "IV-21": "OPEN"},
}
EXPECTED_ALARM_ROWS = [("A17", "CLEARED", "08:14:02"), ("A19", "CLEARED", "03-11 22:40"),
                       ("A17", "ACTIVE", "08:14:57"), ("A18", "INACTIVE", "--")]


def hmi_fields(segs, kb):
    got = {d: {} for d in EXPECTED_HMI}
    for s in segs:
        if s["doc_id"] in got and s["kind"] == "kv":
            got[s["doc_id"]][s["fields"]["label"]] = s["fields"]["value"]
    total = correct = 0
    for d, exp in EXPECTED_HMI.items():
        for k, v in exp.items():
            total += 1
            correct += got[d].get(k) == v
    rows = [s for s in segs if s["doc_id"] == "HMI-ALARMS" and s["kind"] == "table_row"]
    raw_ok = res_ok = 0
    obs = [c for c in kb["claims"] if c["evidence"][0]["doc_id"] == "HMI-ALARMS" and c["rule"] == "HMI-alarm-row"]
    for (tag, state, time), s, c in zip(EXPECTED_ALARM_ROWS, rows, obs):
        cols = s["fields"]["columns"]
        raw_ok += cols.get("TAG") == tag and cols.get("STATE") == state and cols.get("TIME") == time
        res_ok += c["subject"] == tag and cols.get("STATE") == state and cols.get("TIME") == time
    pressure = any(s["doc_id"] == "HMI-HOME" and s["kind"] == "measurement" and s["fields"]["value"] == "200" for s in segs)
    return {"kv_accuracy": round(correct / total, 3), "kv_total": total,
            "alarm_rows_raw_ocr_exact": f"{raw_ok}/{len(EXPECTED_ALARM_ROWS)}",
            "alarm_rows_after_id_repair": f"{res_ok}/{len(EXPECTED_ALARM_ROWS)}",
            "home_pressure_200_read": pressure}


EXPECTED_ALARM_TABLE = {
    "A17": {"Condition": "Hydraulic pressure below 150 bar", "Panel Indication": "RED",
            "Possible Cause(s)": "1. IV-21 closed or partially closed 2. Low hydraulic fluid 3. Pressure sensor signal invalid",
            "Required Action": "See Section 4 of the Maintenance Manual. If persistent > 10 s, run Shutdown Proc. 4.7*"},
    "A18": {"Condition": "Hydraulic pressure above 220 bar", "Panel Indication": "AMBER",
            "Possible Cause(s)": "1. Relief valve fault 2. Setpoint misconfiguration",
            "Required Action": "Stop the HPU. Do not restart until pressure relief is verified."},
    "A19": {"Condition": "Pressure sensor signal invalid", "Panel Indication": "RED",
            "Possible Cause(s)": "1. Sensor wiring fault 2. Sensor drift beyond tolerance (see ECN-1042)",
            "Required Action": "Replace sensor per Maintenance Manual Section 6."},
}


def alarm_table(segs):
    rows = {s["fields"]["Alarm"]: s["fields"] for s in segs if s["doc_id"] == "ALARMS" and s["kind"] == "table_row"}
    total = ok = 0
    for a, cols in EXPECTED_ALARM_TABLE.items():
        for k, v in cols.items():
            total += 1
            got = rows.get(a, {})
            gv = next((got[g] for g in got if ws(g) == k), "")
            ok += ws(gv) == v
    return {"cell_accuracy": round(ok / total, 3), "cells": total}


EXPECTED_EDGES = {
    "DWG-H01": {("PLC-03", "PS-04A"), ("PLC-03", "IV-21"), ("PLC-03", "HPU"), ("PS-04A", "HPU"), ("HPU", "IV-21"),
                ("HPU", "DWG-H01:MAIN-RESERVOIR"), ("DWG-H01:MAIN-RESERVOIR", "DWG-H01:PRESS-CIRCUIT"),
                ("IV-21", "DWG-H01:PRESS-CIRCUIT"), ("DWG-H01:MAIN-RESERVOIR", "DWG-H01:AUXILIARY-RESERVOIR")},
    "DWG-E02": {("Q1", "T1"), ("T1", "PLC-03:POWER-SUPPLY"), ("T1", "PLC-03:I-O-RACK"),
                ("PLC-03:POWER-SUPPLY", "PLC-03:I-O-RACK"), ("PLC-03:I-O-RACK", "KA1"),
                ("PLC-03:POWER-SUPPLY", "DWG-E02:SENSOR-LOOP-POWER-24VDC"), ("PLC-03:I-O-RACK", "IV-21:VALVE-DRIVER")},
    "DWG-W03": {("PLC-03", "TB-7"), ("TB-7", "J-14"), ("TB-7", "J-15"), ("J-14", "PS-04A"), ("J-15", "IV-21:SOLENOID")},
}
EXPECTED_COLORS = {("PLC-03", "PS-04A"): "purple", ("PLC-03", "IV-21"): "purple", ("PLC-03", "HPU"): "grey",
                   ("DWG-H01:MAIN-RESERVOIR", "DWG-H01:AUXILIARY-RESERVOIR"): "tan"}


def drawing_edges(kb):
    out = {}
    for d, exp in EXPECTED_EDGES.items():
        got = {}
        for c in kb["claims"]:
            if c["predicate"] == "connects_to" and c["evidence"][0]["doc_id"] == d:
                got[frozenset((c["subject"], c["value"]))] = c["data"].get("color")
        e = {frozenset(p) for p in exp}
        tp = len(e & set(got))
        col = [got.get(frozenset(p)) == v for p, v in EXPECTED_COLORS.items() if d == "DWG-H01"]
        out[d] = {"precision": round(tp / max(len(got), 1), 3), "recall": round(tp / len(e), 3),
                  "extracted": len(got), "expected": len(e),
                  **({"edge_type_correct": f"{sum(col)}/{len(col)}"} if col else {})}
    return out


ID_CASES = [
    # (text, ocr, expected entity or None)
    ("P.S.04-A", False, "PS-04A"), ("PS 04A", False, "PS-04A"), ("ps-04a", False, "PS-04A"), ("PS04A", False, "PS-04A"),
    ("PS-04", False, "PS-04"), ("PS04", False, "PS-04"), ("P04", False, "PS-04"), ("PS-40", False, "PS-40"),
    ("IV21", False, "IV-21"), ("Isolation Valve", False, "IV-21"), ("Hydraulic Power Pack", False, "HPU"),
    ("HP unit", False, "HPU"), ("Hydraulic Unit", False, "HPU"), ("hydraulic pack", False, "HPU"),
    ("Aegis Controller", False, "PLC-03"), ("HCS Controller", False, "PLC-03"), ("PRESSURE XDCR", False, "PS-04A"),
    ("A17s", False, "A17"), ("AEG-OM-700", False, "DOC:OM"), ("AEG-OM-700 Rev 1", False, "DOC:LEGACY"),
    ("Al7", True, "A17"), ("Al19", True, "A19"), ("A117", True, "A17"), ("Al18", True, "A18"), ("Ql", True, "Q1"),
    ("AEG-DWG-E0O2", True, "DOC:DWG-E02"),
    # negatives: must NOT resolve (or must not resolve to the look-alike)
    ("PS-44", False, None), ("PS-004", False, None), ("Al7", False, None), ("the unit", False, None),
    ("PS-400", False, None), ("A71", False, None),
]


def id_resolution(kb, docs):
    reg = registry_from_kb(kb, docs)
    rows, ok, false_merge = [], 0, 0
    for text, ocr, exp in ID_CASES:
        ms = reg.link(text, ocr=ocr)
        got = ms[0]["entity"] if ms else None
        good = got == exp
        ok += good
        false_merge += (exp is None and got is not None) or (exp is not None and got not in (None, exp))
        rows.append({"text": text, "ocr": ocr, "expected": exp, "got": got, "ok": good,
                     "how": ms[0]["how"] if ms else None})
    return {"accuracy": round(ok / len(ID_CASES), 3), "cases": len(ID_CASES), "false_merges": false_merge,
            "negatives": sum(1 for c in ID_CASES if c[2] is None), "detail": rows}


def claim_audit(kb):
    path = HERE / "claim_audit.yaml"
    if not path.exists():
        return {"status": "no audit file"}
    audit = yaml.safe_load(path.read_text(encoding="utf-8"))
    keys = {(c["subject"], c["predicate"], c["evidence"][0]["seg_id"]) for c in kb["claims"]}
    verdicts = audit["verdicts"]
    # claim ids change between builds, so audited claims are matched on (subject, predicate, segment);
    # anything that no longer exists is reported as stale instead of silently counted
    drift = [v["claim_id"] for v in verdicts if (v["subject"], v["predicate"], v["seg_id"]) not in keys]
    correct = sum(1 for v in verdicts if v["verdict"] == "correct")
    partial = sum(1 for v in verdicts if v["verdict"] == "partially_correct")
    return {"sampled": len(verdicts), "correct": correct, "partially_correct": partial,
            "wrong": len(verdicts) - correct - partial, "precision_strict": round(correct / len(verdicts), 3),
            "precision_lenient": round((correct + partial) / len(verdicts), 3), "stale_entries": drift,
            "seed": audit.get("seed")}


# Facts a reader of the package would list, written from the sources. Each is a
# predicate over claims; recall = share of facts that at least one claim satisfies.
GOLD_FACTS = [
    ("200 bar normal pressure from rev 3.2", lambda c: c["subject"] == "HPU" and c["predicate"] == "normal_operating_pressure" and c["value"] == 200 and c["scope"].get("sw_rev_min") == "3.2"),
    ("180 bar normal pressure before rev 3.2", lambda c: c["subject"] == "HPU" and c["predicate"] == "normal_operating_pressure" and c["value"] == 180 and c["scope"].get("sw_rev_max_exclusive") == "3.2" and c["status"] == "current"),
    ("setpoint change 180 -> 200", lambda c: c["predicate"] == "setpoint_change" and c["value"] == {"from": 180.0, "to": 200.0}),
    ("PS-04 superseded by PS-04A", lambda c: c["predicate"] == "superseded_by" and c["subject"] == "PS-04" and c["value"] == "PS-04A" and c["evidence"][0]["doc_id"] == "ECN-1042"),
    ("PS-04A installed per ECN-1042", lambda c: c["predicate"] == "introduced_by" and c["subject"] == "PS-04A"),
    ("A17 below 150 bar", lambda c: c["subject"] == "A17" and c["predicate"] == "alarm_condition" and c["data"].get("op") == "<" and c["data"].get("value") == 150),
    ("A18 above 220 bar", lambda c: c["subject"] == "A18" and c["predicate"] == "alarm_condition" and c["data"].get("op") == ">" and c["data"].get("value") == 220),
    ("A19 sensor signal invalid", lambda c: c["subject"] == "A19" and c["predicate"] == "alarm_condition"),
    ("A17 cause: IV-21 closed", lambda c: c["subject"] == "A17" and c["predicate"] == "alarm_possible_cause" and "IV-21" in c["value"]),
    ("A17 cause: low fluid", lambda c: c["subject"] == "A17" and c["predicate"] == "alarm_possible_cause" and "fluid" in c["value"].lower()),
    ("A17 cause: sensor signal invalid", lambda c: c["subject"] == "A17" and c["predicate"] == "alarm_possible_cause" and "signal" in c["value"].lower()),
    ("A17 > 10 s -> procedure 4.7", lambda c: c["subject"] == "A17" and c["predicate"] == "alarm_persistence_action" and c["data"].get("seconds") == 10),
    ("procedure 4.7 step: close IV-21", lambda c: c["subject"] == "PROC-4.7" and c["predicate"] == "procedure_step" and "IV-21" in c["value"]),
    ("no reset above 50 bar", lambda c: c["subject"] == "PLC-03" and c["predicate"] == "reset_prohibition" and c["data"].get("value") == 50),
    ("IV-21 location Hydraulic Module", lambda c: c["subject"] == "IV-21" and c["predicate"] == "location" and c["value"] == "Hydraulic Module"),
    ("PS-40 location coolant loop skid B", lambda c: c["subject"] == "PS-40" and c["predicate"] == "location" and "Skid B" in c["value"]),
    ("PS-40 not PS-04", lambda c: c["subject"] == "PS-40" and c["predicate"] == "not_same_as" and c["value"] == "PS-04"),
    ("precondition IV-21 open", lambda c: c["predicate"] == "startup_precondition" and c["data"].get("key") == "IV-21" and c["evidence"][0]["doc_id"] == "OM"),
    ("precondition e-stop reset", lambda c: c["predicate"] == "startup_precondition" and c["data"].get("key") == "E-STOP" and c["evidence"][0]["doc_id"] == "OM"),
    ("precondition fluid level", lambda c: c["predicate"] == "startup_precondition" and c["data"].get("key") == "FLUID-LEVEL" and c["evidence"][0]["doc_id"] == "OM"),
    ("precondition access panel", lambda c: c["predicate"] == "startup_precondition" and c["data"].get("key") == "MAINT-PANEL" and c["evidence"][0]["doc_id"] == "OM"),
    ("rev 3.2 released 2025-09-30", lambda c: c["subject"] == "SW-3.2" and c["predicate"] == "release_date" and c["value"] == "2025-09-30"),
    ("rev 3.3 is only planned", lambda c: c["subject"] == "SW-3.3" and c["predicate"] == "release_date" and c["status"] == "planned"),
    ("HMI tag P.S.04-A = PS-04A", lambda c: c["predicate"] == "observed_label" and c["value"] == "P.S.04-A" and c["subject"] == "PS-04A"),
    ("schematic: PLC-03 - PS-04A signal", lambda c: c["predicate"] == "connects_to" and {c["subject"], c["value"]} == {"PLC-03", "PS-04A"} and c["data"].get("color") == "purple"),
    ("schematic: PLC-03 - IV-21 signal", lambda c: c["predicate"] == "connects_to" and {c["subject"], c["value"]} == {"PLC-03", "IV-21"} and c["data"].get("color") == "purple"),
    ("200 bar for units made after 2024", lambda c: c["predicate"] == "applicability_note" and "2024" in c["value"]),
    ("no calibration interval for PS-04A", lambda c: c["predicate"] == "calibration_interval" and c["status"] == "explicitly_unspecified"),
    ("A01-A16/A20-A34 in AEG-AL-701", lambda c: c["predicate"] == "documented_elsewhere" and c["data"].get("doc_number") == "AEG-AL-701"),
    ("Q1 is a 480 V disconnect", lambda c: c["subject"] == "Q1" and c["predicate"] == "rated_voltage" and "480" in str(c["value"])),
    ("field notes: ~175 bar on Line 4", lambda c: c["predicate"] == "field_observation" and c["data"].get("value") == 175),
    ("PS-04A needs firmware >= 3.2", lambda c: c["subject"] == "PS-04A" and c["predicate"] == "requires_firmware"),
    ("A17 evaluated against active sensor", lambda c: c["subject"] == "A17" and c["predicate"] == "alarm_sensor_reference"),
    ("KA1 e-stop relay on E02", lambda c: c["subject"] == "KA1" and c["predicate"] == "related_to" and c["value"] == "E-STOP"),
    ("PRESSURE XDCR wired at J-14 = PS-04A", lambda c: c["predicate"] == "connects_to" and {c["subject"], c["value"]} == {"J-14", "PS-04A"}),
]


def claim_recall(kb):
    hits = []
    for name, f in GOLD_FACTS:
        ok = any(_safe(f, c) for c in kb["claims"])
        hits.append({"fact": name, "found": ok})
    return {"recall": round(sum(h["found"] for h in hits) / len(hits), 3), "facts": len(hits),
            "missing": [h["fact"] for h in hits if not h["found"]]}


def _safe(f, c):
    try:
        return bool(f(c))
    except Exception:
        return False


def run_all():
    kb = json.loads((OUT / "kb.json").read_text(encoding="utf-8"))
    segs = read_jsonl(OUT / "segments.jsonl")
    docs = load_manifest()
    return {"ocr_scan": ocr_scan(), "hmi_fields": hmi_fields(segs, kb), "alarm_table": alarm_table(segs),
            "drawing_edges": drawing_edges(kb), "id_resolution": id_resolution(kb, docs),
            "claim_audit": claim_audit(kb), "claim_recall": claim_recall(kb)}


if __name__ == "__main__":
    r = run_all()
    r["id_resolution"].pop("detail")
    print(json.dumps(r, indent=2))
