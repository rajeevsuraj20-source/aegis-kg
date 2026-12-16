"""Step 6: represent disagreement explicitly instead of picking a winner.

Claims about the same (subject, predicate) are compared pairwise on a
normalised value. When values differ the pair is classified, first match wins:

  version_scoped          the software-revision ranges do not overlap -> both true
  superseded              one side comes from a superseded document
  low_trust_disagreement  one side is unreviewed field notes (tier 6) / unverified
  historical              one side is marked historical ("for comparison only")
  contradiction           none of the above -> a real, unresolved conflict

Two extra detectors:
  scope_ambiguity         a document limits a value to a population ("units
                          manufactured after 2024") that other documents express
                          only as a software range -> both conditions are reported
  stale_cross_reference   a cross-reference cites a different revision of a
                          document than the one in the package

Nothing is deleted; the query layer shows every side with its trust tier.
"""
from __future__ import annotations

import re
from collections import defaultdict
from itertools import combinations

from ..schema import Conflict

COMPARED = {"normal_operating_pressure", "location", "alarm_condition", "reset_prohibition",
            "alarm_persistence_action", "rated_voltage", "signal_type", "calibration_interval",
            "requires_firmware", "superseded_by"}


def vt(v):
    return tuple(int(x) for x in str(v).split("."))


def sw_range(scope):
    lo = vt(scope["sw_rev_min"]) if scope.get("sw_rev_min") else (0,)
    hi = vt(scope["sw_rev_max_exclusive"]) if scope.get("sw_rev_max_exclusive") else (999,)
    return lo, hi


def disjoint(a, b):
    (alo, ahi), (blo, bhi) = sw_range(a), sw_range(b)
    return ahi <= blo or bhi <= alo


def value_key(c):
    p, d = c["predicate"], c.get("data") or {}
    if p == "alarm_condition":
        return (d.get("op"), d.get("value")) if d.get("value") is not None else c["value"]
    if p == "reset_prohibition":
        return d.get("value")
    if p == "alarm_persistence_action":
        return d.get("seconds")
    if p == "field_observation":
        return d.get("value")
    if p == "location":
        return frozenset(re.findall(r"[a-z0-9]+", str(c["value"]).lower().replace("_", " ")))
    if p == "rated_voltage":
        return str(c["value"]).replace(" ", "").upper()
    return c["value"]


def compatible(p, a, b):
    if p == "location" and isinstance(a, frozenset):
        return a <= b or b <= a
    return a == b


def classify(a, b, docs):
    if disjoint(a["scope"], b["scope"]):
        return "version_scoped"
    if max(a["trust_tier"], b["trust_tier"]) >= 6 or "unverified" in (a["status"], b["status"]):
        return "low_trust_disagreement"
    if "superseded" in (a["status"], b["status"]):
        return "superseded"
    if "historical" in (a["status"], b["status"]):
        return "historical"
    return "contradiction"


RESOLUTION = {
    "version_scoped": "Both hold, for different software revisions. Answer with each value and its revision range.",
    "superseded": "Prefer the current document; mention the superseded value as history only.",
    "low_trust_disagreement": "Report the controlled value; show the low-trust observation as an unverified "
                              "discrepancy with its caveats. Do not let it override.",
    "historical": "Prefer the current value; the other is explicitly for historical comparison.",
    "contradiction": "Unresolved: present both sides with sources and say the package does not settle it.",
    "scope_ambiguity": "State both applicability conditions; the package does not say how they relate.",
    "stale_cross_reference": "Informational: the package contains a later revision than the one cited.",
}


def detect(claims: list[dict], docs) -> list[Conflict]:
    groups = defaultdict(list)
    for c in claims:
        if c["status"] in ("excluded", "planned"):
            continue
        if c["predicate"] in COMPARED:
            groups[(c["subject"], c["predicate"])].append(c)
        elif c["predicate"] == "field_observation" and (c.get("data") or {}).get("value") is not None:
            groups[(c["subject"], "normal_operating_pressure")].append(c)   # observation vs specification

    found: dict = {}
    for (subj, pred), cs in groups.items():
        for a, b in combinations(cs, 2):
            ka, kb = value_key(a), value_key(b)
            if compatible(pred, ka, kb):
                continue
            kind = classify(a, b, docs)
            key = (subj, pred, kind)
            rec = found.setdefault(key, {"claims": [], "pairs": []})
            for c in (a, b):
                if c["claim_id"] not in rec["claims"]:
                    rec["claims"].append(c["claim_id"])
            rec["pairs"].append((a, b))

    out = []
    for (subj, pred, kind), rec in found.items():
        out.append(Conflict(f"X{len(out) + 1:03d}", kind, subj, pred, rec["claims"], explain(kind, rec["pairs"]),
                            RESOLUTION[kind]))

    # scope ambiguity: population statements vs revision statements for the same value
    for c in claims:
        if c["predicate"] != "applicability_note":
            continue
        d = c.get("data") or {}
        about, val = d.get("about"), d.get("value")
        pool = [x for x in claims if x["subject"] == c["subject"] and x["predicate"] == about
                and x["status"] not in ("excluded", "superseded", "historical")]
        if val is None and "higher" in (d.get("refers_to") or "") and pool:
            val = max(x["value"] for x in pool)          # "the higher setpoint" = the larger of the two values
        same = [x for x in pool if x["value"] == val and x["scope"].get("sw_rev_min")]
        if same:
            revs = sorted({x["scope"]["sw_rev_min"] for x in same})
            out.append(Conflict(
                f"X{len(out) + 1:03d}", "scope_ambiguity", c["subject"], about,
                [c["claim_id"]] + [x["claim_id"] for x in same],
                f"{c['evidence'][0]['doc_id']} ties the {about.replace('_', ' ')} change to "
                f"'{d.get('population')}', while {len(same)} claim(s) scope it by software revision "
                f"(from {', '.join(revs)}). The package never states whether every unit on revision "
                f"{revs[0]}+ was manufactured after 2024, or what applies to an older unit that is upgraded.",
                RESOLUTION["scope_ambiguity"]))

    for c in claims:
        if c["predicate"] == "doc_revision_mismatch":
            d = c["data"]
            out.append(Conflict(f"X{len(out) + 1:03d}", "stale_cross_reference", c["subject"], "related_documents",
                                [c["claim_id"]],
                                f"Revision history cites {d['cited']}; the package contains {d['in_package']}. "
                                f"{d['reading'].capitalize()}.", RESOLUTION["stale_cross_reference"]))
    return out


def explain(kind, pairs):
    parts, seen = [], set()
    for a, b in pairs:
        key = (_v(a), _v(b), a["evidence"][0]["doc_id"], b["evidence"][0]["doc_id"])
        if key in seen:
            continue
        seen.add(key)
        parts.append(f"{_desc(a)} vs {_desc(b)}")
    more = f" (+{len(parts) - 4} more pairs)" if len(parts) > 4 else ""
    parts = parts[:4]
    head = {
        "version_scoped": "Different values for non-overlapping software revisions",
        "superseded": "A superseded document disagrees with a current one",
        "low_trust_disagreement": "Unreviewed field notes disagree with controlled documents",
        "historical": "A value marked for historical comparison differs from the current one",
        "contradiction": "Sources disagree and the package gives no rule to reconcile them",
    }[kind]
    tail = ""
    for a, b in pairs:
        for c in (a, b):
            cav = (c.get("data") or {}).get("caveats")
            if cav:
                tail = " Caveats recorded by the field engineer: " + "; ".join(cav) + "."
    return f"{head}: " + "; ".join(parts) + more + "." + tail


def _v(c):
    return c["value"] if c["predicate"] != "field_observation" else (c.get("data") or {}).get("value")


def _desc(c):
    v = _v(c)
    v = f"{v:g}" if isinstance(v, float) else v
    sc = c["scope"]
    rng = []
    if sc.get("sw_rev_min"):
        rng.append(f">= {sc['sw_rev_min']}")
    if sc.get("sw_rev_max_exclusive"):
        rng.append(f"< {sc['sw_rev_max_exclusive']}")
    where = c["evidence"][0]["doc_id"]
    r = f" (rev {' and '.join(rng)})" if rng else ""
    return f"{v}{' ' + c['unit'] if c.get('unit') else ''}{r} [{where}, {c['claim_id']}]"
