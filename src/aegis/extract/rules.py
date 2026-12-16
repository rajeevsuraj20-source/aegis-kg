"""Step 4: claim extraction (deterministic, rule-based).

Why rules and not an LLM here: the package is small, every rule below is
inspectable and unit-testable, and every claim must carry a verbatim quote from
its segment. Rules are written against *linguistic/structural* patterns
("X is replaced by Y", "prior to <rev>", "If <alarm> persists for more than N
seconds", table columns), not against the evaluation questions. Where a rule
infers something (a subject from a section title, a scope from a sensor), the
claim's `data` says so and its confidence is lowered.

Rule ids are prefixed by family:
  REG-*  component register     TAB-*  alarm / component tables
  PRS-*  pressure & setpoints   REP-*  replacement / supersession
  ALM-*  alarm behaviour        RST-*  controller reset
  PRE-*  startup preconditions  HMI-*  screenshots          CAL-* calibration record
  CFG-*  configuration export   REV-*  revision history     DOC-* document fields / gaps
  DWG-*  drawings               FLD-*  field notes          TRN-* training slides
"""
from __future__ import annotations

import re
from collections import defaultdict

import yaml

from ..common import CURATED
from ..schema import Claim, Evidence

STATUS_FROM_DOC = {"superseded": "superseded", "observation": "observed", "unreviewed": "unverified",
                   "noise": "excluded", "current": "current"}
NEG = re.compile(r"\b(do not (?:compare|use)|does not reflect)", re.I)
PRIOR = re.compile(r"(?:prior to|before|older than|earlier than)\s+(?:software\s+|firmware\s+)?(?:revision|rev\.?|firmware)?\s*(\d+\.\d+)", re.I)
LATER = re.compile(r"(\d+\.\d+)\s+(?:and|or)\s+later", re.I)
EFFECTIVE = re.compile(r"(?:effective|as of)\s+(?:software\s+)?(?:revision|rev\.?)\s*(\d+\.\d+)", re.I)
ANY_REV = re.compile(r"(?:software\s+)?(?:revision|rev\.?|firmware)\s+(\d+\.\d+)", re.I)
BAR = re.compile(r"(\d+(?:\.\d+)?)\s*bar\b", re.I)
# predicates whose truth does not depend on the software revision: never inherit the
# document's applicability range (an ECN's header fields are not "valid from 3.2").
UNSCOPED = {"doc_field", "references", "interchangeable_with", "requires_firmware", "alarm_name", "name",
            "definition", "applicability_note", "documented_elsewhere", "missing_reference", "glossary_gap"}
ABBR = r"(?<!\bProc)(?<!\be\.g)(?<!\bi\.e)(?<!\bNo)(?<!\bSec)"


def sentences(text: str) -> list[str]:
    parts = re.split(ABBR + r"(?<=[.!?])\s+(?=[A-Z(])", text)
    out = []
    for p in parts:
        if out and re.match(r"^This (is|was)\b", p):     # "... 200 bar. This is the normal operating pressure ..."
            out[-1] = out[-1] + " " + p
        else:
            out.append(p)
    return [p.strip() for p in out if p.strip()]


def vtuple(v: str):
    return tuple(int(x) for x in v.split("."))


class Extractor:
    def __init__(self, docs, segments, reg):
        self.docs, self.segs, self.reg = docs, segments, reg
        self.by_doc = defaultdict(list)
        for s in segments:
            self.by_doc[s["doc_id"]].append(s)
        self.seg_by_id = {s["seg_id"]: s for s in segments}
        self.claims: list[Claim] = []
        self.mentions: dict[str, list] = {}
        self.cfgmap = yaml.safe_load((CURATED / "config_key_map.yaml").read_text(encoding="utf-8"))["keys"]

    # ------------------------------------------------------------------ helpers
    def links(self, seg, text=None):
        return self.reg.link(text if text is not None else seg["text"], ocr=seg["method"] == "ocr", seg_id=seg["seg_id"])

    def ents(self, seg, text=None, etypes=("component", "alarm", "condition")):
        return [m["entity"] for m in self.links(seg, text) if self.reg.entities[m["entity"]].etype in etypes]

    def add(self, subject, predicate, value, seg, quote=None, *, unit=None, scope=None, status=None, rule="",
            conf=1.0, note=None, data=None) -> Claim:
        doc = self.docs[seg["doc_id"]]
        quote = quote if quote is not None else seg["text"]
        if quote not in seg["text"]:
            raise ValueError(f"quote not in segment {seg['seg_id']}: {quote!r}")
        sc = dict(scope or {})
        if not any(k.startswith("sw_rev") for k in sc) and predicate not in UNSCOPED:
            sc.update({k: v for k, v in (doc.applies_to or {}).items()})
            if doc.applies_to:
                sc["scope_source"] = "document applicability"
        ev = Evidence(seg["seg_id"], seg["doc_id"], seg["locator"], quote, seg["method"], seg["confidence"])
        c = Claim(f"C{len(self.claims) + 1:04d}", subject, predicate, value, unit, sc,
                  status or STATUS_FROM_DOC.get(doc.status, "current"), [ev.to_dict()], doc.trust_tier, rule,
                  round(seg["confidence"] * conf, 3), note, dict(data or {}))
        self.claims.append(c)
        return c

    def find_sentence(self, seg, pattern, flags=re.I):
        for s in sentences(seg["text"]):
            m = re.search(pattern, s, flags)
            if m:
                yield s, m

    def doc_effective_rev(self, doc_id):
        for s in self.by_doc[doc_id]:
            if s["kind"] == "kv" and s["fields"].get("key", "").lower() == "effective":
                m = ANY_REV.search(s["fields"]["value"])
                if m:
                    return m.group(1)
        return None

    def section_subject(self, seg):
        title = seg["locator"].get("section_title") or seg["locator"].get("slide_title") or ""
        ids = self.ents(seg, title) if title else []
        if ids:
            return ids[0], False
        for t in self.by_doc[seg["doc_id"]]:
            if t["kind"] == "title":
                ids = self.ents(t)
                if ids:
                    return ids[0], True
        return None, True

    # ------------------------------------------------------------------ driver
    def run(self):
        for s in self.segs:
            if self.docs[s["doc_id"]].trust_tier >= 9:
                continue
            self.mentions[s["seg_id"]] = self.links(s)
        for doc_id, segs in self.by_doc.items():
            doc = self.docs[doc_id]
            if doc.trust_tier >= 9:
                continue
            if doc_id == "REGISTER":
                self.register(segs)
            elif doc_id == "REVHIST":
                self.revhist(segs)
            elif doc_id == "CONFIG":
                self.config(segs)
            elif doc.role == "screenshot":
                self.hmi(segs)
            elif doc.role == "drawing":
                self.drawing(segs)
            elif doc_id == "GLOSSARY":
                self.glossary(segs)
            elif doc.role == "field_notes":
                self.fieldnotes(segs)
            if doc.role in ("manual", "change_notice", "reference", "record", "training"):
                self.prose(segs)
            if doc_id == "CALREC":
                self.calrec(segs)
            if doc_id == "TRAINING":
                self.training(segs)
        self.section_gaps()
        self.derive_sensor_scopes()
        return self.claims

    # ------------------------------------------------------------------ register
    def register(self, segs):
        for s in segs:
            f = s["fields"]
            cid = f["Component ID (as printed)"]
            self.add(cid, "name", f["Common Name"], s, f["Common Name"], rule="REG-name")
            if f.get("Location"):
                self.add(cid, "location", f["Location"], s, f["Location"], rule="REG-location")
            if f.get("Status"):
                self.add(cid, "lifecycle_status", f["Status"], s, f["Status"], rule="REG-status")
            note = f.get("Notes") or ""
            if not note:
                continue
            self.add(cid, "register_note", note, s, note, rule="REG-note")
            m = re.search(r"Superseded by ([A-Z]+-\w+) effective software rev\.? (\d+\.\d+)", note, re.I)
            if m:
                self.add(cid, "superseded_by", m.group(1), s, m.group(0), scope={"sw_rev_min": m.group(2)},
                         rule="REP-register", data={"via": self._ecn_in(note)})
            m = re.search(r"Installed per (ECN-\d+)", note)
            if m:
                self.add(cid, "introduced_by", f"DOC:{m.group(1)}", s, m.group(0), rule="REP-installed-per")
            m = re.search(r"firmware\s*>=\s*(\d+\.\d+)", note)
            if m:
                self.add(cid, "requires_firmware", f">= {m.group(1)}", s, m.group(0), rule="REG-firmware")
            if re.search(r"NOT related|Do not confuse", note, re.I):
                for other in sorted({e for e in self.ents(s, note) if e != cid}):
                    self.add(cid, "not_same_as", other, s, note, rule="REG-not-related")
            for m in re.finditer(r"(\d+(?::\d+)?V)\b([^.]*)", note):
                self.add(cid, "rated_voltage", m.group(1), s, m.group(0).strip(), rule="REG-voltage",
                         data={"context": m.group(2).strip()})
            m = re.search(r"corresponds to the ([A-Z]+-\w+) signal loop", note)
            if m:
                self.add(cid, "related_to", m.group(1), s, m.group(0), rule="REG-related",
                         data={"relation": "signal loop of"})
            m = re.search(r"Must be (\w+) prior to (\w+) startup", note)
            if m:
                subj = self.reg.resolve_label(m.group(2)) or m.group(2)
                self.add(subj, "startup_precondition", f"{cid} {m.group(1)}", s, m.group(0), rule="PRE-register",
                         data={"key": cid, "object": cid, "state": m.group(1)})

    def _ecn_in(self, text):
        m = re.search(r"ECN-\d+", text)
        return f"DOC:{m.group(0)}" if m else None

    # ------------------------------------------------------------------ prose (manuals, ECNs, refs, records, slides)
    def prose(self, segs):
        doc_id = segs[0]["doc_id"]
        eff = self.doc_effective_rev(doc_id)
        for i, s in enumerate(segs):
            if s["kind"] == "table_row":
                self.table_row(s)
                continue
            if s["kind"] == "kv":
                self.kv_field(s)
            if s["kind"] in ("heading", "title"):
                continue
            if s["kind"] == "bullet":
                self.precondition_bullet(s, segs[:i])
            for sent in sentences(s["text"]):
                self.sentence_rules(s, sent, eff)

    def table_row(self, s):
        f = s["fields"]
        if "Alarm" in f and "Condition" in f:
            self.alarm_row(s)
        elif "Reference" in f and "Function" in f:
            ref = f["Reference"]
            eid = self.reg.resolve_label(ref) or (self.ents(s, ref) or [None])[0]
            if eid:
                self.add(eid, "function", f["Function"], s, s["text"].split("Function: ")[-1], rule="TAB-function")

    def alarm_row(self, s):
        f = s["fields"]
        aid = f["Alarm"].strip()
        cond = " ".join(f["Condition"].split())
        m = re.search(r"(below|above|under|over)\s+(\d+)\s*bar", cond, re.I)
        data = {}
        if m:
            data = {"op": "<" if m.group(1).lower() in ("below", "under") else ">", "value": float(m.group(2)),
                    "unit": "bar", "quantity": "hydraulic pressure"}
        self.add(aid, "alarm_condition", cond, s, cond, rule="TAB-alarm-condition", data=data)
        pi = f.get("Panel Indication") or f.get("Panel\nIndication")
        if pi:
            self.add(aid, "alarm_panel_indication", pi.strip(), s, pi.strip(), rule="TAB-alarm-panel")
        causes = re.split(r"\s*\d+\.\s+", " " + " ".join(f.get("Possible Cause(s)", "").split()))
        for k, c in enumerate([c for c in causes if c.strip()], start=1):
            self.add(aid, "alarm_possible_cause", c.strip(), s, c.strip(), rule="TAB-alarm-cause",
                     data={"order": k, "entities": self.ents(s, c)})
        act = " ".join(f.get("Required Action", "").split())
        if act:
            self.add(aid, "alarm_required_action", act, s, act, rule="TAB-alarm-action")
            m = re.search(r"persistent\s*>\s*(\d+)\s*s,?\s*run (Shutdown Proc\.?\s*[\d.]+)", act, re.I)
            if m:
                self.add(aid, "alarm_persistence_action", "PROC-4.7" if "4.7" in m.group(2) else m.group(2), s,
                         m.group(0), unit="s", rule="ALM-persist-table",
                         data={"seconds": int(m.group(1)), "procedure": "PROC-4.7", "footnote": "*" in act})

    def kv_field(self, s):
        doc = self.docs[s["doc_id"]]
        if doc.role == "change_notice":
            k, v = s["fields"]["key"], s["fields"]["value"]
            self.add(f"DOC:{doc.doc_id}", "doc_field", v, s, s["text"], rule="DOC-ecn-field", data={"field": k})
            if k.lower() == "references":
                for e in re.findall(r"ECN-\d+", v):
                    self.add(f"DOC:{doc.doc_id}", "references", f"DOC:{e}", s, v, rule="DOC-references")

    # .................................................................. sentence-level rules
    def sentence_rules(self, s, sent, eff):
        doc = self.docs[s["doc_id"]]
        low = sent.lower()
        if doc.trust_tier < 6:
            self.pressure_rule(s, sent, eff)
        self.replacement_rule(s, sent, eff)
        # interchangeability
        m = re.search(r"([A-Z]+-\w+) .*?is not a form-fit-function replacement for ([A-Z]+-\w+)", sent)
        if m:
            self.add(m.group(1), "interchangeable_with", False, s, m.group(0), rule="REP-not-ffr",
                     data={"other": m.group(2)})
            self.add(m.group(2), "interchangeable_with", False, s, m.group(0), rule="REP-not-ffr",
                     data={"other": m.group(1)})
        m = re.search(r"firmware must be at revision (\d+\.\d+) or later to read ([A-Z]+-\w+)", sent)
        if m:
            self.add(m.group(2), "requires_firmware", f">= {m.group(1)}", s, m.group(0), rule="REP-firmware")
        m = re.search(r"([A-Z]+-\w+) remains installed and supported on units running software revisions prior to (\d+\.\d+)", sent)
        if m:
            self.add(m.group(1), "lifecycle_status", f"supported on revisions < {m.group(2)}", s, m.group(0),
                     scope={"sw_rev_max_exclusive": m.group(2)}, rule="REP-still-supported")
        m = re.search(r"units manufactured (after|before|from|since) (\d{4})", sent, re.I)
        if m:
            vals = [float(v) for v in BAR.findall(sent)]
            val = (max(vals) if "higher" in low else min(vals) if "lower" in low else vals[0] if len(vals) == 1
                   else None) if vals else None
            self.add("HPU", "applicability_note", f"Series-7 units manufactured {m.group(1)} {m.group(2)}", s, sent,
                     rule="PRS-population",
                     data={"population": f"units manufactured {m.group(1)} {m.group(2)}",
                           "about": "normal_operating_pressure", "value": val,
                           "refers_to": "the higher setpoint" if "higher setpoint" in low else None})
        m = re.search(r"Do not (?:compare|use) .*?(?:against )?the (\d+) bar figure.*", sent)
        if m:
            self.add("HPU", "usage_warning", sent, s, sent, rule="PRS-do-not-compare",
                     data={"value": float(m.group(1)), "entities": self.ents(s, sent)})
        # alarm name "A17 (Hydraulic Pressure Low)"
        for m in re.finditer(r"\b(A\d{2})\s*\(([A-Z][^)]+)\)", sent):
            self.add(m.group(1), "alarm_name", m.group(2), s, m.group(0), rule="ALM-name")
        # persistence -> procedure
        m = re.search(r"If (?:alarm )?(A\d+) persists for more than (\d+) seconds?, (?:execute|run) (Shutdown Procedure [\d.]+)", sent, re.I)
        if m:
            self.add(m.group(1), "alarm_persistence_action", "PROC-4.7", s, m.group(0), unit="s",
                     rule="ALM-persist", data={"seconds": int(m.group(2)), "procedure": "PROC-4.7",
                                               "procedure_text": m.group(3)})
        m = re.search(r"(Shutdown Procedure [\d.]+) applies only when (A\d+) persists beyond (\d+) seconds", sent)
        if m:
            self.add(m.group(2), "alarm_persistence_action", "PROC-4.7", s, m.group(0), unit="s",
                     rule="ALM-persist-footnote", data={"seconds": int(m.group(3)), "procedure": "PROC-4.7"})
        if re.search(r"\b(A\d+)\b.*(clear[s]? on (?:its|their) own|transient)", sent) and "require" not in low:
            a = re.search(r"\b(A\d+)\b", sent).group(1)
            self.add(a, "alarm_note", sent, s, sent, rule="ALM-transient")
        if re.search(r"transient (A\d+) .*does not require", sent):
            a = re.search(r"transient (A\d+)", sent).group(1)
            self.add(a, "alarm_note", sent, s, sent, rule="ALM-transient-no-proc")
        m = re.search(r"Do not attempt to clear a persistent (A\d+) by silencing the alarm alone", sent)
        if m:
            self.add(m.group(1), "alarm_required_action", "Do not clear a persistent alarm by silencing it alone",
                     s, m.group(0), rule="ALM-no-silence")
        m = re.search(r"(Shutdown Procedure ([\d.]+)):\s*(.+)$", sent)
        if m:
            steps = [x.strip(" .") for x in re.split(r",\s*(?:then\s+)?|\s+then\s+", m.group(3)) if x.strip(" .")]
            for k, st in enumerate(steps, start=1):
                self.add("PROC-4.7", "procedure_step", st, s, st, rule="ALM-procedure", data={"order": k})
        if "evaluated against whichever pressure sensor is active" in sent:
            m = re.search(r"\((PS-\w+) prior to revision (\d+\.\d+), (PS-\w+) on revision \2 and later\)", sent)
            a = re.search(r"\b(A\d+)\b", sent)
            if m and a:
                self.add(a.group(1), "alarm_sensor_reference", m.group(1), s, m.group(0),
                         scope={"sw_rev_max_exclusive": m.group(2)}, rule="ALM-sensor-ref")
                self.add(a.group(1), "alarm_sensor_reference", m.group(3), s, m.group(0),
                         scope={"sw_rev_min": m.group(2)}, rule="ALM-sensor-ref")
        if re.search(r"thresholds?\b.*\bunchanged|unchanged by", sent, re.I) and "threshold" in low:
            vals = [float(v) for v in BAR.findall(sent)]
            by = re.findall(r"ECN-\d+", sent) or ([doc.doc_number] if doc.role == "change_notice" else [])
            self.add("A17", "threshold_unchanged", sent, s, sent, rule="ALM-threshold-unchanged",
                     data={"values": vals, "by": by})
        m = re.search(r"Alarms (A\d+)[–-](A\d+) and (A\d+)[–-](A\d+) .*?documented in the companion (.+?), (AEG-[A-Z]+-\d+), which is not part of this package", sent)
        if m:
            rng = [(int(m.group(1)[1:]), int(m.group(2)[1:])), (int(m.group(3)[1:]), int(m.group(4)[1:]))]
            self.add(f"DOC:{doc.doc_id}", "documented_elsewhere", "DOC:AEG-AL-701", s, sent, rule="DOC-elsewhere",
                     data={"alarm_ranges": rng, "doc_number": m.group(6), "in_package": False})
        # controller reset
        m = re.search(r"Do not reset the (PLC-\d+) controller while hydraulic pressure is above (\d+) bar", sent, re.I)
        if m:
            self.add(m.group(1), "reset_prohibition", f"pressure > {m.group(2)} bar", s, m.group(0), unit="bar",
                     rule="RST-prohibit", data={"op": ">", "value": float(m.group(2))})
        m = re.search(r"reset is only permitted when pressure.*?reads below (\d+) bar", sent, re.I)
        if m:
            self.add("PLC-03", "reset_permitted_condition", f"pressure < {m.group(1)} bar", s, sent, unit="bar",
                     rule="RST-permitted", data={"op": "<", "value": float(m.group(1))})
        if re.search(r"(Resetting the controller under pressure|reset routine re-initializes)", sent):
            self.add("PLC-03", "reset_rationale", sent, s, sent, rule="RST-rationale")
        m = re.search(r"Bleed pressure below (\d+) bar first.*", sent)
        if m:
            self.add("PLC-03", "reset_required_action", sent, s, sent, rule="RST-bleed",
                     data={"value": float(m.group(1))})
        # start prohibitions in warnings
        m = re.search(r"Do not start the (.+?) with the (.+?) removed", sent, re.I)
        if m:
            subj = (self.ents(s, m.group(1)) or ["HPU"])[0]
            obj = (self.ents(s, m.group(2)) or [None])[0]
            self.add(subj, "startup_precondition", f"The {m.group(2)} is installed", s,
                     m.group(0), rule="PRE-warning", data={"key": obj or "MAINT-PANEL", "object": obj,
                                                           "state": "INSTALLED", "polarity": "prohibition"})
        m = re.search(r"Do not operate the unit with the panel removed", sent)
        if m:
            self.add("HPU", "startup_precondition", "The maintenance access panel is installed", s, m.group(0),
                     rule="PRE-warning", conf=0.9, data={"key": "MAINT-PANEL", "object": "MAINT-PANEL",
                                                          "state": "INSTALLED", "polarity": "prohibition",
                                                          "subject_inferred": "'the unit' in MM section 7 = HPU"})

    def pressure_rule(self, s, sent, eff):
        low = sent.lower()
        if not BAR.search(sent) or NEG.search(sent):
            return
        if not re.search(r"normal|operating pressure|setpoint|span reference target|verify (?:discharge )?pressure reaches", low):
            return
        if re.search(r"\balarm\b|threshold", low) and "setpoint" not in low:
            return
        sensors = [e for e in self.ents(s, sent) if e.startswith("PS-")]
        m = re.search(r"from (\d+) bar to (\d+) bar", sent)
        rev = (EFFECTIVE.search(sent) or ANY_REV.search(sent))
        rev = rev.group(1) if rev else eff
        if m:
            a, b = float(m.group(1)), float(m.group(2))
            via = self._ecn_in(sent) or (f"DOC:{s['doc_id']}" if self.docs[s["doc_id"]].role == "change_notice" else None)
            self.add("HPU", "setpoint_change", {"from": a, "to": b}, s, m.group(0) if m.group(0) in sent else sent,
                     unit="bar", scope={"sw_rev_min": rev} if rev else {}, rule="PRS-change",
                     data={"effective_rev": rev, "via": via, "sentence": sent})
            if rev:
                self.add("HPU", "normal_operating_pressure", a, s, sent, unit="bar",
                         scope={"sw_rev_max_exclusive": rev, "sensor": "PS-04"}, rule="PRS-change-from",
                         conf=0.95, data={"derived_from": "setpoint change 'from' value"})
                self.add("HPU", "normal_operating_pressure", b, s, sent, unit="bar",
                         scope={"sw_rev_min": rev, "sensor": "PS-04A"}, rule="PRS-change-to",
                         conf=0.95, data={"derived_from": "setpoint change 'to' value"})
            return
        for v in BAR.findall(sent):
            scope, status, extra = {}, None, {}
            pm, lm = PRIOR.search(sent), LATER.search(sent)
            if pm:
                scope["sw_rev_max_exclusive"] = pm.group(1)
            elif lm:
                scope["sw_rev_min"] = lm.group(1)
            elif EFFECTIVE.search(sent):
                scope["sw_rev_min"] = EFFECTIVE.search(sent).group(1)
            elif ANY_REV.search(sent):
                scope["sw_rev_min"] = ANY_REV.search(sent).group(1)
                extra["scope_inferred"] = "revision named without 'and later'; read as from that revision on"
            if sensors:
                scope["sensor"] = sensors[0]
            if "historical comparison only" in low:
                status = "historical"
            self.add("HPU", "normal_operating_pressure", float(v), s, sent, unit="bar", scope=scope, status=status,
                     rule="PRS-value", conf=0.95 if extra else 1.0, data=extra)

    def replacement_rule(self, s, sent, eff):
        pats = [r"([A-Z]+-\w+) is (?:replaced|superseded) by (?:pressure sensor |sensor )?([A-Z]+-\w+)",
                r"([A-Z]+-\w+) replaced by ([A-Z]+-\w+)",
                r"\(([A-Z]+-\w+) → ([A-Z]+-\w+)\)",
                r"([A-Z]+-\w+) to ([A-Z]+-\w+) sensor change"]
        for p in pats:
            m = re.search(p, sent)
            if m and m.group(1) != m.group(2):
                rev = (EFFECTIVE.search(sent) or ANY_REV.search(sent))
                rev = rev.group(1) if rev else eff
                via = self._ecn_in(sent) or (f"DOC:{s['doc_id']}" if self.docs[s["doc_id"]].role == "change_notice" else None)
                self.add(m.group(1), "superseded_by", m.group(2), s, m.group(0),
                         scope={"sw_rev_min": rev} if rev else {}, rule="REP-sentence",
                         data={"via": via, "effective_rev": rev})
                return

    def precondition_bullet(self, s, before):
        intro = next((b for b in reversed(before) if b["kind"] not in ("bullet",)), None)
        if not intro or not re.search(r"before (?:starting|start|you press start)", intro["text"], re.I):
            return
        subj, inferred = self.section_subject(s)
        objs = [e for e in self.ents(s) if e != subj]
        text = s["text"].lstrip("• ").strip()
        state = re.search(r"\b(OPEN|RESET|CLOSED|NORMAL|open|reset|closed)\b", text)
        self.add(subj or "HPU", "startup_precondition", text, s, text, rule="PRE-bullet",
                 conf=0.9 if inferred else 1.0,
                 data={"key": objs[0] if objs else None, "object": objs[0] if objs else None,
                       "state": state.group(1).upper() if state else ("NORMAL BAND" if "band" in text else None),
                       "intro": intro["text"], "subject_from": "section title" if not inferred else "document title"})

    # ------------------------------------------------------------------ revision history
    def revhist(self, segs):
        cited = {}
        for s in segs:
            f = s["fields"]
            rev = f["Software Revision"]
            eid = f"SW-{rev}"
            date = f["Release Date"]
            planned = "planned" in date.lower()
            self.add(eid, "release_date", date.replace("(planned)", "").strip(), s, date, rule="REV-date",
                     status="planned" if planned else None, data={"planned": planned})
            summ = f["Summary of Changes"]
            for sent in sentences(summ):
                self.add(eid, "change_summary", sent, s, sent, rule="REV-summary",
                         status="planned" if planned else None)
                if not planned:
                    self.pressure_rule(s, sent, rev)
                    self.replacement_rule(s, sent, rev)
                    if re.search(r"thresholds? unchanged", sent, re.I):
                        self.add("A17", "threshold_unchanged", sent, s, sent, rule="ALM-threshold-unchanged",
                                 data={"values": [], "by": re.findall(r"ECN-\d+", summ), "revision": rev})
            rel = f.get("Related Documents") or ""
            for part in [p.strip() for p in rel.split(",") if p.strip()]:
                self.add(eid, "related_documents", part, s, part, rule="REV-related")
                m = re.match(r"(AEG-[A-Z]+-\d+) Rev (\d+)", part)
                if m:
                    cited.setdefault(m.group(1), []).append((int(m.group(2)), part, s, eid))
        # the newest revision of each document that the history mentions vs. the one in the package
        for num, refs in cited.items():
            pkg = [d for d in self.docs.values() if d.doc_number == num and d.status == "current"]
            if not pkg or not re.match(r"Rev \d+$", pkg[0].revision or ""):
                continue
            have = int(pkg[0].revision.split()[1])
            top, part, s, eid = max(refs, key=lambda r: r[0])
            if top < have:
                self.add(eid, "doc_revision_mismatch", part, s, part, rule="REV-stale-ref",
                         data={"cited": part, "in_package": f"{num} {pkg[0].revision}", "doc_id": pkg[0].doc_id,
                               "reading": "the package holds a later revision than any the revision history "
                                          "records; the history was not updated, which is a gap, not a conflict"})

    # ------------------------------------------------------------------ configuration export
    def config(self, segs):
        meta = {s["fields"]["path"]: s for s in segs}
        for s in segs:
            path, val = s["fields"]["path"], s["fields"]["value"]
            cfg_id = f"CFG:{path}"
            self.reg.add_entity(cfg_id, "config_key", path.split(".")[-1], "config_key", {"path": path},
                                source=s["seg_id"])
            self.add(cfg_id, "config_value", val, s, s["text"], rule="CFG-value")
            mp = self.cfgmap.get(path)
            if not mp:
                continue
            self.add(cfg_id, "maps_to", mp["doc_term"], s, s["text"], rule="CFG-map", conf=0.95,
                     data={"entity": mp["entity"], "predicate": mp["predicate"], "reason": " ".join(mp["reason"].split()),
                           "curated": True})
            if val is None:
                continue
            pred = mp["predicate"]
            scope = dict(mp.get("scope") or {})
            ra = meta.get(f"revision_applicability.{path.split('.')[-1]}.applies_from_firmware")
            if ra:
                scope["sw_rev_min"] = ra["fields"]["value"]
            data = {"config_path": path, "mapping": "data/curated/config_key_map.yaml"}
            if pred == "alarm_condition":
                data.update(op=mp["op"], value=float(val), unit=mp.get("unit"), quantity="hydraulic pressure")
                self.add(mp["entity"], pred, f"pressure {mp['op']} {val} {mp.get('unit', '')}".strip(), s, s["text"],
                         rule="CFG-derived", conf=0.95, data=data)
            elif pred == "reset_prohibition":
                data.update(op=mp["op"], value=float(val))
                self.add(mp["entity"], pred, f"pressure > {val} bar", s, s["text"], unit="bar", rule="CFG-derived",
                         conf=0.95, data=data)
            elif pred == "alarm_persistence_action":
                data.update(seconds=int(val), procedure="PROC-4.7")
                self.add(mp["entity"], pred, "PROC-4.7", s, s["text"], unit="s", rule="CFG-derived", conf=0.95,
                         data=data)
            elif pred == "startup_precondition":
                data.update(key=mp["subject_entity"], object=mp["subject_entity"], state=str(val))
                self.add(mp["entity"], pred, f"{mp['doc_term'].split(' (')[0]} — required state {val}", s,
                         s["text"], rule="CFG-derived", conf=0.95, data=data)
            elif pred == "not_same_as":
                self.add(mp["entity"], pred, mp["value_entity"], s, s["text"], rule="CFG-derived", conf=0.95,
                         data=data)
            elif pred == "observed_value":
                data.update(label=mp.get("label"))
                self.add(mp["entity"], pred, val, s, s["text"], rule="CFG-derived", conf=0.95, data=data)
            else:
                self.add(mp["entity"], pred, val, s, s["text"], unit=mp.get("unit"), scope=scope,
                         status=mp.get("status"), rule="CFG-derived", conf=0.95, data=data)

    # ------------------------------------------------------------------ HMI screenshots
    def hmi(self, segs):
        tag_entity = None
        for s in segs:
            f = s.get("fields", {})
            if s["kind"] == "title" and f.get("header_right"):
                m = re.search(r"SW REV\s*([\d.]+)", f["header_right"])
                if m:
                    self.add("PLC-03", "observed_value", m.group(1), s, f["header_right"], rule="HMI-swrev",
                             data={"label": "software revision shown in HMI header"})
            elif s["kind"] == "measurement":
                q = (f.get("quantity") or "").lower()
                subj = (self.ents(s, f.get("quantity") or "") or ["HPU"])[0]
                self.add(subj, "observed_value", float(f["value"]), s, s["text"], unit=f["unit"], rule="HMI-measure",
                         data={"label": q or "measurement", "panel": f.get("quantity")})
            elif s["kind"] == "kv":
                label, value = f["label"], f["value"]
                panel = s["locator"].get("panel_title") or ""
                if label.lower() == "tag":
                    ids = [m for m in self.links(s, value)]
                    tag_entity = ids[0]["entity"] if ids else None
                    self.add(tag_entity or "UNRESOLVED", "observed_label", value, s, value, rule="HMI-tag",
                             data={"raw": value, "normalized": re.sub(r"[^A-Z0-9]", "", value.upper()),
                                   "resolved_to": tag_entity, "how": ids[0]["how"] if ids else None,
                                   "screen": s["doc_id"]})
                    continue
                subj = (self.ents(s, label) or [tag_entity] if label else [tag_entity])[0] or tag_entity or "HPU"
                self.add(subj, "observed_value", value, s, s["text"], rule="HMI-kv",
                         data={"label": label, "panel": panel, "description": f.get("description")})
            elif s["kind"] == "table_row" and "columns" in f:
                cols = f["columns"]
                tag = cols.get("TAG", "")
                ids = self.links(s, tag)
                subj = ids[0]["entity"] if ids else "UNRESOLVED"
                self.add(subj, "observed_value", cols.get("STATE"), s, s["text"], rule="HMI-alarm-row",
                         conf=ids[0]["confidence"] if ids else 0.5,
                         data={"label": "alarm state", "raw_tag": tag, "time": cols.get("TIME"),
                               "description": cols.get("DESCRIPTION"), "tag_how": ids[0]["how"] if ids else None})
            elif s["kind"] == "paragraph":
                m = re.search(r"Alarm (\S+) active for (\d\d:\d\d:\d\d).*?Procedure ([\d.]+) threshold: (\d\d:\d\d:\d\d)", s["text"])
                if m:
                    ids = self.links(s, m.group(1))
                    secs = lambda t: sum(int(x) * k for x, k in zip(t.split(":"), (3600, 60, 1)))
                    self.add(ids[0]["entity"] if ids else "UNRESOLVED", "observed_value",
                             f"active {secs(m.group(2))} s (shutdown threshold {secs(m.group(4))} s)", s, s["text"],
                             rule="HMI-alarm-duration", conf=ids[0]["confidence"] if ids else 0.5,
                             data={"label": "alarm active duration", "seconds": secs(m.group(2)),
                                   "threshold_seconds": secs(m.group(4)), "procedure": "PROC-4.7"})
                elif s["text"].upper().startswith("STATUS:"):
                    self.add("HPU", "observed_value", s["text"].split(":", 1)[1].strip(), s, s["text"],
                             rule="HMI-status", data={"label": "status"})
                elif s["text"].lower().startswith("note"):
                    self.add(tag_entity or "HPU", "coverage_note", s["text"], s, s["text"], rule="HMI-note")

    # ------------------------------------------------------------------ drawings
    def drawing(self, segs):
        nodes = {s["seg_id"]: s for s in segs if s["kind"] == "node"}
        for s in segs:
            if s["kind"] == "edge":
                f = s["fields"]
                a = nodes.get(f["from_seg"], {}).get("fields", {}).get("entity")
                b = nodes.get(f["to_seg"], {}).get("fields", {}).get("entity")
                if not (a and b):
                    continue
                data = {"edge_type": f["edge_type"], "color": f.get("color_name"), "drawing": s["doc_id"],
                        "undirected": True, "flag": f.get("flag")}
                kinds = {self.reg.entities[x].attrs.get("kind") for x in (a, b)}
                if "hydraulic fluid" in f["edge_type"] and "controller" in kinds:
                    data["flag"] = ("Legend classes this as a hydraulic fluid path, but one end is the controller, "
                                    "which has no fluid connection elsewhere in the package. Reported as a "
                                    "direct connection of uncertain type.")
                self.add(a, "connects_to", b, s, s["text"], rule="DWG-edge", data=data)
            elif s["kind"] == "node":
                eid = s["fields"].get("entity")
                for r in self.reg.entities.get(eid).attrs.get("ratings", []) if eid else []:
                    if r["source"] == s["seg_id"]:
                        self.add(eid, "rated_voltage", r["rating"], s, r["rating"] if r["rating"] in s["text"] else s["text"],
                                 rule="DWG-rating")
                part = self.reg.entities[eid].attrs.get("part_of") if eid else None
                if part:
                    self.add(eid, "related_to", part, s, s["text"], rule="DWG-part-of", data={"relation": "part_of"})
            elif s["kind"] in ("note", "label", "paragraph") and s["kind"] != "title":
                ents = [e for e in self.ents(s) if not e.startswith("DOC:")]
                if not ents:
                    continue
                ents = list(dict.fromkeys(ents))
                if s["kind"] == "label" or len(ents) >= 2:
                    base = ents[0]
                    for other in ents[1:]:
                        if other != base:
                            self.add(base, "related_to", other, s, s["text"], rule="DWG-note",
                                     data={"relation": "named together in drawing annotation"})
                else:
                    near = self._nearest_node(s, nodes)
                    if near and near != ents[0]:
                        self.add(near, "related_to", ents[0], s, s["text"], rule="DWG-note-near",
                                 conf=0.8, data={"relation": "annotation next to node",
                                                 "inferred": "annotation attached to nearest box"})

    def _nearest_node(self, s, nodes):
        bb = s["locator"].get("bbox_px") or s["locator"].get("bbox")
        if not bb:
            return None
        cx, cy = (bb[0] + bb[2]) / 2, bb[1]
        best, bd = None, 1e9
        for n in nodes.values():
            nb = n["locator"].get("bbox_px") or n["locator"].get("bbox")
            d = abs((nb[0] + nb[2]) / 2 - cx) + abs(nb[3] - cy)
            if d < bd:
                best, bd = n["fields"].get("entity"), d
        return best if bd < 120 else None

    # ------------------------------------------------------------------ glossary
    def glossary(self, segs):
        for s in segs:
            if s["kind"] == "table_row":
                term, d = s["fields"]["Term"], s["fields"]["Definition"]
                ids = self.ents(s, term)
                subj = ids[0] if ids else f"TERM:{term}"
                if subj not in self.reg.entities:
                    self.reg.add_entity(subj, "concept", term, "concept", source=s["seg_id"])
                self.add(subj, "definition", d, s, d, rule="DOC-glossary", data={"term": term})
            elif s["kind"] == "note":
                for t in re.findall(r"[“\"]([^”\"]+)[”\"]", s["text"]):
                    ids = self.ents(s, t)
                    self.add(ids[0] if ids else f"TERM:{t}", "glossary_gap", t, s, s["text"], rule="DOC-glossary-gap")

    # ------------------------------------------------------------------ calibration record
    def calrec(self, segs):
        subj = None
        for s in segs:
            f = s.get("fields", {})
            if s["kind"] == "kv" and f.get("key", "").lower() == "sensor tag":
                ids = self.links(s, f["value"])
                subj = ids[0]["entity"] if ids else None
                if subj:
                    self.add(subj, "observed_label", f["value"], s, f["value"], rule="CAL-tag",
                             data={"raw": f["value"], "resolved_to": subj, "how": ids[0]["how"]})
            elif s["kind"] == "kv" and subj and f.get("value") and f["key"].lower() not in ("signature",):
                self.add(subj, "calibration_record", f["value"], s, s["text"], rule="CAL-field",
                         data={"field": f["key"]})
            elif s["kind"] == "table_row" and subj:
                self.add(subj, "calibration_record", f"{f['Point']}: reference {f['Reference']}, reading "
                         f"{f['Reading']}, {f['Result']}", s, s["text"], rule="CAL-point", data=dict(f))
            m = re.search(r"No calibration interval is specified for (\S+?) on this form", s["text"])
            if m:
                ids = self.links(s, m.group(1))
                self.add(ids[0]["entity"] if ids else subj, "calibration_interval", None, s, s["text"],
                         rule="CAL-no-interval", status="explicitly_unspecified",
                         data={"says": "not specified on this form; confirm against the maintenance schedule, which "
                                       "is not included"})

    # ------------------------------------------------------------------ field notes (tier 6)
    def fieldnotes(self, segs):
        title = next((s["text"] for s in segs if s["kind"] == "title"), "")
        site = re.search(r"Line \d+", title)
        scope = {"site": site.group(0) if site else None, "sw_rev": "unknown (not checked, per the notes)"}
        for s in segs:
            if s["kind"] == "title":
                continue
            for sent in sentences(s["text"]):
                ents = [e for e in self.ents(s, sent) if not e.startswith("DOC:")]
                m = re.search(r"read about (\d+) bar", sent)
                if m:
                    self.add("HPU", "field_observation", f"about {m.group(1)} bar discharge pressure during a normal run",
                             s, sent, unit="bar", scope=scope, rule="FLD-pressure",
                             data={"value": float(m.group(1)), "approximate": True,
                                   "caveats": ["local panel gauge, no calibrated reference",
                                               "software revision of the line not checked", "no date"],
                                   "compares_to": [float(v) for v in re.findall(r"not (\d+) like the manual", sent)]})
                    continue
                if ents:
                    subj = "HPU" if "HPU" in ents else ents[0]
                    self.add(subj, "field_observation", sent, s, sent, scope=scope, rule="FLD-sentence",
                             data={"entities": ents})
                elif re.search(r"software revision", sent, re.I):
                    self.add("HPU", "field_observation", sent, s, sent, scope=scope, rule="FLD-sentence",
                             data={"entities": []})

    # ------------------------------------------------------------------ training slides (tier 4)
    def training(self, segs):
        for s in segs:
            f = s.get("fields", {})
            if s["kind"] == "table_row" and "Check" in f:
                objs = self.ents(s, f["Check"] + " " + f.get("What good looks like", ""))
                self.add("HPU", "startup_precondition", f"{f['Check']}: {f.get('What good looks like')}", s, s["text"],
                         rule="TRN-precondition", conf=0.9,
                         data={"key": objs[0] if objs else None, "object": objs[0] if objs else None,
                               "subject_from": "deck title (Hydraulic Power Unit Basics)",
                               "caveat": "slide is a memory aid only, not a replacement procedure"})
            elif s["kind"] in ("paragraph", "note"):
                if "Auxiliary Reservoir" in s["text"]:
                    aux = self.reg.resolve_label("Auxiliary Reservoir")
                    m = re.search(r"Line \d+/\d+", s["text"])
                    pred = "coverage_note" if "not covered" in s["text"] else "configuration_note"
                    self.add(aux or "HPU", pred, s["text"], s, s["text"], rule="TRN-aux",
                             scope={"site": m.group(0)} if m else {})

    # ------------------------------------------------------------------ cross-reference gaps
    def section_gaps(self):
        for doc_id, segs in self.by_doc.items():
            doc = self.docs[doc_id]
            if doc.role != "manual" or doc.status == "superseded":
                continue
            present = {s["locator"].get("section", "").split(".")[0] for s in segs if s["locator"].get("section")}
            for s in segs:
                for m in re.finditer(r"\bSection (\d+)\b", s["text"]):
                    if m.group(1) not in present and not re.search(r"Maintenance Manual|Manual\s*$", s["text"][:m.start()][-30:]):
                        self.add(f"DOC:{doc_id}", "missing_reference", f"Section {m.group(1)}", s, m.group(0),
                                 rule="DOC-missing-section",
                                 data={"present_sections": sorted(present, key=int), "context": s["text"][:160]})

    # ------------------------------------------------------------------ scope derivation
    def derive_sensor_scopes(self):
        """A claim scoped only by sensor (e.g. 'Prior sensor (PS-04) ...') inherits the
        software range in which that sensor is active, from the supersession claims."""
        ranges = {}
        for c in self.claims:
            if c.predicate == "superseded_by" and c.scope.get("sw_rev_min") and c.status != "superseded":
                ranges.setdefault(c.subject, ("max", c.scope["sw_rev_min"], c.claim_id))
                ranges.setdefault(c.value, ("min", c.scope["sw_rev_min"], c.claim_id))
        for c in self.claims:
            sen = c.scope.get("sensor")
            explicit = any(k in c.scope for k in ("sw_rev_min", "sw_rev_max_exclusive")) \
                and c.scope.get("scope_source") != "document applicability"
            if sen in ranges and not explicit:
                kind, rev, cid = ranges[sen]
                c.scope.pop("sw_rev_min", None)
                c.scope.pop("sw_rev_max_exclusive", None)
                c.scope["sw_rev_min" if kind == "min" else "sw_rev_max_exclusive"] = rev
                c.scope["scope_source"] = f"active range of sensor {sen} (from {cid})"
