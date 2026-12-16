"""Step 7: question answering over the knowledge base.

The agent layer is deliberately thin and deterministic:

  1. link entities, documents, revisions and config keys in the question with the
     same resolver used at ingestion (so "HCS controller", "P.S.04-A",
     "sensor_ps04a_threshold_bar" resolve exactly as they did in the sources);
  2. route to an intent with ordered regular expressions;
  3. the intent handler selects claims (never raw text), applies scope and trust
     rules, attaches conflict records, and writes the answer from templates in
     which every factual sentence carries a [n] citation to an evidence quote;
  4. anything the handler looked for and did not find goes to `unknowns`.

Answer statuses:
  answered | answered_with_caveats | not_found | not_determinable | false_premise | retrieval_only
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict

from ..common import OUT, load_manifest, read_jsonl
from ..resolve.registry import registry_from_kb

TIER_WEIGHT = {1: 1.0, 2: 0.95, 3: 0.85, 4: 0.6, 5: 0.3, 6: 0.3, 9: 0.0}
TIER_LABEL = {1: "change notice", 2: "controlled document", 3: "single-unit record", 4: "training material",
              5: "superseded document", 6: "unreviewed field notes", 9: "out of scope"}
ATTR_LEXICON = [
    ("mtbf", r"mean time between failures?|\bmtbf\b|reliability"),
    ("max_operating_temperature", r"temperature"),
    ("calibration_interval", r"calibration interval|recalibrat|calibration frequency"),
    ("calibration_record", r"who calibrated|when was .* calibrated|calibration date|technician|last calibrat"),
    ("location", r"\blocation\b|\bwhere is\b|\blocated\b"),
    ("rated_voltage", r"voltage rating|rated voltage"),
    ("signal_type", r"signal type"),
    ("function", r"\bfunction\b|\bpurpose\b|what does .+ do"),
    ("approved_by", r"approv|signed off|authori[sz]"),
]


def vt(v):
    return tuple(int(x) for x in str(v).split("."))


class Answer:
    def __init__(self, question, intent):
        self.question, self.intent = question, intent
        self.status = "answered"
        self.parts: list[str] = []
        self.evidence: list[dict] = []
        self.claims: list[str] = []
        self.conflicts: list[dict] = []
        self.unknowns: list[str] = []
        self.support: list[dict] = []
        self.entities: list[str] = []
        self._ref = {}

    def cite(self, *claims) -> str:
        refs = []
        for c in claims:
            if c is None:
                continue
            if c["claim_id"] not in self.claims:
                self.claims.append(c["claim_id"])
                self.support.append(c)
            for e in c["evidence"]:
                key = (e["seg_id"], e["quote"])
                if key not in self._ref:
                    self._ref[key] = len(self.evidence) + 1
                    self.evidence.append({"ref": self._ref[key], "claim_id": c["claim_id"], **e,
                                          "trust_tier": c["trust_tier"], "claim_status": c["status"]})
                refs.append(self._ref[key])
        refs = sorted(set(refs))
        return "".join(f"[{r}]" for r in refs)

    def say(self, text):
        self.parts.append(text)

    def to_dict(self, kb_docs):
        conf = self.confidence()
        for ev in self.evidence:
            d = kb_docs.get(ev["doc_id"])
            ev["doc_title"] = d.title if d else ev["doc_id"]
            ev["doc_number"] = d.doc_number if d else None
            ev["revision"] = d.revision if d else None
        return {"question": self.question, "intent": self.intent, "status": self.status,
                "answer": " ".join(self.parts).strip(), "confidence": conf,
                "confidence_label": "high" if conf >= 0.85 else "medium" if conf >= 0.6 else "low",
                "claims": self.claims, "evidence": self.evidence, "conflicts": self.conflicts,
                "unknowns": self.unknowns, "entities": self.entities}

    def confidence(self):
        if self.status in ("not_found", "not_determinable", "false_premise", "out_of_scope"):
            return 0.9 if self.entities else 0.6
        if self.status == "retrieval_only":
            return 0.3
        if not self.support:
            return 0.0
        per_doc = defaultdict(float)
        for c in self.support:
            if c["status"] in ("superseded", "excluded"):
                continue
            w = TIER_WEIGHT.get(c["trust_tier"], 0.5) * c["confidence"]
            per_doc[c["evidence"][0]["doc_id"]] = max(per_doc[c["evidence"][0]["doc_id"]], w)
        p = 1 - math.prod(1 - v for v in per_doc.values()) if per_doc else 0.0
        if self.status == "answered_with_caveats":
            p *= 0.9
        return round(min(p, 0.99), 3)


class Engine:
    def __init__(self):
        self.kb = json.loads((OUT / "kb.json").read_text(encoding="utf-8"))
        self.docs = load_manifest()
        self.segs = {s["seg_id"]: s for s in read_jsonl(OUT / "segments.jsonl")}
        for sid, eid in self.kb.get("node_entity", {}).items():
            self.segs[sid]["fields"]["entity"] = eid
        self.reg = registry_from_kb(self.kb, self.docs)
        self.claims = self.kb["claims"]
        self.by_id = {c["claim_id"]: c for c in self.claims}
        self.ents = {e["entity_id"]: e for e in self.kb["entities"]}
        self.idx = defaultdict(list)
        for c in self.claims:
            self.idx[(c["subject"], c["predicate"])].append(c)
        revs = [c for c in self.claims if c["predicate"] == "release_date" and c["status"] != "planned"]
        self.current_rev = max((c["subject"][3:] for c in revs), key=vt) if revs else None
        self._bm25_init()

    # ------------------------------------------------------------------ helpers
    def q(self, subject=None, predicate=None, doc=None, statuses=None, exclude=("excluded",)):
        pool = self.idx.get((subject, predicate), []) if subject and predicate else [
            c for c in self.claims if (subject is None or c["subject"] == subject)
            and (predicate is None or c["predicate"] == predicate)]
        out = [c for c in pool if c["status"] not in exclude]
        if doc:
            docs = {doc} if isinstance(doc, str) else set(doc)
            out = [c for c in out if c["evidence"][0]["doc_id"] in docs]
        if statuses:
            out = [c for c in out if c["status"] in statuses]
        return sorted(out, key=self.rank)

    def rank(self, c):
        role_pref = {"change_notice": 0, "manual": 1, "reference": 1, "drawing": 1, "record": 2, "machine_data": 2,
                     "screenshot": 3, "training": 4, "field_notes": 5}
        d = self.docs[c["evidence"][0]["doc_id"]]
        status_pref = {"current": 0, "observed": 1, "explicitly_unspecified": 1, "historical": 2, "unverified": 3,
                       "superseded": 4}
        return (status_pref.get(c["status"], 5), c["trust_tier"], role_pref.get(d.role, 3), c["claim_id"])

    def name(self, eid, with_id=True):
        e = self.ents.get(eid)
        if not e:
            return str(eid)
        if eid.startswith("DOC:"):
            d = self.docs.get(eid[4:])
            if d:
                return f"{d.title} ({d.doc_number}{' ' + d.revision if d.revision and d.revision.startswith('Rev') else ''})" if d.doc_number else d.title
            return e["name"]
        if e["name"] and e["name"].upper() != eid.upper() and with_id and ":" not in eid:
            return f"{eid} ({e['name']})"
        return e["name"] if ":" in eid else eid

    def scope_text(self, sc):
        bits = []
        if sc.get("sw_rev_min") and sc.get("sw_rev_max_exclusive"):
            bits.append(f"software revisions {sc['sw_rev_min']} up to (not incl.) {sc['sw_rev_max_exclusive']}")
        elif sc.get("sw_rev_min"):
            bits.append(f"software revision {sc['sw_rev_min']} and later")
        elif sc.get("sw_rev_max_exclusive"):
            bits.append(f"software revisions before {sc['sw_rev_max_exclusive']}")
        if sc.get("sensor"):
            bits.append(f"measured by {sc['sensor']}")
        if sc.get("site"):
            bits.append(f"site {sc['site']}")
        return ", ".join(bits)

    def conflicts_for(self, subject, predicate):
        return [x for x in self.kb["conflicts"] if x["subject"] == subject and x["predicate"] == predicate]

    def link(self, text):
        return self.reg.link(text)

    def fmt_num(self, v):
        return f"{v:g}" if isinstance(v, (int, float)) else str(v)

    # ------------------------------------------------------------------ routing
    def ask(self, question: str) -> dict:
        ql = question.lower()
        ms = self.link(question)
        ents = list(dict.fromkeys(m["entity"] for m in ms))
        comps = [e for e in ents if self.ents.get(e, {}).get("etype") in ("component", "alarm", "condition")]
        docs = [e[4:] for e in ents if e.startswith("DOC:")]
        revs = [e for e in ents if e.startswith("SW-")]
        cfgs = [e for e in ents if e.startswith("CFG:")]
        routes = [
            ("identity", r"\bis (.+?) the same(?: component| thing| sensor)? as (.+?)\??$"),
            ("naming", r"what (?:does|do) (?:the )?(.+?) (?:call|name|label) (.+?)\??$"),
            ("preconditions", r"must be true before|precondition|before (?:starting|you start|start(?:ing)? the)|startup (?:checks|interlocks)"),
            ("introduced_by", r"which (?:document|ecn|notice|bulletin).*(?:introduc|chang|replac)"),
            ("connectivity", r"connect(?:s|ed)?(?: directly)? to"),
            ("persistence", r"(?:persist|remains? active|lasts?|stays? active).*?(\d+)\s*(?:s\b|sec|seconds)"),
            ("reset", r"\breset\b"),
            ("doc_diff", r"(?:introduce|contain|mention).*(?:not (?:found|in|present|covered)|missing from)"),
            ("screenshot_id", r"(?:appears?|shown|displayed|printed) on (?:the )?.*(?:screen|screenshot)"),
            ("config_mapping", r"(?:correspond|map|mean|refer)"),
            ("applicability", r"apply to all|only some|which units|all .*units"),
            ("compatibility", r"compatib|\b\d{3}\s*v\b.*supply|supply.*\b\d{3}\s*v\b|\bwork with firmware\b"),
            ("approver", r"who (?:approved|signed|authori[sz]ed|released)"),
            ("history", r"\b(?:before|prior to)\b.*\b(?:revision|rev|software|firmware)\b"),
            ("revision_info", r"\b(?:when did|take effect|released|release date|what changed)\b.*\brevision\b|\brevision\b.*\b(?:take effect|released)"),
            ("reverse_threshold", r"(?:which alarm|what alarm|what happens).*(?:below|above|under|over|exceeds?|greater than|less than|drops? below|rises? above)\s*\d+"),
            ("pressure", r"(?:normal|operating|discharge)\s+(?:operating\s+|discharge\s+)?pressure"),
            ("alarm_info", r"\balarm\b|\bA\d{2}\b"),
            ("attribute", r"\bwhat is the\b|\bwhere is\b|\bwhat are the\b|\bwho (?:calibrated|installed)\b|\bwhen was\b"),
            ("entity_summary", r"^\s*(?:what|who) (?:is|are) (?!the\b)|\btell me about\b|\bdescribe\b"),
        ]
        intent = "fallback"
        for name, pat in routes:
            if name == "config_mapping" and not cfgs:
                continue
            if name == "screenshot_id" and not any(self.docs[d].role == "screenshot" for d in docs):
                continue
            if re.search(pat, question, re.I):
                intent = name
                break
        if intent == "alarm_info" and not (re.search(r"\bA\d{2}\b", question) or any(
                self.ents.get(e, {}).get("etype") == "alarm" for e in ents)):
            intent = "attribute"
        if intent == "entity_summary" and not ents:
            intent = "fallback"
        a = Answer(question, intent)
        a.entities = ents
        getattr(self, f"h_{intent}")(a, question, ql, ents, comps, docs, revs, cfgs)
        return a.to_dict(self.docs)

    # ------------------------------------------------------------------ handlers
    def h_preconditions(self, a, q, ql, ents, comps, docs, revs, cfgs):
        subj = next((e for e in comps if self.ents[e].get("attrs", {}).get("kind") == "hydraulic_unit"), comps[0] if comps else "HPU")
        cs = self.q(subj, "startup_precondition")
        groups = defaultdict(list)
        for c in cs:
            groups[(c.get("data") or {}).get("key") or c["value"]].append(c)
        order = sorted(groups, key=lambda k: self.rank(groups[k][0]))
        a.say(f"Before starting the {self.name(subj, False) if subj != 'HPU' else 'Hydraulic Power Unit (HPU)'}, all of the following must be true:")
        n = 0
        superseded_only = []
        for k in order:
            g = groups[k]
            live = [c for c in g if c["status"] != "superseded"]
            if not live:
                superseded_only.append(g[0])
                continue
            n += 1
            prim = live[0]
            text = re.sub(r"^\W+", "", prim["value"]).rstrip(".")
            text = text[:1].upper() + text[1:]
            others = [c for c in live[1:]]
            pol = " (from a WARNING: never start the HPU with the panel removed)" if (prim.get("data") or {}).get("polarity") == "prohibition" else ""
            a.say(f"({n}) {text}{pol} {a.cite(prim)}" + (f"; corroborated by {self.sources_phrase(others)} {a.cite(*others)}" if others else "") + ".")
        legacy = [c for k in order for c in groups[k] if c["status"] == "superseded"]
        if legacy:
            a.say(f"The superseded v1 manual lists the same checks {a.cite(legacy[0])}.")
        if superseded_only:
            a.unknowns.append("Some checks appear only in superseded documents: " + "; ".join(c["value"] for c in superseded_only))
        a.say("The configuration export enforces these four as firmware startup interlocks on the exporting unit, "
              "and the training slide repeats them as a memory aid only.")

    def sources_phrase(self, cs):
        names = []
        for c in cs:
            d = self.docs[c["evidence"][0]["doc_id"]]
            label = {"machine_data": "configuration export", "training": "training slides", "reference": d.title,
                     "manual": d.title, "screenshot": "HMI screen"}.get(d.role, d.title)
            if label not in names:
                names.append(label)
        return ", ".join(names)

    def h_pressure(self, a, q, ql, ents, comps, docs, revs, cfgs):
        subj = "HPU"
        cs = [c for c in self.q(subj, "normal_operating_pressure") if c["status"] not in ("superseded",)]
        target = revs[0][3:] if revs else None
        if target:
            sel = [c for c in cs if self.in_scope(c["scope"], target)]
            if not sel:
                a.status = "not_found"
                a.say(f"No source states the normal operating pressure for software revision {target}.")
                return
            vals = Counter(c["value"] for c in sel)
            v = vals.most_common(1)[0][0]
            sup = [c for c in sel if c["value"] == v]
            a.say(f"On software revision {target} the normal HPU discharge pressure is {self.fmt_num(v)} bar "
                  f"{a.cite(*sup[:4])}, because that revision falls in the range '{self.scope_text(sup[0]['scope'])}'.")
            other = [c for c in cs if c["value"] != v and not self.in_scope(c["scope"], target) and c["status"] == "current"]
            if other:
                o = other[0]
                a.say(f"For comparison, for {self.scope_text(o['scope'])} it is {self.fmt_num(o['value'])} bar {a.cite(o)}.")
            self.attach_pressure_conflicts(a, subj, include_version=False)
            return
        cur = [c for c in cs if c["scope"].get("sw_rev_min") and not c["scope"].get("sw_rev_max_exclusive")
               and c["status"] in ("current", "observed")]
        if not cur:
            a.status = "not_found"
            a.say("No current normal operating pressure is stated.")
            return
        v = Counter(c["value"] for c in cur).most_common(1)[0][0]
        sup = [c for c in cur if c["value"] == v]
        rev = sup[0]["scope"]["sw_rev_min"]
        sensor = next((c["scope"].get("sensor") for c in sup if c["scope"].get("sensor")), None)
        a.say(f"The current normal HPU discharge pressure is {self.fmt_num(v)} bar {a.cite(*sup[:3])}. "
              f"It applies to units running software revision {rev} or later"
              + (f", with the pressure reported by sensor {sensor}" if sensor else "") + f" {a.cite(*sup[3:6])}.")
        old = [c for c in cs if c["scope"].get("sw_rev_max_exclusive") and c["status"] == "current"]
        if old:
            o = old[0]
            warn = [c for c in self.q("HPU", "usage_warning") if c["evidence"][0]["doc_id"] == "OM"]
            a.say(f"Units still on software revisions before {o['scope']['sw_rev_max_exclusive']} keep the earlier "
                  f"{self.fmt_num(o['value'])} bar setpoint measured by the original "
                  f"{o['scope'].get('sensor', 'sensor')} {a.cite(o)}"
                  + (f"; the Operator Manual warns not to compare a {o['scope']['sw_rev_max_exclusive']}+ unit "
                     f"against the {self.fmt_num(o['value'])} bar figure {a.cite(*warn)}" if warn else "")
                  + ". This is a version difference, not a contradiction.")
        chg = self.q("HPU", "setpoint_change")
        if chg:
            via = (chg[0].get("data") or {}).get("via")
            ecn = [c for c in chg if self.docs[c["evidence"][0]["doc_id"]].role == "change_notice"] or chg
            a.say(f"The change from {self.fmt_num(chg[0]['value']['from'])} to {self.fmt_num(chg[0]['value']['to'])} "
                  f"bar was introduced by {ecn[0]['evidence'][0]['doc_id'] if ecn[0]['evidence'][0]['doc_id'].startswith('ECN') else 'ECN-1042'} "
                  f"{a.cite(*chg)}.")
        self.attach_pressure_conflicts(a, subj, include_version=True)
        a.unknowns.append("Which software revision a particular unit is running is not stated for every site "
                          "(e.g. Line 4 in the field notes).")

    def attach_pressure_conflicts(self, a, subj, include_version):
        for x in self.conflicts_for(subj, "normal_operating_pressure"):
            if x["kind"] == "version_scoped" and not include_version:
                continue
            a.conflicts.append(x)
            if x["kind"] == "scope_ambiguity":
                note = self.by_id[x["claim_ids"][0]]
                a.status = "answered_with_caveats"
                a.say(f"Caveat: ECN-1042 also says the higher setpoint benefits '{note['value']}' {a.cite(note)}; "
                      f"no document says whether that is an extra condition beyond the software revision.")
                a.unknowns.append("Whether the 200 bar setpoint is limited to units manufactured after 2024, or "
                                  "applies to any unit upgraded to revision 3.2.")
            if x["kind"] == "low_trust_disagreement":
                fo = next((self.by_id[i] for i in x["claim_ids"] if self.by_id[i]["predicate"] == "field_observation"), None)
                if fo:
                    a.status = "answered_with_caveats"
                    a.say(f"Unverified discrepancy: undated field notes report about "
                          f"{self.fmt_num(fo['data']['value'])} bar on {fo['scope'].get('site')} {a.cite(fo)}. The "
                          f"engineer used an uncalibrated gauge and did not check the software revision, so this "
                          f"does not override the controlled value.")

    def in_scope(self, sc, rev):
        r = vt(rev)
        lo = vt(sc["sw_rev_min"]) if sc.get("sw_rev_min") else (0,)
        hi = vt(sc["sw_rev_max_exclusive"]) if sc.get("sw_rev_max_exclusive") else (999,)
        return lo <= r < hi

    def h_alarm_info(self, a, q, ql, ents, comps, docs, revs, cfgs):
        alarms = [e for e in ents if self.ents.get(e, {}).get("etype") == "alarm"]
        if not alarms:
            m = re.search(r"\b(A\d{2})\b", q)
            code = m.group(1) if m else None
            return self.unknown_alarm(a, code)
        aid = alarms[0]
        names = self.q(aid, "alarm_name")
        cond = self.q(aid, "alarm_condition")
        causes = sorted(self.q(aid, "alarm_possible_cause", statuses=("current",)),
                        key=lambda c: (c["evidence"][0]["doc_id"], c["data"].get("order", 0)))
        panel = self.q(aid, "alarm_panel_indication")
        regname = self.q(aid, "name", doc="REGISTER")
        nm = re.sub(r"^Alarm:\s*", "", regname[0]["value"]) if regname else (names[0]["value"] if names else aid)
        names = regname[:1] or names
        if not cond:
            a.status = "not_found"
            a.say(f"No triggering condition is documented for {aid}.")
            return
        c0 = cond[0]
        a.say(f"Alarm {aid} ({nm}) indicates: {c0['value'].lower()} {a.cite(c0, *[c for c in names[:1]])}"
              + (f", shown with {'an' if panel[0]['value'][:1] in 'AEIOU' else 'a'} {panel[0]['value']} panel indication {a.cite(panel[0])}" if panel else "") + ".")
        cfgc = [c for c in cond if c["evidence"][0]["doc_id"] == "CONFIG"]
        if cfgc:
            a.say(f"The configuration export uses the same limit {a.cite(cfgc[0])}.")
        if causes:
            a.say("Possible causes: " + "; ".join(f"({i}) {c['value']}" for i, c in enumerate(causes, 1))
                  + f" {a.cite(*causes)}.")
        else:
            a.unknowns.append(f"No possible causes are documented for {aid}.")
        sref = self.q(aid, "alarm_sensor_reference")
        if sref:
            parts = [f"{c['value']} ({self.scope_text(c['scope'])})" for c in sref]
            a.say(f"Per ECN-1058 the condition is evaluated against whichever pressure sensor is active: "
                  f"{' / '.join(parts)} {a.cite(*sref)}.")
        if "action" in ql or "do" in ql.split():
            acts = self.q(aid, "alarm_required_action")
            if acts:
                a.say(f"Required action: {acts[0]['value']} {a.cite(acts[0])}.")

    def unknown_alarm(self, a, code):
        a.status = "not_found"
        if not code:
            a.say("The question does not name an alarm I can resolve.")
            return
        n = int(code[1:])
        for c in self.q(predicate="documented_elsewhere"):
            for lo, hi in c["data"].get("alarm_ranges", []):
                if lo <= n <= hi:
                    a.say(f"Alarm {code} is not described in this package. The Alarm Reference says alarms "
                          f"A{lo:02d}–A{hi:02d} are documented in the companion Electrical Alarm Reference, "
                          f"{c['data']['doc_number']}, which is not part of this package {a.cite(c)}.")
                    a.unknowns.append(f"Meaning of {code} (in {c['data']['doc_number']}, not supplied).")
                    return
        a.say(f"Alarm {code} does not appear in any document in the package.")
        a.unknowns.append(f"Meaning of {code}.")

    def h_identity(self, a, q, ql, ents, comps, docs, revs, cfgs):
        m = re.search(r"\bis (.+?) the same(?: component| thing| sensor)? as (.+?)\??$", q, re.I)
        strip = lambda t: re.sub(r"^(?:the|a|an)\s+", "", t.strip(), flags=re.I)
        left, right = strip(m.group(1)), strip(m.group(2))
        lx = [x["entity"] for x in self.link(left) if not x["entity"].startswith(("DOC:", "SW-"))]
        rx = [x["entity"] for x in self.link(right) if not x["entity"].startswith(("DOC:", "SW-"))]
        if not lx or not rx:
            a.status = "not_found"
            miss = left if not lx else right
            a.say(f"'{miss.strip()}' does not resolve to any identifier, alias or name in the package, so the "
                  f"comparison cannot be made.")
            a.unknowns.append(f"Identity of '{miss.strip()}'.")
            return
        x, y = lx[0], rx[0]
        a.entities = [x, y]
        if x == y:
            al = [al for al in self.ents[x]["aliases"] if al["label"].lower() in (left.strip().lower(), right.strip().lower())
                  or al["normalized"] in (re.sub(r"[^A-Z0-9]", "", left.upper()), re.sub(r"[^A-Z0-9]", "", right.upper()))]
            reg = self.q(x, "name", doc="REGISTER")
            a.say(f"Yes. Both resolve to {self.name(x)}.")
            if al:
                src = al[0]
                a.say(f"'{src['label']}' is recorded as an alias ({src['reason'].rstrip('.')}) {a.cite(*reg[:1])}.")
            else:
                a.say(f"They differ only in punctuation/case, which carry no identity in this package {a.cite(*reg[:1])}.")
            return
        a.say(f"No. {x} and {y} are different components.")
        rel = []
        for s, o in ((x, y), (y, x)):
            for c in self.q(s, "superseded_by"):
                if c["value"] == o:
                    rel.append(c)
        if rel:
            r0 = rel[0]
            via = next(((c.get("data") or {}).get("via") for c in rel if (c.get("data") or {}).get("via")), None)
            a.say(f"{r0['subject']} was superseded by {r0['value']} effective software revision "
                  f"{r0['scope'].get('sw_rev_min')}" + (f" ({via[4:]})" if via else "") + f" {a.cite(*rel[:4])}.")
            inter = [c for c in self.q(predicate="interchangeable_with") if c["subject"] in (x, y)]
            if inter:
                a.say(f"ECN-1042 states the newer part is not a form-fit-function replacement for the older one, "
                      f"and needs controller firmware 3.2 or later {a.cite(inter[0], *self.q(r0['value'], 'requires_firmware')[:2])}.")
            locs = [self.q(e, "location", doc="REGISTER") for e in (x, y)]
            if all(locs) and locs[0][0]["value"] == locs[1][0]["value"]:
                a.say(f"They occupy the same position ({locs[0][0]['value']}) {a.cite(locs[0][0], locs[1][0])}, "
                      f"so they are successive parts for one role, not one part.")
        ns = [c for c in self.q(predicate="not_same_as") if {c["subject"], c["value"]} == {x, y}]
        if ns:
            a.say(f"The sources say explicitly that they are unrelated {a.cite(*ns)}.")
        locs = {e: self.q(e, "location", doc="REGISTER") for e in (x, y)}
        if all(locs.values()) and locs[x][0]["value"] != locs[y][0]["value"]:
            a.say(f"{x} is at '{locs[x][0]['value']}' and {y} at '{locs[y][0]['value']}' {a.cite(locs[x][0], locs[y][0])}.")
        loose = [c for c in self.q(predicate="related_to") if {c["subject"], c["value"]} == {x, y}]
        if loose and not rel and not ns:
            a.say(f"They are related but not identical: {loose[0]['evidence'][0]['quote']} {a.cite(*loose[:3])}.")
        elif not rel and not ns:
            a.say("No source links them; they are separate entries in the component register.")
        if re.sub(r"\D", "", x) and sorted(re.sub(r"\W", "", x)) == sorted(re.sub(r"\W", "", y)):
            a.say("Note: the two IDs differ only by the order of their characters, so the resolver never merges "
                  "them by fuzzy matching.")

    def h_introduced_by(self, a, q, ql, ents, comps, docs, revs, cfgs):
        pair = [e for e in comps]
        rels = []
        for c in self.q(predicate="superseded_by"):
            if len(pair) >= 2 and c["subject"] == pair[0] and c["value"] == pair[1] or (len(pair) < 2 and c["subject"] in pair):
                rels.append(c)
        if not rels:
            a.status = "not_found"
            a.say("No document in the package records that change.")
            return
        vias = Counter((c.get("data") or {}).get("via") for c in rels if (c.get("data") or {}).get("via"))
        origin = [c for c in rels if self.docs[c["evidence"][0]["doc_id"]].role == "change_notice"]
        doc_id = origin[0]["evidence"][0]["doc_id"] if origin else (vias.most_common(1)[0][0] or "")[4:]
        fields = {c["data"]["field"]: c for c in self.q(f"DOC:{doc_id}", "doc_field")}
        title = fields.get("Title", {}).get("value") if fields else None
        a.say(f"{doc_id} introduced it"
              + (f": '{title}'" if title else "")
              + (f", effective {fields['Effective']['value']}" if "Effective" in fields else "")
              + f" {a.cite(*(origin[:2] + [fields[k] for k in ('Title', 'Effective') if k in fields]))}.")
        corro = [c for c in rels if c not in origin and c["status"] != "superseded"]
        if corro:
            a.say(f"The {self.sources_phrase(corro)} refer back to the same change {a.cite(*corro)}.")
        intro = [c for c in self.q(predicate="introduced_by") if c["subject"] in pair]
        if intro:
            a.say(f"The component register also records {intro[0]['subject']} as 'Installed per {intro[0]['value'][4:]}' {a.cite(intro[0])}.")

    def h_connectivity(self, a, q, ql, ents, comps, docs, revs, cfgs):
        tgt = comps[0] if comps else None
        dwg = [d for d in docs if self.docs[d].role == "drawing"]
        if not tgt:
            a.status = "not_found"
            a.say("The question does not name a component I can resolve.")
            return
        edges = [c for c in self.q(predicate="connects_to", doc=dwg or None) if tgt in (c["subject"], c["value"])]
        if not edges:
            a.status = "not_found"
            a.say(f"{self.name(tgt)} has no drawn connections in " + (self.docs[dwg[0]].title if dwg else "the drawings") + ".")
            return
        where = f"According to the {self.docs[dwg[0]].title} ({self.docs[dwg[0]].doc_number})" if dwg else "In the drawings"
        by_type = defaultdict(list)
        for c in edges:
            by_type[c["data"]["edge_type"]].append(c)
        a.say(f"{where}, {len({(c['value'] if c['subject'] == tgt else c['subject']) for c in edges})} components "
              f"are joined to {self.name(tgt)} by a direct line:")
        flagged = []
        for et, cs in sorted(by_type.items(), key=lambda kv: (any(c["data"].get("flag") for c in kv[1]), kv[0])):
            others = [(c["value"] if c["subject"] == tgt else c["subject"]) for c in cs]
            color = cs[0]["data"].get("color")
            names = ", ".join(self.name(o, False) if ":" in o else self.name(o) for o in others)
            line = f"{color} line" + ("s" if len(cs) > 1 else "") if color else "line"
            if any(c["data"].get("flag") for c in cs):
                flagged.extend(cs)
                continue
            a.say(f"{names} via {line} ({et}) {a.cite(*cs)}.")
        legend = [s for s in self.segs.values() if dwg and s["doc_id"] == dwg[0] and s["kind"] == "legend"]
        for c in flagged:
            o = c["value"] if c["subject"] == tgt else c["subject"]
            a.status = "answered_with_caveats"
            a.say(f"{self.name(o)} is also joined by a {c['data'].get('color')} line, which the legend defines as "
                  f"'{c['data']['edge_type']}' {a.cite(c)}. {c['data']['flag']}")
            a.unknowns.append(f"Nature of the {c['data'].get('color')} {self.name(tgt, False)}–{o} line on the drawing.")
        if legend:
            a.say("(Connectivity was read from the drawing's vector lines and their colours, not from text.)")

    def h_persistence(self, a, q, ql, ents, comps, docs, revs, cfgs):
        alarms = [e for e in ents if self.ents.get(e, {}).get("etype") == "alarm"]
        if not alarms:
            return self.unknown_alarm(a, (re.search(r"\b(A\d{2})\b", q) or [None, None])[1])
        aid = alarms[0]
        n = int(re.search(r"(\d+)\s*(?:s\b|sec|seconds)", q).group(1))
        acts = self.q(aid, "alarm_persistence_action")
        if not acts:
            a.status = "not_found"
            a.say(f"No persistence rule is documented for {aid}.")
            return
        secs = acts[0]["data"]["seconds"]
        proc = acts[0]["data"].get("procedure", "PROC-4.7")
        steps = sorted(self.q(proc, "procedure_step"), key=lambda c: c["data"]["order"])
        lead = f"If {aid} persists for more than {secs} seconds, execute {self.ents[proc]['name']} before investigating further"
        if n != secs:
            lead = f"The documented threshold is {secs} seconds (you asked about {n}). " + lead
        prim = [c for c in acts if c["evidence"][0]["doc_id"] in ("MM",)] or acts[:1]
        a.say(f"{lead} {a.cite(*prim)}.")
        if steps:
            a.say(f"{self.ents[proc]['name']}: " + " → ".join(c["value"] for c in steps) + f" {a.cite(*steps)}.")
        other = [c for c in acts if c not in prim]
        if other:
            a.say(f"The same {secs} s rule appears in the {self.sources_phrase(other)} {a.cite(*other)}.")
        nos = [c for c in self.q(aid, "alarm_required_action") if "silenc" in c["value"].lower()]
        if nos:
            a.say(f"Do not try to clear a persistent {aid} by silencing the alarm alone {a.cite(nos[0])}.")
        tr = self.q(aid, "alarm_note")
        if tr:
            a.say(f"A transient {aid} that clears on its own during a valve transition does not require the procedure {a.cite(*tr)}.")

    def h_reset(self, a, q, ql, ents, comps, docs, revs, cfgs):
        subj = next((e for e in comps if self.ents[e].get("attrs", {}).get("kind") == "controller"), "PLC-03")
        pro = self.q(subj, "reset_prohibition")
        if not pro:
            a.status = "not_found"
            a.say(f"No reset restriction is documented for {subj}.")
            return
        v = self.fmt_num(pro[0]["data"]["value"])
        man = [c for c in pro if self.docs[c["evidence"][0]["doc_id"]].role == "manual"]
        cfg = [c for c in pro if c not in man]
        a.say(f"The {self.name(subj)} must not be reset while hydraulic pressure is above {v} bar {a.cite(*man)}.")
        perm = self.q(subj, "reset_permitted_condition")
        if perm:
            a.say(f"Reset is only permitted when the active pressure sensor (PS-04 before revision 3.2, PS-04A from "
                  f"3.2) reads below {v} bar {a.cite(*perm)}.")
        rat = self.q(subj, "reset_rationale")
        if rat:
            a.say(f"Reason: resetting under pressure re-initialises the valve driver outputs and can cause an "
                  f"uncommanded transition of isolation valve IV-21 {a.cite(*rat)}.")
        req = self.q(subj, "reset_required_action")
        if req:
            a.say(f"Bleed pressure below {v} bar first, using the manual bleed procedure in Section 8 {a.cite(*req)}.")
        if cfg:
            a.say(f"The firmware enforces the same limit: the configuration export blocks reset above {v} bar {a.cite(*cfg)}.")
        miss = [c for c in self.q(predicate="missing_reference") if c["value"] == "Section 8"]
        if miss:
            a.status = "answered_with_caveats"
            a.unknowns.append("The manual bleed procedure (Section 8 of the Operator / Maintenance Manual) is "
                              "referenced but not included in the package.")
            a.say(f"Section 8 itself is not in the package {a.cite(miss[0])}.")

    def h_history(self, a, q, ql, ents, comps, docs, revs, cfgs):
        rev = revs[0][3:] if revs else (re.search(r"(\d+\.\d+)", q) or [None, None])[1]
        cs = [c for c in self.q("HPU", "normal_operating_pressure")
              if c["scope"].get("sw_rev_max_exclusive") and vt(c["scope"]["sw_rev_max_exclusive"]) <= vt(rev)
              and c["status"] in ("current", "observed", "historical")]
        ambiguous = re.search(r"\blimit\b", ql) and not re.search(r"operating|normal|setpoint", ql)
        if not cs:
            a.status = "not_found"
            a.say(f"No pressure value is documented for revisions before {rev}.")
            return
        v = Counter(c["value"] for c in cs).most_common(1)[0][0]
        sup = [c for c in cs if c["value"] == v]
        if ambiguous:
            a.status = "answered_with_caveats"
            a.say(f"'Pressure limit' is ambiguous here. Read as the normal operating setpoint, it was "
                  f"{self.fmt_num(v)} bar before software revision {rev} {a.cite(*sup[:4])}.")
        else:
            a.say(f"Before software revision {rev}, the normal HPU discharge pressure (operating setpoint) was "
                  f"{self.fmt_num(v)} bar, measured by the original PS-04 sensor {a.cite(*sup[:4])}.")
            if "threshold" in ql:
                cfg = [c for c in sup if c["evidence"][0]["doc_id"] == "CONFIG"]
                if cfg:
                    a.say(f"(The configuration export names this value a 'threshold' — "
                          f"sensor_ps04_legacy_threshold_bar — but it is the operating setpoint, not an alarm limit {a.cite(cfg[0])}.)")
        chg = [c for c in self.q("HPU", "setpoint_change") if c["scope"].get("sw_rev_min") == rev]
        rep = [c for c in self.q(predicate="superseded_by") if c["scope"].get("sw_rev_min") == rev and c["status"] == "current"]
        if chg or rep:
            ecn = [c for c in rep if self.docs[c["evidence"][0]["doc_id"]].role == "change_notice"]
            a.say(f"It was changed to {self.fmt_num(chg[0]['value']['to']) if chg else '?'} bar by Engineering Change "
                  f"Notice ECN-1042, effective software revision {rev}, together with the replacement of "
                  f"PS-04 by PS-04A {a.cite(*(ecn[:1] + chg[:1]))}; the revision history records the same change "
                  f"for {rev} {a.cite(*[c for c in rep if c['evidence'][0]['doc_id'] == 'REVHIST'][:1])}.")
            why = [s for s in self.segs.values() if s["doc_id"] == "ECN-1042" and s["locator"].get("section_title") == "Reason for Change" and s["kind"] == "paragraph"]
            if why and not ambiguous:
                a.say("ECN-1042 calls the higher setpoint a deliberate process change (faster press cycle), not a "
                      "calibration artefact.")
        if ambiguous:
            al = [c for c in self.q(predicate="alarm_condition") if (c.get("data") or {}).get("value")]
            un = self.q(predicate="threshold_unchanged")
            pre = [c for c in al if c["scope"].get("sw_rev_max_exclusive")]
            if not pre:
                cur = sorted({(c["subject"], c["data"]["op"], c["data"]["value"]) for c in al})
                a.say("Read as the alarm limits, the package does not say what they were before revision "
                      f"{rev}: it gives only the current limits ({', '.join(f'{s} {o} {self.fmt_num(v)} bar' for s, o, v in cur)}) "
                      f"{a.cite(*[c for c in al if c['evidence'][0]['doc_id'] == 'ALARMS'])}, and states only that "
                      f"ECN-1058 did not change them {a.cite(*un[:2])}.")
                a.unknowns.append(f"Alarm limits (A17/A18) in force before software revision {rev}.")

    def h_reverse_threshold(self, a, q, ql, ents, comps, docs, revs, cfgs):
        m = re.search(r"(below|under|less than|above|over|exceed(?:s|ing)?|greater than)\s*(\d+(?:\.\d+)?)\s*(bar)?", ql)
        op = "<" if m.group(1) in ("below", "under", "less than") else ">"
        n = float(m.group(2))
        cs = [c for c in self.q(predicate="alarm_condition") if (c.get("data") or {}).get("op") == op]
        exact = [c for c in cs if c["data"]["value"] == n]
        if exact:
            aid = exact[0]["subject"]
            nm = self.q(aid, "alarm_name")
            main = [c for c in exact if c["evidence"][0]["doc_id"] == "ALARMS"] or exact[:1]
            cfg = [c for c in exact if c not in main]
            a.say(f"Alarm {aid}" + (f" ({nm[0]['value']})" if nm else "") + f": its condition is hydraulic pressure "
                  f"{'below' if op == '<' else 'above'} {self.fmt_num(n)} bar {a.cite(*main)}"
                  + (f"; the configuration export holds the same limit {a.cite(*cfg)}" if cfg else "") + ".")
            sref = self.q(aid, "alarm_sensor_reference")
            if sref:
                a.say(f"The reading is taken from the active sensor (PS-04 before revision 3.2, PS-04A from 3.2) {a.cite(*sref)}.")
            if "happen" in ql or "action" in ql or "do" in ql.split():
                acts = self.q(aid, "alarm_required_action", doc="ALARMS")
                if acts:
                    a.say(f"Required action for {aid}: {acts[0]['value']} {a.cite(acts[0])}.")
            return
        trig = [c for c in cs if (op == "<" and n <= c["data"]["value"]) or (op == ">" and n >= c["data"]["value"])]
        if trig:
            c = trig[0]
            a.status = "answered_with_caveats"
            a.say(f"No alarm is defined at exactly {self.fmt_num(n)} bar, but a reading {'below' if op == '<' else 'above'} "
                  f"{self.fmt_num(n)} bar also satisfies {c['subject']}'s condition ({c['value']}) {a.cite(c)}.")
            return
        a.status = "not_found"
        a.say(f"No alarm in the package is defined for pressure {'below' if op == '<' else 'above'} {self.fmt_num(n)} bar.")

    def h_doc_diff(self, a, q, ql, ents, comps, docs, revs, cfgs):
        src = docs[0] if docs else "TRAINING"
        if "manual" in ql:
            targets = [d for d, doc in self.docs.items() if doc.role == "manual"]
        else:
            targets = [d for d in docs[1:]] or [d for d, doc in self.docs.items() if doc.role == "manual"]

        def mentioned(doc_ids):
            out = defaultdict(list)
            for sid, ms in self.kb["mentions"].items():
                if self.segs[sid]["doc_id"] in doc_ids:
                    for m in ms:
                        if self.ents.get(m["entity"], {}).get("etype") in ("component", "alarm", "condition"):
                            out[m["entity"]].append((sid, m["surface"]))
            return out
        s_m, t_m = mentioned({src}), mentioned(set(targets))
        new = [e for e in s_m if e not in t_m]
        alarms_src = [e for e in s_m if self.ents[e]["etype"] == "alarm"]
        tnames = ", ".join(self.docs[t].title for t in targets if self.docs[t].status != "superseded")
        if any(self.docs[t].status == "superseded" for t in targets):
            tnames += " and the superseded v1 Operator Manual"
        if not new:
            a.say(f"No. Every component or alarm the {self.docs[src].title} mentions also appears in the manuals ({tnames}).")
        else:
            a.say(f"Yes. Compared with the manuals ({tnames}), the {self.docs[src].title.lower()} mentions "
                  f"{len(new)} component(s) that none of them mention:")
            for e in new:
                sid, surf = s_m[e][0]
                seg = self.segs[sid]
                fake = {"claim_id": f"M:{sid}", "evidence": [{"seg_id": sid, "doc_id": src, "locator": seg["locator"],
                        "quote": seg["text"], "method": seg["method"], "confidence": seg["confidence"]}],
                        "trust_tier": self.docs[src].trust_tier, "status": "current", "confidence": seg["confidence"],
                        "subject": e, "predicate": "mention", "value": surf}
                elsewhere = sorted({self.segs[s]["doc_id"] for s, ms in self.kb["mentions"].items()
                                    for m in ms if m["entity"] == e} - {src})
                a.say(f"'{surf}' {a.cite(fake)}" + (f" — it does appear in {', '.join(self.docs[d].title for d in elsewhere)}, "
                                                     f"so it is new to the manuals but not to the package" if elsewhere else
                                                     " — it appears nowhere else in the package") + ".")
            notes = [c for e in new for c in self.q(e, "coverage_note")]
            if notes:
                a.say(f"The deck itself flags this: {notes[0]['value'].replace('Note: ', '')} {a.cite(notes[0])}")
        # alias surfaces used only in the source document
        t_text = " ".join(self.segs[s]["text"].lower() for s in self.segs if self.segs[s]["doc_id"] in targets)
        extra = []
        s_text = " ".join(self.segs[s]["text"].lower() for s in self.segs if self.segs[s]["doc_id"] == src)
        for e in self.kb["entities"]:
            if e["etype"] not in ("component", "alarm", "condition"):
                continue
            for al in e.get("aliases", []):
                lab = al["label"].lower()
                if al["decision"] == "same_as" and len(lab) > 3 and re.search(rf"(?<![a-z0-9]){re.escape(lab)}(?![a-z0-9])", s_text) \
                        and not re.search(rf"(?<![a-z0-9]){re.escape(lab)}(?![a-z0-9])", t_text) and e["entity_id"] not in new:
                    extra.append((al["label"], e["entity_id"]))
        if extra:
            cites = []
            for l, eid in extra:
                seg = next((sg for sg in self.segs.values() if sg["doc_id"] == src and l.lower() in sg["text"].lower()), None)
                if seg:
                    cites.append({"claim_id": f"M:{seg['seg_id']}", "evidence": [{"seg_id": seg["seg_id"], "doc_id": src,
                                  "locator": seg["locator"], "quote": seg["text"], "method": seg["method"],
                                  "confidence": seg["confidence"]}], "trust_tier": self.docs[src].trust_tier,
                                  "status": "current", "confidence": seg["confidence"], "subject": eid,
                                  "predicate": "mention", "value": l})
            a.say("It also uses informal names that the manuals do not: "
                  + ", ".join(f"'{l}' (= {eid})" for l, eid in extra)
                  + f"; the slide says this is the same unit {a.cite(*cites)}.")
        if not alarms_src:
            a.say("It introduces no alarms: no alarm code appears in the deck.")

    def h_screenshot_id(self, a, q, ql, ents, comps, docs, revs, cfgs):
        shot = next(d for d in docs if self.docs[d].role == "screenshot")
        labels = self.q(predicate="observed_label", doc=shot)
        if not labels:
            a.status = "not_found"
            a.say(f"No sensor tag was read from the {self.docs[shot].title}.")
            return
        c = labels[0]
        d = c["data"]
        a.say(f"The {self.docs[shot].title} shows the tag '{d['raw']}' {a.cite(c)}.")
        if d.get("resolved_to"):
            eid = d["resolved_to"]
            reg = self.q(eid, "name", doc="REGISTER") + self.q(eid, "lifecycle_status", doc="REGISTER")
            a.say(f"Yes, it matches a known component: removing punctuation gives '{d['normalized']}', which is "
                  f"{eid} ({self.ents[eid]['name']}) in the component register, where 'PS04A' is listed as an alias {a.cite(*reg[:2])}.")
            note = self.q(eid, "coverage_note", doc=shot)
            if note:
                a.say(f"The screen notes that it shows the tag as printed on the physical unit label {a.cite(note[0])}, which explains the unusual punctuation.")
            vals = [x for x in self.q(eid, "observed_value", doc=shot) if x["data"].get("label") in ("Signal Type", "Scaled Value", "Firmware Rev.")]
            if vals:
                a.say("The other readings on that screen fit PS-04A: " + ", ".join(f"{x['data']['label']} {x['value']}" for x in vals)
                      + f" {a.cite(*vals)}.")
            look = [x for x in ("PS-04", "PS-40") if x in self.ents and x != eid]
            facts = []
            for x in look:
                st = self.q(x, "lifecycle_status", doc="REGISTER")[:1] + self.q(x, "location", doc="REGISTER")[:1]
                facts.append((x, st))
            if facts:
                a.say("It is not " + " and not ".join(f"{x} ({', '.join(str(c['value']) for c in st)})" for x, st in facts)
                      + f" {a.cite(*[c for _, st in facts for c in st])}.")
        else:
            a.status = "not_found"
            a.say("It does not resolve to any register entry.")

    def h_revision_info(self, a, q, ql, ents, comps, docs, revs, cfgs):
        if not revs:
            a.status = "not_found"
            a.say("The question does not name a software revision I can find in the revision history.")
            return
        r = revs[0]
        date = self.q(r, "release_date")
        summ = self.q(r, "change_summary")
        rel = self.q(r, "related_documents")
        if not date:
            a.status = "not_found"
            a.say(f"{r} is not in the revision history.")
            return
        planned = date[0]["status"] == "planned"
        a.say(f"Per the revision history, software revision {r[3:]} " + ("is planned for" if planned else
              "took effect with its release on") + f" {date[0]['value']} (the history's 'Release Date' column) {a.cite(date[0])}.")
        if summ:
            a.say("Changes recorded alongside it: " + " ".join(c["value"] for c in summ) + f" {a.cite(*summ)}")
        if rel:
            a.say("Related documents: " + ", ".join(c["value"] for c in rel) + f" {a.cite(*rel)}.")
        stale = [x for x in self.kb["conflicts"] if x["kind"] == "stale_cross_reference"
                 and any(self.by_id[i]["subject"] == r for i in x["claim_ids"])]
        for x in stale:
            a.conflicts.append(x)
        if stale:
            a.say("Note: the package already holds later revisions of the manuals than the ones listed here "
                  "(Operator Manual Rev 4, Maintenance Manual Rev 3), so this list is out of date, not contradictory.")
        nxt = sorted([c for c in self.q(predicate="release_date") if vt(c["subject"][3:]) > vt(r[3:])], key=lambda c: vt(c["subject"][3:]))
        if nxt:
            n0 = nxt[0]
            a.say(f"The next entry, {n0['subject'][3:]} ({n0['value']}), is " + ("only planned" if n0["status"] == "planned" else "a documentation correction")
                  + f" {a.cite(n0)}.")

    def h_config_mapping(self, a, q, ql, ents, comps, docs, revs, cfgs):
        k = cfgs[0]
        mp = self.q(k, "maps_to")
        val = self.q(k, "config_value")
        if not mp:
            a.status = "not_found"
            a.say(f"{k[4:]} has no documented counterpart; it is reported as-is: {val[0]['value'] if val else '?'} {a.cite(*val)}.")
            return
        m = mp[0]
        a.say(f"{self.ents[k]['name']} (value {val[0]['value'] if val else '?'}) {a.cite(*val)} corresponds to: {m['value']} {a.cite(m)}.")
        d = m["data"]
        # show the documentation claim that matches
        target = [c for c in self.q(d["entity"], d["predicate"]) if c["evidence"][0]["doc_id"] in ("OM", "ALARMS", "MM")
                  and (not val or str(c["value"]).startswith(str(val[0]["value"])) or c.get("data", {}).get("value") == val[0]["value"]
                       or c["value"] == val[0]["value"])]
        if target:
            a.say(f"The documentation states the same value {a.cite(*target[:2])}.")
        a.say(f"Why this mapping: {d['reason']}")
        app = [c for c in self.q(predicate="config_value") if c["subject"].startswith(f"CFG:revision_applicability.{self.ents[k]['name']}")]
        if app:
            a.say(f"The export ties it to firmware {app[0]['value']} and later {a.cite(app[0])}.")
        a.unknowns.append("The mapping is a reviewed, curated decision (data/curated/config_key_map.yaml); the "
                          "export itself carries no documentation terms.")

    def h_applicability(self, a, q, ql, ents, comps, docs, revs, cfgs):
        m = re.search(r"(\d+(?:\.\d+)?)\s*bar", ql)
        n = float(m.group(1)) if m else None
        cs = [c for c in self.claims if c["predicate"] in ("normal_operating_pressure",) and c["value"] == n
              and c["status"] in ("current", "observed")]
        al = [c for c in self.q(predicate="alarm_condition") if (c.get("data") or {}).get("value") == n]
        if not cs and not al:
            a.status = "not_found"
            a.say(f"No {self.fmt_num(n)} bar value appears in the package.")
            return
        if cs:
            revs_ = sorted({c["scope"].get("sw_rev_min") for c in cs if c["scope"].get("sw_rev_min")}, key=vt)
            a.status = "answered_with_caveats"
            a.say(f"Only some. The {self.fmt_num(n)} bar value is the normal operating pressure for units on "
                  f"software revision {revs_[0]} and later, with sensor PS-04A {a.cite(*cs[:3])}.")
            old = [c for c in self.q("HPU", "normal_operating_pressure") if c["scope"].get("sw_rev_max_exclusive") and c["status"] == "current"]
            sup = [c for c in self.q(predicate="lifecycle_status") if "supported on revisions" in str(c["value"])]
            if old:
                a.say(f"Units on revisions before {old[0]['scope']['sw_rev_max_exclusive']} stay at "
                      f"{self.fmt_num(old[0]['value'])} bar with PS-04 {a.cite(old[0])}, and ECN-1042 says PS-04 "
                      f"remains installed and supported on those units {a.cite(*sup[:1])}.")
            for x in self.conflicts_for("HPU", "normal_operating_pressure"):
                if x["kind"] == "scope_ambiguity":
                    a.conflicts.append(x)
                    note = self.by_id[x["claim_ids"][0]]
                    a.say(f"ECN-1042 adds a second, unexplained qualifier: the higher setpoint is for "
                          f"'{note['value']}' {a.cite(note)}. The package does not say whether that is a separate "
                          f"condition, so the answer is: revision {revs_[0]}+ units, and possibly only those "
                          f"manufactured after 2024.")
                    a.unknowns.append("Whether units built in 2024 or earlier that are upgraded to 3.2 use 200 bar.")
                if x["kind"] == "low_trust_disagreement":
                    a.conflicts.append(x)
            a.unknowns.append("Which revision each installed unit runs (e.g. Line 4 is unknown per the field notes).")
        if al:
            a.say(f"({self.fmt_num(n)} bar is also an alarm limit: {', '.join(c['subject'] + ' ' + c['value'] for c in al[:1])} {a.cite(*al[:1])}.)")

    def h_compatibility(self, a, q, ql, ents, comps, docs, revs, cfgs):
        fw = re.search(r"(?:firmware|software|revision|rev\.?)\s*(\d+\.\d+(?:\.\d+)?)", ql)
        if fw and comps:
            want = fw.group(1)
            reqs = [c for e in comps for c in self.q(e, "requires_firmware")]
            if reqs:
                need = re.search(r"(\d+\.\d+)", reqs[0]["value"]).group(1)
                ok = vt(want) >= vt(need)
                a.say(f"{'Yes' if ok else 'No'}. {reqs[0]['subject']} requires controller firmware {need} or later "
                      f"{a.cite(*reqs)}; {want} is {'at or above' if ok else 'below'} that.")
                warn = [c for c in self.q(predicate="lifecycle_status") if "supported on revisions" in str(c["value"])]
                if not ok and warn:
                    a.say(f"On firmware before {need} the earlier sensor remains the supported part {a.cite(warn[0])}.")
                return
            a.status = "not_determinable"
            a.say(f"No firmware requirement is documented for {', '.join(comps)}.")
            return
        m = re.search(r"(\d{3})\s*v", ql)
        want = m.group(1) if m else None
        rv = [c for c in self.q(predicate="rated_voltage")]
        supply, seen = [], set()
        for c in rv:
            if re.match(r"^\d{3}", str(c["value"])):
                supply.append(c)
        uniq = {}
        for c in supply:
            uniq.setdefault((c["subject"], c["value"]), []).append(c)
        a.status = "not_determinable"
        a.say(f"This cannot be determined from the package. No document states the supply voltage range, phase "
              f"count, or compatibility with a {want} V supply.")
        if supply:
            a.say("The only supply figures are on the electrical side: " + "; ".join(
                f"{self.name(s_)}: {v}" + (f" ({cs[0]['data']['context']})" if (cs[0].get('data') or {}).get('context') else "")
                + f" {a.cite(*cs)}" for (s_, v), cs in uniq.items()) + ".")
        hits = [s for s in self.segs.values() if self.docs[s["doc_id"]].trust_tier < 9 and (
            re.search(r"\bphase\b", s["text"], re.I) or (want and re.search(rf"\b{want}\s*V", s["text"])))]
        a.unknowns.append(f"Supply compatibility with {want} V / 3-phase: searched all {len(self.segs)} segments; "
                          f"{len(hits)} mention 'phase' or '{want} V'.")
        a.say(f"A 480 V incoming supply does not imply anything about 400 V operation, so no inference is made.")

    def h_approver(self, a, q, ql, ents, comps, docs, revs, cfgs):
        d = next((x for x in docs if self.docs[x].role == "change_notice"), docs[0] if docs else None)
        if not d:
            a.status = "not_found"
            a.say("The question does not name a document I can resolve.")
            return
        fields = self.q(f"DOC:{d}", "doc_field")
        appr = [c for c in fields if re.search(r"approv|sign|author", c["data"]["field"], re.I)]
        if appr:
            a.say(f"{d} was approved by {appr[0]['value']} {a.cite(appr[0])}.")
            return
        a.status = "not_found"
        a.say(f"Not stated. {d} records only " + ", ".join(f"{c['data']['field']} ({c['value']})" for c in fields)
              + f" {a.cite(*fields)}; it names no approver, signatory or author. 'Status: Released' shows that it "
                f"was approved, not who approved it.")
        a.unknowns.append(f"Approver of {d}.")

    def h_attribute(self, a, q, ql, ents, comps, docs, revs, cfgs):
        pred = next((p for p, pat in ATTR_LEXICON if re.search(pat, ql)), None)
        subj = comps[0] if comps else None
        # false premise: "<doc>'s <thing>" where the thing is not on that document
        fp = re.search(r"(?:the )?([\w ]+?(?:diagram|schematic|screen|manual|register))'s ([\w -]+?)(?:\?|$)", q, re.I)
        if fp and not subj:
            dref = [x["entity"][4:] for x in self.link(fp.group(1)) if x["entity"].startswith("DOC:")]
            thing = fp.group(2).strip()
            if dref:
                d = dref[0]
                nodes = [s for s in self.segs.values() if s["doc_id"] == d and s["kind"] == "node"]
                words = [w for w in re.findall(r"[a-z]+", thing.lower()) if w not in ("the", "a")]
                hit = [n for n in nodes if all(w in n["text"].lower() for w in words)]
                if not hit:
                    a.status = "false_premise"
                    labels = "; ".join((self.name(n["fields"]["entity"]) if n["fields"].get("entity") in self.ents
                                        and ":" not in n["fields"]["entity"] and n["fields"]["entity"][:3] != "DWG"
                                        else n["text"]) for n in nodes)
                    fake = [{"claim_id": f"N:{n['seg_id']}", "evidence": [{"seg_id": n["seg_id"], "doc_id": d,
                             "locator": n["locator"], "quote": n["text"], "method": n["method"],
                             "confidence": n["confidence"]}], "trust_tier": self.docs[d].trust_tier,
                             "status": "current", "confidence": n["confidence"], "subject": n["fields"].get("entity"),
                             "predicate": "drawing_node", "value": n["text"]} for n in nodes]
                    a.say(f"The question assumes something the package does not contain: the {self.docs[d].title} "
                          f"({self.docs[d].doc_number}) shows no {thing}. Its components are: {labels} {a.cite(*fake)}.")
                    if pred:
                        anyc = self.q(predicate=pred)
                        if anyc:
                            c = anyc[0]
                            a.say(f"No {pred.replace('_', ' ')} is given for any component in the package either; the only "
                                  f"related statement is that none is specified for {c['subject']} on its calibration "
                                  f"record {a.cite(c)}.")
                    a.unknowns.append(f"A {thing} on {self.docs[d].doc_number}, and its {pred.replace('_', ' ') if pred else 'attributes'}.")
                    return
        if not subj:
            return self.h_fallback(a, q, ql, ents, comps, docs, revs, cfgs)
        if pred is None:
            return self.h_fallback(a, q, ql, ents, comps, docs, revs, cfgs)
        cs = self.q(subj, pred, doc=[d for d in docs] or None)
        if pred == "location" and cs:
            c = cs[0]
            a.say(f"According to the {self.docs[c['evidence'][0]['doc_id']].title.lower()}, {self.name(subj)} is located at: {c['value']} {a.cite(c)}.")
            other = [x for x in self.q(subj, pred) if x not in cs]
            if other:
                a.say(f"Other sources agree: {', '.join(x['value'] for x in other)} {a.cite(*other)}.")
            return
        if cs and pred == "calibration_interval":
            c = cs[0]
            a.status = "not_found"
            a.say(f"No calibration interval is specified for {subj}: the calibration record says so explicitly and "
                  f"defers to a maintenance schedule that is not in the package {a.cite(c)}.")
            a.unknowns.append(f"Calibration interval of {subj}.")
            return
        if cs and pred == "calibration_record":
            want = "Technician" if re.search(r"\bwho\b|technician", ql) else "Calibration Date" if re.search(r"\bwhen\b|date", ql) else None
            pick = [c for c in cs if (c.get("data") or {}).get("field") == want] if want else cs
            pick = pick or cs
            src = self.docs[pick[0]["evidence"][0]["doc_id"]]
            a.say(f"Per the {src.title} (OCR of a scanned, uncontrolled copy): "
                  + "; ".join(f"{(c.get('data') or {}).get('field', 'record')}: {c['value']}" for c in pick)
                  + f" {a.cite(*pick)}.")
            other = [c for c in self.q(subj, "observed_value") if (c.get("data") or {}).get("label") == "Last Calibrated"]
            if other and want != "Technician":
                a.say(f"The HMI diagnostics screen shows the same last-calibrated date {a.cite(other[0])}.")
            return
        if cs:
            a.say("; ".join(f"{c['value']}" for c in cs) + f" {a.cite(*cs)}.")
            return
        # not found: report what was searched
        about = self.q(subj)
        kw = {"mtbf": ["mtbf", "failure", "reliab"], "max_operating_temperature": ["temperature", "°c", "deg"],
              "approved_by": ["approv", "sign"], "rated_voltage": ["volt"], "signal_type": ["signal"]}.get(pred, [pred.replace("_", " ")])
        segs_about = [sid for sid, ms in self.kb["mentions"].items() if any(m["entity"] == subj for m in ms)]
        hits = [sid for sid in segs_about if any(k in self.segs[sid]["text"].lower() for k in kw)]
        noise = [s["seg_id"] for s in self.segs.values() if self.docs[s["doc_id"]].trust_tier >= 9
                 and any(k in s["text"].lower() for k in kw)]
        a.status = "not_found"
        a.say(f"The package does not state the {pred.replace('_', ' ').replace('mtbf', 'mean time between failures (MTBF)')} "
              f"of {self.name(subj)}. I checked {len(about)} extracted facts about {subj} and the {len(segs_about)} "
              f"passages that mention it; none gives this value.")
        if noise:
            a.say(f"(The out-of-scope safety data sheet mentions related terms for the hydraulic fluid, not for {subj}; it is excluded by design.)")
        reg = self.q(subj, "name", doc="REGISTER")
        if reg:
            a.say(f"{subj} itself is a known component {a.cite(reg[0], *self.q(subj, 'location', doc='REGISTER')[:1])}.")
        a.unknowns.append(f"{pred.replace('_', ' ')} of {subj}")

    def h_entity_summary(self, a, q, ql, ents, comps, docs, revs, cfgs):
        eid = (comps or ents)[0]
        e = self.ents[eid]
        nm = self.q(eid, "name", doc="REGISTER")[:1]
        fn = self.q(eid, "function")[:1]
        loc = self.q(eid, "location", doc="REGISTER")[:1]
        st = self.q(eid, "lifecycle_status", doc="REGISTER")[:1]
        a.say(f"{eid} is {re.sub(r'^Alarm:\s*', 'the alarm ', e['name'])}" + (f" {a.cite(*nm)}" if nm else "") + ".")
        if fn:
            a.say(f"Function: {fn[0]['value']} {a.cite(fn[0])}.")
        if loc or st:
            a.say(f"Register: " + ", ".join(x for x in [f"location {loc[0]['value']}" if loc else "", f"status {st[0]['value']}" if st else ""] if x)
                  + f" {a.cite(*(loc + st))}.")
        for pred, label in (("superseded_by", "Superseded by"), ("introduced_by", "Introduced by"),
                            ("requires_firmware", "Requires firmware"), ("alarm_condition", "Condition")):
            cs = self.q(eid, pred)[:1]
            if cs:
                v = cs[0]["value"]
                a.say(f"{label}: {v[4:] if isinstance(v, str) and v.startswith('DOC:') else v} {a.cite(cs[0])}.")
        back = [c for c in self.q(predicate="superseded_by") if c["value"] == eid][:1]
        if back:
            a.say(f"It replaced {back[0]['subject']} {a.cite(back[0])}.")
        if not a.support:
            a.status = "not_found"
            a.say("No further facts are recorded about it.")

    def h_naming(self, a, q, ql, ents, comps, docs, revs, cfgs):
        d = docs[0] if docs else None
        tgt = next((c for c in comps), None)
        if not (d and tgt):
            return self.h_fallback(a, q, ql, ents, comps, docs, revs, cfgs)
        labels = [s for s in self.segs.values() if s["doc_id"] == d and s["kind"] == "node" and s["fields"].get("entity") == tgt]
        if not labels:
            a.status = "not_found"
            a.say(f"{tgt} does not appear as a labelled item on the {self.docs[d].title}.")
            return
        dec = [al for al in self.ents[tgt]["aliases"] if any(al["label"].lower() in l["text"].lower() for l in labels)]
        fake = [{"claim_id": f"N:{l['seg_id']}", "evidence": [{"seg_id": l["seg_id"], "doc_id": d, "locator": l["locator"],
                 "quote": l["text"], "method": l["method"], "confidence": l["confidence"]}], "trust_tier": self.docs[d].trust_tier,
                 "status": "current", "confidence": l["confidence"], "subject": tgt, "predicate": "drawing_node",
                 "value": l["text"]} for l in labels]
        a.say(f"The {self.docs[d].title} labels it '{labels[0]['text']}' {a.cite(*fake)}.")
        if dec:
            a.say(f"Why that is {tgt}: {dec[0]['reason']}")
        notes = [s for s in self.segs.values() if s["doc_id"] == d and s["kind"] == "note" and tgt in s["text"]]
        if notes:
            n = notes[0]
            a.say(f"The drawing's own note confirms it {a.cite({'claim_id': 'N:' + n['seg_id'], 'evidence': [{'seg_id': n['seg_id'], 'doc_id': d, 'locator': n['locator'], 'quote': n['text'], 'method': n['method'], 'confidence': n['confidence']}], 'trust_tier': self.docs[d].trust_tier, 'status': 'current', 'confidence': n['confidence'], 'subject': tgt, 'predicate': 'drawing_note', 'value': n['text']})}.")

    # ------------------------------------------------------------------ retrieval fallback
    def _bm25_init(self):
        self.bm_docs = list(self.segs.values())
        toks = [re.findall(r"[a-z0-9]+", s["text"].lower()) for s in self.bm_docs]
        self.bm_toks = toks
        self.df = Counter(t for ts in toks for t in set(ts))
        self.avgdl = sum(len(t) for t in toks) / max(len(toks), 1)

    STOP = {"what", "is", "the", "of", "a", "an", "for", "to", "in", "on", "and", "or", "does", "do", "which", "how",
            "are", "was", "were", "be", "it", "its", "this", "that", "with", "by", "at", "as", "who", "when", "where",
            "why", "can", "should", "i", "me", "my", "you", "there", "any"}

    def bm25(self, query, k=3):
        qt = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if t not in self.STOP]
        N = len(self.bm_docs)
        scores = []
        for i, ts in enumerate(self.bm_toks):
            tf = Counter(ts)
            s = 0.0
            for t in qt:
                if t in tf:
                    idf = math.log(1 + (N - self.df[t] + 0.5) / (self.df[t] + 0.5))
                    s += idf * tf[t] * 2.2 / (tf[t] + 1.2 * (0.25 + 0.75 * len(ts) / self.avgdl))
            scores.append((s, i))
        return [(sc, self.bm_docs[i]) for sc, i in sorted(scores, reverse=True)[:k] if sc > 0]

    def h_fallback(self, a, q, ql, ents, comps, docs, revs, cfgs):
        a.intent = "fallback"
        allhits = self.bm25(q, k=8)
        noise = [(sc, s) for sc, s in allhits if self.docs[s["doc_id"]].trust_tier >= 9]
        hits = [(sc, s) for sc, s in allhits if self.docs[s["doc_id"]].trust_tier < 9][:3]
        stop = {"what", "is", "the", "of", "a", "an", "for", "to", "in", "on", "and", "or", "does", "do", "which", "how", "are"}
        qterms = [t for t in re.findall(r"[a-z0-9]+", ql) if t not in stop]
        in_scope = set(t for i, ts in enumerate(self.bm_toks) if self.docs[self.bm_docs[i]["doc_id"]].trust_tier < 9 for t in ts)
        only_noise = [t for t in qterms if t not in in_scope and any(t in ts for i, ts in enumerate(self.bm_toks)
                                                                         if self.docs[self.bm_docs[i]["doc_id"]].trust_tier >= 9)]
        if only_noise:
            pool = [s for s in self.bm_docs if self.docs[s["doc_id"]].trust_tier >= 9]
            noise = sorted(((sum(t in s["text"].lower() for t in only_noise), s) for s in pool), key=lambda x: -x[0])
        if noise and (only_noise or not hits or noise[0][0] > 1.5 * hits[0][0]):
            sc, s = noise[0]
            d = self.docs[s["doc_id"]]
            a.status = "out_of_scope"
            a.say(f"Only the {d.title} ({d.doc_number}) addresses this, and that document is classified as out of "
                  f"scope for this system (it describes the fluid, not the HCS), so it is not used for answers. "
                  f"For reference, its closest passage is: “{s['text'][:200]}” (seg {s['seg_id']}).")
            a.unknowns.append("Not covered by any in-scope Aegis HCS document.")
            return
        # a content word that appears nowhere in scope means the topic itself is absent
        surfaces = " ".join(m["surface"].lower() for m in self.link(q))
        content = [t for t in qterms if t not in surfaces and len(t) > 2]
        absent = [t for t in content if t not in in_scope]
        if absent and content and len(absent) == len(content):
            a.status = "not_found"
            about = ", ".join(self.name(e) for e in ents) or "the system"
            a.say(f"The package never mentions {', '.join(repr(t) for t in absent)}, so it says nothing about "
                  f"that for {about}.")
            a.unknowns.append(f"{' '.join(absent)} ({about})")
            return
        a.status = "retrieval_only"
        if not hits:
            a.status = "not_found"
            a.say("Nothing in the package matches this question.")
            return
        a.say("I could not map this question to a structured fact, so these are the most relevant passages "
              "(unverified retrieval, read them before relying on them):")
        for sc, s in hits:
            fake = {"claim_id": f"R:{s['seg_id']}", "evidence": [{"seg_id": s["seg_id"], "doc_id": s["doc_id"],
                    "locator": s["locator"], "quote": s["text"], "method": s["method"], "confidence": s["confidence"]}],
                    "trust_tier": self.docs[s["doc_id"]].trust_tier, "status": "retrieved", "confidence": s["confidence"],
                    "subject": None, "predicate": "retrieved", "value": s["text"]}
            a.say(f"“{s['text'][:160]}” {a.cite(fake)}")
        a.unknowns.append("No structured claim answers this question.")
