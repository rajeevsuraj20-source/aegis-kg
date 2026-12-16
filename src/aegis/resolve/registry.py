"""Entity registry + text linker (Step 5: entity resolution).

Sources of entities, in order:
  1. Component Register rows (authoritative IDs, names, aliases);
  2. one entity per document (doc numbers, titles, everyday names like
     "hydraulic schematic"); a bare doc number resolves to the CURRENT revision
     (AEG-OM-700 -> Rev 4, not the superseded Rev 1);
  3. software revisions from the revision history;
  4. curated extra entities (data/curated/alias_decisions.yaml);
  5. drawing nodes: a node label is resolved, in order, by
       a. an embedded known ID whose remaining words are only the entity's own
          name, a parenthetical name, or electrical ratings -> same_as;
       b. an embedded known ID plus other descriptive words -> new sub-entity
          with part_of (IV-21 SOLENOID is part of IV-21, not IV-21 itself);
       c. a curated alias -> same_as;
       d. an ID-shaped token not in the register -> new, flagged "unregistered";
       e. otherwise a new entity named after the label (Main Reservoir ...).

Every attachment is appended to `decisions` with its reason, and written to
out/alias_decisions.json so a reviewer can audit each one.
"""
from __future__ import annotations

import re
from collections import defaultdict

import yaml

from ..common import CURATED, clean_text
from ..schema import Alias, Entity
from .ids import id_tokens, looks_like_id, norm, ocr_candidates

DOC_ALIASES = {
    "OM": ["operator manual", "operator's manual", "operators manual"],
    "MM": ["maintenance manual"],
    "LEGACY": ["legacy manual", "v1 manual", "legacy operator manual", "operator manual v1"],
    "ECN-1042": ["ECN-1042", "ECN 1042"],
    "ECN-1058": ["ECN-1058", "ECN 1058"],
    "ALARMS": ["alarm reference"],
    "REGISTER": ["component register"],
    "GLOSSARY": ["terminology glossary", "glossary"],
    "REVHIST": ["revision history"],
    "DWG-H01": ["hydraulic schematic", "hydraulic diagram", "hydraulic system diagram"],
    "DWG-E02": ["electrical schematic", "electrical diagram", "electrical system diagram"],
    "DWG-W03": ["wiring diagram", "instrumentation wiring diagram"],
    "HMI-HOME": ["home screen", "home screenshot"],
    "HMI-ALARMS": ["alarm list screen", "alarm screen", "alarms screenshot", "alarm screenshot"],
    "HMI-DIAG": ["diagnostics screen", "diagnostics screenshot", "diagnostic screenshot", "diagnostics page"],
    "CALREC": ["calibration record", "calibration appendix", "scanned appendix"],
    "CONFIG": ["configuration export", "config export", "configuration dump"],
    "FIELDNOTES": ["site survey notes", "field notes", "site visit notes", "field engineer notes"],
    "SDS": ["safety data sheet", "msds"],
    "TRAINING": ["training slide deck", "training slides", "slide deck", "training deck", "training material"],
}
ABBREV = {"XFMR": "TRANSFORMER", "XDCR": "TRANSDUCER", "PSU": "POWER SUPPLY"}
RATING = re.compile(r"\b\d+(?:\.\d+)?(?::\d+)?\s*(?:V|VDC|VAC|A|kW|mA)\b", re.I)
REV_RE = re.compile(r"\b(?:software\s+revision|sw\s*rev\.?|software\s+rev\.?|firmware(?:\s+rev(?:ision)?\.?)?|revision|rev\.?)\s*(\d+\.\d+(?:\.\d+)?)", re.I)


class Registry:
    def __init__(self):
        self.entities: dict[str, Entity] = {}
        self.id_index: dict[str, set] = defaultdict(set)
        self.phrases: dict[str, set] = defaultdict(set)
        self.decisions: list[dict] = []
        self.doc_entity: dict[str, str] = {}

    # ------------------------------------------------------------------ building
    def add_entity(self, entity_id, etype, name, kind=None, attrs=None, source=None) -> Entity:
        if entity_id in self.entities:
            return self.entities[entity_id]
        e = Entity(entity_id, etype, name, [], {**(attrs or {}), **({"kind": kind} if kind else {})})
        self.entities[entity_id] = e
        self._index(entity_id, entity_id, indexable=True)
        if name:
            self._index(name, entity_id, indexable=True)
        if source:
            e.attrs.setdefault("defined_in", source)
        return e

    def _index(self, label, entity_id, indexable=True):
        if not indexable:
            return
        if looks_like_id(label):
            self.id_index[norm(label)].add(entity_id)
        else:
            self.phrases[clean_text(label).lower()].add(entity_id)

    def add_alias(self, entity_id, label, sources, decision, reason, indexable=True, confidence=1.0):
        e = self.entities[entity_id]
        label = clean_text(label)
        if not label or label in ("—", "-"):
            return
        for a in e.aliases:
            if a["label"].lower() == label.lower():
                for s in sources:
                    if s not in a["sources"]:
                        a["sources"].append(s)
                return
        e.aliases.append(Alias(label, norm(label), list(sources), decision, reason, indexable).__dict__)
        if decision == "same_as":
            self._index(label, entity_id, indexable)
        self.decisions.append({"label": label, "entity": entity_id, "decision": decision, "reason": reason,
                               "sources": list(sources), "indexable": indexable, "confidence": confidence})

    def log(self, label, entity, decision, reason, sources, confidence=1.0, **extra):
        self.decisions.append({"label": label, "entity": entity, "decision": decision, "reason": reason,
                               "sources": sources, "confidence": confidence, **extra})

    # ------------------------------------------------------------------ lookup
    def lookup_id(self, token: str) -> set:
        return set(self.id_index.get(norm(token), set()))

    def resolve_label(self, label: str) -> str | None:
        ids = self.lookup_id(label) if looks_like_id(label) else set(self.phrases.get(clean_text(label).lower(), set()))
        return next(iter(ids)) if len(ids) == 1 else None

    def link(self, text: str, ocr: bool = False, seg_id: str | None = None) -> list[dict]:
        """Find entity mentions in text. Returns non-overlapping mentions."""
        mentions, taken = [], []

        def free(a, b):
            return all(b <= x or a >= y for x, y in taken)

        for m in re.finditer(r"(?<![A-Za-z0-9_])([a-z][a-z0-9]*(?:_[a-z0-9]+)+)(?![A-Za-z0-9_])", text):
            ents = self.phrases.get(m.group(1).lower(), set())
            if len(ents) == 1:
                mentions.append({"surface": m.group(1), "entity": next(iter(ents)), "start": m.start(1),
                                 "end": m.end(1), "how": "config_key", "confidence": 1.0})
            taken.append((m.start(1), m.end(1)))   # never re-read a snake_case key as an ID

        # document number + explicit revision ("AEG-OM-700 Rev 1") must win over the bare number
        for m in re.finditer(r"\b([A-Z]{2,4}(?:-[A-Z0-9]+)+)[ ,]+(?:Rev(?:ision)?\.?)\s*(\d+)\b", text):
            ents = self.phrases.get(f"{m.group(1)} rev {m.group(2)}".lower(), set())
            if len(ents) == 1 and free(m.start(), m.end()):
                mentions.append({"surface": m.group(0), "entity": next(iter(ents)), "start": m.start(),
                                 "end": m.end(), "how": "doc_number_with_revision", "confidence": 1.0})
                taken.append((m.start(), m.end()))
        # IDs written with a space instead of a hyphen ("PS 04A"); upper-case prefix only, index-checked
        for m in re.finditer(r"(?<![A-Za-z0-9])([A-Z]{1,4}) (\d{1,3}[A-Z]?)(?![A-Za-z0-9])", text):
            hits = self.lookup_id(m.group(1) + m.group(2))
            if len(hits) == 1 and free(m.start(), m.end()):
                mentions.append({"surface": m.group(0), "entity": next(iter(hits)), "start": m.start(),
                                 "end": m.end(), "how": "spaced_id", "confidence": 0.9})
                taken.append((m.start(), m.end()))
        for tok, a, b in id_tokens(text) if not ocr else self._ocr_tokens(text):
            hits = self.lookup_id(tok)
            how, conf = "exact_id", 1.0
            if hits and norm(tok) != tok.upper().replace("-", "").replace(".", "") and tok not in self.entities:
                how = "normalized_id"
            if not hits and tok.endswith("s") and tok[:-1][-1:].isdigit():   # plural "A17s"
                hits, how, conf = self.lookup_id(tok[:-1]), "plural_stripped", 0.95
            if not hits and ocr:
                cands = [(c, why, f) for c, why, f in ocr_candidates(tok) if self.id_index.get(c)]
                ents = {e for c, _, _ in cands for e in self.id_index[c]}
                if len(ents) == 1:
                    c, why, f = cands[0]
                    hits, how, conf = ents, "ocr_repair", f
                    self.log(tok, next(iter(ents)), "same_as", why, [seg_id] if seg_id else [], f, method="ocr_repair")
                elif len(ents) > 1:
                    self.log(tok, sorted(ents), "ambiguous", "OCR repair matched several IDs; left unlinked",
                             [seg_id] if seg_id else [], 0.0, method="ocr_repair")
            if len(hits) == 1 and free(a, b):
                eid = next(iter(hits))
                mentions.append({"surface": text[a:b], "entity": eid, "start": a, "end": b, "how": how,
                                 "confidence": conf})
                taken.append((a, b))
        low = text.lower()
        for phrase in sorted(self.phrases, key=len, reverse=True):
            if len(phrase) < 3:
                continue
            for m in re.finditer(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", low):
                a, b = m.start(), m.end()
                ents = self.phrases[phrase]
                if len(ents) == 1 and free(a, b):
                    mentions.append({"surface": text[a:b], "entity": next(iter(ents)), "start": a, "end": b,
                                     "how": "alias_phrase", "confidence": 0.9})
                    taken.append((a, b))
        for m in REV_RE.finditer(text):
            eid = f"SW-{m.group(1)}"
            if eid in self.entities and free(m.start(), m.end()):
                mentions.append({"surface": m.group(0), "entity": eid, "start": m.start(), "end": m.end(),
                                 "how": "revision_pattern", "confidence": 1.0})
                taken.append((m.start(), m.end()))
        return sorted(mentions, key=lambda x: x["start"])

    def _ocr_tokens(self, text):
        for m in re.finditer(r"(?<![A-Za-z0-9])([A-Z][A-Za-z0-9|]*(?:[.\-][A-Za-z0-9|]+)*)", text):
            tok = m.group(1).rstrip(".-")
            if len(norm(tok)) <= 12:
                yield tok, m.start(1), m.start(1) + len(tok)


# ---------------------------------------------------------------------- construction
def index_doc_numbers(reg: Registry, docs: dict) -> None:
    for num in {d.doc_number for d in docs.values() if d.doc_number}:
        same = [d for d in docs.values() if d.doc_number == num]
        current = [d for d in same if d.status != "superseded"] or same
        tgt = f"DOC:{current[0].doc_id}"
        reg._index(num, tgt)
        if len(same) > 1:
            reg.log(num, tgt, "same_as",
                    f"Doc number shared by {[d.doc_id for d in same]}; a bare number resolves to the current "
                    f"revision ({current[0].revision}); the superseded one needs an explicit revision.", ["manifest"])
        for d in same:
            if d.revision:
                reg._index(f"{num} {d.revision}", f"DOC:{d.doc_id}")
    reg._index("AEG-AL-701", "DOC:AEG-AL-701")


def registry_from_kb(kb: dict, docs: dict) -> Registry:
    """Rebuild the linker from a saved kb.json (used by the query layer)."""
    reg = Registry()
    for e in kb["entities"]:
        reg.add_entity(e["entity_id"], e["etype"], e["name"], None, e.get("attrs"))
        for a in e.get("aliases", []):
            if a["decision"] == "same_as":
                reg._index(a["label"], e["entity_id"], a.get("indexable", True))
        e2 = reg.entities[e["entity_id"]]
        e2.aliases = e.get("aliases", [])
    for d in docs.values():
        reg.doc_entity[d.doc_id] = f"DOC:{d.doc_id}"
    index_doc_numbers(reg, docs)
    reg.not_same = kb.get("not_same", [])
    return reg


def build_registry(docs: dict, segments: list[dict]) -> Registry:
    reg = Registry()
    by_doc = defaultdict(list)
    for s in segments:
        by_doc[s["doc_id"]].append(s)

    # 1. Component Register
    for s in by_doc["REGISTER"]:
        f = s["fields"]
        cid = f["Component ID (as printed)"]
        etype = "alarm" if re.fullmatch(r"A\d+", cid) else "component"
        kind = {"PLC-03": "controller", "HPU": "hydraulic_unit", "IV-21": "valve", "TB-7": "terminal_block",
                "Q1": "disconnect", "T1": "transformer"}.get(cid, "sensor" if cid.startswith("PS") else etype)
        reg.add_entity(cid, etype, f["Common Name"], kind, {"location": f.get("Location"), "status": f.get("Status")},
                       source=s["seg_id"])
        reg.log(cid, cid, "defined", "Component Register row", [s["seg_id"]])
        for al in (f.get("Known Aliases") or "").split(";"):
            if al.strip() and al.strip() != "—":
                reg.add_alias(cid, al.strip(), [s["seg_id"]], "same_as",
                              "Listed in Component Register 'Known Aliases'")

    # 2. Documents
    for d in docs.values():
        eid = f"DOC:{d.doc_id}"
        reg.add_entity(eid, "document", d.title, d.role, {"doc_id": d.doc_id, "revision": d.revision,
                                                         "status": d.status, "trust_tier": d.trust_tier})
        reg.doc_entity[d.doc_id] = eid
        for a in DOC_ALIASES.get(d.doc_id, []):
            reg.add_alias(eid, a, ["manifest"], "same_as", "Everyday name for this document")
    index_doc_numbers(reg, docs)
    reg.add_entity("DOC:AEG-AL-701", "document", "Electrical Alarm Reference (not in package)", "reference",
                   {"in_package": False})

    # 3. Software revisions
    for s in by_doc["REVHIST"]:
        rev = s["fields"]["Software Revision"]
        eid = f"SW-{rev}"
        reg.add_entity(eid, "software_revision", f"Software revision {rev}", "software_revision", source=s["seg_id"])

    # 4. Curated extras + decisions
    cur = yaml.safe_load((CURATED / "alias_decisions.yaml").read_text(encoding="utf-8"))
    for x in cur.get("extra_entities", []):
        reg.add_entity(x["entity_id"], x["etype"], x["name"], x.get("kind"), source="curated")
        for a in x.get("aliases", []):
            reg.add_alias(x["entity_id"], a, ["curated"], "same_as", "Curated name variant (see alias_decisions.yaml)")
    for dcs in cur.get("decisions", []):
        reg.add_alias(dcs["entity"], dcs["label"], dcs.get("evidence_hint", ["curated"]), dcs["decision"],
                      " ".join(dcs["reason"].split()), dcs.get("indexable", True), 0.9)
    reg.not_same = cur.get("not_same", [])

    # 5. Drawing nodes
    for doc_id in ("DWG-H01", "DWG-W03", "DWG-E02"):
        for s in by_doc[doc_id]:
            if s["kind"] == "node":
                s["fields"]["entity"] = resolve_node(reg, s, doc_id)
    return reg


def resolve_node(reg: Registry, seg: dict, doc_id: str) -> str:
    label = seg["text"]
    ocr = seg["method"] == "ocr"
    known = [m for m in reg.link(label, ocr=ocr, seg_id=seg["seg_id"])
             if reg.entities[m["entity"]].etype in ("component", "alarm", "condition")]
    known_ids = sorted({m["entity"] for m in known})
    rest = label
    for m in sorted(known, key=lambda m: -m["start"]):
        rest = rest[:m["start"]] + " " + rest[m["end"]:]
    ratings = RATING.findall(rest)
    rest_clean = RATING.sub(" ", rest)
    parenthetical = re.findall(r"\(([^)]*)\)", rest_clean)
    rest_clean = re.sub(r"\([^)]*\)", " ", rest_clean)       # "(field device)", "(HCS Controller)"
    unknown_ids = [t for t, _, _ in id_tokens(rest_clean) if looks_like_id(t)]
    words = [ABBREV.get(w.upper(), w.upper()) for w in rest_clean.split()]
    rest_text = " ".join(words).strip()
    loc = [seg["seg_id"]]

    def ratings_note(eid):
        if ratings:
            reg.entities[eid].attrs.setdefault("ratings", []).extend(
                [{"rating": r, "source": seg["seg_id"]} for r in ratings])

    if len(known_ids) == 1 and unknown_ids:
        # e.g. "E-STOP SAFETY RELAY KA1": KA1 is a new, unregistered device inside the e-stop circuit
        parent, tok = known_ids[0], unknown_ids[-1]
        eid = tok.upper()
        reg.add_entity(eid, "component", label.title(), "unregistered",
                       {"part_of": parent, "drawing": doc_id, "in_register": False}, source=seg["seg_id"])
        reg.add_alias(eid, label, loc, "same_as", "Drawing node label")
        reg.log(label, eid, "new_entity", f"'{tok}' is not in the Component Register; created (flagged unregistered) "
                f"as part_of {parent} because the label also names {parent}", loc, 0.8, parent=parent)
        ratings_note(eid)
        return eid
    if len(known_ids) == 1:
        eid = known_ids[0]
        e = reg.entities[eid]
        name_words = set()
        for n in [e.name] + [a["label"] for a in e.aliases]:
            name_words |= {ABBREV.get(w, w) for w in re.findall(r"[A-Z0-9/]+", n.upper())}
        if not rest_text or set(words) <= name_words:
            why = "Drawing label = known ID"
            if rest_text:
                why += f" + words of its own name '{rest_text.title()}'"
            if parenthetical:
                why += f" + parenthetical {parenthetical}"
            if ratings:
                why += f" + rating {ratings}"
            reg.log(label, eid, "same_as", why, loc, min(m["confidence"] for m in known))
            ratings_note(eid)
            return eid
        sub_id = f"{eid}:{re.sub(r'[^A-Z0-9]+', '-', rest_text).strip('-')}"
        if sub_id not in reg.entities:
            reg.add_entity(sub_id, "component", label.title(), "sub_component",
                           {"part_of": eid, "drawing": doc_id}, source=seg["seg_id"])
            reg.add_alias(sub_id, label, loc, "same_as", "Drawing node label")
        reg.log(label, sub_id, "part_of",
                f"Label contains known ID {eid} plus descriptive words '{rest_text.title()}': treated as a part of "
                f"{eid}, not {eid} itself", loc, 0.85, parent=eid)
        ratings_note(sub_id)
        return sub_id
    # curated alias inside the label (e.g. "PRESSURE XDCR (field device)")
    for phrase in sorted(reg.phrases, key=len, reverse=True):
        if phrase and re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", label.lower()):
            ents = reg.phrases[phrase]
            if len(ents) == 1:
                eid = next(iter(ents))
                if reg.entities[eid].etype in ("component", "condition"):
                    reg.log(label, eid, "same_as", f"Label contains curated alias '{phrase}'", loc, 0.9)
                    return eid
    # unregistered ID-shaped token (e.g. KA1, J-14)
    toks = [t for t, _, _ in id_tokens(label) if looks_like_id(t)]
    if toks:
        tok = toks[-1]
        eid = tok.upper()
        # name = full label, so generic words ("Connector") never become a phrase alias on their own
        reg.add_entity(eid, "component", label.title(), "unregistered", {"drawing": doc_id, "in_register": False},
                       source=seg["seg_id"])
        reg.add_alias(eid, label, loc, "same_as", "Drawing node label")
        reg.log(label, eid, "new_entity", f"ID-shaped token '{tok}' is not in the Component Register; created and "
                f"flagged as unregistered", loc, 0.8)
        ratings_note(eid)
        return eid
    eid = f"{doc_id}:{re.sub(r'[^A-Z0-9]+', '-', label.upper()).strip('-')}"
    reg.add_entity(eid, "component", label.title(), "drawing_node", {"drawing": doc_id, "in_register": False},
                   source=seg["seg_id"])
    reg.add_alias(eid, label, loc, "same_as", "Drawing node label")
    reg.log(label, eid, "new_entity", "No register ID or alias matches this drawing label; created from the drawing",
            loc, 0.8)
    ratings_note(eid)
    return eid
