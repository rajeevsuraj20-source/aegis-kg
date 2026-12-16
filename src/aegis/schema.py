"""Intermediate knowledge representation for the Aegis package.

Four layers, each pointing back to the one below it:

    Document  -> one source file (identity, revision, applicability, trust tier)
    Segment   -> a located piece of a document (page/section, table row, slide,
                 JSON path, image box, drawing edge) with the extraction method and
                 a confidence. Segments are the unit of provenance.
    Entity    -> a real-world thing (component, alarm, document, revision, procedure)
                 with every alias seen and WHY it was attached.
    Claim     -> one atomic statement (subject, predicate, value, scope) with one or
                 more Evidence records (segment + verbatim quote).
    Relation  -> a claim whose value is another entity (connects_to, superseded_by...).
    Conflict  -> a typed record linking claims that disagree, with an explanation.

Nothing is ever overwritten: two sources that disagree produce two claims plus a
Conflict record. Version scope lives on the claim (`scope`), so "180 bar before
3.2" and "200 bar from 3.2" are two valid claims, not a contradiction.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class Document:
    doc_id: str
    path: str
    format: str
    title: str
    doc_number: Optional[str]
    revision: Optional[str]
    applies_to: dict
    status: str            # current | superseded | observation | unreviewed | noise
    trust_tier: int        # 1 (most authoritative) .. 9 (noise)
    role: str
    superseded_by: Optional[str] = None
    known_gaps: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Segment:
    seg_id: str
    doc_id: str
    locator: dict          # e.g. {"page": 1, "section": "4.3"} or {"sheet": "Components", "row": 5}
    kind: str              # heading | paragraph | bullet | table_row | kv | label | edge | node | note
    text: str
    method: str            # native_text | structured | ocr | vector_geometry | manual_annotation
    confidence: float = 1.0
    fields: dict = field(default_factory=dict)   # structured payload (row cells, edge ends, ...)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Alias:
    label: str
    normalized: str
    sources: list          # doc_ids where this label was seen / declared
    decision: str          # same_as | part_of | related_to | not_same
    reason: str
    indexable: bool = True  # False for labels too generic to link automatically ("the unit")


@dataclass
class Entity:
    entity_id: str
    etype: str             # component | alarm | document | software_revision | procedure | config_key | site
    name: str
    aliases: list = field(default_factory=list)
    attrs: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Evidence:
    seg_id: str
    doc_id: str
    locator: dict
    quote: str             # verbatim substring of the segment text
    method: str
    confidence: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Claim:
    claim_id: str
    subject: str           # entity_id
    predicate: str
    value: Any
    unit: Optional[str] = None
    scope: dict = field(default_factory=dict)   # sw_rev_min / sw_rev_max_exclusive / sensor / site / population
    status: str = "current"   # current | historical | superseded | planned | observed | unverified | excluded
    evidence: list = field(default_factory=list)
    trust_tier: int = 2
    rule: str = ""         # id of the extraction rule that produced it
    confidence: float = 1.0
    note: Optional[str] = None
    data: dict = field(default_factory=dict)   # structured payload: thresholds, edge type, precondition key...

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


@dataclass
class Conflict:
    conflict_id: str
    kind: str              # version_scoped | superseded | low_trust_disagreement | scope_ambiguity | contradiction
    subject: str
    predicate: str
    claim_ids: list
    explanation: str
    resolution: str        # how the query layer should present it

    def to_dict(self) -> dict:
        return asdict(self)


# Predicate vocabulary (documented so the query layer and README share one list).
PREDICATES = {
    "name": "Official name of the entity",
    "location": "Physical location (component register)",
    "lifecycle_status": "Active / Superseded (component register)",
    "register_note": "Free-text note in the component register",
    "function": "What the component does",
    "startup_precondition": "Condition that must hold before starting the subject",
    "normal_operating_pressure": "Normal discharge pressure (setpoint)",
    "setpoint_change": "A documented change of a setpoint (from -> to, by which document)",
    "alarm_name": "Short name of an alarm",
    "alarm_condition": "Triggering condition of an alarm (structured threshold in fields)",
    "alarm_panel_indication": "Panel colour for an alarm",
    "alarm_possible_cause": "One possible cause of an alarm",
    "alarm_required_action": "Required operator action for an alarm",
    "alarm_persistence_action": "Action required when an alarm persists beyond a duration",
    "procedure_step": "Step of a named procedure",
    "reset_prohibition": "Condition under which the subject must not be reset",
    "superseded_by": "Relation: subject replaced by value",
    "introduced_by": "Relation: subject introduced by document",
    "not_same_as": "Explicit statement that two identifiers are different things",
    "connects_to": "Relation from a drawing (edge type in fields)",
    "release_date": "Effective / release date of a software revision",
    "change_summary": "What changed in a software revision",
    "related_documents": "Documents tied to a revision",
    "doc_field": "Header field of a controlled document (title, status, effective...)",
    "config_value": "Value of a key in the machine configuration export",
    "maps_to": "A configuration key's meaning in document terminology",
    "observed_value": "Value shown on an HMI screen / record for one unit",
    "calibration_record": "Calibration point / date from a calibration record",
    "calibration_interval": "Recalibration interval",
    "field_observation": "Informal observation from field notes",
    "applicability_note": "Statement limiting which units a change applies to",
    "rated_voltage": "Electrical rating stated on a drawing / register",
    "definition": "Glossary definition",
    "interchangeable_with": "Whether two parts are drop-in replacements",
    "requires_firmware": "Minimum controller firmware for a component",
    "signal_type": "Electrical signal type of a sensor",
    "alarm_note": "Additional documented behaviour of an alarm",
    "alarm_sensor_reference": "Which sensor an alarm condition is evaluated against (version-scoped)",
    "alarm_persistence_procedure": "Procedure referenced for a persisting alarm",
    "threshold_unchanged": "Statement that thresholds were NOT changed by a document",
    "reset_permitted_condition": "Condition under which reset is allowed",
    "reset_rationale": "Why a reset restriction exists",
    "reset_required_action": "What to do before a reset",
    "documented_elsewhere": "Content explicitly delegated to a document not in the package",
    "missing_reference": "A cross-reference to a section/document that is not in the package",
    "glossary_gap": "A term the glossary says it does not cover",
    "observed_label": "Identifier exactly as printed on a screen/label, with its resolution",
    "configuration_note": "Site/line-specific configuration statement",
    "coverage_note": "Statement about what a document does / does not cover",
    "related_to": "Loose relation stated by a note or label",
    "drawing_note": "Free-text annotation on a drawing",
    "doc_revision_mismatch": "A cross-reference cites a different revision than the one in the package",
    "references": "Document cross-reference",
    "usage_warning": "Instruction not to use / compare against a given figure",
}
