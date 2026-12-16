# Aegis Knowledge Ingestion Challenge

A pipeline that turns the 20-file Aegis Series-7 HCS documentation package into a
provenance-preserving knowledge base, plus a query interface that answers questions with
evidence. When the sources disagree, set a version scope, or say nothing, the answer says
so too.

```
./run_all.sh                                   # ingest -> build KB -> evaluate -> tests  (~10 s)
PYTHONPATH=src python -m aegis.query.cli "Is PS-04 the same as PS-40?"
PYTHONPATH=src python -m aegis.query.server    # web UI on http://127.0.0.1:8000
```

| Result (details in `out/eval_report.md`) | Value |
|---|---|
| 23 official questions: pass / status / key facts / required citations | 23/23 · 100% · 100% · 100% |
| Unanswerable questions correctly declined (Q19–Q23), false abstentions | 5/5, 0 |
| 12 held-out questions written before the query engine | 12/12 pass |
| Evidence quotes that are verbatim substrings of their source segment | 100% (checked at build and at answer time) |
| Hand audit of 30 random claims (precision) | 29 correct, 1 partially correct, 0 wrong |
| Hand-listed key facts present in the KB (recall) | 35/35 |
| Drawing connectivity, all three drawings (edge precision / recall) | 100% / 100% (21 edges) |
| Identifier resolution incl. 6 must-not-merge cases | 32/32, 0 false merges |

The official questions were visible while I designed the query intents, so the 100% there
shows that the pipeline works end to end. It does not show that it generalises; the
held-out set and the component tests are the better signal (see *Evaluation*).

---

## 1. Architecture

```
 data/raw/aegis-dataset/  20 files, 8 formats         data/curated/  human decisions + reasons
            │                                          manifest.yaml        trust tier, revision
            │                                          alias_decisions.yaml non-obvious identities
            ▼                                          config_key_map.yaml  JSON key -> doc term
 ┌─ Step 2  INGEST  src/aegis/ingest ───────────────────────────────────┐
 │ pdf_text    born-digital PDF: chars, fonts, coords, ruled tables, KV │
 │ pdf_scan    pdfimages -> deskew -> Tesseract (word confidences)      │
 │ pdf_vector  drawing operators: boxes, coloured lines, legend         │
 │ images      HMI screenshots + electrical PNG: OpenCV geometry + OCR  │
 │ structured  HTML DOM, XLSX rows, DOCX, PPTX shapes, JSON paths       │
 └──────────────────────────────────────────────────────────────────────┘
            │  out/segments.jsonl  313 segments: text, locator, method, confidence
            ▼
 Step 5  RESOLVE    register + docs + revisions + drawing nodes -> 85 entities,
            │       alias index, OCR-aware ID repair, decision log
            ▼
 Step 4  EXTRACT    15 rule families -> 336 claims, each with a verbatim quote
            ▼
 Step 6  CONFLICTS  version_scoped | low_trust | scope_ambiguity | stale_ref | ...
            │  out/kb.json  documents, entities, claims, conflicts, mentions
            ▼
 Step 7  QUERY      link question -> route intent -> select claims -> cite -> unknowns
            │       CLI (cli.py) · web UI (server.py) · JSON API /ask?q=
            ▼
 Step 8  EVAL       gold + held-out + probes + component tests -> out/eval_report.md
```

Each stage writes a file that the next stage reads (`segments.jsonl` → `kb.json` → answers).
Any stage can be inspected, diffed, or re-run on its own.

## 2. Intermediate representation

Defined in `src/aegis/schema.py`. There are five record types, and each one points back to the
record below it:

| Record | Holds | Why |
|---|---|---|
| **Document** | id, file, doc number, revision, `applies_to` (software range), status (current / superseded / observation / unreviewed / noise), **trust tier** 1–9 | Trust and applicability belong to the source, so every claim inherits them |
| **Segment** | located piece of text: `locator` (page + section, sheet + row, DOM path, slide + shape, JSON path, pixel bbox, drawing coordinates), `kind`, `method` (native_text / structured / ocr / vector_geometry), `confidence` | Segments are the unit of provenance; a citation is always "this exact text at this exact place" |
| **Entity** | canonical id, type, name, **aliases each with sources, decision and reason** | Identity decisions are data that a reviewer can audit, not code paths |
| **Claim** | `subject, predicate, value, unit`, **`scope`** (sw_rev_min / sw_rev_max_exclusive / sensor / site), **status**, evidence[ ], trust tier, extraction rule id, confidence, structured `data` | Atomic and scoped, so "180 bar before 3.2" and "200 bar from 3.2" are both true |
| **Conflict** | kind, claim ids, explanation, how the answer layer must present it | Disagreement is recorded explicitly; nothing is overwritten |

Example claim (from `out/claims.jsonl`):

```json
{"subject": "HPU", "predicate": "normal_operating_pressure", "value": 180.0, "unit": "bar",
 "scope": {"sw_rev_max_exclusive": "3.2", "sensor": "PS-04"}, "status": "current", "trust_tier": 2,
 "rule": "PRS-value", "confidence": 1.0,
 "evidence": [{"seg_id": "OM#023", "doc_id": "OM", "locator": {"page": [1, 2], "section": "5"},
   "quote": "On revisions prior to 3.2, normal discharge pressure was 180 bar, measured by the original PS-04 sensor.",
   "method": "native_text", "confidence": 1.0}]}
```

The 180 bar claim has status `current`, not `historical`. ECN-1042 says PS-04 "remains installed
and supported" on pre-3.2 units, so 180 bar is still the correct value for those units. The
version lives in the scope. `historical` is used only where a source says so ("for historical
comparison only").

**Trust tiers** (`data/curated/manifest.yaml`): 1 change notice · 2 current controlled document
· 3 single-unit machine data / record (config export, HMI screenshots, calibration record) ·
4 training · 5 superseded · 6 unreviewed field notes · 9 noise (SDS: ingested, never used).

## 3. Extraction pipeline: deterministic vs model-based

| Step | Method | Deterministic? | Why |
|---|---|---|---|
| Born-digital PDF text, fonts, coordinates | pdfplumber | yes | The characters are exact. Layout rules split headings, bullets, steps, warnings and KV header fields, and re-join a paragraph cut by a page break (OM §5 spans pages 1–2) |
| Ruled tables incl. multi-line cells (alarm reference) | pdfplumber table finder, header row → field names | yes | 12/12 cells correct; footnote `*` kept and linked |
| Symbol-font glyphs (`→` decoded as `ﬁ`) | repair by font name, not string replace | yes | Otherwise the ECN title reads "PS-04 fi PS-04A" |
| Scanned PDF | `pdfimages` (lossless) → projection-profile deskew (found 1.7°) → Tesseract LSTM | geometry yes, OCR **model** | Per-paragraph confidence = *minimum* word confidence, so one bad word is never averaged away |
| Hydraulic & wiring drawings | PDF vector operators: filled shapes = nodes, stroked lines = edges, endpoints snapped to boxes, line colour matched to the legend by exact RGB | yes | Topology exists only as geometry; text order is meaningless here (pdfplumber even merges "PS-04A" and "IV-21" into one text line) |
| Electrical PNG | OpenCV: boxes by fill colour, wires = thin connected components, text blobs rotated level by projection search, then Tesseract | geometry yes, OCR **model** | Recovers the rotated, low-contrast "TB-7 REF: PRESSURE XDCR LOOP" label |
| HMI screenshots | panels by contour, OCR at 2×, low-confidence words re-read at 3× with Otsu, rows by y, cells by x-gap, table header detection | geometry yes, OCR **model** | Dark theme, right-aligned values offset from labels |
| HTML / XLSX / DOCX / PPTX / JSON | BeautifulSoup, openpyxl, python-docx, python-pptx, json | yes | The format already carries its structure |
| Claim extraction | 76 named rules (about 55 regular expressions plus table/field mappings) in 15 families (`extract/rules.py`) | yes | Small corpus. Each rule is testable and every claim must quote its segment. Rules match language patterns ("X is replaced by Y", "prior to <rev>", "If <alarm> persists for more than N seconds"), not question wording |
| Config key → doc term, alias judgements | curated YAML with reasons | human | "threshold" in `sensor_ps04a_threshold_bar` is a trap; a wrong automatic guess would silently corrupt answers |
| Answering | intent routing + templates over claims | yes | The brief asks for the agent to be the easy part. Every sentence is traceable to claims |

**No LLM is used anywhere.** This is a choice, not a limitation of the design: an LLM could
plug in at two points without changing the representation. (a) A claim *proposer* for prose,
where the output is accepted only if it validates against the predicate vocabulary and its
quote is a verbatim substring of the segment (the same grounding check already enforced in
`kb/build.py`). (b) An answer *phraser* constrained to the selected claim ids.

## 4. Entity resolution: rules and non-obvious decisions

Rules (`resolve/ids.py`, `resolve/registry.py`):

1. **Normalise IDs** by upper-casing and removing punctuation (`P.S.04-A`, `PS-04A`, `ps04a` → `PS04A`). Then match exactly against register IDs and aliases.
2. **No fuzzy matching on normal text.** `PS04` and `PS40` are one transposition apart and are different sensors.
3. **OCR-aware repair, on OCR segments only.** Map Tesseract's confusions (l/I/| → 1, O → 0) or drop one inserted confusable glyph. Accept the repair only if it gives exactly one known ID, and log it with lower confidence (`Al7`→A17, `Al19`→A19, `Ql`→Q1, `AEG-DWG-E0O2`→E02). Without the repair, 1 of 4 HMI alarm rows reads correctly; with it, 4 of 4.
4. A bare document number resolves to the **current** revision (`AEG-OM-700` → Rev 4). `AEG-OM-700 Rev 1` resolves to the superseded v1.
5. **Drawing labels:** a known ID plus only its own name, a parenthetical or ratings means `same_as` (`CONTROL XFMR T1 480:120V` → T1, rating kept). A known ID plus other words means a **new part-of entity** (`IV-21 SOLENOID`, `IV-21 VALVE DRIVER`, `PLC-03 I/O RACK`). An unknown ID-shaped token means a new entity flagged unregistered (`KA1`, `J-14`).

| Decision | Outcome | Justification |
|---|---|---|
| PS-04 vs PS-04A | **different**, linked `superseded_by` (from 3.2) | ECN-1042: replaced, "not a form-fit-function replacement", needs firmware ≥ 3.2; separate register rows; same location, so successive parts for one role |
| PS-04 vs PS-40 | **different**, `not_same_as` | Register: PS-40 is in the coolant loop on Skid B, "NOT related … do not confuse"; config: "do not map to sensor_ps04a_* keys" |
| `P.S.04-A` (diagnostics screen) | = PS-04A | Normalises to PS04A, a register alias; the screen notes it shows the tag "as printed on the physical unit label" |
| `PRESSURE XDCR` (wiring diagram) | = PS-04A | Two independent sources: the W03 note and the register's TB-7 row ("PS-04A signal loop") |
| Hydraulic Power Pack / HP unit / Hydraulic Unit | = HPU | Register aliases; the glossary omits two of them but says absence ≠ different |
| "hydraulic pack" / "the unit" (slides) | = HPU; "the unit" **not indexed** | Slide says "same thing", but "the unit" is too generic to auto-link ("unit label", "Aegis units") |
| `sensor_ps04a_threshold_bar` | = normal operating pressure setpoint, **not** an alarm threshold | 200 = OM §5 value for ≥ 3.2; same applicability block; the alarm limits are separate keys (150 = A17, 220 = A18) |
| Emergency stop circuit vs relay KA1 | different (`part_of`) | KA1 is one device in the circuit |

Every decision, automatic or curated, is written to `out/alias_decisions.json` with its reason
and evidence.

## 5. Conflicts and version-scoped facts

`kb/conflicts.py` compares claims with the same (subject, predicate) pairwise and classifies
each disagreement (first match wins):

| Kind | Rule | Found in this package |
|---|---|---|
| `version_scoped` | software ranges don't overlap: both true | 200 bar (≥ 3.2, PS-04A) vs 180 bar (< 3.2, PS-04), across OM, ECN-1042, revision history, config, calibration record, legacy manual |
| `low_trust_disagreement` | one side is tier 6 / unverified | Field notes: "about 175 bar" on Line 4, uncalibrated gauge, revision unknown, undated |
| `superseded` | one side from a superseded doc | (legacy manual vs current: same values, so no record was needed) |
| `scope_ambiguity` | a population qualifier that the other sources express only as a revision | ECN-1042: the higher setpoint is for "Series-7 units manufactured after 2024"; every other source scopes 200 bar by revision only |
| `stale_cross_reference` | cites an older revision than the package holds | Revision history lists OM Rev 3 / MM Rev 2; the package has Rev 4 / Rev 3 |
| `contradiction` | none of the above | none found (reported if it ever occurs) |

Additional gap records: Section 8 (manual bleed) is referenced by OM and MM but missing.
Alarms A01–A16 / A20–A34 live in AEG-AL-701, which is not supplied. The calibration interval
is *explicitly* unspecified (stored as a claim with status `explicitly_unspecified`, which is
different from "no data").

## 6. Provenance

Every claim carries ≥ 1 evidence record: `seg_id, doc_id, locator, quote, method, confidence`.
`kb/build.py` refuses to write the KB if any quote is not a verbatim substring of its segment.
The answer layer cites evidence as `[n]`, and each `[n]` lists the document title, number and
revision, the precise locator (page + section / sheet + row / slide + shape / JSON path /
pixel bbox / drawing coordinates), the extraction method and confidence, the trust tier, and
the claim status.

## 7. Query interface

`Engine.ask(question)` returns:

```
answer, status, confidence (+label), claims[], evidence[] (with locators and quotes),
conflicts[] (kind, explanation, handling), unknowns[], entities[]
```

Statuses: `answered`, `answered_with_caveats`, `not_found`, `not_determinable`,
`false_premise`, `out_of_scope`, `retrieval_only` (BM25 passages, explicitly marked
unverified).

The question is linked with the same resolver as the sources, so "HCS controller", "P.S.04-A"
and `sensor_ps04a_threshold_bar` resolve identically. It is then routed to one of about 20
intents (identity, preconditions, version history, connectivity, persistence action, reverse
threshold lookup, config mapping, document diff, false-premise check, and so on). Interfaces:
CLI (`--json` available), a web UI, and a JSON endpoint `/ask?q=`.

**Confidence** = noisy-OR over the distinct documents that support the main statement, where
each document contributes `trust weight × extraction confidence`. Trust weights by tier: 1.0,
0.95, 0.85, 0.6, 0.3, 0.3. The total is ×0.9 when caveats apply, and capped at 0.99.
Declined answers report confidence in the absence: 0.9 when the subject entity resolved, 0.6
otherwise.

## 8. Evaluation

`eval/run_eval.py` scores three question sets and six component tests, and writes
`out/eval_report.md`, `out/eval_results.json` and `out/answers_official.md` (full transcripts).

* **Per-answer checks:** status allowed by the gold file; key facts present; forbidden strings
  absent (hallucination guard); required documents cited (citation recall); cited documents
  relevant (citation precision); every quote verbatim (grounding).
* **Abstention:** precision/recall of declining over the whole set.
* **Held-out set** (12, written before the engine): paraphrases and transfers (P04A, A18, A05
  in a missing document, revision 3.1, MTBF of PS-04A, …). Its gold lists only required
  documents, so its 61% citation precision counts corroborating sources as imprecise; it is a
  lower bound.
* **Dev probes** (12): ad-hoc questions I tried after the engine existed. 9 of the 14 I tried
  first failed: 7 of the first 12 (e.g. "What is PS-04A?", "Is PS-04A compatible with firmware
  3.1?", "flash point of the fluid"), then "weather in Kochi" and "warranty on the HPU", which
  returned irrelevant passages instead of `not_found`. Each was fixed with a generic intent or
  rule, not a per-question rule, and 12 of them are kept as a regression set.
* **Component tests:**

| Stage | Result |
|---|---|
| Scanned page OCR, character error rate | 0.2% raw → 0.1% after deskew (1.7°); all 4 "PS-04A" read exactly |
| HMI label/value pairs | 14/14 |
| HMI alarm rows (tag, state, time) | 1/4 raw OCR → 4/4 after OCR-aware ID repair |
| Alarm table cells | 12/12 |
| Drawing edges H01 / E02 / W03 | 9/9, 7/7, 5/5 (precision and recall 100%); H01 line types 4/4 |
| ID resolution (32 cases, 6 negative) | 32/32, 0 false merges. The first run was 30/32; the test found "PS 04A" (space) and "AEG-OM-700 Rev 1" (revision ignored), both fixed |
| Claim precision (hand audit, 30 random) | 29 correct + 1 partially correct (MM "do not operate with panel removed" filed as a *start* precondition) |
| Claim recall (35 hand-listed facts) | 35/35 |

## 9. Loss and confidence analysis

Where information is lost, how much was measured, and how it shows up in answers:

| Stage | Loss mechanism | Measured | Mitigation / exposure |
|---|---|---|---|
| Scan OCR | skew, noise | CER 0.2% → 0.1%; min word conf per paragraph 0.77–0.96 | claim confidence = segment min confidence; answers say "OCR of a scanned, uncontrolled copy" |
| HMI OCR | font confuses `1` with `l` | 3/4 alarm tags misread raw | closed-vocabulary repair, logged at 0.6–0.75 confidence; never applied to clean text |
| Electrical PNG OCR | small bold text | doc number read `E0O2`, `Q1` read `Ql`; one box label conf 0.53 | repair against known IDs; ingest report flags the doc number mismatch |
| Raster topology | crossing lines | 2 crossing wires join the same pair of boxes here, so no loss | >2 boxes touched → pairwise edges at 0.4 confidence + flag |
| Vector topology | legend semantics | PLC-03–HPU line is drawn grey ("hydraulic fluid path") | plausibility rule: a controller has no fluid port, so the edge is reported as "type uncertain" |
| Layout → segments | paragraph split across pages | OM §5 | re-joined; locator records both pages |
| Claim extraction | rules miss unanticipated phrasing | recall 35/35 on listed facts; unknown on unlisted ones | BM25 fallback returns passages marked unverified, never a fabricated claim |
| Subject inference | "the unit", section-title subjects | 1 partially-correct claim in audit | `data.subject_inferred`, confidence ×0.9 |
| Curated mappings | human error | all 16 config mappings carry a reason | answers say the mapping is curated |
| Scope | population vs revision | 1 scope_ambiguity | surfaced as a caveat and an unknown, never resolved silently |

Calibration on this small set: all 23 official answers pass and 21 are "high" confidence. The
two "medium" ones are the slide-deck answer (tier-4 evidence) and the 400 V question (no
entity resolved). With n = 23 this shows confidence is not *inversely* related to
correctness, not that it is well calibrated.

## 10. What I chose not to do (and why)

* **No vector database / embeddings.** With 313 segments, exact entity linking plus structured
  claims beats semantic similarity, and similarity would happily equate PS-04 with PS-40. BM25
  remains as an explicitly-unverified fallback.
* **No LLM in the critical path** (see §3 for where it would plug in). Every answer here is
  reproducible byte-for-byte and auditable.
* **No graph database.** `kb.json` with in-memory indexes is enough at this size; the claim
  table maps 1:1 to a relational schema or RDF if it grows.
* **No automatic resolution of the scope ambiguity or the field-note discrepancy.** Picking a
  side would be exactly the silent guess the brief forbids.
* **No fine-tuned OCR.** Tesseract + deskew + closed-vocabulary repair reached the measured
  error rates above. A layout model (e.g. a document-AI service) would be the next step for
  messier scans.
* **The SDS is not mined.** It is ingested and searchable but excluded from answers by tier.
  Asking about it returns `out_of_scope` with a pointer instead of an answer.

## 11. Limitations / next steps

* The intents were designed with the official questions visible. Expect misses on very
  different phrasings; these degrade to `retrieval_only` or `not_found`, not to wrong answers.
* Claim rules are tuned to this corpus's phrasing. For a larger corpus I would add an LLM
  claim proposer behind the existing grounding and schema validation, and measure it with the
  same audit.
* Every gold expectation was written by one person; a second annotator would make the
  numbers more trustworthy.
* The web UI is a local development server (no authentication).

## 12. Repository layout

```
data/raw/aegis-dataset/     the 20 source files, untouched
data/curated/               manifest.yaml, alias_decisions.yaml, config_key_map.yaml
src/aegis/schema.py         representation
src/aegis/ingest/           one module per format family + run.py
src/aegis/resolve/          ids.py (normalisation, OCR repair), registry.py (entities, linker)
src/aegis/extract/rules.py  claim rules
src/aegis/kb/               build.py, conflicts.py
src/aegis/query/            engine.py, cli.py, server.py
eval/                       gold.yaml, heldout_questions.yaml, dev_probes.yaml, component_tests.py,
                            claim_audit.yaml, ground_truth/, run_eval.py
tests/                      pytest regression tests
out/                        generated: segments, kb, claims, decisions, eval report, transcripts
docs/                       architecture report (PDF), task statement, questions
```

### How to change it live

* **New alias:** add an entry to `data/curated/alias_decisions.yaml`, then rebuild (`python -m aegis.kb.build`).
* **New claim pattern:** add a regex in `Extractor.sentence_rules` with a new rule id; the grounding check runs automatically.
* **New question type:** add a route regex and an `h_<intent>` handler in `query/engine.py`, then add the question to `eval/dev_probes.yaml`.

## Setup

Python ≥ 3.10, plus the system packages `tesseract-ocr` and `poppler-utils` (see
`requirements.txt` for macOS/Windows notes).

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh
```
