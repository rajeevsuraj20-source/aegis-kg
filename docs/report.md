# Aegis Knowledge Ingestion Challenge — Architecture and Results Report

<div class="subtitle">Report generated 2026-12-16 from the current build (<code>docs/build_report.py</code>). Source code, data decisions and generated outputs are in the repository.</div>

## Overview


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


<div class="pb"></div>

## Appendix A — Evaluation report


Generated by `eval/run_eval.py`. Gold expectations: `eval/gold.yaml` (the 23 official questions) and `eval/heldout_questions.yaml` (12 paraphrase/transfer questions written before the query engine) and `eval/dev_probes.yaml` (12 ad-hoc probes used to find failure modes during development; a regression set, not a generalisation measure).

**Reading these numbers.** The 23 official questions were visible while the intents were designed, so 100% there shows the pipeline works end to end, not that it generalises. The held-out set is the better signal, and it is small (12) and written by the same person. Held-out gold lists only the documents an answer *must* cite (no `may_cite`), so its citation precision counts every corroborating source as imprecise and is a lower bound.

### Official questions (n=23)

| metric | value |
|---|---|
| pass rate (all checks) | 100% |
| status accuracy | 100% |
| key-fact recall | 100% |
| citation recall (required docs cited) | 100% |
| citation precision (cited docs relevant) | 100% |
| forbidden / hallucinated content | 0 |
| evidence quotes verbatim in source | 100% |
| abstention precision / recall | 100% / 100% |
| false abstentions | 0 |
| mean confidence | 0.914 |
| mean latency | 1.9 ms |

By category:

| category | n | pass | status | facts | cite R | cite P |
|---|---|---|---|---|---|---|
| cross_document | 1 | 100% | 100% | 100% | 100% | 100% |
| diagram | 1 | 100% | 100% | 100% | 100% | 100% |
| entity_resolution | 4 | 100% | 100% | 100% | 100% | 100% |
| lookup | 2 | 100% | 100% | 100% | 100% | 100% |
| procedure | 3 | 100% | 100% | 100% | 100% | 100% |
| provenance | 1 | 100% | 100% | 100% | 100% | 100% |
| table | 2 | 100% | 100% | 100% | 100% | 100% |
| unanswerable | 5 | 100% | 100% | 100% | 100% | 100% |
| version_conflict | 4 | 100% | 100% | 100% | 100% | 100% |

Confidence vs. outcome:

| confidence | n | pass rate |
|---|---|---|
| high (>=0.85) | 21 | 100% |
| medium (0.6-0.85) | 2 | 100% |

Per question:

| id | intent | status | facts | cite R | cite P | conf | pass |
|---|---|---|---|---|---|---|---|
| Q1 | preconditions | answered | 100% | 100% | 100% | 0.99 | yes |
| Q2 | pressure | answered_with_caveats | 100% | 100% | 100% | 0.9 | yes |
| Q3 | alarm_info | answered | 100% | 100% | 100% | 0.99 | yes |
| Q4 | identity | answered | 100% | 100% | 100% | 0.99 | yes |
| Q5 | introduced_by | answered | 100% | 100% | 100% | 0.99 | yes |
| Q6 | connectivity | answered_with_caveats | 100% | 100% | 100% | 0.855 | yes |
| Q7 | persistence | answered | 100% | 100% | 100% | 0.99 | yes |
| Q8 | reset | answered_with_caveats | 100% | 100% | 100% | 0.9 | yes |
| Q9 | history | answered | 100% | 100% | 100% | 0.99 | yes |
| Q10 | reverse_threshold | answered | 100% | 100% | 100% | 0.99 | yes |
| Q11 | attribute | answered | 100% | 100% | 100% | 0.95 | yes |
| Q12 | doc_diff | answered | 100% | 100% | 100% | 0.6 | yes |
| Q13 | screenshot_id | answered | 100% | 100% | 100% | 0.99 | yes |
| Q14 | revision_info | answered | 100% | 100% | 100% | 0.95 | yes |
| Q15 | config_mapping | answered | 100% | 100% | 100% | 0.99 | yes |
| Q16 | applicability | answered_with_caveats | 100% | 100% | 100% | 0.9 | yes |
| Q17 | identity | answered | 100% | 100% | 100% | 0.95 | yes |
| Q18 | history | answered_with_caveats | 100% | 100% | 100% | 0.9 | yes |
| Q19 | attribute | not_found | 100% | 100% | 100% | 0.9 | yes |
| Q20 | attribute | false_premise | 100% | 100% | 100% | 0.9 | yes |
| Q21 | approver | not_found | 100% | 100% | 100% | 0.9 | yes |
| Q22 | attribute | not_found | 100% | 100% | 100% | 0.9 | yes |
| Q23 | compatibility | not_determinable | 100% | 100% | 100% | 0.6 | yes |

### Heldout questions (n=12)

| metric | value |
|---|---|
| pass rate (all checks) | 100% |
| status accuracy | 100% |
| key-fact recall | 100% |
| citation recall (required docs cited) | 100% |
| citation precision (cited docs relevant) | 61% |
| forbidden / hallucinated content | 0 |
| evidence quotes verbatim in source | 100% |
| abstention precision / recall | 100% / 100% |
| false abstentions | 0 |
| mean confidence | 0.943 |
| mean latency | 1.0 ms |

By category:

| category | n | pass | status | facts | cite R | cite P |
|---|---|---|---|---|---|---|
| alias | 2 | 100% | 100% | 100% | 100% | 100% |
| diagram | 1 | 100% | 100% | 100% | 100% | 100% |
| lookup | 4 | 100% | 100% | 100% | 100% | 42% |
| mapping | 1 | 100% | 100% | 100% | 100% | 50% |
| unanswerable | 3 | 100% | 100% | 100% | 100% | 67% |
| version | 1 | 100% | 100% | 100% | 100% | 20% |

Confidence vs. outcome:

| confidence | n | pass rate |
|---|---|---|
| high (>=0.85) | 12 | 100% |

Per question:

| id | intent | status | facts | cite R | cite P | conf | pass |
|---|---|---|---|---|---|---|---|
| H1 | attribute | answered | 100% | 100% | 50% | 0.99 | yes |
| H2 | alarm_info | answered | 100% | 100% | 33% | 0.99 | yes |
| H3 | identity | answered | 100% | 100% | 100% | 0.95 | yes |
| H4 | identity | answered | 100% | 100% | 100% | 0.95 | yes |
| H5 | reverse_threshold | answered | 100% | 100% | 50% | 0.99 | yes |
| H6 | pressure | answered_with_caveats | 100% | 100% | 20% | 0.9 | yes |
| H7 | attribute | not_found | 100% | 100% | 0% | 0.9 | yes |
| H8 | approver | not_found | 100% | 100% | 100% | 0.9 | yes |
| H9 | alarm_info | not_found | 100% | 100% | 100% | 0.9 | yes |
| H10 | connectivity | answered | 100% | 100% | 100% | 0.95 | yes |
| H11 | config_mapping | answered | 100% | 100% | 50% | 0.99 | yes |
| H12 | reset | answered_with_caveats | 100% | 100% | 33% | 0.9 | yes |

### Dev_probes questions (n=12)

| metric | value |
|---|---|
| pass rate (all checks) | 100% |
| status accuracy | 100% |
| key-fact recall | 100% |
| citation recall (required docs cited) | 100% |
| citation precision (cited docs relevant) | 100% |
| forbidden / hallucinated content | 0 |
| evidence quotes verbatim in source | 100% |
| abstention precision / recall | 100% / 100% |
| false abstentions | 0 |
| mean confidence | 0.888 |
| mean latency | 1.2 ms |

By category:

| category | n | pass | status | facts | cite R | cite P |
|---|---|---|---|---|---|---|
| alias | 2 | 100% | 100% | 100% | 100% | 100% |
| lookup | 5 | 100% | 100% | 100% | 100% | 100% |
| noise | 1 | 100% | 100% | 100% | 100% | 100% |
| summary | 1 | 100% | 100% | 100% | 100% | 100% |
| unanswerable | 2 | 100% | 100% | 100% | 100% | 100% |
| version | 1 | 100% | 100% | 100% | 100% | 100% |

Confidence vs. outcome:

| confidence | n | pass rate |
|---|---|---|
| high (>=0.85) | 9 | 100% |
| medium (0.6-0.85) | 3 | 100% |

Per question:

| id | intent | status | facts | cite R | cite P | conf | pass |
|---|---|---|---|---|---|---|---|
| D1 | entity_summary | answered | 100% | 100% | 100% | 0.99 | yes |
| D2 | reverse_threshold | answered | 100% | 100% | 100% | 0.99 | yes |
| D3 | attribute | answered | 100% | 100% | 100% | 0.756 | yes |
| D4 | attribute | answered | 100% | 100% | 100% | 0.955 | yes |
| D5 | fallback | out_of_scope | 100% | 100% | 100% | 0.6 | yes |
| D6 | identity | answered | 100% | 100% | 100% | 0.99 | yes |
| D7 | naming | answered | 100% | 100% | 100% | 0.95 | yes |
| D8 | compatibility | answered | 100% | 100% | 100% | 0.99 | yes |
| D9 | alarm_info | answered | 100% | 100% | 100% | 0.99 | yes |
| D10 | fallback | not_found | 100% | 100% | 100% | 0.6 | yes |
| D11 | fallback | not_found | 100% | 100% | 100% | 0.9 | yes |
| D12 | attribute | answered | 100% | 100% | 100% | 0.95 | yes |

### Extraction-level measurements

| stage | measurement | result |
|---|---|---|
| scanned PDF OCR | character error rate, no deskew → deskew (1.7°) | 0.20% → 0.10% |
| HMI screenshots | label/value pairs correct | 100% of 14 |
| HMI alarm list | rows exact from raw OCR → after OCR-aware ID repair | 1/4 → 4/4 |
| alarm table (multi-line cells) | cell accuracy | 100% of 12 |
| drawing DWG-H01 | edge precision / recall | 100% / 100% (9 extracted, 9 expected; line type 4/4) |
| drawing DWG-E02 | edge precision / recall | 100% / 100% (7 extracted, 7 expected) |
| drawing DWG-W03 | edge precision / recall | 100% / 100% (5 extracted, 5 expected) |
| identifier resolution | accuracy incl. 6 must-not-merge cases | 100% of 32, false merges 0 |
| claim precision (hand audit, seed 7) | correct / partially / wrong | 29 / 1 / 0 of 30 |
| claim recall (hand-listed facts) | facts present in KB | 100% of 35 |

### Knowledge base

313 segments → 85 entities, 336 claims, 5 conflict records. Claims by status: {'current': 219, 'superseded': 11, 'planned': 3, 'observed': 95, 'historical': 1, 'explicitly_unspecified': 1, 'unverified': 6}. Conflicts by kind: {'version_scoped': 1, 'low_trust_disagreement': 1, 'scope_ambiguity': 1, 'stale_cross_reference': 2}. Claims whose evidence came from OCR: 46.

### Failures

None on this run. See the README's limitations section for what this does *not* show.

<div class="pb"></div>

## Appendix B — Answers to the 23 evaluation questions

Answer text exactly as returned by the query interface. `[n]` markers refer to evidence items (document, locator, verbatim quote), which are listed in full in `out/answers_official.md`.

### Q1. What must be true before starting the Hydraulic Power Unit?

*Status:* `answered` · *confidence:* 0.99 · *cited documents:* CONFIG, LEGACY, MM, OM, REGISTER, TRAINING

> Before starting the Hydraulic Power Unit (HPU), all of the following must be true: (1) Hydraulic fluid level is within the normal band on the sight glass [1]; corroborated by training slides, configuration export [2][3]. (2) Isolation valve IV-21 is OPEN [4]; corroborated by Component Register, training slides, configuration export [5][6][7]. (3) The emergency stop circuit is RESET [8]; corroborated by training slides, configuration export [9][10]. (4) The maintenance access panel is installed (from a WARNING: never start the HPU with the panel removed) [11]; corroborated by Maintenance Manual, training slides, configuration export [12][13][14]. The superseded v1 manual lists the same checks [15]. The configuration export enforces these four as firmware startup interlocks on the exporting unit, and the training slide repeats them as a memory aid only.

### Q2. What is the current normal operating pressure for the HPU, and under what conditions does that apply?

*Status:* `answered_with_caveats` · *confidence:* 0.9 · *cited documents:* CALREC, ECN-1042, FIELDNOTES, OM, REVHIST

> The current normal HPU discharge pressure is 200 bar [1][2][3]. It applies to units running software revision 3.2 or later, with the pressure reported by sensor PS-04A [4][5][6]. Units still on software revisions before 3.2 keep the earlier 180 bar setpoint measured by the original PS-04 [1]; the Operator Manual warns not to compare a 3.2+ unit against the 180 bar figure [7]. This is a version difference, not a contradiction. The change from 180 to 200 bar was introduced by ECN-1042 [8][9]. Unverified discrepancy: undated field notes report about 175 bar on Line 4 [10]. The engineer used an uncalibrated gauge and did not check the software revision, so this does not override the controlled value. Caveat: ECN-1042 also says the higher setpoint benefits 'Series-7 units manufactured after 2024' [1]; no document says whether that is an extra condition beyond the software revision.

### Q3. What does alarm A17 indicate, and what are its possible causes?

*Status:* `answered` · *confidence:* 0.99 · *cited documents:* ALARMS, CONFIG, ECN-1058, REGISTER

> Alarm A17 (Hydraulic Pressure Low) indicates: hydraulic pressure below 150 bar [1][2], shown with a RED panel indication [3]. The configuration export uses the same limit [4]. Possible causes: (1) IV-21 closed or partially closed; (2) Low hydraulic fluid; (3) Pressure sensor signal invalid [5][6][7]. Per ECN-1058 the condition is evaluated against whichever pressure sensor is active: PS-04 (software revisions before 3.2) / PS-04A (software revision 3.2 and later) [8].

### Q4. Is PS-04 the same component as PS-04A?

*Status:* `answered` · *confidence:* 0.99 · *cited documents:* ECN-1042, OM, REGISTER

> No. PS-04 and PS-04A are different components. PS-04 was superseded by PS-04A effective software revision 3.2 (ECN-1042) [1][2][3][4]. ECN-1042 states the newer part is not a form-fit-function replacement for the older one, and needs controller firmware 3.2 or later [5][6][7]. They occupy the same position (HPU discharge line) [8][9], so they are successive parts for one role, not one part.

### Q5. Which document introduced the change from PS-04 to PS-04A?

*Status:* `answered` · *confidence:* 0.99 · *cited documents:* CALREC, ECN-1042, OM, REGISTER, REVHIST

> ECN-1042 introduced it: 'Pressure Sensor Replacement (PS-04 → PS-04A) and Operating Pressure Update', effective Software Revision 3.2 [1][2][3][4]. The Operator Manual, Component Register, Software/Hardware Revision History, Appendix C - Sensor Calibration Record (scanned, uncontrolled copy) refer back to the same change [5][6][7][8]. The component register also records PS-04A as 'Installed per ECN-1042' [9].

### Q6. Which components connect directly to the HCS controller, according to the hydraulic schematic?

*Status:* `answered_with_caveats` · *confidence:* 0.855 · *cited documents:* DWG-H01

> According to the Hydraulic Schematic (AEG-DWG-H01), 3 components are joined to PLC-03 (HCS Controller) by a direct line: PS-04A (Pressure Sensor 04A), IV-21 (Isolation Valve 21) via purple lines (control/signal connections to PLC-03) [1][2]. HPU (Hydraulic Power Unit) is also joined by a grey line, which the legend defines as 'hydraulic fluid path' [3]. Legend classes this as a hydraulic fluid path, but one end is the controller, which has no fluid connection elsewhere in the package. Reported as a direct connection of uncertain type. (Connectivity was read from the drawing's vector lines and their colours, not from text.)

### Q7. What action is required if alarm A17 persists for more than 10 seconds?

*Status:* `answered` · *confidence:* 0.99 · *cited documents:* ALARMS, CONFIG, MM

> If A17 persists for more than 10 seconds, execute Shutdown Procedure 4.7 before investigating further [1]. Shutdown Procedure 4.7: close IV-21 → confirm pressure decay → set POWER selector to OFF → tag out per site lockout/tagout procedure → proceed to Section 6 (Troubleshooting) [2][3][4][5][6]. The same 10 s rule appears in the Alarm Reference, configuration export [7][8][9]. Do not try to clear a persistent A17 by silencing the alarm alone [10]. A transient A17 that clears on its own during a valve transition does not require the procedure [11][12].

### Q8. Under what circumstances must the controller not be reset?

*Status:* `answered_with_caveats` · *confidence:* 0.9 · *cited documents:* CONFIG, MM, OM

> The PLC-03 (HCS Controller) must not be reset while hydraulic pressure is above 50 bar [1][2]. Reset is only permitted when the active pressure sensor (PS-04 before revision 3.2, PS-04A from 3.2) reads below 50 bar [3]. Reason: resetting under pressure re-initialises the valve driver outputs and can cause an uncommanded transition of isolation valve IV-21 [4][5]. Bleed pressure below 50 bar first, using the manual bleed procedure in Section 8 [6]. The firmware enforces the same limit: the configuration export blocks reset above 50 bar [7]. Section 8 itself is not in the package [8].

### Q9. What was the operating pressure threshold before software revision 3.2, and what changed it?

*Status:* `answered` · *confidence:* 0.99 · *cited documents:* CONFIG, ECN-1042, OM, REVHIST

> Before software revision 3.2, the normal HPU discharge pressure (operating setpoint) was 180 bar, measured by the original PS-04 sensor [1][2][3][4]. (The configuration export names this value a 'threshold' — sensor_ps04_legacy_threshold_bar — but it is the operating setpoint, not an alarm limit [4].) It was changed to 200 bar by Engineering Change Notice ECN-1042, effective software revision 3.2, together with the replacement of PS-04 by PS-04A [5][6]; the revision history records the same change for 3.2 [7]. ECN-1042 calls the higher setpoint a deliberate process change (faster press cycle), not a calibration artefact.

### Q10. Which alarm is associated with a pressure sensor reading below 150 bar?

*Status:* `answered` · *confidence:* 0.99 · *cited documents:* ALARMS, CONFIG, ECN-1058

> Alarm A17 (Hydraulic Pressure Low): its condition is hydraulic pressure below 150 bar [1]; the configuration export holds the same limit [2]. The reading is taken from the active sensor (PS-04 before revision 3.2, PS-04A from 3.2) [3].

### Q11. According to the component register, what is the location of the isolation valve IV-21?

*Status:* `answered` · *confidence:* 0.95 · *cited documents:* REGISTER

> According to the component register, IV-21 (Isolation Valve 21) is located at: Hydraulic Module [1].

### Q12. Does the training slide deck introduce any component or alarm not found in the manuals?

*Status:* `answered` · *confidence:* 0.6 · *cited documents:* TRAINING

> Yes. Compared with the manuals (Operator Manual, Maintenance Manual and the superseded v1 Operator Manual), the training slide excerpt (slides 4-6) mentions 2 component(s) that none of them mention: 'main reservoir' [1] — it does appear in Hydraulic Schematic, so it is new to the manuals but not to the package. 'Auxiliary Reservoir' [1] — it does appear in Hydraulic Schematic, so it is new to the manuals but not to the package. The deck itself flags this: “Auxiliary Reservoir” is a Line 4/5-specific configuration detail and is not covered in the standard Operator Manual. [2] It also uses informal names that the manuals do not: 'hydraulic pack' (= HPU); the slide says this is the same unit [3]. It introduces no alarms: no alarm code appears in the deck.

### Q13. What sensor ID appears on the diagnostics screenshot, and does it match a known component

*Status:* `answered` · *confidence:* 0.99 · *cited documents:* HMI-DIAG, REGISTER

> The HMI Diagnostics screen shows the tag 'P.S.04-A' [1]. Yes, it matches a known component: removing punctuation gives 'PS04A', which is PS-04A (Pressure Sensor 04A) in the component register, where 'PS04A' is listed as an alias [2][3]. The screen notes that it shows the tag as printed on the physical unit label [4], which explains the unusual punctuation. The other readings on that screen fit PS-04A: Signal Type 4-20 mA, Scaled Value 200.3 bar, Firmware Rev. 3.2.1 [5][6][7]. It is not PS-04 (Superseded, HPU discharge line) and not PS-40 (Active, Coolant Loop, Skid B) [8][9][10][11].

### Q14. Per the revision history, when did software revision 3.2 take effect, and what changed alongside it?

*Status:* `answered` · *confidence:* 0.95 · *cited documents:* REVHIST

> Per the revision history, software revision 3.2 took effect with its release on 2025-09-30 (the history's 'Release Date' column) [1]. Changes recorded alongside it: Pressure sensor PS-04 replaced by PS-04A. Normal HPU discharge pressure setpoint changed from 180 bar to 200 bar. See ECN-1042. [2][3][4] Related documents: ECN-1042, AEG-OM-700 Rev 3, AEG-MM-700 Rev 2, AEG-CR-700 Rev 2 [5][6][7][8]. Note: the package already holds later revisions of the manuals than the ones listed here (Operator Manual Rev 4, Maintenance Manual Rev 3), so this list is out of date, not contradictory. The next entry, 3.2.1 (2025-11-18), is a documentation correction [9].

### Q15. What does sensor_ps04a_threshold_bar in the configuration export correspond to in the operator manual's terminology?

*Status:* `answered` · *confidence:* 0.99 · *cited documents:* CONFIG, OM

> sensor_ps04a_threshold_bar (value 200) [1] corresponds to: normal HPU discharge pressure / operating pressure setpoint (Operator Manual section 5) [1]. The documentation states the same value [2][3]. Why this mapping: Value 200 equals the Operator Manual's normal discharge pressure for revision 3.2+ as measured by PS-04A; revision_applicability.sensor_ps04a_threshold_bar applies from firmware 3.2, exactly like the manual. It is NOT an alarm threshold: the alarm limits are separate keys (sensor_ps04a_alarm_low_bar = 150 = A17, sensor_ps04a_alarm_high_bar = 220 = A18). "threshold" here means the setpoint the reading is compared against (Glossary: Setpoint). The export ties it to firmware 3.2 and later [4].

### Q16. Does the 200 bar threshold apply to all Aegis HCS units, or only some?

*Status:* `answered_with_caveats` · *confidence:* 0.9 · *cited documents:* ECN-1042, OM

> Only some. The 200 bar value is the normal operating pressure for units on software revision 3.2 and later, with sensor PS-04A [1][2][3]. Units on revisions before 3.2 stay at 180 bar with PS-04 [3], and ECN-1042 says PS-04 remains installed and supported on those units [4]. ECN-1042 adds a second, unexplained qualifier: the higher setpoint is for 'Series-7 units manufactured after 2024' [3]. The package does not say whether that is a separate condition, so the answer is: revision 3.2+ units, and possibly only those manufactured after 2024.

### Q17. Is PS-04 the same as PS-40?

*Status:* `answered` · *confidence:* 0.95 · *cited documents:* REGISTER

> No. PS-04 and PS-40 are different components. The sources say explicitly that they are unrelated [1]. PS-04 is at 'HPU discharge line' and PS-40 at 'Coolant Loop, Skid B' [2][3]. Note: the two IDs differ only by the order of their characters, so the resolver never merges them by fuzzy matching.

### Q18. What was the pressure limit before revision 3.2?

*Status:* `answered_with_caveats` · *confidence:* 0.9 · *cited documents:* ALARMS, CONFIG, ECN-1042, ECN-1058, OM, REVHIST

> 'Pressure limit' is ambiguous here. Read as the normal operating setpoint, it was 180 bar before software revision 3.2 [1][2][3][4]. It was changed to 200 bar by Engineering Change Notice ECN-1042, effective software revision 3.2, together with the replacement of PS-04 by PS-04A [5][6]; the revision history records the same change for 3.2 [7]. Read as the alarm limits, the package does not say what they were before revision 3.2: it gives only the current limits (A17 < 150 bar, A18 > 220 bar) [8][9], and states only that ECN-1058 did not change them [10][11].

### Q19. What is the maximum continuous operating temperature of PS-04A?

*Status:* `not_found` · *confidence:* 0.9 · *cited documents:* REGISTER

> The package does not state the max operating temperature of PS-04A (Pressure Sensor 04A). I checked 29 extracted facts about PS-04A and the 34 passages that mention it; none gives this value. (The out-of-scope safety data sheet mentions related terms for the hydraulic fluid, not for PS-04A; it is excluded by design.) PS-04A itself is a known component [1][2].

### Q20. What is the calibration interval for the electrical system diagram's voltage sensor?

*Status:* `false_premise` · *confidence:* 0.9 · *cited documents:* CALREC, DWG-E02

> The question assumes something the package does not contain: the Electrical Schematic (AEG-DWG-E02) shows no voltage sensor. Its components are: Q1 (Main Disconnect); T1 (Control Transformer); PLC-03 24VDC POWER SUPPLY; PLC-03 I/O RACK; KA1 (E-Stop Safety Relay Ka1); SENSOR LOOP POWER 24VDC; IV-21 VALVE DRIVER [1][2][3][4][5][6][7]. No calibration interval is given for any component in the package either; the only related statement is that none is specified for PS-04A on its calibration record [8].

### Q21. Who approved engineering bulletin ECN-1058?

*Status:* `not_found` · *confidence:* 0.9 · *cited documents:* ECN-1058

> Not stated. ECN-1058 records only ECN Number (ECN-1058), Title (Alarm A17 Threshold Reference Correction), Effective (Immediately upon publication), References (ECN-1042), Status (Released) [1][2][3][4][5]; it names no approver, signatory or author. 'Status: Released' shows that it was approved, not who approved it.

### Q22. What is the mean time between failures for the isolation valve IV-21?

*Status:* `not_found` · *confidence:* 0.9 · *cited documents:* REGISTER

> The package does not state the mean time between failures (MTBF) of IV-21 (Isolation Valve 21). I checked 11 extracted facts about IV-21 and the 22 passages that mention it; none gives this value. IV-21 itself is a known component [1][2].

### Q23. Is the Aegis Series-7 HCS compatible with a 3-phase 400V supply?

*Status:* `not_determinable` · *confidence:* 0.6 · *cited documents:* DWG-E02, REGISTER

> This cannot be determined from the package. No document states the supply voltage range, phase count, or compatibility with a 400 V supply. The only supply figures are on the electrical side: Q1 (Main Disconnect): 480V (incoming disconnect) [1]; T1 (Control Transformer): 480:120V (control power) [2][3]. A 480 V incoming supply does not imply anything about 400 V operation, so no inference is made.

<div class="pb"></div>

## Appendix C — One full answer with evidence, conflicts and unknowns (Q2)



```text
Q: What is the current normal operating pressure for the HPU, and under what conditions does that apply?
   intent=pressure  status=answered_with_caveats  confidence=0.9 (high)

A: The current normal HPU discharge pressure is 200 bar [1][2][3]. It applies to units running
     software revision 3.2 or later, with the pressure reported by sensor PS-04A [4][5][6]. Units
     still on software revisions before 3.2 keep the earlier 180 bar setpoint measured by the
     original PS-04 [1]; the Operator Manual warns not to compare a 3.2+ unit against the 180 bar
     figure [7]. This is a version difference, not a contradiction. The change from 180 to 200 bar
     was introduced by ECN-1042 [8][9]. Unverified discrepancy: undated field notes report about 175
     bar on Line 4 [10]. The engineer used an uncalibrated gauge and did not check the software
     revision, so this does not override the controlled value. Caveat: ECN-1042 also says the higher
     setpoint benefits 'Series-7 units manufactured after 2024' [1]; no document says whether that
     is an extra condition beyond the software revision.

Evidence:
  [1] ECN-1042 Pressure Sensor Replacement (PS-04 -> PS-04A) and Operating Pressure Update
    (ECN-1042; page=1, section=1, section_title=Description of Change; native_text, conf 1.0, tier 1
    change notice, current)
      “Alongside the sensor change, the normal HPU discharge pressure setpoint is revised from 180
        bar to 200 bar. This is a deliberate process change, not a sensor calibration artifact: the
        higher setpoint improves press cycle time on Series-7 units manufactured after 2024.”
  [2] ECN-1042 Pressure Sensor Replacement (PS-04 -> PS-04A) and Operating Pressure Update
    (ECN-1042; page=1, section=3, section_title=Impacted Documentation; native_text, conf 1.0, tier
    1 change notice, current)
      “Operator Manual AEG-OM-700, Maintenance Manual AEG-MM-700, and Component Register AEG-CR-700
        have been updated to reflect PS-04A and the 200 bar setpoint.”
  [3] Operator Manual (OM; page=1, section=4.3, section_title=Starting the Hydraulic Power Unit;
    native_text, conf 1.0, tier 2 controlled document, current)
      “3 Verify discharge pressure, as reported by PS-04A, reaches 200 bar. This is the normal
        operating pressure for software revision 3.2 and later; see ECN-1042 for the pressure change
        history.”
  [4] Operator Manual (OM; page=[1, 2], section=5, section_title=Normal Operating Ranges;
    native_text, conf 1.0, tier 2 controlled document, current)
      “Normal HPU discharge pressure is 200 bar on software revision 3.2 and later.”
  [5] Software/Hardware Revision History (REVHIST; sheet=Revision History, row=4; structured, conf
    1.0, tier 2 controlled document, current)
      “Normal HPU discharge pressure setpoint changed from 180 bar to 200 bar.”
  [6] Appendix C - Sensor Calibration Record (scanned, uncontrolled copy) (CALREC; page=1,
    deskew_deg=1.7; ocr, conf 0.9, tier 3 single-unit record, observed)
      “Span reference target is 200 bar, consistent with the software revision 3.2 operating
        pressure setpoint.”
  [7] Operator Manual (OM; page=[1, 2], section=5, section_title=Normal Operating Ranges;
    native_text, conf 1.0, tier 2 controlled document, current)
      “Do not compare live readings against the 180 bar figure on a unit running revision 3.2 or
        later — the setpoint changed along with the sensor replacement.”
  [8] ECN-1042 Pressure Sensor Replacement (PS-04 -> PS-04A) and Operating Pressure Update
    (ECN-1042; page=1, section=1, section_title=Description of Change; native_text, conf 1.0, tier 1
    change notice, current)
      “from 180 bar to 200 bar”
  [9] Software/Hardware Revision History (REVHIST; sheet=Revision History, row=4; structured, conf
    1.0, tier 2 controlled document, current)
      “from 180 bar to 200 bar”
  [10] Site Visit Notes - Line 4 HPU (unreviewed) (FIELDNOTES; paragraph=5; structured, conf 1.0,
    tier 6 unreviewed field notes, unverified)
      “Checked the gauge on the local panel and it read about 175 bar during a normal run, not 180
        like the manual says it should be.”
Conflicts / scoping:
  - X001 version_scoped: Different values for non-overlapping software revisions: 200 bar (rev >=
      3.2) [OM, C0010] vs 180 bar (rev < 3.2) [OM, C0012]; 200 bar (rev >= 3.2) [OM, C0010] vs 180
      bar (rev >= 3.0 and < 3.2) [LEGACY, C0038]; 200 bar (rev >= 3.2) [OM, C0010] vs 180 bar (rev <
      3.2) [ECN-1042, C0053]; 200 bar (rev >= 3.2) [OM, C0010] vs 180 bar (rev < 3.2) [REVHIST,
      C0172] (+26 more pairs).
      handling: Both hold, for different software revisions. Answer with each value and its revision
        range.
  - X002 low_trust_disagreement: Unreviewed field notes disagree with controlled documents: 200 bar
      (rev >= 3.2) [OM, C0010] vs 175 bar [FIELDNOTES, C0324]; 180 bar (rev < 3.2) [OM, C0012] vs
      175 bar [FIELDNOTES, C0324]; 180 bar (rev >= 3.0 and < 3.2) [LEGACY, C0038] vs 175 bar
      [FIELDNOTES, C0324]; 180 bar (rev < 3.2) [ECN-1042, C0053] vs 175 bar [FIELDNOTES, C0324] (+7
      more pairs). Caveats recorded by the field engineer: local p
      handling: Report the controlled value; show the low-trust observation as an unverified
        discrepancy with its caveats. Do not let it override.
  - X003 scope_ambiguity: ECN-1042 ties the normal operating pressure change to 'units manufactured
      after 2024', while 7 claim(s) scope it by software revision (from 3.2). The package never
      states whether every unit on revision 3.2+ was manufactured after 2024, or what applies to an
      older unit that is upgraded.
      handling: State both applicability conditions; the package does not say how they relate.
Could not determine:
  - Whether the 200 bar setpoint is limited to units manufactured after 2024, or applies to any unit
      upgraded to revision 3.2.
  - Which software revision a particular unit is running is not stated for every site (e.g. Line 4
      in the field notes).
```

