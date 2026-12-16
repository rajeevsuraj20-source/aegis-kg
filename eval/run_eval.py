"""Step 8: evaluation harness.

    python eval/run_eval.py      ->  out/eval_results.json, out/eval_report.md

Answer-level metrics (per question, then averaged and broken down by category):
  status_ok        the answer status is one the gold file allows (e.g. not_found for
                   an unanswerable question; answered for an answerable one)
  fact_recall      share of must_include facts present in the answer text
  forbidden_hit    any must_not_include string present (hallucination / wrong claim)
  cite_recall      share of must_cite documents among the cited evidence
  cite_precision   share of cited documents that are in must_cite + may_cite
  grounded         every evidence quote is a verbatim substring of its segment, and
                   every segment's text is reproducible from its source file
                   (checked once for the whole KB at build time, re-checked here)
  pass             status_ok AND fact_recall == 1 AND not forbidden_hit AND cite_recall == 1

Abstention metrics over the whole set:
  abstention_precision / recall: of the questions the system declined to answer,
  how many should have been declined, and vice versa.
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import yaml

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

from aegis.common import OUT  # noqa: E402
from aegis.query.engine import Engine  # noqa: E402

ABSTAIN = {"not_found", "not_determinable", "false_premise", "out_of_scope"}


def contains(text, alt):
    t = text.lower()
    return any(a.strip().lower() in t for a in alt.split("|"))


def score(item, ans, segs):
    text = ans["answer"]
    cited = {e["doc_id"] for e in ans["evidence"]}
    inc = item.get("must_include", [])
    fr = sum(contains(text, x) for x in inc) / len(inc) if inc else 1.0
    forb = [x for x in item.get("must_not_include", []) if contains(text, x)]
    mc = set(item.get("must_cite", []))
    allowed = mc | set(item.get("may_cite", []))
    cr = len(mc & cited) / len(mc) if mc else 1.0
    cp = len(cited & allowed) / len(cited) if cited else 1.0
    grounded = all(e["quote"] in segs[e["seg_id"]]["text"] for e in ans["evidence"])
    status_ok = ans["status"] in item["expected_status"]
    return {
        "id": item["id"], "category": item["category"], "question": item["question"],
        "intent": ans["intent"], "status": ans["status"], "expected_status": item["expected_status"],
        "status_ok": status_ok, "fact_recall": round(fr, 3),
        "missing_facts": [x for x in inc if not contains(text, x)], "forbidden_hit": forb,
        "cite_recall": round(cr, 3), "cite_precision": round(cp, 3),
        "cited_docs": sorted(cited), "uncited_required": sorted(mc - cited), "extra_cited": sorted(cited - allowed),
        "grounded": grounded, "confidence": ans["confidence"], "n_evidence": len(ans["evidence"]),
        "n_conflicts": len(ans["conflicts"]), "n_unknowns": len(ans["unknowns"]),
        "pass": status_ok and fr == 1.0 and not forb and cr == 1.0 and grounded,
        "answer": text,
    }


def aggregate(rows):
    n = len(rows)
    if not n:
        return {}
    agg = {
        "n": n,
        "pass_rate": round(sum(r["pass"] for r in rows) / n, 3),
        "status_accuracy": round(sum(r["status_ok"] for r in rows) / n, 3),
        "fact_recall": round(sum(r["fact_recall"] for r in rows) / n, 3),
        "cite_recall": round(sum(r["cite_recall"] for r in rows) / n, 3),
        "cite_precision": round(sum(r["cite_precision"] for r in rows) / n, 3),
        "forbidden_hits": sum(bool(r["forbidden_hit"]) for r in rows),
        "grounded_rate": round(sum(r["grounded"] for r in rows) / n, 3),
        "mean_confidence": round(sum(r["confidence"] for r in rows) / n, 3),
    }
    should = [r for r in rows if set(r["expected_status"]) <= ABSTAIN]
    did = [r for r in rows if r["status"] in ABSTAIN]
    tp = sum(1 for r in did if set(r["expected_status"]) <= ABSTAIN)
    agg["abstention_precision"] = round(tp / len(did), 3) if did else None
    agg["abstention_recall"] = round(tp / len(should), 3) if should else None
    agg["false_abstentions"] = sum(1 for r in did if not set(r["expected_status"]) <= ABSTAIN)
    return agg


def calibration(rows):
    """Do higher confidences go with passing answers? (coarse, n is small)"""
    bins = defaultdict(list)
    for r in rows:
        b = "high (>=0.85)" if r["confidence"] >= 0.85 else "medium (0.6-0.85)" if r["confidence"] >= 0.6 else "low (<0.6)"
        bins[b].append(r["pass"])
    return {b: {"n": len(v), "pass_rate": round(sum(v) / len(v), 3)} for b, v in bins.items()}


def main():
    from component_tests import run_all
    eng = Engine()
    segs = eng.segs
    out = {}
    for name, path in (("official", HERE / "gold.yaml"), ("heldout", HERE / "heldout_questions.yaml"),
                       ("dev_probes", HERE / "dev_probes.yaml")):
        items = yaml.safe_load(path.read_text(encoding="utf-8"))["questions"]
        rows, times = [], []
        for it in items:
            t0 = time.perf_counter()
            ans = eng.ask(it["question"])
            times.append(time.perf_counter() - t0)
            rows.append(score(it, ans, segs))
        cats = defaultdict(list)
        for r in rows:
            cats[r["category"]].append(r)
        out[name] = {"overall": aggregate(rows), "by_category": {k: aggregate(v) for k, v in sorted(cats.items())},
                     "calibration": calibration(rows), "latency_ms_mean": round(1000 * sum(times) / len(times), 1),
                     "rows": rows}
    from aegis.query.cli import render
    gold = yaml.safe_load((HERE / "gold.yaml").read_text(encoding="utf-8"))["questions"]
    tx = ["# Answers to the 23 evaluation questions", "",
          "Full output of the query interface (answer, evidence with locations, conflicts, unknowns). "
          "Regenerated by `eval/run_eval.py`.", ""]
    for it in gold:
        tx += [f"## {it['id']}", "", "```text", render(eng.ask(it["question"])), "```", ""]
    (OUT / "answers_official.md").write_text("\n".join(tx), encoding="utf-8")
    comp = run_all()
    out["components"] = comp
    out["kb_stats"] = json.loads((OUT / "kb_stats.json").read_text())
    (OUT / "eval_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "eval_report.md").write_text(report(out), encoding="utf-8")
    o, h = out["official"]["overall"], out["heldout"]["overall"]
    print(f"official: pass {o['pass_rate']:.0%}  status {o['status_accuracy']:.0%}  facts {o['fact_recall']:.0%}  "
          f"cite R {o['cite_recall']:.0%} P {o['cite_precision']:.0%}  forbidden {o['forbidden_hits']}  "
          f"abstain P/R {o['abstention_precision']}/{o['abstention_recall']}")
    print(f"held-out: pass {h['pass_rate']:.0%}  status {h['status_accuracy']:.0%}  facts {h['fact_recall']:.0%}  "
          f"cite R {h['cite_recall']:.0%} P {h['cite_precision']:.0%}  forbidden {h['forbidden_hits']}")
    d = out["dev_probes"]["overall"]
    print(f"dev probes: pass {d['pass_rate']:.0%}  (regression set; see dev_probes.yaml header)")
    for r in out["official"]["rows"] + out["heldout"]["rows"] + out["dev_probes"]["rows"]:
        if not r["pass"]:
            print("  FAIL", r["id"], r["status"], r["missing_facts"], r["forbidden_hit"], r["uncited_required"])
    print("-> out/eval_report.md")


def pct(x):
    return "n/a" if x is None else f"{x:.0%}" if isinstance(x, float) else str(x)


def report(out):
    L = ["# Evaluation report", "",
         "Generated by `eval/run_eval.py`. Gold expectations: `eval/gold.yaml` (the 23 official questions) and "
         "`eval/heldout_questions.yaml` (12 paraphrase/transfer questions written before the query engine) and "
         "`eval/dev_probes.yaml` (12 ad-hoc probes used to find failure modes during development; a regression "
         "set, not a generalisation measure).", "",
         "**Reading these numbers.** The 23 official questions were visible while the intents were designed, so "
         "100% there shows the pipeline works end to end, not that it generalises. The held-out set is the better "
         "signal, and it is small (12) and written by the same person. Held-out gold lists only the documents an "
         "answer *must* cite (no `may_cite`), so its citation precision counts every corroborating source as "
         "imprecise and is a lower bound.", ""]
    for name in ("official", "heldout", "dev_probes"):
        o = out[name]["overall"]
        L += [f"## {name.capitalize()} questions (n={o['n']})", "",
              "| metric | value |", "|---|---|",
              f"| pass rate (all checks) | {pct(o['pass_rate'])} |",
              f"| status accuracy | {pct(o['status_accuracy'])} |",
              f"| key-fact recall | {pct(o['fact_recall'])} |",
              f"| citation recall (required docs cited) | {pct(o['cite_recall'])} |",
              f"| citation precision (cited docs relevant) | {pct(o['cite_precision'])} |",
              f"| forbidden / hallucinated content | {o['forbidden_hits']} |",
              f"| evidence quotes verbatim in source | {pct(o['grounded_rate'])} |",
              f"| abstention precision / recall | {pct(o['abstention_precision'])} / {pct(o['abstention_recall'])} |",
              f"| false abstentions | {o['false_abstentions']} |",
              f"| mean confidence | {o['mean_confidence']} |",
              f"| mean latency | {out[name]['latency_ms_mean']} ms |", ""]
        L += ["By category:", "", "| category | n | pass | status | facts | cite R | cite P |", "|---|---|---|---|---|---|---|"]
        for c, a in out[name]["by_category"].items():
            L.append(f"| {c} | {a['n']} | {pct(a['pass_rate'])} | {pct(a['status_accuracy'])} | {pct(a['fact_recall'])} | "
                     f"{pct(a['cite_recall'])} | {pct(a['cite_precision'])} |")
        L += ["", "Confidence vs. outcome:", "", "| confidence | n | pass rate |", "|---|---|---|"]
        for b, v in out[name]["calibration"].items():
            L.append(f"| {b} | {v['n']} | {pct(v['pass_rate'])} |")
        L += ["", "Per question:", "", "| id | intent | status | facts | cite R | cite P | conf | pass |", "|---|---|---|---|---|---|---|---|"]
        for r in out[name]["rows"]:
            L.append(f"| {r['id']} | {r['intent']} | {r['status']} | {pct(r['fact_recall'])} | {pct(r['cite_recall'])} | "
                     f"{pct(r['cite_precision'])} | {r['confidence']} | {'yes' if r['pass'] else '**no**'} |")
        L.append("")
    c = out["components"]
    L += ["## Extraction-level measurements", "",
          "| stage | measurement | result |", "|---|---|---|",
          f"| scanned PDF OCR | character error rate, no deskew → deskew ({c['ocr_scan']['deskew']['angle_deg']}°) | "
          f"{c['ocr_scan']['no_deskew']['cer']:.2%} → {c['ocr_scan']['deskew']['cer']:.2%} |",
          f"| HMI screenshots | label/value pairs correct | {pct(c['hmi_fields']['kv_accuracy'])} of {c['hmi_fields']['kv_total']} |",
          f"| HMI alarm list | rows exact from raw OCR → after OCR-aware ID repair | {c['hmi_fields']['alarm_rows_raw_ocr_exact']} → {c['hmi_fields']['alarm_rows_after_id_repair']} |",
          f"| alarm table (multi-line cells) | cell accuracy | {pct(c['alarm_table']['cell_accuracy'])} of {c['alarm_table']['cells']} |"]
        # noqa
    for d, v in c["drawing_edges"].items():
        L.append(f"| drawing {d} | edge precision / recall | {pct(v['precision'])} / {pct(v['recall'])} "
                 f"({v['extracted']} extracted, {v['expected']} expected"
                 + (f"; line type {v['edge_type_correct']}" if "edge_type_correct" in v else "") + ") |")
    ir = c["id_resolution"]
    L.append(f"| identifier resolution | accuracy incl. {ir['negatives']} must-not-merge cases | {pct(ir['accuracy'])} of {ir['cases']}, false merges {ir['false_merges']} |")
    ca = c["claim_audit"]
    if "sampled" in ca:
        L.append(f"| claim precision (hand audit, seed {ca['seed']}) | correct / partially / wrong | {ca['correct']} / {ca['partially_correct']} / {ca['wrong']} of {ca['sampled']} |")
    cr = c["claim_recall"]
    L.append(f"| claim recall (hand-listed facts) | facts present in KB | {pct(cr['recall'])} of {cr['facts']} |")
    k = out["kb_stats"]
    L += ["", "## Knowledge base", "",
          f"{k['segments']} segments → {k['entities']} entities, {k['claims']} claims, {k['conflicts']} conflict records. "
          f"Claims by status: {k['claims_by_status']}. Conflicts by kind: {k['conflicts_by_kind']}. "
          f"Claims whose evidence came from OCR: {k['claims_from_ocr']}.", ""]
    fails = [r for n in ("official", "heldout", "dev_probes") for r in out[n]["rows"] if not r["pass"]]
    L += ["## Failures", ""]
    if not fails:
        L.append("None on this run. See the README's limitations section for what this does *not* show.")
    for r in fails:
        L.append(f"- **{r['id']}** ({r['status']}): missing {r['missing_facts']}, forbidden {r['forbidden_hit']}, "
                 f"uncited {r['uncited_required']}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
