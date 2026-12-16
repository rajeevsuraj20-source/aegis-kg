"""Command-line query interface.

    python -m aegis.query.cli "Is PS-04 the same as PS-40?"
    python -m aegis.query.cli --json "What does alarm A17 indicate?"
    python -m aegis.query.cli            # interactive prompt
"""
from __future__ import annotations

import argparse
import json
import textwrap

from .engine import TIER_LABEL, Engine


def render(ans: dict) -> str:
    w = lambda s, i="": textwrap.fill(s, 100, initial_indent=i, subsequent_indent=" " * len(i) + "  ")
    out = [f"Q: {ans['question']}",
           f"   intent={ans['intent']}  status={ans['status']}  confidence={ans['confidence']} ({ans['confidence_label']})",
           "", w(ans["answer"], "A: "), ""]
    if ans["evidence"]:
        out.append("Evidence:")
        for e in ans["evidence"]:
            loc = ", ".join(f"{k}={v}" for k, v in e["locator"].items() if k not in ("bbox", "bbox_px", "panel", "component_bbox_px"))
            out.append(w(f"[{e['ref']}] {e['doc_title']} ({e['doc_id']}; {loc}; {e['method']}, "
                         f"conf {e['confidence']}, tier {e['trust_tier']} {TIER_LABEL.get(e['trust_tier'], '')}, "
                         f"{e['claim_status']})", "  "))
            out.append(w(f"“{e['quote'][:300]}”", "      "))
    if ans["conflicts"]:
        out.append("Conflicts / scoping:")
        for x in ans["conflicts"]:
            out.append(w(f"{x['conflict_id']} {x['kind']}: {x['explanation'][:400]}", "  - "))
            out.append(w(f"handling: {x['resolution']}", "      "))
    if ans["unknowns"]:
        out.append("Could not determine:")
        for u in ans["unknowns"]:
            out.append(w(u, "  - "))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    eng = Engine()
    qs = [" ".join(args.question)] if args.question else None
    if qs:
        ans = eng.ask(qs[0])
        print(json.dumps(ans, indent=2, ensure_ascii=False) if args.json else render(ans))
        return
    while True:
        try:
            q = input("\nask> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q:
            print(render(eng.ask(q)))


if __name__ == "__main__":
    main()
