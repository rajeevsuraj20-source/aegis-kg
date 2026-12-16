"""Build docs/Aegis_Architecture_Report.pdf from README.md + the generated evaluation outputs.

    python docs/build_report.py

Single source of truth: the report is the README (design) followed by the
evaluation report and the answers produced by the current build, so the PDF can
never drift from the code. Needs pandoc and a Chromium/Chrome binary.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS, OUT = ROOT / "docs", ROOT / "out"

CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
body { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1d2330; max-width: none; margin: 0; padding: 0; }
h1 { font-size: 19pt; margin: 0 0 4pt; color: #1d2330; }
h2 { font-size: 14pt; margin: 20pt 0 6pt; padding-bottom: 3pt; border-bottom: 1px solid #d9dde5; color: #23406e; page-break-after: avoid; }
h3 { font-size: 11.5pt; margin: 14pt 0 4pt; color: #23406e; page-break-after: avoid; }
p, li { orphans: 3; widows: 3; }
code { font-family: 'DejaVu Sans Mono', monospace; font-size: 8.8pt; background: #f3f5f8; padding: 0 2px; border-radius: 2px; }
pre { font-family: 'DejaVu Sans Mono', monospace; font-size: 7.4pt; line-height: 1.3; background: #f7f8fa; border: 1px solid #e3e6ec; padding: 7pt 8pt; border-radius: 4px; white-space: pre-wrap; page-break-inside: avoid; }
pre code { background: none; padding: 0; font-size: inherit; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font-size: 9pt; page-break-inside: auto; }
tr { page-break-inside: avoid; }
th, td { border: 1px solid #dfe3ea; padding: 3pt 5pt; vertical-align: top; text-align: left; }
th { background: #eef2f8; }
blockquote { margin: 6pt 0; padding: 4pt 10pt; border-left: 3px solid #c9d3e3; color: #444; }
.subtitle { color: #5b6474; font-size: 10pt; margin-bottom: 14pt; }
.pb { page-break-before: always; }
"""


def demote(md: str, by: int = 1) -> str:
    return re.sub(r"^(#+)", lambda m: "#" * min(len(m.group(1)) + by, 6), md, flags=re.M)


def main():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    readme = re.sub(r"^# .*\n", "", readme, count=1)
    readme = readme.split("## Setup")[0]
    ev = json.loads((OUT / "eval_results.json").read_text(encoding="utf-8"))
    evrep = (OUT / "eval_report.md").read_text(encoding="utf-8")
    evrep = re.sub(r"^# .*\n", "", evrep, count=1)

    parts = [
        "# Aegis Knowledge Ingestion Challenge — Architecture and Results Report\n",
        f'<div class="subtitle">Report generated {date.today().isoformat()} from the current build '
        f"(<code>docs/build_report.py</code>). Source code, data decisions and generated outputs are in the repository.</div>\n",
        "## Overview\n",
        readme,
        '<div class="pb"></div>\n',
        "## Appendix A — Evaluation report\n",
        demote(evrep, 1),
        '<div class="pb"></div>\n',
        "## Appendix B — Answers to the 23 evaluation questions\n",
        "Answer text exactly as returned by the query interface. `[n]` markers refer to evidence items "
        "(document, locator, verbatim quote), which are listed in full in `out/answers_official.md`.\n",
    ]
    for r in ev["official"]["rows"]:
        parts.append(f"### {r['id']}. {r['question']}\n")
        parts.append(f"*Status:* `{r['status']}` · *confidence:* {r['confidence']} · *cited documents:* "
                     f"{', '.join(r['cited_docs']) or '—'}\n")
        parts.append("> " + r["answer"].replace("\n", " ") + "\n")
    q2 = (OUT / "answers_official.md").read_text(encoding="utf-8").split("## Q2")[1].split("## Q3")[0]
    parts += ['<div class="pb"></div>\n', "## Appendix C — One full answer with evidence, conflicts and unknowns (Q2)\n", q2]
    md = "\n".join(parts)
    (DOCS / "report.md").write_text(md, encoding="utf-8")
    (DOCS / "report.css").write_text(CSS, encoding="utf-8")
    html = DOCS / "report.html"  # intermediate, deleted after printing
    subprocess.run(["pandoc", str(DOCS / "report.md"), "-f", "gfm+raw_html", "-t", "html5", "-s",
                    "--metadata", "pagetitle=Aegis Architecture and Results Report", "--css", "report.css",
                    "--embed-resources", "-o", str(html)], check=True, cwd=DOCS)
    chrome = next((shutil.which(c) for c in ("google-chrome", "chromium", "chromium-browser", "chrome") if shutil.which(c)), None)
    if not chrome:
        sys.exit("No Chrome/Chromium found; open docs/report.html and print to PDF instead.")
    pdf = DOCS / "Aegis_Architecture_Report.pdf"
    subprocess.run([chrome, "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", html.as_uri()], check=True, capture_output=True, timeout=120)
    html.unlink(missing_ok=True)
    print(f"-> {pdf}")


if __name__ == "__main__":
    main()
