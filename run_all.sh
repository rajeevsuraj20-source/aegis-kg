#!/usr/bin/env bash
# Rebuild everything from the raw files and re-run the evaluation.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=src
PY=${PYTHON:-python3}
echo "== Step 2: ingest";            $PY -m aegis.ingest.run
echo "== Steps 3-6: build KB";       $PY -m aegis.kb.build
echo "== Step 8: evaluate";          $PY eval/run_eval.py
echo "== tests";                     $PY -m pytest -q tests
echo
echo "Ask a question:   PYTHONPATH=src python -m aegis.query.cli \"Is PS-04 the same as PS-40?\""
echo "Web UI:           PYTHONPATH=src python -m aegis.query.server   (then open http://127.0.0.1:8000)"
