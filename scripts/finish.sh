#!/usr/bin/env bash
# Re-running this script after evaluation rebuilds the report using saved test results.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/SageMaker/uv:$HOME/.local/bin:$PATH"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLBACKEND=Agg
uv sync --locked --quiet
.venv/bin/python -m amazon_review_sentiment.publish --preflight
.venv/bin/python -m pytest -q --junitxml=data/tests.xml
if [[ ! -f reports/tables/test_overall.csv ]]; then
  .venv/bin/python evaluate.py
fi
.venv/bin/python -m amazon_review_sentiment.publish
