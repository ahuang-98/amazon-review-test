#!/usr/bin/env bash
# Run data engineering, exploration and fitting. Leave the test set for finish.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/SageMaker/uv:$HOME/.local/bin:$PATH"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLBACKEND=Agg
if [[ -f models/evaluation_started.json || -f reports/tables/test_overall.csv ]]; then
  echo "Evaluation already started. Resume with bash scripts/finish.sh." >&2
  exit 1
fi
if [[ $# -eq 0 ]]; then
  echo 'Use --bucket NAME for Athena or --reuse for verified local exports.' >&2
  exit 2
fi
uv sync --locked --quiet
if [[ "$1" != "--reuse" ]]; then
  .venv/bin/python -m amazon_review_sentiment.ingest "$@"
  for option in "$@"; do
    case "$option" in --check-only|--write-sql|--help|-h) exit 0 ;; esac
  done
elif [[ $# -ne 1 ]]; then
  echo "Use --reuse alone to resume with the existing data." >&2
  exit 2
fi
.venv/bin/python -c 'from pathlib import Path; from amazon_review_sentiment.sample import verify_exports; verify_exports(Path.cwd())'
.venv/bin/python eda.py
.venv/bin/python prepare_data.py
.venv/bin/python train.py
echo "Review reports/tables/validation.csv and split_support.csv. When ready, run bash scripts/finish.sh"
