#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/SageMaker/uv:$HOME/.local/bin:$PATH"
uv run --locked python -m amazon_review_sentiment.ingest "$@"
