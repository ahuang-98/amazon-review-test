#!/usr/bin/env bash
# Run in a JupyterLab terminal opened on a SageMaker notebook instance.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/SageMaker/uv:$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  mkdir -p "$HOME/SageMaker/uv"
  curl -LsSf https://astral.sh/uv/install.sh | UV_INSTALL_DIR="$HOME/SageMaker/uv" sh
fi
export UV_LINK_MODE=copy
uv --version
uv sync --locked --python 3.13
.venv/bin/python -m pytest -q
echo "Setup complete. Choose the source in the run guide."
