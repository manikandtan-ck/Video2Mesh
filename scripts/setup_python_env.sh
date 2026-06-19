#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required. Install it from https://docs.astral.sh/uv/ or use pip/venv manually." >&2
  exit 1
fi

uv venv --python 3.11
uv pip install -e ".[dev,ui]"
echo "Environment ready. Activate it with: source .venv/bin/activate"
