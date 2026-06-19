#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-python}"
RECON_BIN="${RECON_BIN:-recon-poc}"
if [ -x .venv/bin/python ]; then
  PYTHON_BIN=".venv/bin/python"
fi
if [ -x .venv/bin/recon-poc ]; then
  RECON_BIN=".venv/bin/recon-poc"
fi
"$PYTHON_BIN" scripts/make_sample.py
"$RECON_BIN" run \
  --input ./data/samples \
  --output ./outputs/run_001 \
  --keyframes 8 \
  --resolution 512 \
  --max-points 50000 \
  --voxel-size 0.02 \
  --keep-largest-cluster \
  --overwrite
