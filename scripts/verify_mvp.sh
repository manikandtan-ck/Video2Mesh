#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -x .venv/bin/recon-poc ]; then
  echo "Missing .venv/bin/recon-poc. Run ./scripts/setup_python_env.sh first." >&2
  exit 1
fi

.venv/bin/python scripts/make_sample.py
.venv/bin/recon-poc run \
  --input ./data/samples \
  --output ./outputs/verify_mvp \
  --keyframes 4 \
  --resolution 128 \
  --mode dvlt \
  --meshing-mode meshflow \
  --max-points 1000 \
  --voxel-size 0.04 \
  --keep-largest-cluster \
  --overwrite
.venv/bin/python scripts/verify_mvp.py ./outputs/verify_mvp
