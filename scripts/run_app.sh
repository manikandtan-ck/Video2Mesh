#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [ -x .venv/bin/recon-poc ]; then
  exec .venv/bin/recon-poc ui
fi
exec recon-poc ui
