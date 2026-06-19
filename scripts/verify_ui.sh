#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PORT="${PORT:-8501}"
LOG_PATH="${LOG_PATH:-/tmp/video2mesh_streamlit_ui.log}"

if [ ! -x .venv/bin/streamlit ]; then
  echo "Missing .venv/bin/streamlit. Run ./scripts/setup_python_env.sh first." >&2
  exit 1
fi

.venv/bin/streamlit run src/mac_3d_recon_poc/ui/app.py \
  --server.headless true \
  --server.port "$PORT" \
  --server.address 127.0.0.1 \
  >"$LOG_PATH" 2>&1 &
pid=$!

cleanup() {
  kill "$pid" >/dev/null 2>&1 || true
  wait "$pid" >/dev/null 2>&1 || true
}
trap cleanup EXIT

for _ in $(seq 1 30); do
  if curl -fsS "http://127.0.0.1:${PORT}" >/dev/null; then
    echo "Streamlit UI verified at http://127.0.0.1:${PORT}"
    exit 0
  fi
  sleep 1
done

echo "Streamlit UI did not become ready. Last log lines:" >&2
tail -n 60 "$LOG_PATH" >&2 || true
exit 1
