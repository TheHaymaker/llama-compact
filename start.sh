#!/bin/bash
# Launch the auto-compacting proxy in front of llama-server.
# Usage: BACKEND_URL=http://127.0.0.1:8080 PORT=8737 bash start.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
exec "$PY" compact_proxy.py \
  --backend "${BACKEND_URL:-http://127.0.0.1:8080}" \
  --port "${PORT:-8737}" \
  --threshold "${COMPACTION_THRESHOLD:-0.80}" \
  --keep-recent "${KEEP_RECENT:-6}"