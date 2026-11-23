#!/usr/bin/env bash
set -euo pipefail
LAG_PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$LAG_PROJECT_ROOT/.env.local" ]]; then
  set -a
  source "$LAG_PROJECT_ROOT/.env.local"
  set +a
fi
export PYTHONPATH="$LAG_PROJECT_ROOT/src"
LAG_RUN_PYTHON="${LAG_API_PYTHON:-$LAG_PROJECT_ROOT/.venvs/sam3d/bin/python}"
exec "$LAG_RUN_PYTHON" -m uvicorn language_affordance_grasp.api.app:app \
  --host "${LAG_API_HOST:-127.0.0.1}" --port "${LAG_API_PORT:-8000}" --workers 1
