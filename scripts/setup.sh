#!/usr/bin/env bash
set -euo pipefail
LAG_PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$LAG_PROJECT_ROOT/.env.local" ]]; then
  set -a
  source "$LAG_PROJECT_ROOT/.env.local"
  set +a
fi
LAG_RUN_PYTHON="${LAG_PIPELINE_PYTHON:-$LAG_PROJECT_ROOT/.venvs/sam3d/bin/python}"
if [[ ! -x "$LAG_RUN_PYTHON" ]]; then
  printf '%s\n' 'Missing SAM3D Python. Run ./scripts/install.sh first.' >&2
  exit 1
fi
export PYTHONPATH="$LAG_PROJECT_ROOT/src"
exec "$LAG_RUN_PYTHON" "$LAG_PROJECT_ROOT/scripts/check_environment.py"
