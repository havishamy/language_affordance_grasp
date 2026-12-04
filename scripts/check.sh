#!/usr/bin/env bash
set -euo pipefail
LAG_PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$LAG_PROJECT_ROOT/src"
cd "$LAG_PROJECT_ROOT"
mkdir -p runs
exec "${LAG_PIPELINE_PYTHON:-$LAG_PROJECT_ROOT/.venvs/sam3d/bin/python}" -m unittest discover -s tests -v
