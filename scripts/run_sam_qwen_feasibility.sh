#!/usr/bin/env bash
set -euo pipefail

TEST_REPO=/home/dsj/code/language_affordance_grasp
TEST_PY="$TEST_REPO/runs/qwen_affordance_eval_20261117/.venv/bin/python"
TEST_OUT="$TEST_REPO/runs/qwen_affordance_eval_20261117/sam_instances_bf16"
TEST_SCRIPT="$TEST_REPO/scripts/benchmark_qwen_affordance.py"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
cd "$TEST_REPO"

if [[ ! -f "$TEST_OUT/manifest.json" ]]; then
  "$TEST_PY" "$TEST_SCRIPT" prepare --output "$TEST_OUT"
fi
"$TEST_PY" -u "$TEST_SCRIPT" ground --task objects --quantization bf16 --output "$TEST_OUT"
"$TEST_PY" -u "$TEST_SCRIPT" reparse --task objects --output "$TEST_OUT"
"$TEST_PY" -u "$TEST_SCRIPT" segment --task objects --output "$TEST_OUT"
"$TEST_PY" -u "$TEST_SCRIPT" prepare-sam-parts --output "$TEST_OUT"
"$TEST_PY" -u "$TEST_SCRIPT" ground --quantization bf16 --output "$TEST_OUT"
"$TEST_PY" -u "$TEST_SCRIPT" reparse --output "$TEST_OUT"
"$TEST_PY" -u "$TEST_SCRIPT" segment --output "$TEST_OUT"
"$TEST_PY" -u "$TEST_SCRIPT" render --output "$TEST_OUT"
