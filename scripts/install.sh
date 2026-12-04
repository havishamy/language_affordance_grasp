#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

case "${1:-}" in
  --help|-h)
    printf '%s\n' 'Usage: ./scripts/install.sh [--cpu]' \
      'Default: install the Linux CUDA 12.1 runtime (requires conda).' \
      '--cpu: install the dependencies for API tests.'
    exit 0
    ;;
  --cpu)
    "${LAG_BOOTSTRAP_PYTHON:-python3.11}" -m venv .venvs/cpu
    .venvs/cpu/bin/python -m pip install -c environments/core-constraints.txt -e '.[test]'
    exit 0
    ;;
  "")
    ;;
  *)
    printf 'Unknown option: %s\n' "$1" >&2
    exit 2
    ;;
esac

sam3d_env="$project_root/.venvs/sam3d"
qwen_env="$project_root/.venvs/qwen-sam"
if [[ -L "$sam3d_env" || -L "$qwen_env" ]]; then
  printf '%s\n' 'This checkout has linked environments. Run the installer from a fresh checkout to create repository-local environments.' >&2
  exit 1
fi

conda_bin="${CONDA_EXE:-conda}"
if [[ ! -x "$sam3d_env/bin/python" ]]; then
  "$conda_bin" create --yes --prefix "$sam3d_env" --override-channels -c conda-forge \
    'python=3.11' pip 'cuda-toolkit=12.1' 'gxx_linux-64=12' ninja
fi

set +u
source "$("$conda_bin" info --base)/etc/profile.d/conda.sh"
conda activate "$sam3d_env"
set -u
export CUDA_HOME="$sam3d_env" FORCE_CUDA=1 MAX_JOBS="${MAX_JOBS:-4}"
sam3d_python="$sam3d_env/bin/python"

"$sam3d_python" -m pip install --index-url https://download.pytorch.org/whl/cu121 \
  'torch==2.5.1' 'torchvision==0.20.1'
"$sam3d_python" -m pip install -c environments/core-constraints.txt setuptools wheel packaging
"$sam3d_python" -m pip install -c environments/core-constraints.txt -e '.[test]' -r environments/sam3d-runtime.txt \
  --find-links https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html 'kaolin==0.17.0'
"$sam3d_python" -m pip install --no-build-isolation \
  'pytorch3d @ git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47' \
  'gsplat @ git+https://github.com/nerfstudio-project/gsplat.git@2323de5905d5e90e035f792fe65bad0fedd413e7'

# The vendored SAM3D selects this backend on these cards.
if "$sam3d_python" -c 'import torch; raise SystemExit(not any(any(model in torch.cuda.get_device_name(i) for model in ("A100", "H100", "H200")) for i in range(torch.cuda.device_count())))'; then
  "$sam3d_python" -m pip install --no-build-isolation 'flash-attn==2.8.3'
fi

"$sam3d_python" -m venv --system-site-packages "$qwen_env"
"$qwen_env/bin/python" -m pip install -r environments/qwen-sam2.txt
