"""Download the public evaluation model without touching server environments."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/qwen_affordance_eval_20261117"
os.environ.setdefault("HF_HOME", str(RUN / "hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

from huggingface_hub import HfApi, snapshot_download

if __name__ == "__main__":
    repo = "Qwen/Qwen3-VL-8B-Instruct"
    info = HfApi().model_info(repo, files_metadata=True)
    patterns = ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"]
    revision = info.sha
    print(json.dumps({"model": repo, "revision": revision,
                      "weight_bytes": sum((f.size or 0) for f in info.siblings
                                          if f.rfilename.endswith('.safetensors'))}), flush=True)
    path = snapshot_download(repo, revision=revision,
                             local_dir=ROOT.parent / "model_cache/Qwen3-VL-8B-Instruct",
                             allow_patterns=patterns, max_workers=3)
    (RUN / "model_download.json").write_text(json.dumps(
        {"model": repo, "revision": revision, "path": path}, indent=2) + "\n")
    print("MODEL_READY " + path, flush=True)
