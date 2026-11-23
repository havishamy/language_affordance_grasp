#!/usr/bin/env python3
"""Check runtime files and package versions without allocating GPU memory."""
from importlib import metadata
import json
from pathlib import Path
import subprocess

from language_affordance_grasp.config import resolved_runtime

config = resolved_runtime()
missing = [path for path in config["models"].values() if not Path(path).exists()]
missing += [config["runtime"][key] for key in ("sam3d_python", "qwen_python")
            if not Path(config["runtime"][key]).is_file()]
checkpoint_dir = Path(config["models"]["sam3d_config"]).parent
from omegaconf import OmegaConf
pipeline = OmegaConf.load(config["models"]["sam3d_config"])
for key in pipeline:
    if key.endswith("_ckpt_path") and pipeline[key]:
        p = checkpoint_dir / pipeline[key]
        if not p.is_file():
            missing.append(str(p))
packages = {}
for name in ("torch", "torchvision", "numpy", "open3d", "trimesh", "pytorch3d", "kaolin", "MoGe", "fastapi"):
    packages[name] = metadata.version(name)
qwen_check = subprocess.run([config["runtime"]["qwen_python"], "-c",
    "from importlib.metadata import version; import json; print(json.dumps({n:version(n) for n in ['torch','transformers','bitsandbytes','accelerate']}))"],
    check=True, text=True, capture_output=True)
print(json.dumps(dict(missing=missing, sam3d_packages=packages,
                      qwen_packages=json.loads(qwen_check.stdout)), indent=2))
raise SystemExit(bool(missing))
