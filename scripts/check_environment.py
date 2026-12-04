#!/usr/bin/env python3
"""Check runtime files and package versions without allocating GPU memory."""

import json
from pathlib import Path
import subprocess
import sys

import yaml

from language_affordance_grasp.config import resolved_runtime


def versions(python, names):
    check = subprocess.run(
        [
            str(python),
            "-c",
            "import json, sys\n"
            "from importlib.metadata import PackageNotFoundError, version\n"
            "packages = {}\n"
            "for name in sys.argv[1:]:\n"
            "    try:\n"
            "        packages[name] = version(name)\n"
            "    except PackageNotFoundError:\n"
            "        packages[name] = None\n"
            "print(json.dumps(packages))",
            *names,
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    return json.loads(check.stdout)


def main():
    config = resolved_runtime()
    paths = {key: Path(path) for key, path in config["models"].items()}
    missing = [str(path) for path in paths.values() if not path.exists()]
    pipeline_config = paths["sam3d_config"]
    if pipeline_config.is_file():
        pipeline = yaml.safe_load(pipeline_config.read_text())
        for key, value in pipeline.items():
            if value and key.endswith(("_ckpt_path", "_config_path")):
                path = pipeline_config.parent / value
                if not path.is_file() or not path.stat().st_size:
                    missing.append(str(path.resolve()))
    qwen = paths["qwen"]
    if qwen.is_dir():
        for name in ("config.json", "tokenizer.json", "preprocessor_config.json"):
            if not (qwen / name).is_file():
                missing.append(str(qwen / name))
        index = qwen / "model.safetensors.index.json"
        if index.is_file():
            for name in set(json.loads(index.read_text())["weight_map"].values()):
                if not (qwen / name).is_file() or not (qwen / name).stat().st_size:
                    missing.append(str(qwen / name))
        elif not (qwen / "model.safetensors").is_file():
            missing.append(str(qwen / "model.safetensors"))
    for name in ("sam2", "moge"):
        if paths[name].is_file() and not paths[name].stat().st_size:
            missing.append(str(paths[name]))

    sam3d = versions(
        sys.executable,
        (
            "torch",
            "torchvision",
            "numpy",
            "open3d",
            "trimesh",
            "pytorch3d",
            "kaolin",
            "gsplat",
            "MoGe",
            "fastapi",
        ),
    )
    qwen_python = Path(config["runtime"]["qwen_python"])
    qwen_packages = {}
    if qwen_python.is_file():
        qwen_packages = versions(
            qwen_python, ("torch", "transformers", "bitsandbytes", "accelerate")
        )
        missing.extend(
            f"{qwen_python}: {key}"
            for key, version in qwen_packages.items()
            if version is None
        )
    else:
        missing.append(str(qwen_python))
    missing.extend(
        f"{sys.executable}: {key}" for key, version in sam3d.items() if version is None
    )
    print(
        json.dumps(
            dict(
                missing=sorted(set(missing)),
                sam3d_packages=sam3d,
                qwen_packages=qwen_packages,
            ),
            indent=2,
        )
    )
    return bool(missing)


if __name__ == "__main__":
    raise SystemExit(main())
