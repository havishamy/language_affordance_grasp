"""Project-relative configuration shared by API, CLI and model workers."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_path(value: str | Path) -> Path:
    path = Path(os.path.expandvars(str(value))).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def interpreter_path(value: str | Path) -> Path:
    # Resolving bin/python follows its symlink into the base interpreter and
    # bypasses pyvenv.cfg, silently losing the Qwen environment's dependencies.
    path = Path(os.path.expandvars(str(value))).expanduser()
    return Path(os.path.abspath(path if path.is_absolute() else PROJECT_ROOT / path))


def load_config(path: str | Path | None = None) -> dict:
    chosen = project_path(path or os.environ.get("LAG_CONFIG", "configs/default.yaml"))
    data = yaml.safe_load(chosen.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Expected a configuration mapping: {chosen}")
    return data


def resolved_runtime(path: str | Path | None = None) -> dict:
    config = load_config(path)
    overrides = {
        "qwen": "LAG_QWEN_MODEL",
        "sam2": "LAG_SAM_CHECKPOINT",
        "sam3d_config": "LAG_SAM3D_CONFIG",
        "moge": "LAG_MOGE_CHECKPOINT",
        "dinov2": "LAG_DINOV2_REPO",
        "sam3d_repo": "LAG_SAM3D_REPO",
        "sam2_repo": "LAG_SAM_REPO",
        "pose_profile": "LAG_POSE_REFINEMENT_CONFIG",
    }
    for key, env in overrides.items():
        config["models"][key] = str(
            project_path(os.environ.get(env, config["models"][key]))
        )
    config["runtime"]["sam3d_python"] = str(
        interpreter_path(
            os.environ.get(
                "LAG_PIPELINE_PYTHON",
                config["runtime"].get("sam3d_python", sys.executable),
            )
        )
    )
    config["runtime"]["qwen_python"] = str(
        interpreter_path(
            os.environ.get("LAG_QWEN_PYTHON", config["runtime"]["qwen_python"])
        )
    )
    config["runtime"]["quantization"] = os.environ.get(
        "LAG_QWEN_QUANTIZATION", config["runtime"].get("quantization", "nf4")
    )
    return config


def worker_environment(config: dict, gpu: str | int, output: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=str(gpu),
        PYTHONPATH=str(PROJECT_ROOT / "src"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        LIDRA_SKIP_INIT="true",
        LAG_DINOV2_REPO=config["models"]["dinov2"],
        LAG_MOGE_CHECKPOINT=config["models"]["moge"],
        MPLCONFIGDIR=str(output / ".matplotlib"),
        XDG_CONFIG_HOME=str(output / ".config"),
        CONDA_PREFIX=str(Path(config["runtime"]["sam3d_python"]).parent.parent),
    )
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return env
