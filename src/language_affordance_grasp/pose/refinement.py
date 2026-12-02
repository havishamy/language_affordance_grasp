"""Configurable refinement of cached SAM3D meshes, without generative inference."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

from language_affordance_grasp.config import PROJECT_ROOT as ROOT

LEGACY_PARAMETERS = dict(
    render_min_size=640,
    optimize_steps=120,
    lr_scale=0.002,
    lr_yaw=0.002,
    lr_tilt=0.0005,
    lr_shift=0.0002,
    lr_lift=0.0005,
    scale_search_steps=19,
    scale_search_min_ratio=0.60,
    scale_search_max_ratio=1.05,
    scale_only_steps=15,
    max_tangent_shift=0.005,
    shift_reg_weight=0.05,
    shift_reg_reference=0.005,
    early_stop_patience=40,
    early_stop_min_delta=0.0001,
    log_every_n_steps=5,
)
OPTION_KEYS = {
    "max_tilt_deg",
    "max_lift_m",
    "tilt_reg_weight",
    "lift_reg_weight",
    "mask_weight",
    "iou_weight",
    "contact_weight",
    "penetration_weight",
    "axis_weight",
    "penetration_tail_weight",
    "scale_reg_weight",
    "summary_only",
    "scale_min_ratio",
    "scale_max_ratio",
    "axis_method",
    "axis_direction_policy",
    "initial_yaw_count",
    "direction_search",
    "forced_axis_sign",
    "direction_choice",
    "allow_cpu_fallback",
}
EXTRA_KEYS = {
    "overlay_every_n_steps",
    "alignment_every_n_steps",
    "max_search_down_px",
    "support_bottom_band",
    "local_window_radius_px",
    "max_depth_deviation_m",
    "refinement_options",
}


def validate_parameters(parameters):
    if not isinstance(parameters, dict):
        raise ValueError("Refinement parameters must be an object")
    unknown = set(parameters) - set(LEGACY_PARAMETERS) - EXTRA_KEYS
    if unknown:
        raise ValueError(f"Unknown refinement parameters: {sorted(unknown)}")
    for key, value in parameters.items():
        if key == "refinement_options":
            continue
        if value is None and key == "early_stop_patience":
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"Invalid refinement parameter {key}={value!r}")
    for key in ("render_min_size", "optimize_steps", "log_every_n_steps"):
        if key in parameters and (
            not isinstance(parameters[key], int) or parameters[key] < 1
        ):
            raise ValueError(f"{key} must be a positive integer")
    if (
        parameters.get("max_tangent_shift", 1) <= 0
        or parameters.get("shift_reg_reference", 1) <= 0
    ):
        raise ValueError("Shift bound/reference must be positive")
    options = parameters.get("refinement_options", {})
    if not isinstance(options, dict) or set(options) - OPTION_KEYS:
        raise ValueError("Unknown or invalid refinement_options")
    for key, value in options.items():
        if key == "axis_method":
            if value not in (
                "vertex_pca",
                "surface_pca",
                "trimmed_pca",
                "slice_centerline",
                "support_centerline",
                "support_plane",
                "consensus",
            ):
                raise ValueError("Unknown axis_method")
        elif key == "axis_direction_policy":
            if value not in ("silhouette", "support_geometry", "audit_geometry"):
                raise ValueError("Unknown axis_direction_policy")
        elif key == "direction_search":
            if value not in ("initial_only", "optimize_both"):
                raise ValueError("Unknown direction_search")
        elif key == "direction_choice":
            if value not in ("final_iou", "validated_final_iou", "support_tiebreak"):
                raise ValueError("Unknown direction_choice")
        elif key == "forced_axis_sign":
            if value not in (-1, 0, 1):
                raise ValueError("Invalid forced_axis_sign")
        elif key in ("summary_only", "allow_cpu_fallback"):
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be a boolean")
        elif (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"Invalid refinement option {key}={value!r}")
    if options.get("max_tilt_deg", 0) > 30 or options.get("max_lift_m", 0) > 0.05:
        raise ValueError("Refinement bounds exceed 30 degrees / 5 cm")
    if options.get("scale_min_ratio", 0.5) <= 0 or options.get(
        "scale_min_ratio", 0.5
    ) > options.get("scale_max_ratio", 1.5):
        raise ValueError("Invalid refinement scale range")
    if "initial_yaw_count" in options and (
        not isinstance(options["initial_yaw_count"], int)
        or not 1 <= options["initial_yaw_count"] <= 8
    ):
        raise ValueError("initial_yaw_count must be in 1..8")
    return copy.deepcopy(parameters)


def load_profile(path=None, mode="selected"):
    if mode == "legacy":
        return {
            "name": "legacy",
            "parameters": copy.deepcopy(LEGACY_PARAMETERS),
            "source": "built-in",
        }
    chosen = Path(path) if path else ROOT / "configs/pose_refinement.json"
    if not chosen.exists() and path is None:
        return {
            "name": "legacy",
            "parameters": copy.deepcopy(LEGACY_PARAMETERS),
            "source": "built-in (no selected profile)",
        }
    data = json.loads(chosen.read_text(encoding="utf-8"))
    validate_parameters(data.get("parameters"))
    for obj, overrides in data.get("object_overrides", {}).items():
        if obj not in ("wide_mouth_bottle", "beaker", "dropper"):
            raise ValueError(f"Unsupported object override {obj}")
        validate_parameters(overrides)
        if {
            "axis_method",
            "axis_direction_policy",
            "direction_search",
            "direction_choice",
            "forced_axis_sign",
            "initial_yaw_count",
        } & set(overrides.get("refinement_options", {})):
            raise ValueError(
                "axis_method must be global; object-specific axis selection is not supported"
            )
    data["source"] = str(chosen.resolve())
    data["sha256"] = hashlib.sha256(chosen.read_bytes()).hexdigest()
    return data


def refinement_kwargs(profile, obj=None):
    if obj in ("dropper_a", "dropper_b"):
        obj = "dropper"
    values = {**LEGACY_PARAMETERS, **profile["parameters"]}
    overrides = profile.get("object_overrides", {}).get(obj, {})
    if {
        "axis_method",
        "axis_direction_policy",
        "direction_search",
        "direction_choice",
        "forced_axis_sign",
        "initial_yaw_count",
    } & set(overrides.get("refinement_options", {})):
        raise ValueError("axis_method must be global for every object")
    options = {
        **values.get("refinement_options", {}),
        **overrides.get("refinement_options", {}),
    }
    values.update(overrides)
    if options:
        values["refinement_options"] = options
    return validate_parameters(values)
