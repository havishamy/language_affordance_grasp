from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


from .utils import write_json
from .instances import (
    SINGLE_OBJECTS,
    DUAL_OBJECTS,
    affordances_for,
    DEFAULT_MINIMUM_DROPPER_SIZE_RATIO,
)

SUPPORTED_OBJECTS = SINGLE_OBJECTS


SUPPORTED_AFFORDANCES = {
    "wide_mouth_bottle": ["stopper", "body_grasp"],
    "beaker": ["mouth"],
    "dropper": ["bulb"],
}
DUAL_AFFORDANCES = affordances_for(DUAL_OBJECTS)


OBJECT_COLORS = {
    "wide_mouth_bottle": np.asarray([255, 150, 40], dtype=np.uint8),
    "beaker": np.asarray([70, 220, 120], dtype=np.uint8),
    "dropper": np.asarray([50, 180, 255], dtype=np.uint8),
    "dropper_a": np.asarray([50, 180, 255], dtype=np.uint8),
    "dropper_b": np.asarray([190, 120, 255], dtype=np.uint8),
}


REGION_COLORS = {
    ("wide_mouth_bottle", "stopper"): np.asarray([255, 255, 255], dtype=np.float32),
    ("wide_mouth_bottle", "body_grasp"): np.asarray([255, 130, 30], dtype=np.float32),
    ("beaker", "mouth"): np.asarray([255, 215, 0], dtype=np.float32),
    ("dropper", "bulb"): np.asarray([255, 0, 255], dtype=np.float32),
    ("dropper_a", "bulb"): np.asarray([255, 0, 255], dtype=np.float32),
    ("dropper_b", "bulb"): np.asarray([120, 100, 255], dtype=np.float32),
}


class ContractError(RuntimeError):
    def __init__(
        self,
        stage: str,
        code: str,
        message: str,
        object_name: str | None = None,
        region: str | None = None,
    ) -> None:
        super().__init__(message)
        self.payload = {
            "stage": stage,
            "object": object_name,
            "region": region,
            "code": code,
            "message": message,
        }


def parse_json_value(value: str, label: str) -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise ContractError(
            "input_validation",
            "INVALID_JSON_FIELD",
            f"{label} is not valid JSON: {exc}",
        ) from exc


def validate_request_shape(objects: Any, regions: Any) -> None:
    if objects != SINGLE_OBJECTS and objects != DUAL_OBJECTS:
        raise ContractError(
            "input_validation",
            "UNSUPPORTED_OBJECT_REQUEST",
            f"requested_objects must be {SINGLE_OBJECTS} or {DUAL_OBJECTS}, got {objects!r}",
        )
    expected = affordances_for(objects)
    if regions != expected:
        raise ContractError(
            "input_validation",
            "UNSUPPORTED_AFFORDANCE_REQUEST",
            f"requested_affordance_regions must be exactly {expected}, got {regions!r}",
        )


def validate_minimum_dropper_size_ratio(value=DEFAULT_MINIMUM_DROPPER_SIZE_RATIO):
    try:
        ratio = float(value)
    except (TypeError, ValueError) as exc:
        raise ContractError(
            "input_validation",
            "INVALID_DROPPER_SIZE_RATIO",
            "minimum_dropper_size_ratio must be finite and > 1",
        ) from exc
    if isinstance(value, bool) or not np.isfinite(ratio) or ratio <= 1:
        raise ContractError(
            "input_validation",
            "INVALID_DROPPER_SIZE_RATIO",
            "minimum_dropper_size_ratio must be finite and > 1",
        )
    return ratio


def _load_mapping(path: str | Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise ContractError(
            "input_validation", "INVALID_JSON_FILE", f"Unable to parse {label}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise ContractError(
            "input_validation",
            "INVALID_JSON_FILE",
            f"{label} must contain a JSON object",
        )
    return payload


def validate_inputs(args: argparse.Namespace) -> dict[str, Any]:
    from .table_reference import load_reference

    try:
        reference = load_reference(getattr(args, "table_plane_reference", None))
    except (ValueError, OSError) as exc:
        raise ContractError(
            "input_validation", "INVALID_TABLE_PLANE_REFERENCE", str(exc)
        ) from exc
    objects = parse_json_value(args.requested_objects_json, "requested_objects")
    regions = parse_json_value(
        args.requested_affordance_regions_json, "requested_affordance_regions"
    )
    validate_request_shape(objects, regions)
    ratio = validate_minimum_dropper_size_ratio(
        getattr(args, "minimum_dropper_size_ratio", DEFAULT_MINIMUM_DROPPER_SIZE_RATIO)
    )
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", args.capture_id):
        raise ContractError(
            "input_validation",
            "INVALID_CAPTURE_ID",
            "capture_id must contain 1 to 128 letters, digits, underscores, dots, or hyphens",
        )
    if not np.isfinite(args.depth_scale) or not (0.0 < args.depth_scale <= 1.0):
        raise ContractError(
            "input_validation",
            "INVALID_DEPTH_SCALE",
            "depth_scale must be finite and in (0, 1]",
        )

    try:
        rgb = np.asarray(Image.open(args.rgb).convert("RGB"))
        depth = np.asarray(Image.open(args.depth))
    except Exception as exc:
        raise ContractError(
            "input_validation",
            "INVALID_IMAGE",
            f"Unable to decode RGB/depth input: {exc}",
        ) from exc
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ContractError(
            "input_validation",
            "INVALID_RGB",
            f"RGB must be uint8 HxWx3, got {rgb.shape} {rgb.dtype}",
        )
    if depth.ndim != 2 or depth.dtype != np.uint16:
        raise ContractError(
            "input_validation",
            "INVALID_DEPTH",
            f"Depth must be uint16 HxW, got {depth.shape} {depth.dtype}",
        )
    if rgb.shape[:2] != depth.shape:
        raise ContractError(
            "input_validation",
            "IMAGE_SIZE_MISMATCH",
            f"RGB shape {rgb.shape[:2]} does not match depth shape {depth.shape}",
        )

    camera = _load_mapping(args.intrinsics, "camera JSON")
    required_camera = ("width", "height", "fx", "fy", "cx", "cy")
    missing = [key for key in required_camera if key not in camera]
    if missing:
        raise ContractError(
            "input_validation",
            "INVALID_INTRINSICS",
            f"camera JSON is missing {missing}",
        )
    height, width = depth.shape
    if int(camera["width"]) != width or int(camera["height"]) != height:
        raise ContractError(
            "input_validation",
            "INTRINSICS_SIZE_MISMATCH",
            f"camera size {(camera['height'], camera['width'])} does not match image size {(height, width)}",
        )
    intrinsics_values = np.asarray(
        [camera[key] for key in ("fx", "fy", "cx", "cy")], dtype=np.float64
    )
    if not np.isfinite(intrinsics_values).all() or np.any(intrinsics_values[:2] <= 0.0):
        raise ContractError(
            "input_validation",
            "INVALID_INTRINSICS",
            "Camera intrinsics must be finite with fx/fy > 0",
        )
    camera_scale = camera.get("depth_scale_m_per_unit")
    if camera_scale is not None and not np.isclose(
        float(camera_scale), args.depth_scale, rtol=1e-6, atol=1e-12
    ):
        raise ContractError(
            "input_validation",
            "DEPTH_SCALE_MISMATCH",
            f"Form depth_scale {args.depth_scale} does not match camera JSON value {camera_scale}",
        )

    world_ee = _load_mapping(args.world_ee, "T_world_ee JSON")
    if "T_world_ee" not in world_ee:
        raise ContractError(
            "input_validation",
            "INVALID_WORLD_EE",
            "T_world_ee JSON must contain T_world_ee",
        )
    transform = np.asarray(world_ee["T_world_ee"], dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ContractError(
            "input_validation",
            "INVALID_WORLD_EE",
            "T_world_ee must be a finite 4x4 matrix",
        )
    if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise ContractError(
            "input_validation",
            "INVALID_WORLD_EE",
            "T_world_ee must have homogeneous last row",
        )
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-2) or not np.isclose(
        np.linalg.det(rotation), 1.0, atol=2e-2
    ):
        raise ContractError(
            "input_validation",
            "INVALID_WORLD_EE",
            "T_world_ee rotation must be orthonormal",
        )

    result = {
        "capture_id": args.capture_id,
        "rgb_shape": list(rgb.shape),
        "depth_shape": list(depth.shape),
        "depth_dtype": str(depth.dtype),
        "depth_raw_range": [int(depth.min()), int(depth.max())],
        "depth_scale": float(args.depth_scale),
        "requested_objects": objects,
        "requested_affordance_regions": regions,
    }
    if objects == DUAL_OBJECTS:
        result["minimum_dropper_size_ratio"] = ratio
    if reference is not None:
        result["table_plane_reference"] = reference
    if args.output:
        write_json(Path(args.output), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def _load_mask(path: str | Path, shape: tuple[int, int]) -> np.ndarray:
    mask = np.asarray(Image.open(path).convert("L")) > 0
    if mask.shape != shape:
        raise ContractError(
            "affordance_validation",
            "MASK_SIZE_MISMATCH",
            f"Mask {path} has shape {mask.shape}, expected {shape}",
        )
    return mask


def validate_affordance(args: argparse.Namespace) -> dict[str, Any]:
    heatmap = np.asarray(np.load(args.heatmap), dtype=np.float64)
    if heatmap.ndim == 3:
        heatmap = heatmap[..., 0]
    if heatmap.ndim != 2 or not np.isfinite(heatmap).all():
        raise ContractError(
            "affordance_validation",
            "INVALID_HEATMAP",
            f"Affordance heatmap must be a finite 2D array, got {heatmap.shape}",
            args.object,
            args.region,
        )
    heatmap = np.maximum(heatmap, 0.0)
    target = _load_mask(args.target_mask, heatmap.shape)
    other = np.zeros(heatmap.shape, dtype=bool)
    for path in args.other_mask:
        other |= _load_mask(path, heatmap.shape)
    other &= ~target
    if not np.any(target) or float(heatmap.max()) <= 0.0:
        raise ContractError(
            "affordance_validation",
            "EMPTY_AFFORDANCE",
            "Target mask or affordance heatmap is empty",
            args.object,
            args.region,
        )

    y_peak, x_peak = np.unravel_index(int(np.argmax(heatmap)), heatmap.shape)
    ys, xs = np.where(target)
    y_min, y_max = int(ys.min()), int(ys.max()) + 1
    relative_y = (float(y_peak) - y_min) / max(y_max - y_min, 1)
    desired = target.copy()
    if args.region == "stopper":
        desired[int(round(y_min + 0.30 * (y_max - y_min))) :, :] = False
    elif args.region == "mouth":
        desired[int(round(y_min + 0.30 * (y_max - y_min))) :, :] = False
    elif args.region == "bulb":
        desired[int(round(y_min + 0.45 * (y_max - y_min))) :, :] = False
    elif args.region == "body_grasp":
        desired[: int(round(y_min + 0.30 * (y_max - y_min))), :] = False
        desired[int(round(y_min + 0.85 * (y_max - y_min))) :, :] = False
    target_peak = float(heatmap[target].max())
    other_peak = float(heatmap[other].max()) if np.any(other) else 0.0
    valid = bool(
        target[y_peak, x_peak] and desired[y_peak, x_peak] and target_peak > other_peak
    )
    metrics = {
        "object": args.object,
        "region": args.region,
        "argmax_uv": [int(x_peak), int(y_peak)],
        "argmax_inside_target": bool(target[y_peak, x_peak]),
        "argmax_inside_expected_vertical_band": bool(desired[y_peak, x_peak]),
        "argmax_relative_y": relative_y,
        "target_peak": target_peak,
        "other_peak": other_peak,
        "valid": valid,
    }
    write_json(Path(args.output), metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    if not valid:
        raise ContractError(
            "affordance_validation",
            "AFFORDANCE_OUTSIDE_REQUESTED_REGION",
            f"Affordance validation failed: {metrics}",
            args.object,
            args.region,
        )
    return metrics


def validate_affordance_separation(args: argparse.Namespace) -> dict[str, Any]:
    first = np.asarray(np.load(args.first_heatmap), dtype=np.float64)
    second = np.asarray(np.load(args.second_heatmap), dtype=np.float64)
    if first.ndim == 3:
        first = first[..., 0]
    if second.ndim == 3:
        second = second[..., 0]
    if first.shape != second.shape or first.ndim != 2:
        raise ContractError(
            "affordance_validation",
            "HEATMAP_SIZE_MISMATCH",
            f"Heatmap shapes differ: {first.shape} vs {second.shape}",
            args.object,
            f"{args.first_region}_vs_{args.second_region}",
        )
    mask = _load_mask(args.target_mask, first.shape)
    first[~np.isfinite(first)] = 0.0
    second[~np.isfinite(second)] = 0.0
    first_values = first[mask]
    second_values = second[mask]
    first_active = mask & (first >= np.quantile(first_values, 1.0 - args.top_fraction))
    second_active = mask & (
        second >= np.quantile(second_values, 1.0 - args.top_fraction)
    )
    intersection = int(np.logical_and(first_active, second_active).sum())
    union = int(np.logical_or(first_active, second_active).sum())
    top_iou = float(intersection / max(union, 1))
    first_y, first_x = np.unravel_index(int(np.argmax(first)), first.shape)
    second_y, second_x = np.unravel_index(int(np.argmax(second)), second.shape)
    ys = np.where(mask)[0]
    height = max(int(ys.max() - ys.min() + 1), 1)
    vertical_gap = float(abs(second_y - first_y) / height)
    result = {
        "object": args.object,
        "first_region": args.first_region,
        "second_region": args.second_region,
        "first_argmax_uv": [int(first_x), int(first_y)],
        "second_argmax_uv": [int(second_x), int(second_y)],
        "top_fraction": float(args.top_fraction),
        "top_region_iou": top_iou,
        "vertical_peak_gap_fraction": vertical_gap,
        "max_iou": float(args.max_iou),
        "min_vertical_gap": float(args.min_vertical_gap),
        "valid": bool(
            top_iou <= args.max_iou and vertical_gap >= args.min_vertical_gap
        ),
    }
    write_json(Path(args.output), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["valid"]:
        raise ContractError(
            "affordance_validation",
            "AFFORDANCE_REGIONS_NOT_SEPARATED",
            f"Affordance regions overlap too strongly: {result}",
            args.object,
            f"{args.first_region}_vs_{args.second_region}",
        )
    return result
