from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from language_affordance_grasp.utils import write_json


MANUAL_AFFORDANCE_KEYS = {
    ("wide_mouth_bottle", "stopper"),
    ("wide_mouth_bottle", "body_grasp"),
    ("beaker", "mouth"),
    ("dropper", "bulb"),
    ("dropper_a", "bulb"),
    ("dropper_b", "bulb"),
}


def load_mask(path: str | Path, shape: tuple[int, int]) -> np.ndarray:
    mask = np.asarray(Image.open(path).convert("L")) > 0
    if mask.shape != shape:
        raise ValueError(f"Mask {path} has shape {mask.shape}, expected {shape}")
    return mask


def _manual_point_from_payload(
    payload: Any, object_name: str, region_name: str
) -> tuple[float, float]:
    try:
        point = payload[object_name][region_name]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Missing manual point {object_name}.{region_name}") from exc
    if not isinstance(point, list) or len(point) != 2:
        raise ValueError(f"Manual point {object_name}.{region_name} must be [u, v]")
    u, v = float(point[0]), float(point[1])
    if not math.isfinite(u) or not math.isfinite(v):
        raise ValueError(
            f"Manual point {object_name}.{region_name} contains NaN or Inf"
        )
    return u, v


def manual_heatmap(args: argparse.Namespace) -> dict[str, Any]:
    key = (args.object, args.region)
    if key not in MANUAL_AFFORDANCE_KEYS:
        raise ValueError(
            f"Unsupported manual affordance key: {args.object}.{args.region}"
        )
    if not math.isfinite(args.sigma) or args.sigma <= 0.0:
        raise ValueError("--sigma must be finite and positive")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rgb = np.asarray(Image.open(args.rgb).convert("RGB"), dtype=np.uint8)
    height, width = rgb.shape[:2]
    target_mask = load_mask(args.target_mask, (height, width))
    payload = json.loads(args.points_json)
    u, v = _manual_point_from_payload(payload, args.object, args.region)
    if not (0.0 <= u < width and 0.0 <= v < height):
        raise ValueError(
            f"Manual point {args.object}.{args.region}={[u, v]} is outside "
            f"the {width}x{height} image"
        )

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    sigma = float(args.sigma)
    heatmap = np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / (2.0 * sigma * sigma)).astype(
        np.float32
    )
    heatmap_path = output_dir / "affordance_heatmap.npy"
    np.save(heatmap_path, heatmap)
    normalized_u8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(str(output_dir / "affordance_heatmap.png"), normalized_u8)

    color = cv2.applyColorMap(normalized_u8, cv2.COLORMAP_JET)[..., ::-1]
    alpha = (0.55 * heatmap)[..., None]
    overlay = np.clip(rgb * (1.0 - alpha) + color * alpha, 0, 255).astype(np.uint8)
    point_uv_int = [int(round(u)), int(round(v))]
    cv2.circle(overlay, tuple(point_uv_int), 7, (255, 255, 255), -1)
    cv2.putText(
        overlay,
        f"manual {args.object}.{args.region}",
        (max(0, point_uv_int[0] - 80), max(18, point_uv_int[1] - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    Image.fromarray(overlay).save(output_dir / "affordance_overlay.png")

    sample_x = min(width - 1, max(0, point_uv_int[0]))
    sample_y = min(height - 1, max(0, point_uv_int[1]))
    inside_target = bool(target_mask[sample_y, sample_x])
    result = {
        "source": "manual",
        "object": args.object,
        "region": args.region,
        "point_uv": [u, v],
        "point_uv_rounded": point_uv_int,
        "sigma_px": sigma,
        "inside_target_mask": inside_target,
        "validation_bypassed": True,
        "heatmap_path": str(heatmap_path),
        "rgb_path": str(Path(args.rgb).resolve()),
        "target_mask_path": str(Path(args.target_mask).resolve()),
        "image_shape": [height, width],
    }
    write_json(output_dir / "affordance_metadata.json", result)
    write_json(output_dir / "quality_metrics.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result
