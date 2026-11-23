from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np
import trimesh
from PIL import Image
from .utils import write_json

SAM3D_TO_OPENCV = np.diag([-1.0, -1.0, 1.0, 1.0])


def _as_transform(value: Any, label: str) -> np.ndarray:
    transform = np.asarray(value, dtype=np.float64)
    if transform.shape != (4, 4):
        raise ValueError(f"{label} must be a 4x4 matrix, got {transform.shape}")
    if not np.isfinite(transform).all():
        raise ValueError(f"{label} contains non-finite values")
    if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-5):
        raise ValueError(f"{label} must have homogeneous last row [0, 0, 0, 1]")
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-2):
        raise ValueError(f"{label} rotation is not orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=2e-2):
        raise ValueError(f"{label} rotation determinant must be +1")
    return transform


def _matrix_from_mapping(
    mapping: dict[str, Any], keys: tuple[str, ...]
) -> tuple[np.ndarray | None, str | None]:
    for key in keys:
        if key in mapping:
            return _as_transform(mapping[key], key), key
    return None, None


def load_transform_file(
    path: str | Path, preferred_keys: tuple[str, ...] = ()
) -> tuple[np.ndarray, str]:
    transform_path = Path(path).expanduser().resolve()
    if transform_path.suffix.lower() == ".npy":
        return (
            _as_transform(np.load(transform_path), transform_path.name),
            "matrix_file",
        )
    if transform_path.suffix.lower() == ".json":
        with transform_path.open("r", encoding="utf-8") as file_handle:
            payload = json.load(file_handle)
        if isinstance(payload, list):
            return _as_transform(payload, transform_path.name), "matrix_file"
        if not isinstance(payload, dict):
            raise ValueError(f"Expected a matrix or mapping in {transform_path}")
        matrix, key = _matrix_from_mapping(
            payload, preferred_keys + ("matrix", "transform", "T")
        )
        if matrix is None or key is None:
            available = ", ".join(sorted(payload))
            raise ValueError(
                f"No supported transform key found in {transform_path}; available keys: {available}"
            )
        return matrix, key
    return _as_transform(np.loadtxt(transform_path), transform_path.name), "matrix_file"


def resolve_world_from_opencv_camera(
    calibration_path: str | Path,
    world_ee_path: str | Path | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    calibration_path = Path(calibration_path).expanduser().resolve()
    direct_keys = ("T_world_cam", "T_base_cam", "T_world_camera", "camera_to_world")
    ee_cam_keys = ("T_ee_cam", "T_gripper_cam", "T_gripper_camera", "camera_to_gripper")
    cam_ee_keys = ("T_cam_ee", "T_cam_gripper", "gripper_to_camera")
    world_ee_keys = ("T_world_ee", "T_base_ee", "T_base_gripper", "gripper_to_world")

    payload: dict[str, Any] | None = None
    if calibration_path.suffix.lower() == ".json":
        with calibration_path.open("r", encoding="utf-8") as file_handle:
            loaded = json.load(file_handle)
        if isinstance(loaded, dict):
            payload = loaded

    if payload is not None:
        direct, direct_key = _matrix_from_mapping(payload, direct_keys)
        if direct is not None:
            return direct, {
                "mode": "direct_world_camera",
                "calibration_path": str(calibration_path),
                "source_key": direct_key,
            }

        ee_cam, ee_cam_key = _matrix_from_mapping(payload, ee_cam_keys)
        if ee_cam is None:
            cam_ee, cam_ee_key = _matrix_from_mapping(payload, cam_ee_keys)
            if cam_ee is not None:
                ee_cam = np.linalg.inv(cam_ee)
                ee_cam_key = f"inverse({cam_ee_key})"
        embedded_world_ee, embedded_world_ee_key = _matrix_from_mapping(
            payload, world_ee_keys
        )
        if world_ee_path:
            world_ee, world_ee_key = load_transform_file(world_ee_path, world_ee_keys)
            world_ee_source = str(Path(world_ee_path).expanduser().resolve())
        else:
            world_ee, world_ee_key = embedded_world_ee, embedded_world_ee_key
            world_ee_source = str(calibration_path)
        if ee_cam is not None and world_ee is not None:
            return _as_transform(world_ee @ ee_cam, "T_world_cam"), {
                "mode": "eye_in_hand",
                "calibration_path": str(calibration_path),
                "eye_in_hand_key": ee_cam_key,
                "world_ee_path": world_ee_source,
                "world_ee_key": world_ee_key,
            }
        if ee_cam is not None:
            raise ValueError(
                "Eye-in-hand calibration provides T_ee_cam but no capture-time T_world_ee. "
                "Add T_world_ee/T_base_ee to the calibration JSON or pass --world-ee."
            )

    calibration, calibration_key = load_transform_file(
        calibration_path,
        direct_keys + ee_cam_keys + cam_ee_keys,
    )
    if world_ee_path:
        world_ee, world_ee_key = load_transform_file(world_ee_path, world_ee_keys)
        return _as_transform(world_ee @ calibration, "T_world_cam"), {
            "mode": "eye_in_hand_matrix_files",
            "calibration_path": str(calibration_path),
            "eye_in_hand_key": calibration_key,
            "world_ee_path": str(Path(world_ee_path).expanduser().resolve()),
            "world_ee_key": world_ee_key,
        }

    return calibration, {
        "mode": "direct_world_camera_matrix_file",
        "calibration_path": str(calibration_path),
        "source_key": calibration_key,
    }


def load_mesh(path: str | Path) -> trimesh.Trimesh:
    mesh_like = trimesh.load(str(path), process=False)
    if isinstance(mesh_like, trimesh.Scene):
        if not mesh_like.geometry:
            raise ValueError(f"No mesh geometry found in {path}")
        mesh = trimesh.util.concatenate(
            tuple(item.copy() for item in mesh_like.geometry.values())
        )
    elif isinstance(mesh_like, trimesh.Trimesh):
        mesh = mesh_like.copy()
    else:
        raise TypeError(f"Expected triangle mesh in {path}, got {type(mesh_like)}")
    mesh.remove_unreferenced_vertices()
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"Mesh is empty in {path}")
    return mesh


def validate_mask(
    mask_path: str | Path, rgb_path: str | Path, label: str, min_area: int
) -> dict[str, Any]:
    mask = np.asarray(Image.open(mask_path).convert("L")) > 0
    rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
    if mask.shape != rgb.shape[:2]:
        raise ValueError(
            f"{label} mask shape {mask.shape} does not match RGB shape {rgb.shape[:2]}"
        )
    area = int(mask.sum())
    if area < int(min_area):
        raise ValueError(
            f"{label} mask has only {area} pixels; expected at least {min_area}"
        )
    result = {
        "label": label,
        "mask_path": str(Path(mask_path).resolve()),
        "shape": list(mask.shape),
        "area_px": area,
        "fraction": float(area / mask.size),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def normalize_intrinsics_file(
    input_path: str | Path, output_path: str | Path
) -> dict[str, Any]:
    input_path = Path(input_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    with input_path.open("r", encoding="utf-8") as file_handle:
        payload = json.load(file_handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected intrinsics mapping in {input_path}")

    source_key = "root"
    source = payload
    for candidate in ("aligned_depth_intrinsics", "color_intrinsics", "intrinsics"):
        if candidate in payload and isinstance(payload[candidate], dict):
            source_key = candidate
            source = payload[candidate]
            break
    if "K" in payload:
        matrix = np.asarray(payload["K"], dtype=np.float64)
        if matrix.shape != (3, 3):
            raise ValueError(f"K must be 3x3 in {input_path}")
        fx, fy, cx, cy = matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2]
        source_key = "K"
    else:
        fx = float(source["fx"])
        fy = float(source.get("fy", fx))
        cx = float(source.get("cx", source.get("ppx")))
        cy = float(source.get("cy", source.get("ppy")))
    canonical = {
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
        "source_path": str(input_path),
        "source_key": source_key,
    }
    if "width" in source:
        canonical["width"] = int(source["width"])
    if "height" in source:
        canonical["height"] = int(source["height"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, canonical)
    print(json.dumps(canonical, ensure_ascii=False, indent=2))
    return canonical


def validate_calibration(
    calibration_path: str | Path, world_ee_path: str | Path | None
) -> dict[str, Any]:
    transform, info = resolve_world_from_opencv_camera(calibration_path, world_ee_path)
    result = {
        "valid": True,
        "calibration": info,
        "T_world_opencv_camera": transform.tolist(),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result
