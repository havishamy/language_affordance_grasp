"""Request-scoped base-table initialization. Pure NumPy; no scene correction."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np

BASE_TABLE_REFERENCE = {
    "frame": "base",
    "units": "meters",
    "normal": [0, 0, 1],
    "offset_m": 0.0,
    "apply_stage": "pose_initialization",
    "allowed_adjustment": "z_translation_only",
    "preserve_object_xy": True,
    "preserve_object_rotation": True,
    "preserve_object_scale": True,
    "postsolve_scene_transform": False,
}


def _unique_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate table reference field: {key}")
        result[key] = value
    return result


def parse_reference(value):
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value, object_pairs_hook=_unique_keys)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid table_plane_reference JSON: {exc}") from exc
    if not isinstance(value, dict) or set(value) != set(BASE_TABLE_REFERENCE):
        raise ValueError(
            "table_plane_reference must contain exactly the base z=0 initialization fields"
        )
    for key, expected in BASE_TABLE_REFERENCE.items():
        actual = value[key]
        if isinstance(expected, bool):
            valid = actual is expected
        elif key == "normal":
            valid = (
                isinstance(actual, list)
                and len(actual) == 3
                and all(type(v) in (int, float) and np.isfinite(v) for v in actual)
                and actual == expected
            )
        elif key == "offset_m":
            valid = type(actual) in (int, float) and np.isfinite(actual) and actual == 0
        else:
            valid = isinstance(actual, str) and actual == expected
        if not valid:
            raise ValueError(f"Unsupported table_plane_reference.{key}: {actual!r}")
    return deepcopy(value)


def load_reference(path):
    return None if not path else parse_reference(Path(path).read_text())


def _transform(value):
    value = np.asarray(value, dtype=np.float64)
    if (
        value.shape != (4, 4)
        or not np.isfinite(value).all()
        or not np.allclose(value[3], [0, 0, 0, 1], atol=1e-9)
        or not np.allclose(value[:3, :3].T @ value[:3, :3], np.eye(3), atol=0.02)
        or not np.isclose(np.linalg.det(value[:3, :3]), 1, atol=0.02)
    ):
        raise ValueError(
            "Table initialization requires a finite column-vector SE(3) transform"
        )
    return value


def _scale(value):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim == 0:
        value = np.repeat(value, 3)
    if value.shape != (3,) or not np.isfinite(value).all() or np.any(value <= 0):
        raise ValueError("Table initialization scale must be positive, scalar or XYZ")
    return value


def plane_in_camera(T_world_camera, reference):
    parse_reference(reference)
    transform = _transform(T_world_camera)
    return transform[:3, :3].T @ np.array([0.0, 0.0, 1.0]), float(transform[2, 3])


def initialize_pose_z_only(vertices_object, T_world_object, scale, reference):
    if parse_reference(reference) is None:
        raise ValueError("No table reference supplied for initialization")
    vertices = np.asarray(vertices_object, dtype=np.float64)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or not len(vertices)
        or not np.isfinite(vertices).all()
    ):
        raise ValueError("Table initialization needs finite canonical XYZ vertices")
    before = _transform(T_world_object).copy()
    scale = _scale(scale)
    points = (vertices * scale) @ before[:3, :3].T + before[:3, 3]
    minimum = float(points[:, 2].min())
    after = before.copy()
    after[2, 3] -= minimum
    minimum_after = float(
        ((vertices * scale) @ after[:3, :3].T + after[:3, 3])[:, 2].min()
    )
    audit = dict(
        T_world_object_before=before.tolist(),
        T_world_object_after=after.tolist(),
        scale_before=scale.tolist(),
        scale_after=scale.tolist(),
        support_min_z_before_m=minimum,
        support_min_z_after_m=minimum_after,
    )
    validate_initialization_audit(audit, vertices)
    return after, audit


def initialize_camera_pose_z_only(
    vertices_object, T_camera_object, scale, T_world_camera, reference
):
    world_camera = _transform(T_world_camera)
    before = world_camera @ _transform(T_camera_object)
    after, audit = initialize_pose_z_only(vertices_object, before, scale, reference)
    return np.linalg.inv(world_camera) @ after, audit


def validate_initialization_audit(audit, vertices_object=None):
    if not isinstance(audit, dict):
        raise ValueError("Missing genuine base-table initialization audit")
    before = _transform(audit["T_world_object_before"])
    after = _transform(audit["T_world_object_after"])
    difference = after - before
    delta = float(difference[2, 3])
    difference[2, 3] = 0
    if np.max(np.abs(difference)) > 1e-9:
        raise ValueError("Table initialization changed XY or rotation")
    scale_before, scale_after = (
        _scale(audit["scale_before"]),
        _scale(audit["scale_after"]),
    )
    if not np.array_equal(scale_before, scale_after):
        raise ValueError("Table initialization changed scale")
    low_before, low_after = (
        float(audit["support_min_z_before_m"]),
        float(audit["support_min_z_after_m"]),
    )
    if (
        not np.isfinite([low_before, low_after]).all()
        or abs(low_after) > 1e-6
        or abs((low_after - low_before) - delta) > 1e-9
    ):
        raise ValueError("Inconsistent table initialization support Z audit")
    if vertices_object is not None:
        vertices = np.asarray(vertices_object, dtype=np.float64)
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or not len(vertices)
            or not np.isfinite(vertices).all()
        ):
            raise ValueError("Invalid canonical vertices for table audit validation")
        for transform, recorded in ((before, low_before), (after, low_after)):
            actual = float(
                ((vertices * scale_before) @ transform[:3, :3].T + transform[:3, 3])[
                    :, 2
                ].min()
            )
            if abs(actual - recorded) > 1e-6:
                raise ValueError(
                    "Table initialization support Z does not match canonical vertices"
                )


def result_confirmation(reference, table_audits):
    reference = parse_reference(reference)
    if reference is None or not table_audits:
        raise ValueError("Cannot confirm an initialization that was not performed")
    for audit in table_audits.values():
        validate_initialization_audit(audit)
    return {**reference, "applied": True, "objects": deepcopy(table_audits)}


def validate_confirmation(confirmation, reference, vertices_by_object):
    reference = parse_reference(reference)
    if (
        not isinstance(confirmation, dict)
        or confirmation.get("applied") is not True
        or any(confirmation.get(key) != value for key, value in reference.items())
        or not isinstance(confirmation.get("objects"), dict)
        or set(confirmation["objects"]) != set(vertices_by_object)
    ):
        raise ValueError("Missing or mismatched base-table initialization confirmation")
    for name, vertices in vertices_by_object.items():
        validate_initialization_audit(confirmation["objects"][name], vertices)
