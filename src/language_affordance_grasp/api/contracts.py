from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from language_affordance_grasp.instances import (
    SINGLE_OBJECTS,
    DUAL_OBJECTS,
    affordances_for,
    object_class,
    scene_name,
    MODEL_TRANSFORM_CONVENTION,
)
from language_affordance_grasp.validation import validate_request_shape


def required_artifacts(objects=SINGLE_OBJECTS):
    paths = [
        "result.json",
        "job.json",
        "pipeline.log",
        "00_segmentation/depth_clouds/depth_clouds.json",
        "overlays/segmentation_overlay.png",
        "overlays/affordance_overlay.png",
    ]
    paths += [f"models/{scene_name(objects)}.{ext}" for ext in ("ply", "glb")]
    for name, parts in affordances_for(objects).items():
        paths += [
            f"models/{name}_{suffix}"
            for suffix in (
                "world.ply",
                "canonical.ply",
                "camera_mesh.ply",
                "world_mesh.ply",
                "world_mesh.glb",
            )
        ]
        paths += [
            f"00_segmentation/depth_clouds/{name}_depth_{frame}.ply"
            for frame in ("camera", "world")
        ]
        for part in parts:
            paths += [
                f"affordance_regions/{name}/{part}_world.{ext}"
                for ext in ("ply", "npz")
            ]
        if list(objects) == DUAL_OBJECTS:
            paths += [
                f"02_sam3d/{name}/pose_result.json",
                f"00_segmentation/{name}/mask.png",
            ]
            paths += [
                f"01_affordance/{name}/{part}/quality_metrics.json" for part in parts
            ]
    return tuple(paths)


COMPLEX_REQUIRED_ARTIFACTS = required_artifacts()


def _safe_output_artifact(output_dir: Path, relative: str) -> Path:
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(f"Unsafe artifact path: {relative}")
    path = (output_dir / relative_path).resolve()
    if output_dir.resolve() not in path.parents:
        raise ValueError(f"Artifact escapes output directory: {relative}")
    return path


def _artifact(output_dir, value, expected):
    if value != expected:
        raise ValueError(f"Artifact reference must be {expected}, got {value!r}")
    path = _safe_output_artifact(output_dir, value)
    if not path.is_file():
        raise ValueError(f"Missing artifact: {value}")
    return path


def _points(path, minimum=1):
    model = trimesh.load(path, process=False)
    if not hasattr(model, "vertices"):
        raise ValueError(f"Artifact has no XYZ vertices: {path}")
    points = np.asarray(model.vertices, dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or len(points) < minimum
        or not np.isfinite(points).all()
    ):
        raise ValueError(f"Invalid finite XYZ points: {path}")
    return points


def validate_complex_result(
    output_dir: Path, result: dict[str, Any], job_id: str, metadata: dict[str, Any]
) -> None:
    expected_objects = metadata["requested_objects"]
    regions = metadata["requested_affordance_regions"]
    validate_request_shape(expected_objects, regions)
    dual = expected_objects == DUAL_OBJECTS
    if (
        result.get("job_id") != job_id
        or result.get("capture_id") != metadata["capture_id"]
    ):
        raise ValueError("result.json job_id/capture_id does not match the queued job")
    if result.get("frame") != "world" or result.get("units") != "meters":
        raise ValueError("result.json must use world coordinates in meters")
    if result.get("model_transform_convention") != MODEL_TRANSFORM_CONVENTION:
        raise ValueError("Incorrect model_transform_convention")
    calibration = result.get("calibration", {})
    if (
        calibration.get("ee_frame") != "tool0"
        or calibration.get("world_frame") != "base"
    ):
        raise ValueError("Calibration must use tool0 and base frames")
    if not isinstance(result.get("coordinate_conventions"), dict):
        raise ValueError("Missing coordinate_conventions")
    if result.get("requested_objects") != expected_objects:
        raise ValueError("result.json requested_objects does not match the request")
    objects = result.get("objects")
    if not isinstance(objects, dict) or list(objects) != expected_objects:
        raise ValueError("result.json objects are missing or out of request order")
    for name in expected_objects:
        item = objects[name]
        transform = np.asarray(item.get("T_world_object"), dtype=np.float64)
        scale = np.asarray(item.get("scale"), dtype=np.float64)
        if scale.ndim == 0:
            scale = np.repeat(scale, 3)
        if (
            not item.get("model_id")
            or transform.shape != (4, 4)
            or not np.isfinite(transform).all()
            or scale.shape != (3,)
            or not np.isfinite(scale).all()
            or np.any(scale <= 0)
            or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-8)
        ):
            raise ValueError(f"Invalid model pose/scale for {name}")
        if dual and (
            item.get("instance_id") != name
            or item.get("object_class") != object_class(name)
        ):
            raise ValueError(f"Incorrect instance_id/object_class for {name}")
        paths = {}
        for key, suffix in (
            ("model_points_world_artifact", "world.ply"),
            ("model_canonical_artifact", "canonical.ply"),
            ("model_mesh_camera_artifact", "camera_mesh.ply"),
            ("model_mesh_world_artifact", "world_mesh.ply"),
            ("model_mesh_world_glb_artifact", "world_mesh.glb"),
        ):
            paths[key] = _artifact(output_dir, item.get(key), f"models/{name}_{suffix}")
        for frame in ("camera", "world"):
            key = f"observed_depth_{frame}_artifact"
            _artifact(
                output_dir,
                item.get(key),
                f"00_segmentation/depth_clouds/{name}_depth_{frame}.ply",
            )
        if dual:
            _points(paths["model_points_world_artifact"], 10)
            canonical = _points(paths["model_canonical_artifact"])
            world = _points(paths["model_mesh_world_artifact"])
            reconstructed = (canonical * scale) @ transform[:3, :3].T + transform[:3, 3]
            if (
                world.shape != reconstructed.shape
                or np.max(np.linalg.norm(world - reconstructed, axis=1)) >= 1e-4
            ):
                raise ValueError(
                    f"Canonical/world mesh point correspondence is invalid for {name}"
                )
            axis = np.asarray(item.get("main_axis_world"), dtype=np.float64)
            if (
                axis.shape != (3,)
                or not np.isfinite(axis).all()
                or np.linalg.norm(axis) < 1e-8
            ):
                raise ValueError(f"Invalid main_axis_world for {name}")
            pose = json.loads(
                (output_dir / f"02_sam3d/{name}/pose_result.json").read_text()
            )
            iou = pose.get("silhouette_iou")
            if (
                not isinstance(iou, (float, int))
                or not np.isfinite(iou)
                or not 0 <= iou <= 1
            ):
                raise ValueError(f"Invalid silhouette_iou for {name}")
        actual_regions = item.get("affordance_regions", {})
        if list(actual_regions) != regions[name]:
            raise ValueError(f"Affordance regions for {name} do not match request")
        for region in regions[name]:
            data = actual_regions[region]
            points = np.asarray(data.get("points_world"), dtype=np.float64)
            if (
                points.ndim != 2
                or points.shape[1] != 3
                or len(points) < 3
                or not np.isfinite(points).all()
            ):
                raise ValueError(f"Invalid world affordance points for {name}/{region}")
            prefix = f"affordance_regions/{name}/{region}_world"
            ply = _artifact(
                output_dir, data.get("points_world_artifact"), prefix + ".ply"
            )
            npz = _artifact(
                output_dir, data.get("points_world_npz_artifact"), prefix + ".npz"
            )
            if dual:
                with np.load(npz, allow_pickle=False) as pack:
                    saved, scores = pack["points_world"], pack["scores"]
                    if (
                        saved.shape != points.shape
                        or not np.isfinite(saved).all()
                        or not np.allclose(saved, points, rtol=0, atol=1e-7)
                        or scores.shape != (len(points),)
                        or not np.isfinite(scores).all()
                    ):
                        raise ValueError(
                            f"NPZ point/score correspondence is invalid for {name}/{region}"
                        )
                    if "scores" in data and not np.array_equal(
                        np.asarray(data["scores"], dtype=np.float32), scores
                    ):
                        raise ValueError(f"JSON/NPZ scores differ for {name}/{region}")
                ply_points = _points(ply, 3)
                if ply_points.shape != points.shape or not np.allclose(
                    ply_points, points, rtol=0, atol=1e-7
                ):
                    raise ValueError(f"PLY/JSON points differ for {name}/{region}")
    reference = metadata.get("table_plane_reference")
    if reference is not None:
        from language_affordance_grasp.table_reference import validate_confirmation

        if result.get("table_plane_source") != "base_reference":
            raise ValueError(
                "Requested base reference was replaced by an observed table"
            )
        canonical = {
            name: _points(output_dir / objects[name]["model_canonical_artifact"])
            for name in expected_objects
        }
        validate_confirmation(result.get("table_plane_reference"), reference, canonical)
    elif "table_plane_reference" in result:
        raise ValueError("Unrequested base table reference leaked into the result")
    if dual:
        from language_affordance_grasp.dropper_size import rank_exported_droppers

        actual = rank_exported_droppers(
            output_dir, objects, metadata.get("minimum_dropper_size_ratio", 1.10)
        )
        declared = result.get("dropper_size_ranking", {})
        if any(
            declared.get(key) != actual[key]
            for key in ("method", "small_id", "large_id")
        ):
            raise ValueError(
                "Dropper size roles/method differ from exported world models"
            )
        for key in ("large_to_small_ratio", "minimum_ratio"):
            if not np.isclose(
                declared.get(key, np.nan), actual[key], rtol=1e-12, atol=0
            ):
                raise ValueError(f"Incorrect dropper ranking {key}")
        for name, size in actual["models"].items():
            claimed = declared.get("models", {}).get(name, {})
            for key in ("dimensions_m", "volume_m3"):
                values = np.asarray(claimed.get(key, np.nan))
                if values.shape != np.asarray(size[key]).shape or not np.allclose(
                    values, size[key], rtol=1e-12, atol=0
                ):
                    raise ValueError(
                        f"Incorrect dropper ranking measurement {name}/{key}"
                    )
