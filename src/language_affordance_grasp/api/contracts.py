from __future__ import annotations

from pathlib import Path
from typing import Any


from language_affordance_grasp.validation import SUPPORTED_OBJECTS

COMPLEX_REQUIRED_ARTIFACTS = (
    "result.json",
    "job.json",
    "pipeline.log",
    "models/wide_mouth_bottle_world.ply",
    "models/beaker_world.ply",
    "models/dropper_world.ply",
    "models/wide_mouth_bottle_canonical.ply",
    "models/beaker_canonical.ply",
    "models/dropper_canonical.ply",
    "models/wide_mouth_bottle_camera_mesh.ply",
    "models/beaker_camera_mesh.ply",
    "models/dropper_camera_mesh.ply",
    "models/wide_mouth_bottle_world_mesh.ply",
    "models/beaker_world_mesh.ply",
    "models/dropper_world_mesh.ply",
    "models/wide_mouth_bottle_world_mesh.glb",
    "models/beaker_world_mesh.glb",
    "models/dropper_world_mesh.glb",
    "models/three_object_scene_world.ply",
    "models/three_object_scene_world.glb",
    "00_segmentation/depth_clouds/depth_clouds.json",
    "00_segmentation/depth_clouds/wide_mouth_bottle_depth_camera.ply",
    "00_segmentation/depth_clouds/wide_mouth_bottle_depth_world.ply",
    "00_segmentation/depth_clouds/beaker_depth_camera.ply",
    "00_segmentation/depth_clouds/beaker_depth_world.ply",
    "00_segmentation/depth_clouds/dropper_depth_camera.ply",
    "00_segmentation/depth_clouds/dropper_depth_world.ply",
    "affordance_regions/wide_mouth_bottle/stopper_world.ply",
    "affordance_regions/wide_mouth_bottle/stopper_world.npz",
    "affordance_regions/wide_mouth_bottle/body_grasp_world.ply",
    "affordance_regions/wide_mouth_bottle/body_grasp_world.npz",
    "affordance_regions/beaker/mouth_world.ply",
    "affordance_regions/beaker/mouth_world.npz",
    "affordance_regions/dropper/bulb_world.ply",
    "affordance_regions/dropper/bulb_world.npz",
    "overlays/segmentation_overlay.png",
    "overlays/affordance_overlay.png",
)


def _safe_output_artifact(output_dir: Path, relative: str) -> Path:
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(f"Unsafe artifact path: {relative}")
    path = (output_dir / relative_path).resolve()
    if output_dir.resolve() not in path.parents:
        raise ValueError(f"Artifact escapes output directory: {relative}")
    return path


def validate_complex_result(
    output_dir: Path,
    result: dict[str, Any],
    job_id: str,
    metadata: dict[str, Any],
) -> None:
    if (
        result.get("job_id") != job_id
        or result.get("capture_id") != metadata["capture_id"]
    ):
        raise ValueError("result.json job_id/capture_id does not match the queued job")
    if result.get("frame") != "world" or result.get("units") != "meters":
        raise ValueError("result.json must use world coordinates in meters")
    if result.get("requested_objects") != SUPPORTED_OBJECTS:
        raise ValueError("result.json requested_objects does not match the contract")
    objects = result.get("objects")
    if not isinstance(objects, dict) or list(objects) != SUPPORTED_OBJECTS:
        raise ValueError("result.json objects are missing or out of contract order")
    for object_name in SUPPORTED_OBJECTS:
        item = objects[object_name]
        transform = item.get("T_world_object")
        scale = item.get("scale")
        if (
            not item.get("model_id")
            or not isinstance(transform, list)
            or not isinstance(scale, list)
        ):
            raise ValueError(f"Incomplete model metadata for {object_name}")
        artifact = item.get("model_points_world_artifact")
        if (
            not isinstance(artifact, str)
            or not _safe_output_artifact(output_dir, artifact).is_file()
        ):
            raise ValueError(f"Missing model artifact for {object_name}: {artifact}")
        for artifact_key in (
            "model_canonical_artifact",
            "model_mesh_camera_artifact",
            "model_mesh_world_artifact",
            "model_mesh_world_glb_artifact",
        ):
            artifact = item.get(artifact_key)
            if (
                not isinstance(artifact, str)
                or not _safe_output_artifact(output_dir, artifact).is_file()
            ):
                raise ValueError(
                    f"Missing {artifact_key} for {object_name}: {artifact}"
                )
        for artifact_key in (
            "observed_depth_camera_artifact",
            "observed_depth_world_artifact",
        ):
            artifact = item.get(artifact_key)
            if (
                not isinstance(artifact, str)
                or not _safe_output_artifact(output_dir, artifact).is_file()
            ):
                raise ValueError(
                    f"Missing {artifact_key} for {object_name}: {artifact}"
                )
        expected_regions = metadata["requested_affordance_regions"].get(object_name, [])
        actual_regions = item.get("affordance_regions", {})
        if list(actual_regions) != expected_regions:
            raise ValueError(
                f"Affordance regions for {object_name} do not match request"
            )
        for region_name in expected_regions:
            points = actual_regions[region_name].get("points_world")
            if not isinstance(points, list) or not points:
                raise ValueError(
                    f"Empty world affordance points for {object_name}/{region_name}"
                )
            artifact = actual_regions[region_name].get("points_world_artifact")
            if (
                not isinstance(artifact, str)
                or not _safe_output_artifact(output_dir, artifact).is_file()
            ):
                raise ValueError(
                    f"Missing region artifact for {object_name}/{region_name}"
                )
            npz_artifact = actual_regions[region_name].get("points_world_npz_artifact")
            if (
                not isinstance(npz_artifact, str)
                or not _safe_output_artifact(output_dir, npz_artifact).is_file()
            ):
                raise ValueError(
                    f"Missing region NPZ artifact for {object_name}/{region_name}"
                )
