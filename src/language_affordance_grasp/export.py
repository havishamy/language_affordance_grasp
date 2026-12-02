from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image

from language_affordance_grasp.projection import load_intrinsics
from language_affordance_grasp.geometry import (
    SAM3D_TO_OPENCV,
    load_mesh,
    resolve_world_from_opencv_camera,
)


import os
from .utils import write_json
from .validation import (
    OBJECT_COLORS,
    REGION_COLORS,
    ContractError,
    parse_json_value,
    validate_request_shape,
    _load_mask,
)
from .instances import (
    DUAL_OBJECTS,
    INSTANCE_SEEDS,
    object_class,
    region_pairs,
    region_argument,
    scene_name,
    MODEL_TRANSFORM_CONVENTION,
)


def requested_objects(args):
    return parse_json_value(args.requested_objects_json, "requested_objects")


def quaternion_wxyz_to_matrix(value: Any) -> np.ndarray:
    quaternion = np.asarray(value, dtype=np.float64)
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError("rotation_quaternion_wxyz must contain four finite values")
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-10:
        raise ValueError("rotation quaternion has zero norm")
    w, x, y, z = quaternion / norm
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    return points @ transform[:3, :3].T + transform[:3, 3]


def sample_mesh_points(mesh: trimesh.Trimesh, count: int, seed: int) -> np.ndarray:
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        points, _ = trimesh.sample.sample_surface(mesh, int(count))
    finally:
        np.random.set_state(state)
    return np.asarray(points, dtype=np.float64)


def downsample_points(points: np.ndarray, maximum: int, seed: int) -> np.ndarray:
    if len(points) <= maximum:
        return points
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(points), size=maximum, replace=False))
    return points[indices]


def canonical_model_id(
    mesh: trimesh.Trimesh, rotation: np.ndarray, translation: np.ndarray, scale: float
) -> str:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    canonical = ((vertices - translation[None, :]) @ rotation) / scale
    canonical = np.round(canonical, decimals=6).astype("<f4", copy=False)
    faces = np.asarray(mesh.faces, dtype="<i4")
    digest = hashlib.sha256()
    digest.update(np.asarray(canonical.shape, dtype="<i8").tobytes())
    digest.update(canonical.tobytes())
    digest.update(np.asarray(faces.shape, dtype="<i8").tobytes())
    digest.update(faces.tobytes())
    return f"sam3d-generated-sha256:{digest.hexdigest()}"


def export_point_cloud(path: Path, points: np.ndarray, color: np.ndarray) -> None:
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or len(points) == 0
        or not np.isfinite(points).all()
    ):
        raise ValueError(
            f"Cannot export invalid point cloud {path}: shape={points.shape}"
        )
    colors = np.tile(np.asarray(color, dtype=np.uint8)[None, :], (len(points), 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    trimesh.points.PointCloud(points.astype(np.float32), colors=colors).export(path)


def export_masked_depth_clouds(
    args: argparse.Namespace,
    output_dir: Path,
    world_from_sam3d: np.ndarray,
) -> dict[str, dict[str, Any]]:
    rgb = np.asarray(Image.open(args.rgb).convert("RGB"), dtype=np.uint8)
    depth_raw = np.asarray(Image.open(args.depth))
    if depth_raw.ndim != 2:
        raise ContractError(
            "depth_cloud_export",
            "INVALID_DEPTH",
            f"Expected 2D depth image, got {depth_raw.shape}",
        )
    depth = depth_raw.astype(np.float64) * float(args.depth_scale)
    intrinsics = load_intrinsics(args.intrinsics)
    if rgb.shape[:2] != depth.shape:
        raise ContractError(
            "depth_cloud_export",
            "IMAGE_SIZE_MISMATCH",
            f"RGB shape {rgb.shape[:2]} does not match depth shape {depth.shape}",
        )
    height, width = depth.shape
    ys, xs = np.indices((height, width), dtype=np.float64)
    z = depth
    x = -((xs - float(intrinsics[0, 2])) / float(intrinsics[0, 0])) * z
    y = -((ys - float(intrinsics[1, 2])) / float(intrinsics[1, 1])) * z
    organized = np.stack([x, y, z], axis=-1)
    mask_paths = {
        name: getattr(args, name + "_mask") for name in requested_objects(args)
    }
    depth_dir = output_dir / "00_segmentation" / "depth_clouds"
    depth_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict[str, Any]] = {}
    for object_name, mask_path in mask_paths.items():
        mask = _load_mask(mask_path, depth.shape)
        valid = mask & np.isfinite(depth) & (depth > 0.0)
        points_camera = organized[valid]
        colors = rgb[valid]
        if len(points_camera) < 50:
            raise ContractError(
                "depth_cloud_export",
                "NO_VALID_DEPTH_POINTS",
                f"Only {len(points_camera)} valid masked depth points",
                object_name,
            )
        points_world = transform_points(points_camera, world_from_sam3d)
        camera_path = depth_dir / f"{object_name}_depth_camera.ply"
        world_path = depth_dir / f"{object_name}_depth_world.ply"
        trimesh.points.PointCloud(
            points_camera.astype(np.float32), colors=colors
        ).export(camera_path)
        trimesh.points.PointCloud(
            points_world.astype(np.float32), colors=colors
        ).export(world_path)
        summary[object_name] = {
            "valid_point_count": int(len(points_camera)),
            "depth_camera_artifact": camera_path.relative_to(output_dir).as_posix(),
            "depth_world_artifact": world_path.relative_to(output_dir).as_posix(),
            "bounds_camera": np.stack(
                [points_camera.min(axis=0), points_camera.max(axis=0)]
            ).tolist(),
            "bounds_world": np.stack(
                [points_world.min(axis=0), points_world.max(axis=0)]
            ).tolist(),
        }
    write_json(
        depth_dir / "depth_clouds.json",
        {
            "depth_scale": float(args.depth_scale),
            "invalid_depth_rule": "raw depth 0 is excluded",
            "camera_frame": "SAM3D camera: x left, y up, z forward",
            "world_frame": "base",
            "objects": summary,
        },
    )
    return summary


def load_region(
    path: Path, object_name: str, region: str
) -> tuple[np.ndarray, np.ndarray | None]:
    try:
        pack = np.load(path)
        points = np.asarray(pack["points"], dtype=np.float64)
        scores = (
            np.asarray(pack["scores"], dtype=np.float64).reshape(-1)
            if "scores" in pack
            else None
        )
    except Exception as exc:
        raise ContractError(
            "affordance_region_export",
            "INVALID_REGION_FILE",
            f"Unable to read projected affordance points from {path}: {exc}",
            object_name,
            region,
        ) from exc
    finite = (
        np.isfinite(points).all(axis=1)
        if points.ndim == 2 and points.shape[1] == 3
        else np.zeros(0, dtype=bool)
    )
    if scores is not None:
        if len(scores) != len(points):
            raise ContractError(
                "affordance_region_export",
                "INVALID_REGION_FILE",
                f"Point/score length mismatch in {path}",
                object_name,
                region,
            )
        finite &= np.isfinite(scores)
    if points.ndim != 2 or points.shape[1] != 3 or not np.any(finite):
        raise ContractError(
            "affordance_region_export",
            "NO_VALID_WORLD_POINTS",
            f"No finite projected affordance points in {path}",
            object_name,
            region,
        )
    return points[finite], None if scores is None else scores[finite]


def make_overlays(args: argparse.Namespace, output_dir: Path) -> None:
    rgb = np.asarray(Image.open(args.rgb).convert("RGB"), dtype=np.float32)
    segmentation = rgb.copy()
    for object_name in requested_objects(args):
        path = getattr(args, object_name + "_mask")
        mask = _load_mask(path, rgb.shape[:2])
        segmentation[mask] = (
            0.55 * segmentation[mask] + 0.45 * OBJECT_COLORS[object_name]
        )
    overlay_dir = output_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(segmentation, 0, 255).astype(np.uint8)).save(
        overlay_dir / "segmentation_overlay.png"
    )

    affordance = rgb.copy()
    for object_name, region in region_pairs(requested_objects(args)):
        path = getattr(args, region_argument(object_name, region) + "_heatmap")
        heatmap = np.asarray(np.load(path), dtype=np.float32)
        if heatmap.ndim == 3:
            heatmap = heatmap[..., 0]
        heatmap[~np.isfinite(heatmap)] = 0.0
        maximum = float(heatmap.max())
        normalized = heatmap / maximum if maximum > 0 else np.zeros_like(heatmap)
        alpha = (0.5 * normalized)[..., None]
        color = REGION_COLORS[(object_name, region)]
        affordance = affordance * (1.0 - alpha) + color[None, None, :] * alpha
    Image.fromarray(np.clip(affordance, 0, 255).astype(np.uint8)).save(
        overlay_dir / "affordance_overlay.png"
    )


def export_results(args: argparse.Namespace) -> dict[str, Any]:
    from .table_reference import load_reference, result_confirmation

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    failure_path = output_dir / "failure.json"
    try:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", args.job_id):
            raise ContractError(
                "result_export",
                "INVALID_JOB_ID",
                "job_id must contain only letters, digits, underscores, or hyphens",
            )
        if (
            args.model_point_count <= 0
            or not (256 <= args.max_region_points <= 4096)
            or not np.isfinite(args.depth_scale)
            or not (0.0 < args.depth_scale <= 1.0)
        ):
            raise ContractError(
                "result_export",
                "INVALID_EXPORT_LIMIT",
                "model_point_count must be positive, max_region_points must be in [256, 4096], and depth_scale in (0, 1]",
            )
        objects = parse_json_value(args.requested_objects_json, "requested_objects")
        regions = parse_json_value(
            args.requested_affordance_regions_json, "requested_affordance_regions"
        )
        validate_request_shape(objects, regions)
        reference = load_reference(getattr(args, "table_plane_reference", None))
        table_audits = {}
        dual = objects == DUAL_OBJECTS
        world_from_opencv, calibration_info = resolve_world_from_opencv_camera(
            args.calibration, args.world_ee
        )
        world_from_sam3d = world_from_opencv @ SAM3D_TO_OPENCV
        if not np.isfinite(world_from_sam3d).all():
            raise ContractError(
                "result_export",
                "INVALID_CALIBRATION_CHAIN",
                "World calibration chain is non-finite",
            )
        depth_clouds = export_masked_depth_clouds(args, output_dir, world_from_sam3d)

        object_inputs = {
            name: (
                getattr(args, name + "_mesh"),
                getattr(args, name + "_pose"),
                INSTANCE_SEEDS[name],
            )
            for name in objects
        }
        region_inputs = {
            (name, part): getattr(args, region_argument(name, part) + "_region")
            for name, part in region_pairs(objects)
        }
        if dual:
            for field in ("mask", "mesh", "pose"):
                paths = [
                    Path(getattr(args, name + "_" + field)).resolve()
                    for name in ("dropper_a", "dropper_b")
                ]
                if paths[0] == paths[1]:
                    raise ContractError(
                        "result_export",
                        "DUPLICATE_DROPPER_ARTIFACT",
                        f"Droppers share the same {field} input",
                    )
            paths = [
                Path(region_inputs[name, "bulb"]).resolve()
                for name in ("dropper_a", "dropper_b")
            ]
            if paths[0] == paths[1]:
                raise ContractError(
                    "result_export",
                    "DUPLICATE_DROPPER_ARTIFACT",
                    "Droppers share a projected bulb region",
                )
        (output_dir / "models").mkdir(parents=True, exist_ok=True)
        result_objects: dict[str, Any] = {}
        world_scene_meshes: list[trimesh.Trimesh] = []
        for object_name, (mesh_path, pose_path, seed) in object_inputs.items():
            try:
                mesh = load_mesh(mesh_path)
                pose = json.loads(Path(pose_path).read_text(encoding="utf-8"))
                scale = float(pose["uniform_scale"])
                rotation = quaternion_wxyz_to_matrix(pose["rotation_quaternion_wxyz"])
                translation = np.asarray(
                    pose["translation_pytorch3d"], dtype=np.float64
                )
                # Retain recovery's selected pose, including its soft support
                # tie-break and fallback when support evidence is absent.
            except Exception as exc:
                raise ContractError(
                    "model_export",
                    "INVALID_MODEL_POSE",
                    f"Invalid mesh or pose for {object_name}: {exc}",
                    object_name,
                ) from exc
            if (
                not np.isfinite(scale)
                or scale <= 0.0
                or translation.shape != (3,)
                or not np.isfinite(translation).all()
            ):
                raise ContractError(
                    "model_export",
                    "INVALID_MODEL_POSE",
                    "Scale/translation is invalid",
                    object_name,
                )
            if reference is not None:
                if pose.get("table_plane_source") != "base_reference":
                    raise ContractError(
                        "result_export",
                        "TABLE_REFERENCE_NOT_APPLIED",
                        "Requested base reference was not used for initialization",
                        object_name,
                    )
                table_audits[object_name] = pose.get("table_plane_initialization_audit")

            sam3d_from_object = np.eye(4, dtype=np.float64)
            sam3d_from_object[:3, :3] = rotation
            sam3d_from_object[:3, 3] = translation
            world_from_object = world_from_sam3d @ sam3d_from_object
            if not np.isfinite(world_from_object).all():
                raise ContractError(
                    "model_export",
                    "INVALID_MODEL_POSE",
                    "T_world_object is non-finite",
                    object_name,
                )

            canonical_vertices = (
                (np.asarray(mesh.vertices) - translation[None, :]) @ rotation
            ) / scale
            canonical_mesh = mesh.copy()
            canonical_mesh.vertices = canonical_vertices
            canonical_artifact = Path("models") / f"{object_name}_canonical.ply"
            canonical_mesh.export(output_dir / canonical_artifact)

            camera_mesh_artifact = Path("models") / f"{object_name}_camera_mesh.ply"
            mesh.export(output_dir / camera_mesh_artifact)
            world_mesh = mesh.copy()
            world_mesh.apply_transform(world_from_sam3d)
            world_mesh.visual.face_colors = np.tile(
                np.concatenate(
                    [OBJECT_COLORS[object_name], np.asarray([255], dtype=np.uint8)]
                )[None, :],
                (len(world_mesh.faces), 1),
            )
            world_mesh_artifact = Path("models") / f"{object_name}_world_mesh.ply"
            world_mesh_glb_artifact = Path("models") / f"{object_name}_world_mesh.glb"
            world_mesh.export(output_dir / world_mesh_artifact)
            world_mesh.export(output_dir / world_mesh_glb_artifact)
            world_scene_meshes.append(world_mesh)

            camera_points = sample_mesh_points(mesh, args.model_point_count, seed)
            world_points = transform_points(camera_points, world_from_sam3d)
            artifact = Path("models") / f"{object_name}_world.ply"
            export_point_cloud(
                output_dir / artifact, world_points, OBJECT_COLORS[object_name]
            )
            object_payload: dict[str, Any] = {
                "instance_id": object_name,
                "object_class": object_class(object_name),
                "model_id": canonical_model_id(mesh, rotation, translation, scale),
                "T_world_object": world_from_object.tolist(),
                "scale": [scale, scale, scale],
                "model_points_world_artifact": artifact.as_posix(),
                "model_canonical_artifact": canonical_artifact.as_posix(),
                "model_mesh_camera_artifact": camera_mesh_artifact.as_posix(),
                "model_mesh_world_artifact": world_mesh_artifact.as_posix(),
                "model_mesh_world_glb_artifact": world_mesh_glb_artifact.as_posix(),
                "observed_depth_camera_artifact": depth_clouds[object_name][
                    "depth_camera_artifact"
                ],
                "observed_depth_world_artifact": depth_clouds[object_name][
                    "depth_world_artifact"
                ],
                "canonical_definition": (
                    "SAM3D generated local mesh after LOCAL_TO_PYTORCH3D conversion; content-addressed per exact "
                    "generated mesh. The canonical origin and axes are not guaranteed to match across different captures."
                ),
                "affordance_regions": {},
            }
            if (
                pose.get("main_axis_camera") is not None
                and pose.get("main_axis_origin_camera") is not None
            ):
                camera_axis = np.asarray(pose["main_axis_camera"], dtype=np.float64)
                camera_origin = np.asarray(
                    pose["main_axis_origin_camera"], dtype=np.float64
                )
                if (
                    camera_axis.shape != (3,)
                    or camera_origin.shape != (3,)
                    or not np.isfinite([camera_axis, camera_origin]).all()
                    or np.linalg.norm(camera_axis) < 1e-8
                ):
                    raise ContractError(
                        "model_export",
                        "INVALID_MODEL_AXIS",
                        "Invalid model axis line",
                        object_name,
                    )
                axis_world = world_from_sam3d[:3, :3] @ camera_axis
                axis_world /= np.linalg.norm(axis_world)
                axis_origin_world = transform_points(
                    camera_origin[None], world_from_sam3d
                )[0]
                projected = (world_points - axis_origin_world) @ axis_world
                axis_points = (
                    axis_origin_world
                    + np.linspace(projected.min(), projected.max(), 80)[:, None]
                    * axis_world
                )
                axis_artifact = Path("models") / f"{object_name}_main_axis_world.ply"
                export_point_cloud(
                    output_dir / axis_artifact, axis_points, np.asarray([255, 40, 40])
                )
                object_payload.update(
                    main_axis_world=axis_world.tolist(),
                    main_axis_origin_world=axis_origin_world.tolist(),
                    main_axis_world_artifact=axis_artifact.as_posix(),
                    axis_estimation=pose.get("axis_estimation"),
                    main_axis_definition="Geometry-derived undirected line shared by the mesh and its model point cloud",
                )
                if pose.get("orientation_validation") is not None:
                    object_payload["orientation_validation"] = pose[
                        "orientation_validation"
                    ]
            for requested_region in regions.get(object_name, []):
                camera_region, region_scores = load_region(
                    Path(region_inputs[(object_name, requested_region)]),
                    object_name,
                    requested_region,
                )
                world_region = transform_points(camera_region, world_from_sam3d)
                if dual and (len(world_region) < 3 or region_scores is None):
                    raise ContractError(
                        "affordance_region_export",
                        "INVALID_REGION_FILE",
                        "Dual-instance regions require at least three points with their own finite scores",
                        object_name,
                        requested_region,
                    )
                if len(world_region) > args.max_region_points:
                    rng = np.random.default_rng(seed + len(requested_region))
                    selected_indices = np.sort(
                        rng.choice(
                            len(world_region),
                            size=args.max_region_points,
                            replace=False,
                        )
                    )
                    world_region = world_region[selected_indices]
                    if region_scores is not None:
                        region_scores = region_scores[selected_indices]
                if dual:
                    # JSON and NPZ have exactly the same serialized points/order.
                    world_region = world_region.astype(np.float32).astype(np.float64)
                region_artifact = (
                    Path("affordance_regions")
                    / object_name
                    / f"{requested_region}_world.ply"
                )
                region_npz_artifact = (
                    Path("affordance_regions")
                    / object_name
                    / f"{requested_region}_world.npz"
                )
                export_point_cloud(
                    output_dir / region_artifact,
                    world_region,
                    REGION_COLORS[(object_name, requested_region)],
                )
                npz_payload: dict[str, np.ndarray] = {
                    "points_world": world_region.astype(np.float32)
                }
                if region_scores is not None:
                    npz_payload["scores"] = region_scores.astype(np.float32)
                (output_dir / region_npz_artifact).parent.mkdir(
                    parents=True, exist_ok=True
                )
                np.savez_compressed(output_dir / region_npz_artifact, **npz_payload)
                object_payload["affordance_regions"][requested_region] = {
                    "points_world": world_region.tolist(),
                    "points_world_artifact": region_artifact.as_posix(),
                    "points_world_npz_artifact": region_npz_artifact.as_posix(),
                }
                if dual:
                    object_payload["affordance_regions"][requested_region]["scores"] = (
                        region_scores.astype(np.float32).tolist()
                    )
            result_objects[object_name] = object_payload

        scene_world = trimesh.util.concatenate(tuple(world_scene_meshes))
        scene_world_ply = Path("models") / (scene_name(objects) + ".ply")
        scene_world_glb = Path("models") / (scene_name(objects) + ".glb")
        scene_world.export(output_dir / scene_world_ply)
        scene_world.export(output_dir / scene_world_glb)
        make_overlays(args, output_dir)
        calibration_bytes = Path(args.calibration).read_bytes()
        payload = {
            "job_id": args.job_id,
            "capture_id": args.capture_id,
            "frame": "world",
            "units": "meters",
            "model_transform_convention": MODEL_TRANSFORM_CONVENTION,
            "requested_objects": objects,
            "table_plane_source": "base_reference"
            if reference is not None
            else "depth_ransac",
            "objects": result_objects,
            "artifacts": {
                scene_name(objects) + "_ply": scene_world_ply.as_posix(),
                scene_name(objects) + "_glb": scene_world_glb.as_posix(),
                "scene_world_ply": scene_world_ply.as_posix(),
                "scene_world_glb": scene_world_glb.as_posix(),
                "segmentation_overlay": "overlays/segmentation_overlay.png",
                "affordance_overlay": "overlays/affordance_overlay.png",
                "pipeline_log": "pipeline.log",
            },
            "calibration": {
                "id": f"sha256:{hashlib.sha256(calibration_bytes).hexdigest()}",
                "ee_frame": "tool0",
                "world_frame": "base",
                "details": calibration_info,
            },
            "coordinate_conventions": {
                "opencv_camera": "x right, y down, z forward",
                "sam3d_camera": "x left, y up, z forward",
                "T_opencv_from_sam3d": SAM3D_TO_OPENCV.tolist(),
                "T_world_from_sam3d": world_from_sam3d.tolist(),
            },
        }
        if reference is not None:
            payload["table_plane_reference"] = result_confirmation(
                reference, table_audits
            )
        if dual:
            from .dropper_size import rank_exported_droppers

            payload["dropper_size_ranking"] = rank_exported_droppers(
                output_dir,
                result_objects,
                getattr(args, "minimum_dropper_size_ratio", 1.10),
            )
        perception_path = output_dir / "perception.json"
        if perception_path.is_file():
            perception = json.loads(perception_path.read_text(encoding="utf-8"))
            payload["perception"] = {
                key: perception[key]
                for key in (
                    "backend",
                    "qwen_model",
                    "quantization",
                    "sam_checkpoint",
                    "region_representation",
                    "object_prompt_version",
                )
                if key in perception
            }
            payload["artifacts"]["perception_metadata"] = "perception.json"
        write_json(output_dir / "result.json", payload)
        if failure_path.exists():
            failure_path.unlink()
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return payload
    except ContractError as exc:
        write_json(failure_path, exc.payload)
        raise
    except Exception as exc:
        error = ContractError("result_export", "UNEXPECTED_EXPORT_ERROR", str(exc))
        write_json(failure_path, error.payload)
        raise error from exc


def export_combined_mesh_and_point_cloud(
    object_mesh_path: str,
    table_mesh_path: str,
    output_dir: str,
    total_point_samples: int = 120000,
    table_point_ratio: float = 0.35,
) -> dict:
    os.makedirs(output_dir, exist_ok=True)

    object_mesh = load_mesh(object_mesh_path)
    table_mesh = load_mesh(table_mesh_path)

    object_mesh.visual.face_colors = np.tile(
        np.array([[80, 180, 255, 255]], dtype=np.uint8), (len(object_mesh.faces), 1)
    )
    table_mesh.visual.face_colors = np.tile(
        np.array([[180, 180, 180, 255]], dtype=np.uint8), (len(table_mesh.faces), 1)
    )

    combined_mesh = trimesh.util.concatenate([table_mesh, object_mesh])
    combined_mesh_path = os.path.join(
        output_dir, "combined_table_object_camera_mesh.ply"
    )
    combined_mesh.export(combined_mesh_path)

    table_samples = int(round(float(total_point_samples) * float(table_point_ratio)))
    table_samples = max(table_samples, max(len(table_mesh.vertices), 2048))
    object_samples = max(
        int(total_point_samples) - table_samples, max(len(object_mesh.vertices), 4096)
    )

    table_points, _ = trimesh.sample.sample_surface(table_mesh, table_samples)
    object_points, _ = trimesh.sample.sample_surface(object_mesh, object_samples)
    points = np.concatenate(
        [table_points.astype(np.float32), object_points.astype(np.float32)], axis=0
    )

    table_colors = np.tile(
        np.array([[160, 160, 160]], dtype=np.uint8), (len(table_points), 1)
    )
    object_colors = np.tile(
        np.array([[80, 180, 255]], dtype=np.uint8), (len(object_points), 1)
    )
    colors = np.concatenate([table_colors, object_colors], axis=0)

    combined_cloud = trimesh.points.PointCloud(points, colors=colors)
    combined_cloud_path = os.path.join(
        output_dir, "combined_table_object_camera_pointcloud.ply"
    )
    combined_cloud.export(combined_cloud_path)

    return {
        "combined_mesh_camera_ply": combined_mesh_path,
        "combined_pointcloud_camera_ply": combined_cloud_path,
        "combined_point_count": int(len(points)),
        "table_point_count": int(len(table_points)),
        "object_point_count": int(len(object_points)),
    }
