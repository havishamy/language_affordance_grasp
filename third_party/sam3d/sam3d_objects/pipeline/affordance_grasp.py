import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Optional

import cv2
import numpy as np
import trimesh
from PIL import Image

from sam3d_objects.pipeline.glass_pose_recovery import load_intrinsics


@dataclass
class GripperSpec:
    min_width: float = 0.005
    max_width: float = 0.090
    finger_length: float = 0.060
    finger_thickness: float = 0.008
    palm_depth: float = 0.040
    width_margin: float = 0.004
    finger_span: Optional[float] = None
    approach_depth: Optional[float] = None
    neighborhood_radius: Optional[float] = None


@dataclass
class GraspCandidate:
    score: float
    affordance_score: float
    width: float
    point_camera: list[float]
    center_camera: list[float]
    contact_left_camera: list[float]
    contact_right_camera: list[float]
    normal_camera: list[float]
    closing_axis_camera: list[float]
    finger_axis_camera: list[float]
    approach_axis_camera: list[float]
    rotation_matrix_camera: list[list[float]]
    pixel_uv: list[float]
    neighbor_count: int


@dataclass
class GraspSynthesisResult:
    affordance_map_path: str
    mesh_path: str
    intrinsics_path: str
    pose_result_path: Optional[str]
    sampled_surface_points: int
    visible_surface_points: int
    affordance_threshold: float
    best_grasp: Optional[GraspCandidate]
    top_grasps: list[GraspCandidate]
    colored_pointcloud_path: Optional[str]
    best_gripper_mesh_path: Optional[str]
    best_grasp_overlay_path: Optional[str]


def load_affordance_map(path: str) -> np.ndarray:
    suffix = os.path.splitext(path)[1].lower()
    if suffix == ".npy":
        affordance = np.load(path)
    elif suffix == ".npz":
        pack = np.load(path)
        if "affordance" in pack:
            affordance = pack["affordance"]
        else:
            affordance = pack[pack.files[0]]
    else:
        affordance = np.asarray(Image.open(path)).astype(np.float32)

    if affordance.ndim == 3:
        affordance = affordance[..., 0]
    affordance = affordance.astype(np.float32)
    affordance[~np.isfinite(affordance)] = 0.0

    v_min = float(affordance.min())
    v_max = float(affordance.max())
    if v_max > v_min:
        affordance = (affordance - v_min) / (v_max - v_min)
    else:
        affordance = np.zeros_like(affordance, dtype=np.float32)
    return affordance


def load_pose_result(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_mesh_camera(mesh_path: str) -> trimesh.Trimesh:
    mesh_like = trimesh.load(mesh_path, process=False)
    if isinstance(mesh_like, trimesh.Scene):
        if not mesh_like.geometry:
            raise ValueError(f"No geometry found in scene: {mesh_path}")
        mesh = trimesh.util.concatenate(tuple(g.copy() for g in mesh_like.geometry.values()))
    elif isinstance(mesh_like, trimesh.Trimesh):
        mesh = mesh_like.copy()
    else:
        raise TypeError(f"Unsupported mesh type: {type(mesh_like)}")

    mesh.remove_unreferenced_vertices()
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"Mesh is empty: {mesh_path}")
    return mesh


def project_points_camera(points: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    z = np.clip(points[:, 2], 1e-8, None)
    u = -(points[:, 0] / z) * float(intrinsics[0, 0]) + float(intrinsics[0, 2])
    v = -(points[:, 1] / z) * float(intrinsics[1, 1]) + float(intrinsics[1, 2])
    return np.stack([u, v], axis=1).astype(np.float32)


def bilinear_sample(image: np.ndarray, uv: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    x = uv[:, 0]
    y = uv[:, 1]

    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, width - 1)
    y1 = np.clip(y0 + 1, 0, height - 1)
    x0 = np.clip(x0, 0, width - 1)
    y0 = np.clip(y0, 0, height - 1)

    wa = (x1 - x) * (y1 - y)
    wb = (x - x0) * (y1 - y)
    wc = (x1 - x) * (y - y0)
    wd = (x - x0) * (y - y0)

    return (
        wa * image[y0, x0]
        + wb * image[y0, x1]
        + wc * image[y1, x0]
        + wd * image[y1, x1]
    ).astype(np.float32)


def _face_visibility_mask(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
    view_dirs = -points
    view_norm = np.linalg.norm(view_dirs, axis=1, keepdims=True) + 1e-8
    view_dirs = view_dirs / view_norm
    facing = np.sum(normals * view_dirs, axis=1)
    return facing > 0.0


def sample_visible_surface_with_affordance(
    mesh: trimesh.Trimesh,
    affordance_map: np.ndarray,
    intrinsics: np.ndarray,
    sample_count: int = 80000,
) -> dict:
    points, face_indices = trimesh.sample.sample_surface(mesh, sample_count)
    normals = mesh.face_normals[face_indices].astype(np.float32)
    uv = project_points_camera(points.astype(np.float32), intrinsics)

    height, width = affordance_map.shape[:2]
    inside = (
        (uv[:, 0] >= 0.0)
        & (uv[:, 0] <= width - 1.0)
        & (uv[:, 1] >= 0.0)
        & (uv[:, 1] <= height - 1.0)
        & (points[:, 2] > 1e-6)
    )
    facing = _face_visibility_mask(points, normals)
    valid = inside & facing
    if not np.any(valid):
        return {
            "points": np.zeros((0, 3), dtype=np.float32),
            "normals": np.zeros((0, 3), dtype=np.float32),
            "scores": np.zeros((0,), dtype=np.float32),
            "pixels": np.zeros((0, 2), dtype=np.float32),
            "face_indices": np.zeros((0,), dtype=np.int32),
            "sampled_surface_points": int(sample_count),
        }

    points = points[valid].astype(np.float32)
    normals = normals[valid]
    uv = uv[valid]
    face_indices = face_indices[valid].astype(np.int32)
    scores = bilinear_sample(affordance_map, uv)

    pixel_x = np.clip(np.round(uv[:, 0]).astype(np.int32), 0, width - 1)
    pixel_y = np.clip(np.round(uv[:, 1]).astype(np.int32), 0, height - 1)
    pixel_id = pixel_y * width + pixel_x
    depth = points[:, 2]

    order = np.lexsort((depth, pixel_id))
    pixel_sorted = pixel_id[order]
    keep_sorted = np.ones(len(order), dtype=bool)
    keep_sorted[1:] = pixel_sorted[1:] != pixel_sorted[:-1]
    keep = order[keep_sorted]

    return {
        "points": points[keep],
        "normals": normals[keep],
        "scores": scores[keep],
        "pixels": uv[keep],
        "face_indices": face_indices[keep],
        "sampled_surface_points": int(sample_count),
    }


def _normalize(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < eps:
        return np.zeros_like(vec)
    return vec / norm


def _weighted_tangent_pca(
    points: np.ndarray,
    weights: np.ndarray,
    origin: np.ndarray,
    normal: np.ndarray,
) -> np.ndarray:
    rel = points - origin[None]
    rel = rel - (rel @ normal)[:, None] * normal[None]
    if len(rel) < 2:
        return np.zeros((0, 3), dtype=np.float32)

    cov = (rel * weights[:, None]).T @ rel / max(float(weights.sum()), 1e-8)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    basis = eigvecs[:, order].T.astype(np.float32)
    basis = np.stack([_normalize(v) for v in basis], axis=0)
    return basis


def infer_grasp_frame(
    candidate_point: np.ndarray,
    candidate_normal: np.ndarray,
    neighborhood_points: np.ndarray,
    neighborhood_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    normal = _normalize(candidate_normal.astype(np.float32))
    approach = _normalize(-normal)

    basis = _weighted_tangent_pca(
        neighborhood_points,
        neighborhood_scores,
        candidate_point,
        normal,
    )
    finger = None
    for axis in basis:
        axis = axis - float(np.dot(axis, approach)) * approach
        axis = _normalize(axis)
        if np.linalg.norm(axis) > 0.5:
            finger = axis
            break

    if finger is None:
        fallback = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        if abs(float(np.dot(fallback, approach))) > 0.9:
            fallback = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        finger = fallback - float(np.dot(fallback, approach)) * approach
        finger = _normalize(finger)

    closing = _normalize(np.cross(finger, approach))
    finger = _normalize(np.cross(approach, closing))
    return closing.astype(np.float32), finger.astype(np.float32), approach.astype(np.float32)


def _default_span(value: Optional[float], fallback: float) -> float:
    return fallback if value is None else float(value)


def fit_parallel_jaw_grasp(
    mesh_points: np.ndarray,
    candidate_point: np.ndarray,
    closing: np.ndarray,
    finger: np.ndarray,
    approach: np.ndarray,
    spec: GripperSpec,
    object_scale: float,
) -> Optional[dict]:
    finger_span = _default_span(spec.finger_span, min(max(object_scale * 0.30, 0.015), 0.10))
    approach_depth = _default_span(spec.approach_depth, min(max(object_scale * 0.20, 0.015), 0.08))

    rel = mesh_points - candidate_point[None]
    local_c = rel @ closing
    local_f = rel @ finger
    local_a = rel @ approach

    band = (
        (np.abs(local_f) <= finger_span * 0.5)
        & (local_a <= spec.finger_thickness)
        & (local_a >= -approach_depth)
    )
    if int(band.sum()) < 30:
        return None

    c_values = local_c[band]
    a_values = local_a[band]
    c_min = float(np.percentile(c_values, 5.0))
    c_max = float(np.percentile(c_values, 95.0))
    a_min = float(np.percentile(a_values, 5.0))
    a_max = float(np.percentile(a_values, 95.0))

    if c_min >= 0.0 or c_max <= 0.0:
        return None

    raw_width = c_max - c_min
    width = raw_width + 2.0 * float(spec.width_margin)
    if width < float(spec.min_width) or width > float(spec.max_width):
        return None

    center = (
        candidate_point
        + 0.5 * (c_min + c_max) * closing
        + 0.5 * (a_min + a_max) * approach
    ).astype(np.float32)
    contact_left = (center + 0.5 * width * closing).astype(np.float32)
    contact_right = (center - 0.5 * width * closing).astype(np.float32)

    front_collision = np.any(
        (np.abs(local_f) <= finger_span * 0.5)
        & (np.abs(local_c - 0.5 * (c_min + c_max)) <= width * 0.6)
        & (local_a > spec.finger_thickness)
    )
    if front_collision:
        return None

    return {
        "center": center,
        "contact_left": contact_left,
        "contact_right": contact_right,
        "width": float(width),
        "finger_span": float(finger_span),
        "approach_depth": float(approach_depth),
        "support_count": int(band.sum()),
    }


def _make_rotation_matrix(closing: np.ndarray, finger: np.ndarray, approach: np.ndarray) -> np.ndarray:
    return np.stack([closing, finger, approach], axis=1).astype(np.float32)


def _score_grasp(
    affordance_score: float,
    width: float,
    support_count: int,
    spec: GripperSpec,
) -> float:
    width_mid = 0.5 * (float(spec.min_width) + float(spec.max_width))
    width_span = max(0.5 * (float(spec.max_width) - float(spec.min_width)), 1e-6)
    width_term = math.exp(-abs(width - width_mid) / width_span)
    support_term = min(support_count / 120.0, 1.0)
    return float(affordance_score * (0.55 + 0.45 * width_term) * (0.60 + 0.40 * support_term))


def _nms_points(points: np.ndarray, scores: np.ndarray, radius: float) -> np.ndarray:
    order = np.argsort(scores)[::-1]
    keep = []
    suppressed = np.zeros(len(points), dtype=bool)
    for idx in order:
        if suppressed[idx]:
            continue
        keep.append(idx)
        dists = np.linalg.norm(points - points[idx][None], axis=1)
        suppressed |= dists < radius
        suppressed[idx] = False
    return np.asarray(keep, dtype=np.int32)


def synthesize_grasps_from_affordance(
    mesh: trimesh.Trimesh,
    affordance_map: np.ndarray,
    intrinsics: np.ndarray,
    spec: Optional[GripperSpec] = None,
    sample_count: int = 80000,
    affordance_threshold: float = 0.35,
    top_k: int = 20,
    max_candidates_to_fit: int = 120,
) -> tuple[list[GraspCandidate], dict]:
    spec = spec or GripperSpec()
    visible = sample_visible_surface_with_affordance(
        mesh=mesh,
        affordance_map=affordance_map,
        intrinsics=intrinsics,
        sample_count=sample_count,
    )

    visible_points = visible["points"]
    visible_normals = visible["normals"]
    visible_scores = visible["scores"]
    visible_pixels = visible["pixels"]

    if len(visible_points) == 0:
        return [], visible

    bbox_extent = mesh.bounds[1] - mesh.bounds[0]
    object_scale = float(np.linalg.norm(bbox_extent))
    neighborhood_radius = _default_span(
        spec.neighborhood_radius,
        min(max(object_scale * 0.12, 0.012), 0.05),
    )

    active = visible_scores >= float(affordance_threshold)
    if int(active.sum()) == 0:
        return [], visible

    active_points = visible_points[active]
    active_normals = visible_normals[active]
    active_scores = visible_scores[active]
    active_pixels = visible_pixels[active]

    nms_radius = min(max(object_scale * 0.04, 0.010), 0.03)
    keep = _nms_points(active_points, active_scores, radius=nms_radius)
    keep = keep[:max_candidates_to_fit]

    dense_surface_points = np.asarray(mesh.vertices, dtype=np.float32)
    if len(dense_surface_points) < 2000:
        extra, _ = trimesh.sample.sample_surface(mesh, 30000)
        dense_surface_points = np.concatenate([dense_surface_points, extra.astype(np.float32)], axis=0)

    grasps = []
    for idx in keep:
        point = active_points[idx]
        normal = active_normals[idx]
        score = float(active_scores[idx])

        dists = np.linalg.norm(active_points - point[None], axis=1)
        neighbor_mask = dists <= neighborhood_radius
        if int(neighbor_mask.sum()) < 10:
            continue

        closing, finger, approach = infer_grasp_frame(
            candidate_point=point,
            candidate_normal=normal,
            neighborhood_points=active_points[neighbor_mask],
            neighborhood_scores=active_scores[neighbor_mask],
        )
        fitted = fit_parallel_jaw_grasp(
            mesh_points=dense_surface_points,
            candidate_point=point,
            closing=closing,
            finger=finger,
            approach=approach,
            spec=spec,
            object_scale=object_scale,
        )
        if fitted is None:
            continue

        grasp_score = _score_grasp(
            affordance_score=score,
            width=fitted["width"],
            support_count=fitted["support_count"],
            spec=spec,
        )
        rotation = _make_rotation_matrix(closing, finger, approach)
        grasps.append(
            GraspCandidate(
                score=grasp_score,
                affordance_score=score,
                width=fitted["width"],
                point_camera=point.tolist(),
                center_camera=fitted["center"].tolist(),
                contact_left_camera=fitted["contact_left"].tolist(),
                contact_right_camera=fitted["contact_right"].tolist(),
                normal_camera=normal.tolist(),
                closing_axis_camera=closing.tolist(),
                finger_axis_camera=finger.tolist(),
                approach_axis_camera=approach.tolist(),
                rotation_matrix_camera=rotation.tolist(),
                pixel_uv=active_pixels[idx].tolist(),
                neighbor_count=int(neighbor_mask.sum()),
            )
        )

    grasps.sort(key=lambda item: item.score, reverse=True)
    return grasps[:top_k], visible


def export_colored_affordance_points(
    points: np.ndarray,
    scores: np.ndarray,
    output_path: str,
) -> Optional[str]:
    if len(points) == 0:
        return None
    scores_u8 = np.clip(scores * 255.0, 0.0, 255.0).astype(np.uint8)
    colors_bgr = cv2.applyColorMap(scores_u8.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
    colors_rgb = colors_bgr[:, ::-1]
    cloud = trimesh.points.PointCloud(points, colors=colors_rgb)
    cloud.export(output_path)
    return output_path


def _transform_box(extents: tuple[float, float, float], transform: np.ndarray, color: tuple[int, int, int, int]) -> trimesh.Trimesh:
    box = trimesh.creation.box(extents=extents)
    box.apply_transform(transform)
    box.visual.face_colors = np.tile(np.array([color], dtype=np.uint8), (len(box.faces), 1))
    return box


def build_gripper_mesh(candidate: GraspCandidate, spec: GripperSpec) -> trimesh.Trimesh:
    center = np.asarray(candidate.center_camera, dtype=np.float32)
    closing = np.asarray(candidate.closing_axis_camera, dtype=np.float32)
    finger = np.asarray(candidate.finger_axis_camera, dtype=np.float32)
    approach = np.asarray(candidate.approach_axis_camera, dtype=np.float32)
    width = float(candidate.width)

    rotation = np.stack([closing, finger, approach], axis=1).astype(np.float32)
    palm_center = center + approach * (0.5 * spec.palm_depth)
    finger_offset = 0.5 * width + 0.5 * spec.finger_thickness
    finger_center_a = center + closing * finger_offset - approach * (0.5 * spec.finger_length)
    finger_center_b = center - closing * finger_offset - approach * (0.5 * spec.finger_length)

    def make_tf(origin: np.ndarray) -> np.ndarray:
        tf = np.eye(4, dtype=np.float32)
        tf[:3, :3] = rotation
        tf[:3, 3] = origin
        return tf

    palm = _transform_box(
        (width + 2.0 * spec.finger_thickness, spec.finger_span or spec.finger_length * 0.5, spec.palm_depth),
        make_tf(palm_center),
        (80, 80, 80, 255),
    )
    finger_a = _transform_box(
        (spec.finger_thickness, spec.finger_span or spec.finger_length * 0.5, spec.finger_length),
        make_tf(finger_center_a),
        (255, 120, 0, 255),
    )
    finger_b = _transform_box(
        (spec.finger_thickness, spec.finger_span or spec.finger_length * 0.5, spec.finger_length),
        make_tf(finger_center_b),
        (255, 120, 0, 255),
    )
    return trimesh.util.concatenate([palm, finger_a, finger_b])


def export_best_grasp_overlay(
    rgb_image: np.ndarray,
    candidate: GraspCandidate,
    intrinsics: np.ndarray,
    output_path: str,
) -> str:
    overlay = rgb_image.copy()
    center = np.asarray(candidate.center_camera, dtype=np.float32)
    left = np.asarray(candidate.contact_left_camera, dtype=np.float32)
    right = np.asarray(candidate.contact_right_camera, dtype=np.float32)
    approach = np.asarray(candidate.approach_axis_camera, dtype=np.float32)

    def proj(p: np.ndarray) -> tuple[int, int]:
        uv = project_points_camera(p[None], intrinsics)[0]
        return int(round(float(uv[0]))), int(round(float(uv[1])))

    center_uv = proj(center)
    left_uv = proj(left)
    right_uv = proj(right)
    approach_uv = proj(center + approach * 0.05)

    cv2.line(overlay, left_uv, right_uv, (0, 255, 255), 3)
    cv2.line(overlay, center_uv, approach_uv, (255, 0, 0), 3)
    cv2.circle(overlay, center_uv, 5, (0, 255, 0), -1)
    cv2.circle(overlay, left_uv, 4, (0, 128, 255), -1)
    cv2.circle(overlay, right_uv, 4, (0, 128, 255), -1)
    Image.fromarray(overlay).save(output_path)
    return output_path


def run_affordance_grasp_pipeline(
    affordance_map_path: str,
    intrinsics_path: str,
    output_dir: str,
    pose_result_path: Optional[str] = None,
    mesh_path: Optional[str] = None,
    rgb_path: Optional[str] = None,
    gripper_spec: Optional[GripperSpec] = None,
    sample_count: int = 80000,
    affordance_threshold: float = 0.35,
    top_k: int = 20,
) -> GraspSynthesisResult:
    os.makedirs(output_dir, exist_ok=True)

    pose_result = None
    if pose_result_path is not None:
        pose_result = load_pose_result(pose_result_path)
        if mesh_path is None:
            mesh_path = pose_result["optimized_mesh_camera_ply"]
    if mesh_path is None:
        raise ValueError("Either mesh_path or pose_result_path must be provided.")

    spec = gripper_spec or GripperSpec()
    affordance_map = load_affordance_map(affordance_map_path)
    intrinsics = load_intrinsics(intrinsics_path)
    mesh = load_mesh_camera(mesh_path)

    grasps, visible = synthesize_grasps_from_affordance(
        mesh=mesh,
        affordance_map=affordance_map,
        intrinsics=intrinsics,
        spec=spec,
        sample_count=sample_count,
        affordance_threshold=affordance_threshold,
        top_k=top_k,
    )

    pointcloud_path = export_colored_affordance_points(
        visible["points"],
        visible["scores"],
        os.path.join(output_dir, "affordance_points_camera.ply"),
    )

    best_gripper_mesh_path = None
    best_overlay_path = None
    best_grasp = grasps[0] if grasps else None
    if best_grasp is not None:
        gripper_mesh = build_gripper_mesh(best_grasp, spec)
        best_gripper_mesh_path = os.path.join(output_dir, "best_gripper_camera.glb")
        gripper_mesh.export(best_gripper_mesh_path)
        if rgb_path is not None:
            rgb_image = np.asarray(Image.open(rgb_path).convert("RGB"))
            best_overlay_path = export_best_grasp_overlay(
                rgb_image=rgb_image,
                candidate=best_grasp,
                intrinsics=intrinsics,
                output_path=os.path.join(output_dir, "best_grasp_overlay.png"),
            )

    result = GraspSynthesisResult(
        affordance_map_path=affordance_map_path,
        mesh_path=mesh_path,
        intrinsics_path=intrinsics_path,
        pose_result_path=pose_result_path,
        sampled_surface_points=int(visible["sampled_surface_points"]),
        visible_surface_points=int(len(visible["points"])),
        affordance_threshold=float(affordance_threshold),
        best_grasp=best_grasp,
        top_grasps=grasps,
        colored_pointcloud_path=pointcloud_path,
        best_gripper_mesh_path=best_gripper_mesh_path,
        best_grasp_overlay_path=best_overlay_path,
    )

    with open(os.path.join(output_dir, "grasp_result.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(result), f, ensure_ascii=False, indent=2)
    return result
