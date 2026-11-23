import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Optional

import cv2
import numpy as np
import trimesh
from PIL import Image
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation
from sklearn.cluster import DBSCAN

from sam3d_objects.pipeline.affordance_grasp import (
    bilinear_sample,
    load_affordance_map,
    load_mesh_camera,
    load_pose_result,
    project_points_camera,
    sample_visible_surface_with_affordance,
)
from sam3d_objects.pipeline.glass_pose_recovery import load_intrinsics


@dataclass
class WeightedPointCloud:
    points: np.ndarray
    weights: np.ndarray


@dataclass
class SuperquadricParams:
    center: np.ndarray
    rotation: np.ndarray
    scales: np.ndarray
    epsilons: np.ndarray


@dataclass
class PlaneConstraint:
    normal: np.ndarray
    offset: float
    safety_margin: float = 0.01


@dataclass
class GripperModel:
    ellipsoid_radii: np.ndarray
    workspace_min: Optional[np.ndarray] = None
    workspace_max: Optional[np.ndarray] = None
    support_plane: Optional[PlaneConstraint] = None


@dataclass
class GraspPose:
    position: np.ndarray
    quaternion: np.ndarray
    rotation_matrix: np.ndarray
    score: float
    objective_value: float


@dataclass
class AffordanceAgeResult:
    affordance_map_path: str
    mesh_path: str
    intrinsics_path: str
    pose_result_path: Optional[str]
    sampled_surface_points: int
    visible_surface_points: int
    active_surface_points: int
    downsampled_points: int
    selected_cluster_points: int
    affordance_threshold: float
    voxel_size: float
    dbscan_eps: float
    dbscan_min_samples: int
    selected_cluster_mean_weight: float
    superquadric: SuperquadricParams
    grasp_pose: GraspPose
    weighted_cloud_path: Optional[str]
    selected_cluster_path: Optional[str]
    superquadric_path: Optional[str]
    gripper_path: Optional[str]
    cluster_overlay_path: Optional[str]
    best_grasp_overlay_path: Optional[str]


def _normalize(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < eps:
        return np.zeros_like(vec)
    return vec / norm


def _to_serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, dict):
        return {k: _to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_serializable(v) for v in value]
    return value


def _fit_plane(points: np.ndarray) -> PlaneConstraint:
    if len(points) < 3:
        raise ValueError("Need at least 3 points to fit a plane.")
    center = points.mean(axis=0)
    centered = points - center[None]
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = _normalize(vh[-1].astype(np.float64))
    if normal[1] < 0.0:
        normal = -normal
    offset = -float(np.dot(normal, center))
    return PlaneConstraint(normal=normal, offset=offset)


def load_table_plane_from_pose_result(pose_result: dict) -> Optional[PlaneConstraint]:
    table_path = pose_result.get("table_mesh_camera_ply")
    if not table_path or not os.path.exists(table_path):
        return None
    table_mesh = load_mesh_camera(table_path)
    return _fit_plane(np.asarray(table_mesh.vertices, dtype=np.float64))


def lift_affordance_to_aligned_mesh(
    mesh: trimesh.Trimesh,
    affordance_map: np.ndarray,
    intrinsics: np.ndarray,
    sample_count: int = 80000,
    affordance_threshold: float = 0.2,
    max_points: Optional[int] = 20000,
) -> tuple[WeightedPointCloud, dict]:
    visible = sample_visible_surface_with_affordance(
        mesh=mesh,
        affordance_map=affordance_map,
        intrinsics=intrinsics,
        sample_count=sample_count,
    )

    points = visible["points"].astype(np.float64)
    scores = visible["scores"].astype(np.float64)
    active_mask = scores >= float(affordance_threshold)
    if int(active_mask.sum()) == 0:
        raise ValueError("No visible surface points exceed the affordance threshold.")

    points = points[active_mask]
    scores = scores[active_mask]

    if max_points is not None and len(points) > max_points:
        keep = np.argsort(scores)[-max_points:]
        points = points[keep]
        scores = scores[keep]

    cloud = WeightedPointCloud(points=points, weights=scores)
    visible["active_points"] = points
    visible["active_scores"] = scores
    return cloud, visible


def voxel_downsample_weighted(
    cloud: WeightedPointCloud,
    voxel_size: float = 0.005,
    weight_mode: str = "max",
) -> WeightedPointCloud:
    if len(cloud.points) == 0:
        raise ValueError("Empty point cloud.")

    voxel_idx = np.floor(cloud.points / float(voxel_size)).astype(np.int64)
    buckets = {}
    for index, key in enumerate(map(tuple, voxel_idx)):
        buckets.setdefault(key, []).append(index)

    points = []
    weights = []
    for inds in buckets.values():
        inds = np.asarray(inds, dtype=np.int64)
        local_points = cloud.points[inds]
        local_weights = cloud.weights[inds]
        centroid = np.sum(local_points * local_weights[:, None], axis=0) / (np.sum(local_weights) + 1e-8)
        if weight_mode == "max":
            weight = float(np.max(local_weights))
        elif weight_mode == "mean":
            weight = float(np.mean(local_weights))
        else:
            raise ValueError(f"Unknown weight_mode: {weight_mode}")
        points.append(centroid)
        weights.append(weight)

    return WeightedPointCloud(
        points=np.asarray(points, dtype=np.float64),
        weights=np.asarray(weights, dtype=np.float64),
    )


def cluster_and_filter_affordance(
    cloud: WeightedPointCloud,
    eps: float = 0.02,
    min_samples: int = 10,
    min_cluster_points: int = 30,
    min_mean_weight: float = 0.25,
    keep_top_k: int = 1,
) -> tuple[list[WeightedPointCloud], np.ndarray]:
    if len(cloud.points) < min_cluster_points:
        raise ValueError("Too few points before DBSCAN.")

    labels = DBSCAN(eps=float(eps), min_samples=int(min_samples)).fit_predict(cloud.points)
    clusters = []
    for label in sorted(set(labels)):
        if label == -1:
            continue
        inds = np.where(labels == label)[0]
        if len(inds) < int(min_cluster_points):
            continue
        mean_weight = float(np.mean(cloud.weights[inds]))
        if mean_weight < float(min_mean_weight):
            continue
        score = mean_weight * np.log(len(inds) + 1.0)
        clusters.append(
            (
                score,
                WeightedPointCloud(
                    points=cloud.points[inds],
                    weights=cloud.weights[inds],
                ),
            )
        )

    if not clusters:
        raise ValueError("No valid affordance cluster after DBSCAN filtering.")

    clusters.sort(key=lambda item: item[0], reverse=True)
    return [cluster for _, cluster in clusters[:keep_top_k]], labels


def init_superquadric_from_pca(cloud: WeightedPointCloud) -> SuperquadricParams:
    weights = cloud.weights.astype(np.float64)
    weights = weights / (np.sum(weights) + 1e-8)
    center = np.sum(cloud.points * weights[:, None], axis=0)
    centered = cloud.points - center[None]
    cov = (centered * weights[:, None]).T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]
    if np.linalg.det(eigvecs) < 0.0:
        eigvecs[:, -1] *= -1.0

    local = (eigvecs.T @ centered.T).T
    min_local = np.percentile(local, 5.0, axis=0)
    max_local = np.percentile(local, 95.0, axis=0)
    scales = np.maximum(0.5 * (max_local - min_local), 0.003)

    return SuperquadricParams(
        center=center,
        rotation=eigvecs,
        scales=scales,
        epsilons=np.array([1.0, 1.0], dtype=np.float64),
    )


def superquadric_F(points: np.ndarray, params: SuperquadricParams, eps: float = 1e-8) -> np.ndarray:
    q = (params.rotation.T @ (points - params.center).T).T
    a1, a2, a3 = np.maximum(params.scales, eps)
    e1, e2 = np.maximum(params.epsilons, eps)
    x = np.abs(q[:, 0] / a1) + eps
    y = np.abs(q[:, 1] / a2) + eps
    z = np.abs(q[:, 2] / a3) + eps
    term_xy = (x ** (2.0 / e2) + y ** (2.0 / e2)) ** (e2 / e1)
    term_z = z ** (2.0 / e1)
    return term_xy + term_z


def pack_superquadric(params: SuperquadricParams) -> np.ndarray:
    return np.concatenate(
        [
            params.center,
            Rotation.from_matrix(params.rotation).as_rotvec(),
            np.log(params.scales),
            np.log(params.epsilons),
        ]
    )


def unpack_superquadric(x: np.ndarray) -> SuperquadricParams:
    return SuperquadricParams(
        center=x[0:3],
        rotation=Rotation.from_rotvec(x[3:6]).as_matrix(),
        scales=np.exp(x[6:9]),
        epsilons=np.exp(x[9:11]),
    )


def fit_superquadric(
    cloud: WeightedPointCloud,
    beta_volume: float = 1e-3,
    beta_scale_prior: float = 1e-2,
    beta_eps_prior: float = 1e-3,
    max_nfev: int = 300,
) -> SuperquadricParams:
    init = init_superquadric_from_pca(cloud)
    x0 = pack_superquadric(init)
    points = cloud.points.astype(np.float64)
    weights = cloud.weights.astype(np.float64)
    weights = weights / (np.max(weights) + 1e-8)
    init_log_scales = np.log(init.scales)

    def residual_fn(x: np.ndarray) -> np.ndarray:
        params = unpack_superquadric(x)
        data_res = np.sqrt(weights + 1e-6) * (superquadric_F(points, params) - 1.0)
        volume = np.prod(np.exp(x[6:9]))
        volume_res = np.array([math.sqrt(beta_volume) * volume], dtype=np.float64)
        scale_res = math.sqrt(beta_scale_prior) * (x[6:9] - init_log_scales)
        eps_res = math.sqrt(beta_eps_prior) * x[9:11]
        return np.concatenate([data_res, volume_res, scale_res, eps_res])

    lower = np.array(
        [-np.inf, -np.inf, -np.inf, -np.pi, -np.pi, -np.pi, np.log(0.002), np.log(0.002), np.log(0.002), np.log(0.2), np.log(0.2)],
        dtype=np.float64,
    )
    upper = np.array(
        [np.inf, np.inf, np.inf, np.pi, np.pi, np.pi, np.log(0.5), np.log(0.5), np.log(0.5), np.log(2.5), np.log(2.5)],
        dtype=np.float64,
    )
    result = least_squares(
        residual_fn,
        x0,
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=0.1,
        max_nfev=int(max_nfev),
    )
    return unpack_superquadric(result.x)


def sample_ellipsoid_surface(radii: np.ndarray, num_theta: int = 16, num_phi: int = 16) -> np.ndarray:
    rx, ry, rz = radii.astype(np.float64)
    points = []
    for i in range(int(num_theta)):
        theta = 2.0 * np.pi * i / float(num_theta)
        for j in range(1, int(num_phi)):
            phi = np.pi * j / float(num_phi)
            points.append(
                [
                    rx * np.sin(phi) * np.cos(theta),
                    ry * np.sin(phi) * np.sin(theta),
                    rz * np.cos(phi),
                ]
            )
    return np.asarray(points, dtype=np.float64)


def transform_points_by_pose(local_points: np.ndarray, pose6: np.ndarray) -> np.ndarray:
    rotation = Rotation.from_rotvec(pose6[3:6]).as_matrix()
    return (rotation @ local_points.T).T + pose6[0:3]


def select_closest_half_to_superquadric(world_points: np.ndarray, affordance_sq: SuperquadricParams) -> np.ndarray:
    residual = np.abs(superquadric_F(world_points, affordance_sq) - 1.0)
    keep_count = max(1, world_points.shape[0] // 2)
    return world_points[np.argsort(residual)[:keep_count]]


def workspace_penalty(t: np.ndarray, gripper: GripperModel) -> float:
    if gripper.workspace_min is None or gripper.workspace_max is None:
        return 0.0
    lower_violation = np.maximum(gripper.workspace_min - t, 0.0)
    upper_violation = np.maximum(t - gripper.workspace_max, 0.0)
    return float(np.sum(lower_violation ** 2) + np.sum(upper_violation ** 2))


def plane_penalty(world_points: np.ndarray, plane: Optional[PlaneConstraint]) -> float:
    if plane is None:
        return 0.0
    signed = world_points @ plane.normal + float(plane.offset)
    violation = np.maximum(float(plane.safety_margin) - signed, 0.0)
    return float(np.mean(violation ** 2))


def _candidate_gripper_rotations(sq: SuperquadricParams) -> list[np.ndarray]:
    axes = sq.rotation.astype(np.float64)
    candidates = []
    for approach_idx in range(3):
        for closing_idx in range(3):
            if closing_idx == approach_idx:
                continue
            for approach_sign in (-1.0, 1.0):
                for closing_sign in (-1.0, 1.0):
                    approach = approach_sign * axes[:, approach_idx]
                    closing = closing_sign * axes[:, closing_idx]
                    finger = _normalize(np.cross(approach, closing))
                    if np.linalg.norm(finger) < 0.5:
                        continue
                    closing = _normalize(np.cross(finger, approach))
                    rotation = np.stack([closing, finger, approach], axis=1)
                    if np.linalg.det(rotation) > 0.0:
                        candidates.append(rotation)
    unique = []
    for rotation in candidates:
        if not any(np.allclose(rotation, existing, atol=1e-5) for existing in unique):
            unique.append(rotation)
    return unique


def initial_pose_from_superquadric(sq: SuperquadricParams, gripper: Optional[GripperModel] = None) -> np.ndarray:
    rotation = sq.rotation
    if gripper is not None:
        candidates = _candidate_gripper_rotations(sq)
        if candidates:
            smallest_axis = int(np.argmin(sq.scales))
            for candidate in candidates:
                if int(np.argmax(np.abs(candidate[:, 2]))) == smallest_axis:
                    rotation = candidate
                    break
            else:
                rotation = candidates[0]
    return np.concatenate([sq.center.copy(), Rotation.from_matrix(rotation).as_rotvec()])


def optimize_gripper_pose(
    affordance_sq: SuperquadricParams,
    gripper: GripperModel,
    init_pose6: Optional[np.ndarray] = None,
    num_theta: int = 16,
    num_phi: int = 16,
) -> GraspPose:
    local_points = sample_ellipsoid_surface(gripper.ellipsoid_radii, num_theta=num_theta, num_phi=num_phi)
    if init_pose6 is None:
        init_pose6 = initial_pose_from_superquadric(affordance_sq, gripper=gripper)
    init_pose6 = init_pose6.astype(np.float64)

    seeds = []
    for rotation in _candidate_gripper_rotations(affordance_sq):
        pose = np.concatenate([affordance_sq.center.copy(), Rotation.from_matrix(rotation).as_rotvec()])
        approach = rotation[:, 2]
        for offset in (0.0, 0.5 * float(gripper.ellipsoid_radii[2]), -0.5 * float(gripper.ellipsoid_radii[2])):
            seed = pose.copy()
            seed[0:3] += offset * approach
            seeds.append(seed)
    seeds.append(init_pose6)

    def objective(pose6: np.ndarray) -> float:
        world_pts_all = transform_points_by_pose(local_points, pose6)
        world_pts_close = select_closest_half_to_superquadric(world_pts_all, affordance_sq)
        align_loss = float(np.mean((superquadric_F(world_pts_close, affordance_sq) - 1.0) ** 2))
        return (
            align_loss
            + 100.0 * workspace_penalty(pose6[0:3], gripper)
            + 100.0 * plane_penalty(world_pts_all, gripper.support_plane)
            + 1e-3 * float(np.sum((pose6 - init_pose6) ** 2))
        )

    best_result = None
    best_value = np.inf
    for seed in seeds:
        result = minimize(objective, seed, method="BFGS", options={"maxiter": 200, "gtol": 1e-6})
        value = float(result.fun)
        if value < best_value:
            best_value = value
            best_result = result

    if best_result is None:
        raise RuntimeError("Failed to optimize gripper pose.")

    pose6 = best_result.x.astype(np.float64)
    rotation = Rotation.from_rotvec(pose6[3:6])
    return GraspPose(
        position=pose6[0:3],
        quaternion=rotation.as_quat(),
        rotation_matrix=rotation.as_matrix(),
        score=float(1.0 / (1.0 + best_value)),
        objective_value=best_value,
    )


def estimate_affordance_aware_grasp(
    mesh: trimesh.Trimesh,
    affordance_map: np.ndarray,
    intrinsics: np.ndarray,
    gripper: GripperModel,
    sample_count: int = 80000,
    affordance_threshold: float = 0.2,
    voxel_size: float = 0.005,
    dbscan_eps: float = 0.02,
    dbscan_min_samples: int = 10,
    max_projected_points: Optional[int] = 20000,
) -> tuple[GraspPose, SuperquadricParams, WeightedPointCloud, WeightedPointCloud, WeightedPointCloud, dict]:
    raw_cloud, visible = lift_affordance_to_aligned_mesh(
        mesh=mesh,
        affordance_map=affordance_map,
        intrinsics=intrinsics,
        sample_count=sample_count,
        affordance_threshold=affordance_threshold,
        max_points=max_projected_points,
    )
    cloud_ds = voxel_downsample_weighted(raw_cloud, voxel_size=voxel_size, weight_mode="max")
    clusters, _ = cluster_and_filter_affordance(
        cloud_ds,
        eps=dbscan_eps,
        min_samples=dbscan_min_samples,
        min_cluster_points=30,
        min_mean_weight=0.25,
        keep_top_k=1,
    )
    selected_cluster = clusters[0]
    affordance_sq = fit_superquadric(selected_cluster)
    grasp_pose = optimize_gripper_pose(
        affordance_sq,
        gripper,
        init_pose6=initial_pose_from_superquadric(affordance_sq, gripper=gripper),
    )
    return grasp_pose, affordance_sq, selected_cluster, cloud_ds, raw_cloud, visible


def colorize_weights(weights: np.ndarray) -> np.ndarray:
    if len(weights) == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    weights = weights.astype(np.float32)
    weights = (weights - weights.min()) / (weights.max() - weights.min() + 1e-8)
    colors_bgr = cv2.applyColorMap(np.clip(weights * 255.0, 0.0, 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    return colors_bgr[:, 0, ::-1]


def export_weighted_point_cloud(cloud: WeightedPointCloud, output_path: str) -> Optional[str]:
    if len(cloud.points) == 0:
        return None
    trimesh.points.PointCloud(cloud.points, colors=colorize_weights(cloud.weights)).export(output_path)
    return output_path


def _signed_power(x: np.ndarray, exponent: float) -> np.ndarray:
    return np.sign(x) * (np.abs(x) ** exponent)


def sample_superquadric_surface(params: SuperquadricParams, num_eta: int = 32, num_omega: int = 32) -> np.ndarray:
    a1, a2, a3 = params.scales.astype(np.float64)
    e1, e2 = params.epsilons.astype(np.float64)
    etas = np.linspace(-0.5 * np.pi, 0.5 * np.pi, int(num_eta))
    omegas = np.linspace(-np.pi, np.pi, int(num_omega), endpoint=False)
    local_points = []
    for eta in etas:
        c_eta = math.cos(eta)
        s_eta = math.sin(eta)
        z = a3 * _signed_power(np.array([s_eta]), e1)[0]
        c_eta_term = _signed_power(np.array([c_eta]), e1)[0]
        for omega in omegas:
            c_omega = math.cos(omega)
            s_omega = math.sin(omega)
            x = a1 * c_eta_term * _signed_power(np.array([c_omega]), e2)[0]
            y = a2 * c_eta_term * _signed_power(np.array([s_omega]), e2)[0]
            local_points.append([x, y, z])
    local_points = np.asarray(local_points, dtype=np.float64)
    return (params.rotation @ local_points.T).T + params.center


def export_superquadric_points(params: SuperquadricParams, output_path: str) -> str:
    points = sample_superquadric_surface(params)
    colors = np.tile(np.array([[60, 220, 120]], dtype=np.uint8), (len(points), 1))
    trimesh.points.PointCloud(points, colors=colors).export(output_path)
    return output_path


def export_gripper_ellipsoid(pose: GraspPose, gripper: GripperModel, output_path: str) -> str:
    local_points = sample_ellipsoid_surface(gripper.ellipsoid_radii, num_theta=24, num_phi=24)
    points = (pose.rotation_matrix @ local_points.T).T + pose.position[None]
    colors = np.tile(np.array([[255, 160, 0]], dtype=np.uint8), (len(points), 1))
    trimesh.points.PointCloud(points, colors=colors).export(output_path)
    return output_path


def export_cluster_overlay(
    affordance_map: np.ndarray,
    cluster: WeightedPointCloud,
    intrinsics: np.ndarray,
    output_path: str,
) -> str:
    overlay = cv2.cvtColor(np.clip(affordance_map * 255.0, 0.0, 255.0).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    uv = project_points_camera(cluster.points.astype(np.float32), intrinsics)
    colors = colorize_weights(cluster.weights)
    height, width = overlay.shape[:2]
    for (u, v), color in zip(uv, colors):
        x = int(round(float(u)))
        y = int(round(float(v)))
        if 0 <= x < width and 0 <= y < height:
            cv2.circle(overlay, (x, y), 1, tuple(int(c) for c in color.tolist()), -1)
    Image.fromarray(overlay).save(output_path)
    return output_path


def export_best_grasp_overlay(
    rgb_image: np.ndarray,
    pose: GraspPose,
    gripper: GripperModel,
    intrinsics: np.ndarray,
    output_path: str,
) -> str:
    overlay = rgb_image.copy()
    center = pose.position.astype(np.float32)
    rotation = pose.rotation_matrix.astype(np.float32)
    closing = rotation[:, 0]
    approach = rotation[:, 2]
    width = float(2.0 * gripper.ellipsoid_radii[0])
    left = center + 0.5 * width * closing
    right = center - 0.5 * width * closing

    def proj(p: np.ndarray) -> tuple[int, int]:
        uv = project_points_camera(p[None], intrinsics)[0]
        return int(round(float(uv[0]))), int(round(float(uv[1])))

    center_uv = proj(center)
    left_uv = proj(left)
    right_uv = proj(right)
    approach_uv = proj(center + approach * max(0.04, float(gripper.ellipsoid_radii[2]) * 1.5))
    cv2.line(overlay, left_uv, right_uv, (0, 255, 255), 3)
    cv2.line(overlay, center_uv, approach_uv, (255, 0, 0), 3)
    cv2.circle(overlay, center_uv, 5, (0, 255, 0), -1)
    Image.fromarray(overlay).save(output_path)
    return output_path


def run_affordance_age_pipeline(
    affordance_map_path: str,
    intrinsics_path: str,
    output_dir: str,
    pose_result_path: Optional[str] = None,
    mesh_path: Optional[str] = None,
    rgb_path: Optional[str] = None,
    sample_count: int = 80000,
    affordance_threshold: float = 0.2,
    voxel_size: float = 0.005,
    dbscan_eps: float = 0.02,
    dbscan_min_samples: int = 10,
    max_projected_points: Optional[int] = 20000,
    gripper_model: Optional[GripperModel] = None,
) -> AffordanceAgeResult:
    os.makedirs(output_dir, exist_ok=True)

    pose_result = None
    if pose_result_path is not None:
        pose_result = load_pose_result(pose_result_path)
        if mesh_path is None:
            mesh_path = pose_result["optimized_mesh_camera_ply"]
    if mesh_path is None:
        raise ValueError("Either mesh_path or pose_result_path must be provided.")

    affordance_map = load_affordance_map(affordance_map_path)
    intrinsics = load_intrinsics(intrinsics_path)
    mesh = load_mesh_camera(mesh_path)

    if gripper_model is None:
        gripper_model = GripperModel(
            ellipsoid_radii=np.array([0.045, 0.018, 0.035], dtype=np.float64),
        )
    if gripper_model.support_plane is None and pose_result is not None:
        plane = load_table_plane_from_pose_result(pose_result)
        if plane is not None:
            gripper_model = GripperModel(
                ellipsoid_radii=gripper_model.ellipsoid_radii.copy(),
                workspace_min=None if gripper_model.workspace_min is None else gripper_model.workspace_min.copy(),
                workspace_max=None if gripper_model.workspace_max is None else gripper_model.workspace_max.copy(),
                support_plane=PlaneConstraint(
                    normal=plane.normal.copy(),
                    offset=float(plane.offset),
                    safety_margin=0.01,
                ),
            )

    grasp_pose, affordance_sq, selected_cluster, cloud_ds, cloud_raw, visible = estimate_affordance_aware_grasp(
        mesh=mesh,
        affordance_map=affordance_map,
        intrinsics=intrinsics,
        gripper=gripper_model,
        sample_count=sample_count,
        affordance_threshold=affordance_threshold,
        voxel_size=voxel_size,
        dbscan_eps=dbscan_eps,
        dbscan_min_samples=dbscan_min_samples,
        max_projected_points=max_projected_points,
    )

    weighted_cloud_path = export_weighted_point_cloud(cloud_ds, os.path.join(output_dir, "affordance_cloud_camera.ply"))
    selected_cluster_path = export_weighted_point_cloud(selected_cluster, os.path.join(output_dir, "selected_affordance_cluster_camera.ply"))
    superquadric_path = export_superquadric_points(affordance_sq, os.path.join(output_dir, "affordance_superquadric_camera.ply"))
    gripper_path = export_gripper_ellipsoid(grasp_pose, gripper_model, os.path.join(output_dir, "gripper_ellipsoid_camera.ply"))
    cluster_overlay_path = export_cluster_overlay(
        affordance_map,
        selected_cluster,
        intrinsics,
        os.path.join(output_dir, "selected_cluster_overlay.png"),
    )

    best_grasp_overlay_path = None
    if rgb_path is not None:
        rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
        best_grasp_overlay_path = export_best_grasp_overlay(
            rgb,
            grasp_pose,
            gripper_model,
            intrinsics,
            os.path.join(output_dir, "best_grasp_overlay.png"),
        )

    result = AffordanceAgeResult(
        affordance_map_path=affordance_map_path,
        mesh_path=mesh_path,
        intrinsics_path=intrinsics_path,
        pose_result_path=pose_result_path,
        sampled_surface_points=int(visible["sampled_surface_points"]),
        visible_surface_points=int(len(visible["points"])),
        active_surface_points=int(len(cloud_raw.points)),
        downsampled_points=int(len(cloud_ds.points)),
        selected_cluster_points=int(len(selected_cluster.points)),
        affordance_threshold=float(affordance_threshold),
        voxel_size=float(voxel_size),
        dbscan_eps=float(dbscan_eps),
        dbscan_min_samples=int(dbscan_min_samples),
        selected_cluster_mean_weight=float(np.mean(selected_cluster.weights)),
        superquadric=affordance_sq,
        grasp_pose=grasp_pose,
        weighted_cloud_path=weighted_cloud_path,
        selected_cluster_path=selected_cluster_path,
        superquadric_path=superquadric_path,
        gripper_path=gripper_path,
        cluster_overlay_path=cluster_overlay_path,
        best_grasp_overlay_path=best_grasp_overlay_path,
    )

    with open(os.path.join(output_dir, "age_result.json"), "w", encoding="utf-8") as f:
        json.dump(_to_serializable(asdict(result)), f, ensure_ascii=False, indent=2)
    return result
