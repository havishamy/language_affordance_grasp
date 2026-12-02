import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Optional

import cv2
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
import trimesh
from loguru import logger
from PIL import Image
from pytorch3d.renderer import (
    BlendParams,
    MeshRasterizer,
    MeshRenderer,
    PerspectiveCameras,
    RasterizationSettings,
    SoftSilhouetteShader,
    TexturesVertex,
)
from pytorch3d.structures import Meshes
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_quaternion


LOCAL_TO_PYTORCH3D = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float32,
)
PYTORCH3D_TO_CAMERA = np.array(
    [
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)


@dataclass
class PlaneEstimate:
    normal: np.ndarray
    offset: float
    centroid: np.ndarray
    tangent_u: np.ndarray
    tangent_v: np.ndarray
    point_count: int
    corners: np.ndarray


@dataclass
class GlassPoseResult:
    plane_normal_pytorch3d: list[float]
    plane_offset_pytorch3d: float
    plane_centroid_pytorch3d: list[float]
    contact_point_pytorch3d: list[float]
    contact_point_camera: list[float]
    uniform_scale: float
    rotation_quaternion_wxyz: list[float]
    translation_pytorch3d: list[float]
    translation_camera: list[float]
    silhouette_iou: float
    mask_mse: float
    axis_alignment_cosine: float
    min_plane_distance: float
    camera_transform_row_major: list[list[float]]
    camera_convention_transform_row_major: list[list[float]]
    optimized_mesh_ply: str
    optimized_mesh_camera_ply: str
    optimized_mesh_glb: str
    table_mesh_camera_ply: str
    table_mesh_glb: str
    scene_glb: str
    overlay_path: str
    axis_visualization_path: Optional[str] = None
    optimized_axis_visualization_path: Optional[str] = None
    overlay_sequence_dir: Optional[str] = None
    bottom_depth_debug_path: Optional[str] = None
    bottom_depth_anchor_camera: Optional[list[float]] = None
    bottom_depth_search_offset_px: Optional[float] = None


@dataclass
class BottomDepthAnchorEstimate:
    point_pytorch3d: np.ndarray
    point_camera: np.ndarray
    support_pixels_xy: np.ndarray
    sampled_pixels_xy: np.ndarray
    sampled_points_camera: np.ndarray
    mean_search_offset_px: float


def append_jsonl_record(path: str, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_rgb_image(path: str) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    return np.asarray(image).astype(np.uint8)


def load_binary_mask(path: str) -> np.ndarray:
    mask = np.asarray(Image.open(path))
    if mask.ndim == 3:
        mask = mask[..., -1]
    return mask > 0


def load_depth_image(path: str, depth_scale: float = 1.0) -> np.ndarray:
    depth = np.asarray(Image.open(path)).astype(np.float32)
    depth = depth * float(depth_scale)
    depth[~np.isfinite(depth)] = 0.0
    return depth


def load_intrinsics(path: str) -> np.ndarray:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "K" in data:
        K = np.asarray(data["K"], dtype=np.float32)
    elif "intrinsics" in data:
        K = np.asarray(data["intrinsics"], dtype=np.float32)
    else:
        fx = data["fx"]
        fy = data.get("fy", fx)
        cx = data["cx"]
        cy = data["cy"]
        K = np.array(
            [
                [fx, 0.0, cx],
                [0.0, fy, cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

    if K.shape != (3, 3):
        raise ValueError(f"Expected a 3x3 intrinsics matrix, got shape {K.shape}")
    return K


def backproject_depth_to_pointmap(
    depth: np.ndarray, intrinsics: np.ndarray
) -> np.ndarray:
    height, width = depth.shape
    ys, xs = np.indices((height, width), dtype=np.float32)
    fx = float(intrinsics[0, 0])
    fy = float(intrinsics[1, 1])
    cx = float(intrinsics[0, 2])
    cy = float(intrinsics[1, 2])

    z = depth.astype(np.float32)
    valid = np.isfinite(z) & (z > 0.0)
    x = -((xs - cx) / fx) * z
    y = -((ys - cy) / fy) * z

    pointmap = np.stack([x, y, z], axis=-1)
    pointmap[~valid] = np.nan
    return pointmap


def _sample_points(points: np.ndarray, max_points: int = 200000) -> np.ndarray:
    if len(points) <= max_points:
        return points
    indices = np.random.choice(len(points), size=max_points, replace=False)
    return points[indices]


def estimate_table_plane(
    pointmap: np.ndarray,
    object_mask: np.ndarray,
    table_mask: Optional[np.ndarray] = None,
) -> PlaneEstimate:
    valid = np.isfinite(pointmap).all(axis=-1) & (pointmap[..., 2] > 0.0)
    object_mask = object_mask.astype(bool)
    dilated_object = cv2.dilate(
        object_mask.astype(np.uint8),
        np.ones((15, 15), dtype=np.uint8),
        iterations=1,
    ).astype(bool)

    if table_mask is not None:
        candidates = valid & table_mask.astype(bool)
    else:
        ys, xs = np.where(object_mask)
        if len(ys) == 0:
            raise ValueError("Object mask is empty.")
        y_min = int(ys.min())
        y_max = int(ys.max())
        lower_band = np.zeros_like(valid, dtype=bool)
        lower_band[max(y_min, pointmap.shape[0] // 3) :, :] = True
        expanded_roi = np.zeros_like(valid, dtype=bool)
        x_pad = max(20, int((xs.max() - xs.min()) * 0.35))
        x0 = max(int(xs.min()) - x_pad, 0)
        x1 = min(int(xs.max()) + x_pad + 1, pointmap.shape[1])
        y0 = max(y_max - 10, 0)
        expanded_roi[y0:, x0:x1] = True
        candidates = valid & (~dilated_object) & lower_band & expanded_roi
        if int(candidates.sum()) < 2000:
            lower_half = np.zeros_like(valid, dtype=bool)
            lower_half[pointmap.shape[0] // 2 :, :] = True
            candidates = valid & (~dilated_object) & lower_half

    points = pointmap[candidates]
    if len(points) < 1000:
        raise ValueError(
            f"Not enough valid table points for plane fitting: {len(points)} points."
        )

    points = _sample_points(points, max_points=200000)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))

    point_depth = points[:, 2]
    dist_threshold = float(np.clip(np.median(point_depth) * 0.003, 0.003, 0.02))
    plane_model, inliers = pcd.segment_plane(
        distance_threshold=dist_threshold,
        ransac_n=3,
        num_iterations=1500,
    )

    normal = np.asarray(plane_model[:3], dtype=np.float32)
    normal /= np.linalg.norm(normal) + 1e-8
    offset = float(plane_model[3])
    if normal[1] < 0.0:
        normal = -normal
        offset = -offset

    inlier_points = points[np.asarray(inliers)]
    if len(inlier_points) == 0:
        raise ValueError("Plane fitting returned no inlier points.")
    centroid = inlier_points.mean(axis=0).astype(np.float32)

    tangent_seed = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if abs(float(np.dot(tangent_seed, normal))) > 0.95:
        tangent_seed = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    tangent_u = tangent_seed - np.dot(tangent_seed, normal) * normal
    tangent_u /= np.linalg.norm(tangent_u) + 1e-8
    tangent_v = np.cross(normal, tangent_u)
    tangent_v /= np.linalg.norm(tangent_v) + 1e-8

    rel = inlier_points - centroid[None]
    u = rel @ tangent_u
    v = rel @ tangent_v
    u_min, u_max = np.percentile(u, [1, 99])
    v_min, v_max = np.percentile(v, [1, 99])
    corners = np.array(
        [
            centroid + u_min * tangent_u + v_min * tangent_v,
            centroid + u_max * tangent_u + v_min * tangent_v,
            centroid + u_max * tangent_u + v_max * tangent_v,
            centroid + u_min * tangent_u + v_max * tangent_v,
        ],
        dtype=np.float32,
    )

    logger.info(
        "Estimated table plane with {} inliers, normal={}, offset={:.6f}",
        len(inlier_points),
        normal.tolist(),
        offset,
    )
    return PlaneEstimate(
        normal=normal,
        offset=offset,
        centroid=centroid,
        tangent_u=tangent_u,
        tangent_v=tangent_v,
        point_count=int(len(inlier_points)),
        corners=corners,
    )


def support_pixels_from_mask(mask: np.ndarray, bottom_band: int = 6) -> np.ndarray:
    mask = mask.astype(bool)
    xs = np.where(mask.any(axis=0))[0]
    if len(xs) == 0:
        raise ValueError("Object mask is empty.")

    points = []
    max_row = -1
    bottom_rows = {}
    for x in xs:
        ys = np.where(mask[:, x])[0]
        if len(ys) == 0:
            continue
        y = int(ys.max())
        bottom_rows[x] = y
        max_row = max(max_row, y)

    for x, y in bottom_rows.items():
        if y >= max_row - bottom_band:
            points.append((x, y))

    if not points:
        raise ValueError("Failed to extract support pixels from mask.")
    return np.asarray(points, dtype=np.float32)


def rays_from_pixels(pixels_xy: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    fx = float(intrinsics[0, 0])
    fy = float(intrinsics[1, 1])
    cx = float(intrinsics[0, 2])
    cy = float(intrinsics[1, 2])

    x = -((pixels_xy[:, 0] - cx) / fx)
    y = -((pixels_xy[:, 1] - cy) / fy)
    z = np.ones_like(x)
    rays = np.stack([x, y, z], axis=1)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True) + 1e-8
    return rays


def intersect_rays_with_plane(
    rays: np.ndarray,
    plane_normal: np.ndarray,
    plane_offset: float,
) -> np.ndarray:
    denom = rays @ plane_normal
    valid = np.abs(denom) > 1e-6
    t = np.full((len(rays),), np.nan, dtype=np.float32)
    t[valid] = -plane_offset / denom[valid]
    points = rays * t[:, None]
    points[~valid] = np.nan
    points[t <= 0] = np.nan
    return points


def estimate_contact_point(
    mask: np.ndarray,
    intrinsics: np.ndarray,
    plane: PlaneEstimate,
) -> np.ndarray:
    support_pixels = support_pixels_from_mask(mask)
    rays = rays_from_pixels(support_pixels, intrinsics)
    support_points = intersect_rays_with_plane(rays, plane.normal, plane.offset)
    valid = np.isfinite(support_points).all(axis=1)
    support_points = support_points[valid]
    if len(support_points) == 0:
        raise ValueError("Failed to intersect support rays with the table plane.")

    med = np.median(support_points, axis=0)
    deviations = np.linalg.norm(support_points - med[None], axis=1)
    keep = deviations <= np.percentile(deviations, 85)
    support_points = support_points[keep]
    return support_points.mean(axis=0).astype(np.float32)


def base_table_initialization_context(object_mask, intrinsics, world_from_camera, reference):
    """Express base z=0 in this camera and intersect bottom rays; no depth fit."""
    from language_affordance_grasp.table_reference import plane_in_camera

    normal, offset = plane_in_camera(world_from_camera, reference)
    pixels = support_pixels_from_mask(object_mask, bottom_band=5)
    points = intersect_rays_with_plane(rays_from_pixels(pixels, intrinsics), normal, offset)
    valid = np.isfinite(points).all(axis=1)
    points, pixels = points[valid], pixels[valid]
    if not len(points):
        raise ValueError("Requested base plane has no forward intersection with the object bottom rays")
    median = np.median(points, axis=0)
    distance = np.linalg.norm(points - median, axis=1)
    keep = distance <= np.percentile(distance, 85)
    points, pixels = points[keep], pixels[keep]
    anchor = points.mean(axis=0).astype(np.float32)
    # Table geometry below is only a visualization of the known plane.
    tangent_seed = np.array([0., 0., 1.])
    if abs(tangent_seed @ normal) > .95:
        tangent_seed = np.array([1., 0., 0.])
    tangent_u = tangent_seed - (tangent_seed @ normal) * normal
    tangent_u /= np.linalg.norm(tangent_u)
    tangent_v = np.cross(normal, tangent_u)
    h, w = object_mask.shape
    xx, yy = np.meshgrid(np.linspace(0, w-1, 12), np.linspace(h/3, h-1, 12))
    grid = np.c_[xx.ravel(), yy.ravel()]
    table_points = intersect_rays_with_plane(rays_from_pixels(grid, intrinsics), normal, offset)
    table_points = table_points[np.isfinite(table_points).all(axis=1)]
    if not len(table_points):
        table_points = points
    rel = table_points - anchor
    # Avoid a degenerate debug rectangle without imposing object dimensions.
    minimum_span = float(anchor[2] / max(float(intrinsics[0, 0]), 1) * 20)
    u = np.quantile(rel @ tangent_u, [.05, .95])
    v = np.quantile(rel @ tangent_v, [.05, .95])
    u = [min(u[0], -minimum_span), max(u[1], minimum_span)]
    v = [min(v[0], -minimum_span), max(v[1], minimum_span)]
    corners = np.array([anchor + a*tangent_u + b*tangent_v for a,b in
                        ((u[0],v[0]),(u[1],v[0]),(u[1],v[1]),(u[0],v[1]))], dtype=np.float32)
    plane = PlaneEstimate(normal=np.asarray(normal, dtype=np.float32), offset=float(offset),
                          centroid=anchor.copy(), tangent_u=tangent_u.astype(np.float32),
                          tangent_v=tangent_v.astype(np.float32), point_count=0, corners=corners)
    bottom = BottomDepthAnchorEstimate(point_pytorch3d=anchor.copy(), point_camera=anchor.copy(),
                                      support_pixels_xy=pixels, sampled_pixels_xy=pixels.copy(),
                                      sampled_points_camera=points.astype(np.float32), mean_search_offset_px=0.)
    return plane, anchor, bottom


def infer_upright_axis_sign_from_image(
    mask: np.ndarray, rgb_image: np.ndarray
) -> float:
    mask = mask.astype(bool)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return 1.0

    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    center = pts.mean(axis=0)
    rel = pts - center[None]
    cov = rel.T @ rel / max(len(rel), 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, int(np.argmax(eigvals))]
    axis = axis / (np.linalg.norm(axis) + 1e-8)
    if axis[1] > 0:
        axis = -axis
    perp = np.array([-axis[1], axis[0]], dtype=np.float32)
    proj = rel @ axis
    extent = float(proj.max() - proj.min())
    if extent < 1e-4:
        return 1.0

    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    edge = cv2.Canny(gray, 60, 160) > 0
    silhouette = cv2.Canny((mask.astype(np.uint8)) * 255, 50, 150) > 0
    inner_edge = (
        edge
        & mask
        & (
            ~cv2.dilate(
                silhouette.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1
            ).astype(bool)
        )
    )

    scores = {}
    for name, cond in {
        "top": proj > proj.max() - 0.18 * extent,
        "bottom": proj < proj.min() + 0.18 * extent,
    }.items():
        end_pts = pts[cond]
        if len(end_pts) == 0:
            scores[name] = -1e9
            continue
        end_center = end_pts.mean(axis=0)
        half_width = np.abs((end_pts - end_center) @ perp)
        width_score = float(np.percentile(half_width, 85))

        band = np.zeros_like(mask, dtype=bool)
        band[end_pts[:, 1].astype(int), end_pts[:, 0].astype(int)] = True
        band = (
            cv2.dilate(
                band.astype(np.uint8), np.ones((9, 9), np.uint8), iterations=1
            ).astype(bool)
            & mask
        )
        inner_score = float((inner_edge & band).sum()) / max(int(band.sum()), 1)

        scores[name] = width_score + 30.0 * inner_score

    logger.info("image-based end scores: {}", scores)
    return 1.0 if scores["top"] >= scores["bottom"] else -1.0


def to_single_trimesh(mesh_like) -> trimesh.Trimesh:
    if isinstance(mesh_like, trimesh.Trimesh):
        return mesh_like.copy()
    if isinstance(mesh_like, trimesh.Scene):
        if not mesh_like.geometry:
            raise ValueError("Input scene contains no geometry.")
        return trimesh.util.concatenate(
            tuple(g.copy() for g in mesh_like.geometry.values())
        )
    raise TypeError(f"Unsupported mesh type: {type(mesh_like)}")


def cleanup_mesh(
    mesh: trimesh.Trimesh,
    fill_holes: bool = False,
    smooth_iters: int = 0,
    target_triangles: int = 2500,
) -> trimesh.Trimesh:
    mesh = mesh.copy()
    if hasattr(mesh, "unique_faces"):
        mesh.update_faces(mesh.unique_faces())
    elif hasattr(mesh, "remove_duplicate_faces"):
        mesh.remove_duplicate_faces()

    if hasattr(mesh, "nondegenerate_faces"):
        mesh.update_faces(mesh.nondegenerate_faces())
    elif hasattr(mesh, "remove_degenerate_faces"):
        mesh.remove_degenerate_faces()

    mesh.remove_unreferenced_vertices()
    if fill_holes:
        mesh.fill_holes()

    if len(mesh.faces) > target_triangles:
        mesh_o3d = o3d.geometry.TriangleMesh()
        mesh_o3d.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices))
        mesh_o3d.triangles = o3d.utility.Vector3iVector(np.asarray(mesh.faces))
        mesh_o3d = mesh_o3d.simplify_quadric_decimation(target_triangles)
        if smooth_iters > 0:
            mesh_o3d = mesh_o3d.filter_smooth_taubin(number_of_iterations=smooth_iters)
        mesh = trimesh.Trimesh(
            vertices=np.asarray(mesh_o3d.vertices),
            faces=np.asarray(mesh_o3d.triangles),
            process=False,
        )
    elif smooth_iters > 0:
        mesh_o3d = o3d.geometry.TriangleMesh()
        mesh_o3d.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices))
        mesh_o3d.triangles = o3d.utility.Vector3iVector(np.asarray(mesh.faces))
        mesh_o3d = mesh_o3d.filter_smooth_taubin(number_of_iterations=smooth_iters)
        mesh = trimesh.Trimesh(
            vertices=np.asarray(mesh_o3d.vertices),
            faces=np.asarray(mesh_o3d.triangles),
            process=False,
        )

    return mesh


def trimesh_local_to_pytorch3d(mesh: trimesh.Trimesh, device: torch.device) -> Meshes:
    vertices = np.asarray(mesh.vertices, dtype=np.float32) @ LOCAL_TO_PYTORCH3D
    faces = np.asarray(mesh.faces, dtype=np.int64)
    verts_t = torch.from_numpy(vertices).to(device=device, dtype=torch.float32)
    faces_t = torch.from_numpy(faces).to(device=device, dtype=torch.int64)
    textures = TexturesVertex(verts_features=torch.ones_like(verts_t)[None])
    return Meshes(verts=[verts_t], faces=[faces_t], textures=textures)


def estimate_mesh_axis(
    mesh_vertices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    center = mesh_vertices.mean(axis=0)
    centered = mesh_vertices - center[None]
    cov = centered.T @ centered / max(len(centered), 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, int(np.argmax(eigvals))].astype(np.float32)
    axis /= np.linalg.norm(axis) + 1e-8
    if axis[1] < 0.0:
        axis = -axis

    proj = mesh_vertices @ axis
    min_proj = float(proj.min())
    max_proj = float(proj.max())
    height = max(max_proj - min_proj, 1e-5)
    support_mask = proj <= (min_proj + 0.05 * height)
    if int(support_mask.sum()) < 20:
        support_mask = proj <= (min_proj + 0.1 * height)
    support_center = mesh_vertices[support_mask].mean(axis=0).astype(np.float32)
    return axis, support_center, height


def estimate_mesh_end_support(
    mesh_vertices: np.ndarray, axis: np.ndarray, end_sign: float
) -> tuple[np.ndarray, float]:
    axis = axis / (np.linalg.norm(axis) + 1e-8)
    proj = mesh_vertices @ axis
    min_proj = float(proj.min())
    max_proj = float(proj.max())
    height = max(max_proj - min_proj, 1e-5)
    if end_sign >= 0:
        support_mask = proj >= (max_proj - 0.08 * height)
    else:
        support_mask = proj <= (min_proj + 0.08 * height)
    if int(support_mask.sum()) < 20:
        if end_sign >= 0:
            support_mask = proj >= (max_proj - 0.12 * height)
        else:
            support_mask = proj <= (min_proj + 0.12 * height)
    support_center = mesh_vertices[support_mask].mean(axis=0).astype(np.float32)
    return support_center, height


def estimate_mesh_end_cap_center(
    mesh_vertices: np.ndarray,
    axis: np.ndarray,
    end_sign: float,
    end_ratio: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    axis = axis / (np.linalg.norm(axis) + 1e-8)
    proj = mesh_vertices @ axis
    min_proj = float(proj.min())
    max_proj = float(proj.max())
    height = max(max_proj - min_proj, 1e-5)
    if end_sign >= 0:
        end_mask = proj >= (max_proj - end_ratio * height)
    else:
        end_mask = proj <= (min_proj + end_ratio * height)
    if int(end_mask.sum()) < 20:
        if end_sign >= 0:
            end_mask = proj >= (max_proj - 0.12 * height)
        else:
            end_mask = proj <= (min_proj + 0.12 * height)
    return mesh_vertices[end_mask].mean(axis=0).astype(np.float32), end_mask


def estimate_mesh_contact_frontier(
    mesh_vertices: np.ndarray,
    plane_normal: np.ndarray,
    support_ratio: float = 0.08,
    front_percentile: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    mesh_vertices = np.asarray(mesh_vertices, dtype=np.float32)
    if (
        mesh_vertices.ndim != 2
        or mesh_vertices.shape[1] != 3
        or len(mesh_vertices) == 0
    ):
        raise ValueError("mesh_vertices must have shape [N, 3] with N > 0.")

    normal = np.asarray(plane_normal, dtype=np.float32).reshape(3)
    normal /= np.linalg.norm(normal) + 1e-8

    signed = mesh_vertices @ normal
    signed_min = float(signed.min())
    signed_max = float(signed.max())
    support_extent = max(signed_max - signed_min, 1e-5)

    support_mask = None
    for ratio in (support_ratio, 0.12, 0.18):
        candidate = signed <= (signed_min + float(ratio) * support_extent)
        if int(candidate.sum()) >= 16:
            support_mask = candidate
            break
    if support_mask is None:
        support_mask = signed <= (signed_min + 0.25 * support_extent)

    support_points = mesh_vertices[support_mask]
    support_depth = support_points[:, 2]

    frontier_local_mask = None
    for percentile in (front_percentile, 30.0, 45.0):
        depth_threshold = float(np.percentile(support_depth, percentile))
        candidate = support_depth <= depth_threshold
        if int(candidate.sum()) >= 8:
            frontier_local_mask = candidate
            break
    if frontier_local_mask is None:
        frontier_local_mask = np.ones(len(support_points), dtype=bool)

    frontier_mask = np.zeros((len(mesh_vertices),), dtype=bool)
    frontier_mask[np.where(support_mask)[0][frontier_local_mask]] = True
    frontier_center = mesh_vertices[frontier_mask].mean(axis=0).astype(np.float32)
    return frontier_center, frontier_mask


def sample_pointmap_for_alignment(
    pointmap: np.ndarray,
    plane: Optional[PlaneEstimate] = None,
    anchor_point_pytorch3d: Optional[np.ndarray] = None,
    limit: int = 120000,
    plane_band_m: float = 0.03,
    lateral_radius_m: float = 0.8,
    z_margin_m: float = 0.25,
) -> np.ndarray:
    valid = np.isfinite(pointmap).all(axis=-1) & (pointmap[..., 2] > 0.0)
    points = pointmap[valid].astype(np.float32)
    if len(points) == 0:
        return points

    if plane is not None:
        signed = points @ plane.normal + plane.offset
        plane_keep = np.abs(signed) <= float(plane_band_m)
        if anchor_point_pytorch3d is not None:
            anchor = np.asarray(anchor_point_pytorch3d, dtype=np.float32).reshape(3)
            tangent_u = plane.tangent_u / (np.linalg.norm(plane.tangent_u) + 1e-8)
            tangent_v = plane.tangent_v / (np.linalg.norm(plane.tangent_v) + 1e-8)
            rel = points - anchor[None]
            du = np.abs(rel @ tangent_u)
            dv = np.abs(rel @ tangent_v)
            dz = np.abs(points[:, 2] - anchor[2])
            local_keep = (
                (du <= float(lateral_radius_m))
                & (dv <= float(lateral_radius_m))
                & (dz <= float(z_margin_m))
            )
            keep = plane_keep & local_keep
        else:
            keep = plane_keep

        kept_points = points[keep]
        if len(kept_points) >= 256:
            points = kept_points

    if len(points) <= limit:
        return points
    idx = np.linspace(0, len(points) - 1, limit, dtype=np.int64)
    return points[idx]


def export_alignment_visualization_ply(
    output_path: str,
    depth_points_camera: np.ndarray,
    table_mesh_camera: trimesh.Trimesh,
    fitted_mesh_camera: trimesh.Trimesh,
    table_point_count: int = 40000,
    fitted_point_count: int = 40000,
) -> str:
    point_sets = []
    color_sets = []

    if depth_points_camera is not None and len(depth_points_camera) > 0:
        depth_colors = np.tile(
            np.array([[80, 160, 255]], dtype=np.uint8), (len(depth_points_camera), 1)
        )
        point_sets.append(depth_points_camera.astype(np.float32))
        color_sets.append(depth_colors)

    if table_mesh_camera is not None and len(table_mesh_camera.faces) > 0:
        table_points, _ = trimesh.sample.sample_surface(
            table_mesh_camera, table_point_count
        )
        table_colors = np.tile(
            np.array([[170, 170, 170]], dtype=np.uint8), (len(table_points), 1)
        )
        point_sets.append(table_points.astype(np.float32))
        color_sets.append(table_colors)

    if fitted_mesh_camera is not None and len(fitted_mesh_camera.faces) > 0:
        fitted_points, _ = trimesh.sample.sample_surface(
            fitted_mesh_camera, fitted_point_count
        )
        fitted_colors = np.tile(
            np.array([[255, 120, 80]], dtype=np.uint8), (len(fitted_points), 1)
        )
        point_sets.append(fitted_points.astype(np.float32))
        color_sets.append(fitted_colors)

    if not point_sets:
        raise ValueError("No geometry available for alignment visualization export.")

    merged_points = np.concatenate(point_sets, axis=0)
    merged_colors = np.concatenate(color_sets, axis=0)
    merged = trimesh.points.PointCloud(merged_points, colors=merged_colors)
    merged.export(output_path)
    return output_path


def score_projected_axis_direction(
    verts_world_p3d: np.ndarray,
    intrinsics: np.ndarray,
    image_shape: tuple[int, int],
    target_mask: np.ndarray,
    return_mask: bool = False,
) -> float | tuple[float, np.ndarray]:
    verts_camera = np.asarray(verts_world_p3d, dtype=np.float32) @ PYTORCH3D_TO_CAMERA
    valid = np.isfinite(verts_camera).all(axis=1) & (verts_camera[:, 2] > 1e-6)
    verts_camera = verts_camera[valid]
    if len(verts_camera) == 0:
        return (-1e9, np.zeros(image_shape, dtype=bool)) if return_mask else -1e9

    uv = project_camera_points_to_pixels(verts_camera, intrinsics)
    valid_uv = np.isfinite(uv).all(axis=1)
    uv = uv[valid_uv]
    if len(uv) == 0:
        return (-1e9, np.zeros(image_shape, dtype=bool)) if return_mask else -1e9

    h, w = image_shape
    pred_mask = np.zeros((h, w), dtype=np.uint8)
    uv_int = np.round(uv).astype(np.int32)
    inside = (
        (uv_int[:, 0] >= 0)
        & (uv_int[:, 0] < w)
        & (uv_int[:, 1] >= 0)
        & (uv_int[:, 1] < h)
    )
    uv_int = uv_int[inside]
    if len(uv_int) == 0:
        return (-1e9, np.zeros((h, w), dtype=bool)) if return_mask else -1e9

    pred_mask[uv_int[:, 1], uv_int[:, 0]] = 255
    pred_mask = cv2.dilate(pred_mask, np.ones((5, 5), np.uint8), iterations=1)
    pred_mask = (
        cv2.morphologyEx(
            pred_mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=1
        )
        > 0
    )
    gt_mask = target_mask > 0.5
    intersection = float((pred_mask & gt_mask).sum())
    union = float((pred_mask | gt_mask).sum())
    if union <= 0:
        return (-1e9, pred_mask) if return_mask else -1e9
    score = intersection / union
    return (score, pred_mask) if return_mask else score


def make_table_mesh_camera(plane: PlaneEstimate) -> trimesh.Trimesh:
    # The fitted plane is estimated directly from the depth backprojection,
    # which is already in camera coordinates.
    corners_camera = plane.corners
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    mesh = trimesh.Trimesh(vertices=corners_camera, faces=faces, process=False)
    mesh.visual.face_colors = np.tile(
        np.array([[180, 180, 180, 180]], dtype=np.uint8), (len(faces), 1)
    )
    return mesh


def make_camera_marker(scale: float = 0.03) -> trimesh.Trimesh:
    cone = trimesh.creation.cone(radius=0.35 * scale, height=scale, sections=24)
    cone.apply_translation([0.0, 0.0, scale * 0.5])
    cone.visual.face_colors = [255, 120, 0, 255]
    axes = []
    for vec, color in [
        (np.array([scale, 0.0, 0.0]), [255, 0, 0, 255]),
        (np.array([0.0, scale, 0.0]), [0, 255, 0, 255]),
        (np.array([0.0, 0.0, scale]), [0, 120, 255, 255]),
    ]:
        cyl = trimesh.creation.cylinder(
            radius=0.04 * scale,
            segment=np.stack([np.zeros(3), vec], axis=0),
            sections=12,
        )
        cyl.visual.face_colors = color
        axes.append(cyl)
    return trimesh.util.concatenate([cone, *axes])


def export_scene_bundle(
    object_mesh_camera: trimesh.Trimesh,
    table_mesh_camera: trimesh.Trimesh,
    output_dir: str,
) -> str:
    scene = trimesh.Scene()
    obj = object_mesh_camera.copy()
    obj.visual.face_colors = [80, 180, 255, 220]
    table = table_mesh_camera.copy()
    cam = make_camera_marker()
    scene.add_geometry(table, node_name="table")
    scene.add_geometry(obj, node_name="object")
    scene.add_geometry(cam, node_name="camera")
    path = os.path.join(output_dir, "scene_camera.glb")
    scene.export(path)
    return path


def _rotation_matrix_from_axis_angle(
    axis: np.ndarray, angle: torch.Tensor, device: torch.device
) -> torch.Tensor:
    axis_t = torch.as_tensor(axis, device=device, dtype=torch.float32)
    axis_t = axis_t / (torch.linalg.norm(axis_t) + 1e-8)
    return axis_angle_to_matrix((axis_t * angle).unsqueeze(0))[0]


def rotation_from_a_to_b(vec_a: np.ndarray, vec_b: np.ndarray) -> np.ndarray:
    a = vec_a / (np.linalg.norm(vec_a) + 1e-8)
    b = vec_b / (np.linalg.norm(vec_b) + 1e-8)
    c = np.clip(float(np.dot(a, b)), -1.0, 1.0)
    if c > 1.0 - 1e-6:
        return np.eye(3, dtype=np.float32)
    if c < -1.0 + 1e-6:
        axis = np.cross(a, np.array([1.0, 0.0, 0.0], dtype=np.float32))
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, np.array([0.0, 0.0, 1.0], dtype=np.float32))
        axis = axis / (np.linalg.norm(axis) + 1e-8)
        angle = math.pi
    else:
        axis = np.cross(a, b)
        axis = axis / (np.linalg.norm(axis) + 1e-8)
        angle = math.acos(c)

    K = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float32,
    )
    return (
        np.eye(3, dtype=np.float32)
        + math.sin(angle) * K
        + (1.0 - math.cos(angle)) * (K @ K)
    )


def camera_depth_side_directions_on_plane(
    plane_normal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    normal = np.asarray(plane_normal, dtype=np.float32).reshape(3)
    normal = normal / (np.linalg.norm(normal) + 1e-8)
    camera_depth_axis = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    depth_dir = camera_depth_axis - float(np.dot(camera_depth_axis, normal)) * normal
    if np.linalg.norm(depth_dir) < 1e-6:
        depth_dir = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    depth_dir = depth_dir / (np.linalg.norm(depth_dir) + 1e-8)
    side_dir = np.cross(normal, depth_dir)
    side_dir = side_dir / (np.linalg.norm(side_dir) + 1e-8)
    return depth_dir.astype(np.float32), side_dir.astype(np.float32)


def make_silhouette_renderer(
    image_shape: tuple[int, int],
    intrinsics: np.ndarray,
    device: torch.device,
    min_size: int = 384,
) -> tuple[MeshRenderer, tuple[int, int], np.ndarray]:
    height, width = image_shape
    scale = 1.0
    if min(height, width) > min_size:
        scale = float(min_size) / float(min(height, width))

    render_h = int(round(height * scale))
    render_w = int(round(width * scale))
    K = intrinsics.copy().astype(np.float32)
    K[:2, :] *= scale
    K[2, 2] = 1.0

    cameras = PerspectiveCameras(
        focal_length=torch.tensor([[K[0, 0], K[1, 1]]], device=device),
        principal_point=torch.tensor([[K[0, 2], K[1, 2]]], device=device),
        image_size=torch.tensor([[render_h, render_w]], device=device),
        in_ndc=False,
        device=device,
    )
    raster_settings = RasterizationSettings(
        image_size=(render_h, render_w),
        blur_radius=1e-6,
        faces_per_pixel=8,
        max_faces_per_bin=20000,
    )
    blend_params = BlendParams(
        sigma=1e-4,
        gamma=1e-4,
        background_color=(0.0, 0.0, 0.0),
    )
    renderer = MeshRenderer(
        rasterizer=MeshRasterizer(cameras=cameras, raster_settings=raster_settings),
        shader=SoftSilhouetteShader(blend_params=blend_params),
    )
    return renderer, (render_h, render_w), K


def build_optimization_mesh(
    local_mesh: Meshes, transformed_vertices: torch.Tensor
) -> Meshes:
    return Meshes(
        verts=[transformed_vertices],
        faces=[local_mesh.faces_packed()],
        textures=local_mesh.textures,
    )


def compute_iou_from_alpha(
    alpha: torch.Tensor, target_mask: torch.Tensor
) -> torch.Tensor:
    pred = (alpha > 0.5).float()
    gt = (target_mask > 0.5).float()
    intersection = (pred * gt).sum()
    union = ((pred + gt) > 0).float().sum()
    return intersection / (union + 1e-6)


def create_overlay(rgb: np.ndarray, alpha: np.ndarray, mask: np.ndarray) -> np.ndarray:
    overlay = rgb.astype(np.float32).copy()
    pred = alpha > 0.5
    gt = mask > 0.5

    overlay[pred] = 0.6 * overlay[pred] + 0.4 * np.array(
        [255.0, 0.0, 0.0], dtype=np.float32
    )
    overlay[gt] = 0.6 * overlay[gt] + 0.4 * np.array(
        [0.0, 255.0, 0.0], dtype=np.float32
    )
    border = cv2.Canny((pred.astype(np.uint8) * 255), 50, 150) > 0
    overlay[border] = np.array([255.0, 255.0, 0.0], dtype=np.float32)
    return np.clip(overlay, 0, 255).astype(np.uint8)


def project_camera_points_to_pixels(
    points_camera: np.ndarray, intrinsics: np.ndarray
) -> np.ndarray:
    points_camera = np.asarray(points_camera, dtype=np.float32)
    z = np.clip(points_camera[:, 2], 1e-8, None)
    fx = float(intrinsics[0, 0])
    fy = float(intrinsics[1, 1])
    cx = float(intrinsics[0, 2])
    cy = float(intrinsics[1, 2])
    u = (-points_camera[:, 0] / z) * fx + cx
    v = (-points_camera[:, 1] / z) * fy + cy
    return np.stack([u, v], axis=1)


def _to_cv2_point(
    point_like: np.ndarray,
    image_shape: Optional[tuple[int, ...]] = None,
    margin_factor: float = 10.0,
) -> Optional[tuple[int, int]]:
    point = np.asarray(point_like, dtype=np.float32).reshape(-1)
    if point.shape[0] < 2 or not np.isfinite(point[:2]).all():
        return None

    x = float(point[0])
    y = float(point[1])

    # OpenCV drawing APIs expect coordinates that fit into a C int. Extremely
    # large but finite projections can still fail argument parsing.
    int32_limit = float(2**31 - 1)
    if abs(x) > int32_limit or abs(y) > int32_limit:
        return None

    if image_shape is not None and len(image_shape) >= 2:
        h = float(image_shape[0])
        w = float(image_shape[1])
        max_x = max(w * margin_factor, 1.0)
        max_y = max(h * margin_factor, 1.0)
        if abs(x) > max_x or abs(y) > max_y:
            return None

    return (int(round(x)), int(round(y)))


def draw_axis_visualization(
    rgb_image: np.ndarray,
    intrinsics: np.ndarray,
    center_camera: np.ndarray,
    axis_camera: np.ndarray,
    support_camera: Optional[np.ndarray] = None,
    support_pixels_xy: Optional[np.ndarray] = None,
    sampled_pixels_xy: Optional[np.ndarray] = None,
    sampled_points_camera: Optional[np.ndarray] = None,
    axis_length: float = 0.12,
) -> np.ndarray:
    vis = rgb_image.copy()
    image_shape = vis.shape
    center_camera = np.asarray(center_camera, dtype=np.float32).reshape(1, 3)
    axis_camera = np.asarray(axis_camera, dtype=np.float32).reshape(-1)
    if axis_camera.shape[0] != 3:
        raise ValueError(
            f"axis_camera must have 3 values, got shape {axis_camera.shape}"
        )
    axis_camera = axis_camera / (np.linalg.norm(axis_camera) + 1e-8)
    end_camera = center_camera[0] + axis_camera * float(axis_length)

    axis_pixels = project_camera_points_to_pixels(
        np.stack([center_camera[0], end_camera], axis=0),
        intrinsics,
    )
    p0 = (
        _to_cv2_point(axis_pixels[0], image_shape=image_shape)
        if len(axis_pixels) > 0
        else None
    )
    p1 = (
        _to_cv2_point(axis_pixels[1], image_shape=image_shape)
        if len(axis_pixels) > 1
        else None
    )
    if p0 is not None and p1 is not None:
        try:
            cv2.arrowedLine(vis, p0, p1, (255, 80, 0), 3, cv2.LINE_AA, 0, 0.18)
        except Exception:
            logger.warning(
                "Failed to draw arrowed axis line with p0={} p1={}, falling back to plain line.",
                p0,
                p1,
            )
            cv2.line(vis, p0, p1, (255, 80, 0), 3, cv2.LINE_AA)
        try:
            cv2.circle(vis, p0, 6, (255, 255, 0), -1)
        except Exception:
            logger.warning("Failed to draw axis origin marker with p0={}.", p0)
    else:
        logger.warning(
            "Skipping axis line visualization because projected points are invalid or out of range: p0={} p1={}",
            p0,
            p1,
        )

    if support_camera is not None:
        support_uv = project_camera_points_to_pixels(
            np.asarray(support_camera, dtype=np.float32).reshape(1, 3),
            intrinsics,
        )[0]
        support_pt = _to_cv2_point(support_uv, image_shape=image_shape)
        if support_pt is not None:
            try:
                cv2.circle(vis, support_pt, 6, (0, 255, 255), -1)
            except Exception:
                logger.warning(
                    "Failed to draw support point marker with point={}.", support_pt
                )

    if support_pixels_xy is not None and len(support_pixels_xy) > 0:
        pts = np.round(np.asarray(support_pixels_xy, dtype=np.float32)).astype(int)
        for u, v in pts[:: max(len(pts) // 80, 1)]:
            cv2.circle(vis, (int(u), int(v)), 2, (0, 255, 0), -1)

    if sampled_pixels_xy is not None and len(sampled_pixels_xy) > 0:
        pts = np.round(np.asarray(sampled_pixels_xy, dtype=np.float32)).astype(int)
        for u, v in pts[:: max(len(pts) // 80, 1)]:
            cv2.circle(vis, (int(u), int(v)), 2, (0, 140, 255), -1)

    if sampled_points_camera is not None and len(sampled_points_camera) > 0:
        sampled_uv = project_camera_points_to_pixels(
            np.asarray(sampled_points_camera, dtype=np.float32),
            intrinsics,
        )
        sampled_uv = np.round(sampled_uv).astype(int)
        for u, v in sampled_uv[:: max(len(sampled_uv) // 80, 1)]:
            cv2.circle(vis, (int(u), int(v)), 2, (255, 0, 255), -1)

    return vis


def estimate_bottom_table_depth_anchor(
    pointmap: np.ndarray,
    object_mask: np.ndarray,
    intrinsics: np.ndarray,
    plane: PlaneEstimate,
    max_search_down_px: int = 12,
    support_bottom_band: int = 5,
    local_window_radius_px: int = 1,
    max_depth_deviation_m: float = 0.02,
) -> BottomDepthAnchorEstimate:
    mask = object_mask.astype(bool)
    support_pixels = support_pixels_from_mask(mask, bottom_band=support_bottom_band)
    if len(support_pixels) == 0:
        raise ValueError(
            "Failed to extract bottom support pixels for depth anchor estimation."
        )

    h, w = mask.shape
    valid_candidates = []
    sampled_pixels = []
    sampled_points = []
    search_offsets = []

    for x_f, y_f in support_pixels:
        x = int(round(float(x_f)))
        y = int(round(float(y_f)))
        found = None
        for dy in range(1, max_search_down_px + 1):
            yy = y + dy
            if yy >= h:
                break
            x0 = max(0, x - local_window_radius_px)
            x1 = min(w, x + local_window_radius_px + 1)
            y0 = max(0, yy - local_window_radius_px)
            y1 = min(h, yy + local_window_radius_px + 1)

            window_points = pointmap[y0:y1, x0:x1].reshape(-1, 3)
            valid = np.isfinite(window_points).all(axis=1) & (window_points[:, 2] > 0.0)
            if not np.any(valid):
                continue

            window_points = window_points[valid]
            signed = window_points @ plane.normal + plane.offset
            on_plane = np.abs(signed) <= max_depth_deviation_m
            if not np.any(on_plane):
                continue

            plane_points = window_points[on_plane]
            median_z = np.median(plane_points[:, 2])
            keep = np.abs(plane_points[:, 2] - median_z) <= max_depth_deviation_m
            plane_points = plane_points[keep]
            if len(plane_points) == 0:
                continue

            found = plane_points.mean(axis=0).astype(np.float32)
            sampled_pixels.append(np.array([x, yy], dtype=np.float32))
            sampled_points.append(found)
            search_offsets.append(float(dy))
            break

        if found is not None:
            valid_candidates.append(found)

    if len(valid_candidates) < 4:
        raise ValueError(
            f"Failed to find enough reliable table-depth anchors under the object bottom: {len(valid_candidates)}"
        )

    candidates = np.asarray(valid_candidates, dtype=np.float32)
    med = np.median(candidates, axis=0)
    deviations = np.linalg.norm(candidates - med[None], axis=1)
    keep = deviations <= np.percentile(deviations, 75)
    candidates = candidates[keep]
    sampled_points_arr = np.asarray(sampled_points, dtype=np.float32)
    sampled_pixels_arr = np.asarray(sampled_pixels, dtype=np.float32)
    search_offsets_arr = np.asarray(search_offsets, dtype=np.float32)
    if sampled_points_arr.shape[0] == keep.shape[0]:
        sampled_points_arr = sampled_points_arr[keep]
        sampled_pixels_arr = sampled_pixels_arr[keep]
        search_offsets_arr = search_offsets_arr[keep]

    point_pytorch3d = candidates.mean(axis=0).astype(np.float32)
    point_camera = point_pytorch3d.copy()
    return BottomDepthAnchorEstimate(
        point_pytorch3d=point_pytorch3d,
        point_camera=point_camera,
        support_pixels_xy=np.asarray(support_pixels, dtype=np.float32),
        sampled_pixels_xy=sampled_pixels_arr,
        sampled_points_camera=sampled_points_arr,
        mean_search_offset_px=(
            float(np.mean(search_offsets_arr))
            if len(search_offsets_arr) > 0
            else float("nan")
        ),
    )


def recover_glass_pose(
    rgb_image: np.ndarray,
    depth_image: np.ndarray,
    object_mask: np.ndarray,
    intrinsics: np.ndarray,
    sam3d_output: dict,
    output_dir: str,
    table_mask: Optional[np.ndarray] = None,
    device: str = "cuda",
    fill_holes: bool = False,
    smooth_iters: int = 0,
    render_min_size: int = 640,
    optimize_steps: int = 120,
    lr_scale: float = 5e-4,
    lr_yaw: float = 2e-3,
    lr_tilt: float = 5e-4,
    lr_shift: float = 1e-3,
    lr_lift: float = 5e-4,
    early_stop_patience: Optional[int] = None,
    early_stop_min_delta: float = 0.0,
    log_every_n_steps: int = 20,
) -> GlassPoseResult:
    os.makedirs(output_dir, exist_ok=True)
    device_t = torch.device(device)

    pointmap = backproject_depth_to_pointmap(depth_image, intrinsics)
    plane = estimate_table_plane(pointmap, object_mask, table_mask=table_mask)
    contact_point = estimate_contact_point(object_mask, intrinsics, plane)
    image_end_sign = infer_upright_axis_sign_from_image(object_mask, rgb_image)

    def _optimize_on_device(active_device: torch.device):
        mesh_local_inner = to_single_trimesh(sam3d_output["glb"])
        mesh_local_inner = cleanup_mesh(
            mesh_local_inner,
            fill_holes=fill_holes,
            smooth_iters=smooth_iters,
        )
        mesh_p3d_local_inner = trimesh_local_to_pytorch3d(
            mesh_local_inner, active_device
        )
        local_vertices_inner = (
            mesh_p3d_local_inner.verts_packed().detach().cpu().numpy()
        )
        axis_local_inner, _, mesh_height_inner = estimate_mesh_axis(
            local_vertices_inner
        )

        bbox_rows, _ = np.where(object_mask)
        bbox_height_px = float(bbox_rows.max() - bbox_rows.min() + 1)
        support_depth = float(contact_point[2])
        initial_height_m = max(
            (bbox_height_px * support_depth) / float(intrinsics[1, 1]), 1e-3
        )
        initial_scale_inner = float(
            np.clip(initial_height_m / mesh_height_inner, 0.02, 5.0)
        )
        plane_normal_t_inner = torch.tensor(
            plane.normal, device=active_device, dtype=torch.float32
        )
        tangent_u_t_inner = torch.tensor(
            plane.tangent_u, device=active_device, dtype=torch.float32
        )
        tangent_v_t_inner = torch.tensor(
            plane.tangent_v, device=active_device, dtype=torch.float32
        )
        contact_point_t_inner = torch.tensor(
            contact_point, device=active_device, dtype=torch.float32
        )

        renderer_inner, render_shape_inner, _ = make_silhouette_renderer(
            rgb_image.shape[:2],
            intrinsics,
            active_device,
            min_size=render_min_size,
        )
        render_h_inner, render_w_inner = render_shape_inner
        target_mask_np_inner = cv2.resize(
            object_mask.astype(np.uint8),
            (render_w_inner, render_h_inner),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.float32)
        target_mask_t_inner = torch.from_numpy(target_mask_np_inner).to(
            device=active_device
        )
        init_render_device = active_device
        init_renderer, init_render_shape, _ = make_silhouette_renderer(
            rgb_image.shape[:2],
            intrinsics,
            init_render_device,
            min_size=render_min_size,
        )
        init_render_h, init_render_w = init_render_shape
        init_target_mask_np = cv2.resize(
            object_mask.astype(np.uint8),
            (init_render_w, init_render_h),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.float32)
        init_target_mask_t = torch.from_numpy(init_target_mask_np).to(
            device=init_render_device
        )

        log_scale = torch.nn.Parameter(
            torch.tensor(
                math.log(initial_scale_inner), device=active_device, dtype=torch.float32
            )
        )
        yaw = torch.nn.Parameter(
            torch.tensor(0.0, device=active_device, dtype=torch.float32)
        )
        tilt_u = torch.nn.Parameter(
            torch.tensor(0.0, device=active_device, dtype=torch.float32)
        )
        tilt_v = torch.nn.Parameter(
            torch.tensor(0.0, device=active_device, dtype=torch.float32)
        )
        shift_u = torch.nn.Parameter(
            torch.tensor(0.0, device=active_device, dtype=torch.float32)
        )
        shift_v = torch.nn.Parameter(
            torch.tensor(0.0, device=active_device, dtype=torch.float32)
        )
        lift_n = torch.nn.Parameter(
            torch.tensor(0.0, device=active_device, dtype=torch.float32)
        )

        optimizer = torch.optim.Adam(
            [
                {"params": [log_scale], "lr": float(lr_scale)},
                {"params": [yaw], "lr": float(lr_yaw)},
                {"params": [tilt_u, tilt_v], "lr": float(lr_tilt)},
                {"params": [shift_u, shift_v], "lr": float(lr_shift)},
                {"params": [lift_n], "lr": float(lr_lift)},
            ]
        )

        best_state_inner = None
        best_loss_inner = float("inf")
        best_step_inner = -1
        stagnant_steps = 0
        verts_local_inner = mesh_p3d_local_inner.verts_packed()
        candidate_axis_local = axis_local_inner * float(image_end_sign)
        base_rotation_inner = rotation_from_a_to_b(candidate_axis_local, plane.normal)
        base_rotation_t_inner = torch.tensor(
            base_rotation_inner, device=active_device, dtype=torch.float32
        )
        support_center_local_inner, _ = estimate_mesh_contact_frontier(
            (local_vertices_inner * initial_scale_inner) @ base_rotation_inner.T,
            plane.normal,
        )
        support_center_local_inner = (
            support_center_local_inner
            @ base_rotation_inner
            / max(initial_scale_inner, 1e-8)
        ).astype(np.float32)
        support_center_local_t_inner = torch.tensor(
            support_center_local_inner, device=active_device, dtype=torch.float32
        )
        axis_local_t_inner = torch.tensor(
            candidate_axis_local, device=active_device, dtype=torch.float32
        )

        for step in range(optimize_steps):
            optimizer.zero_grad()

            scale = torch.exp(log_scale)
            rot_yaw = _rotation_matrix_from_axis_angle(plane.normal, yaw, active_device)
            rot_tilt_u = _rotation_matrix_from_axis_angle(
                plane.tangent_u, tilt_u, active_device
            )
            rot_tilt_v = _rotation_matrix_from_axis_angle(
                plane.tangent_v, tilt_v, active_device
            )
            rotation = rot_tilt_v @ rot_tilt_u @ rot_yaw @ base_rotation_t_inner

            verts_rs = (verts_local_inner * scale) @ rotation.transpose(0, 1)
            support_center_rs = (
                support_center_local_t_inner * scale
            ) @ rotation.transpose(0, 1)

            support_center_proj = (
                support_center_rs
                - (torch.dot(plane_normal_t_inner, support_center_rs) + plane.offset)
                * plane_normal_t_inner
            )
            tangent_target = (
                contact_point_t_inner
                + shift_u * tangent_u_t_inner
                + shift_v * tangent_v_t_inner
            )
            tangent_delta = tangent_target - support_center_proj

            signed_no_translation = verts_rs @ plane_normal_t_inner + plane.offset
            min_signed = torch.min(signed_no_translation)
            translation = tangent_delta + (-min_signed + lift_n) * plane_normal_t_inner

            verts_world = verts_rs + translation
            rendered = renderer_inner(
                build_optimization_mesh(mesh_p3d_local_inner, verts_world)
            )
            alpha = rendered[..., 3][0]

            loss_mask = F.mse_loss(alpha, target_mask_t_inner)
            intersection = torch.sum(alpha * target_mask_t_inner)
            union = torch.sum(alpha) + torch.sum(target_mask_t_inner) - intersection
            loss_iou = 1.0 - (intersection + 1.0) / (union + 1.0)

            signed = verts_world @ plane_normal_t_inner + plane.offset
            loss_penetration = torch.relu(-signed).mean()
            loss_contact = torch.square(torch.quantile(signed, 0.01))
            axis_world_t = axis_local_t_inner @ rotation.transpose(0, 1)
            axis_world_t = axis_world_t / (torch.linalg.norm(axis_world_t) + 1e-8)
            loss_axis = torch.square(
                1.0 - torch.dot(axis_world_t, plane_normal_t_inner)
            )
            loss_tilt = 2.0 * (tilt_u.square() + tilt_v.square())
            loss_shift = 0.02 * (shift_u.square() + shift_v.square())
            loss_lift = 2.0 * lift_n.square()
            loss_scale_reg = 0.02 * torch.square(
                log_scale - math.log(initial_scale_inner)
            )

            loss = (
                120.0 * loss_mask
                + 20.0 * loss_iou
                + 50.0 * loss_penetration
                + 10.0 * loss_contact
                + 8.0 * loss_axis
                + loss_tilt
                + loss_shift
                + loss_lift
                + loss_scale_reg
            )
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                lift_n.clamp_(min=-0.01, max=0.10)
                log_scale.clamp_(min=math.log(0.01), max=math.log(20.0))
                yaw.clamp_(min=-math.pi, max=math.pi)
                tilt_u.clamp_(min=-0.6, max=0.6)
                tilt_v.clamp_(min=-0.6, max=0.6)

            loss_value = float(loss.item())
            if loss_value < best_loss_inner - float(early_stop_min_delta):
                best_loss_inner = loss_value
                best_step_inner = step
                stagnant_steps = 0
                best_state_inner = {
                    "mesh_local": mesh_local_inner,
                    "scale": float(scale.detach().cpu().item()),
                    "rotation": rotation.detach().cpu().numpy(),
                    "translation": translation.detach().cpu().numpy(),
                    "verts_world": verts_world.detach().cpu().numpy(),
                    "alpha": alpha.detach().cpu().numpy(),
                    "loss_mask": float(loss_mask.detach().cpu().item()),
                    "loss_iou": float(loss_iou.detach().cpu().item()),
                    "min_plane_distance": float(signed.detach().cpu().min().item()),
                    "axis_local": axis_local_inner,
                    "target_mask_np": target_mask_np_inner,
                    "render_shape": (render_h_inner, render_w_inner),
                }
            else:
                stagnant_steps += 1

            if step % max(log_every_n_steps, 1) == 0 or step == optimize_steps - 1:
                logger.info(
                    "glass pose optimization device={} step={} loss={:.6f} mask_mse={:.6f} iou={:.4f}",
                    active_device,
                    step,
                    loss_value,
                    float(loss_mask.detach().cpu().item()),
                    float((1.0 - loss_iou).detach().cpu().item()),
                )

            if (
                early_stop_patience is not None
                and early_stop_patience > 0
                and stagnant_steps >= early_stop_patience
            ):
                logger.info(
                    "glass pose optimization early stop on device={} at step={} best_step={} best_loss={:.6f}",
                    active_device,
                    step,
                    best_step_inner,
                    best_loss_inner,
                )
                break

        return best_state_inner

    try:
        best_state = _optimize_on_device(device_t)
    except RuntimeError as e:
        if "out of memory" not in str(e).lower():
            raise
        logger.warning("CUDA OOM during silhouette optimization, retrying on CPU.")
        if device_t.type == "cuda":
            torch.cuda.empty_cache()
        device_t = torch.device("cpu")
        best_state = _optimize_on_device(device_t)

    if best_state is None:
        raise RuntimeError("Glass pose optimization failed to produce a valid state.")

    mesh_local = best_state["mesh_local"]
    rotation_np = best_state["rotation"].astype(np.float32)
    translation_np = best_state["translation"].astype(np.float32)
    scale_value = float(best_state["scale"])

    mesh_world_p3d = mesh_local.copy()
    world_vertices_p3d = best_state["verts_world"]
    mesh_world_p3d.vertices = world_vertices_p3d
    mesh_world_camera = mesh_world_p3d.copy()
    mesh_world_camera.vertices = world_vertices_p3d @ PYTORCH3D_TO_CAMERA
    table_mesh_camera = make_table_mesh_camera(plane)

    optimized_mesh_ply = os.path.join(output_dir, "optimized_mesh_pytorch3d.ply")
    optimized_mesh_camera_ply = os.path.join(output_dir, "optimized_mesh_camera.ply")
    optimized_mesh_glb = os.path.join(output_dir, "optimized_mesh_camera.glb")
    table_mesh_camera_ply = os.path.join(output_dir, "table_camera.ply")
    table_mesh_glb = os.path.join(output_dir, "table_camera.glb")
    mesh_world_p3d.export(optimized_mesh_ply)
    mesh_world_camera.export(optimized_mesh_camera_ply)
    mesh_world_camera.export(optimized_mesh_glb)
    table_mesh_camera.export(table_mesh_camera_ply)
    table_mesh_camera.export(table_mesh_glb)
    scene_glb = export_scene_bundle(mesh_world_camera, table_mesh_camera, output_dir)

    render_h, render_w = best_state["render_shape"]
    target_mask_np = best_state["target_mask_np"]
    rgb_resized = cv2.resize(
        rgb_image, (render_w, render_h), interpolation=cv2.INTER_AREA
    )
    overlay = create_overlay(rgb_resized, best_state["alpha"], target_mask_np)
    overlay_path = os.path.join(output_dir, "overlay.png")
    Image.fromarray(overlay).save(overlay_path)

    rotation_t = torch.from_numpy(rotation_np).unsqueeze(0)
    quat_wxyz = matrix_to_quaternion(rotation_t)[0].detach().cpu().numpy().tolist()
    axis_world = best_state["axis_local"] @ rotation_np.T
    axis_world = axis_world / (np.linalg.norm(axis_world) + 1e-8)

    row_major_linear = LOCAL_TO_PYTORCH3D @ (scale_value * rotation_np.T)
    camera_transform = np.eye(4, dtype=np.float32)
    camera_transform[:3, :3] = row_major_linear
    camera_transform[3, :3] = translation_np

    camera_convention_transform = np.eye(4, dtype=np.float32)
    camera_convention_transform[:3, :3] = row_major_linear @ PYTORCH3D_TO_CAMERA
    camera_convention_transform[3, :3] = translation_np @ PYTORCH3D_TO_CAMERA

    result = GlassPoseResult(
        plane_normal_pytorch3d=plane.normal.tolist(),
        plane_offset_pytorch3d=float(plane.offset),
        plane_centroid_pytorch3d=plane.centroid.tolist(),
        contact_point_pytorch3d=contact_point.tolist(),
        contact_point_camera=contact_point.tolist(),
        uniform_scale=scale_value,
        rotation_quaternion_wxyz=quat_wxyz,
        translation_pytorch3d=translation_np.tolist(),
        translation_camera=translation_np.tolist(),
        silhouette_iou=float(1.0 - best_state["loss_iou"]),
        mask_mse=float(best_state["loss_mask"]),
        axis_alignment_cosine=float(np.dot(axis_world, plane.normal)),
        min_plane_distance=float(best_state["min_plane_distance"]),
        camera_transform_row_major=camera_transform.tolist(),
        camera_convention_transform_row_major=camera_convention_transform.tolist(),
        optimized_mesh_ply=optimized_mesh_ply,
        optimized_mesh_camera_ply=optimized_mesh_camera_ply,
        optimized_mesh_glb=optimized_mesh_glb,
        table_mesh_camera_ply=table_mesh_camera_ply,
        table_mesh_glb=table_mesh_glb,
        scene_glb=scene_glb,
        overlay_path=overlay_path,
        axis_visualization_path=None,
        optimized_axis_visualization_path=None,
        overlay_sequence_dir=None,
        bottom_depth_debug_path=None,
        bottom_depth_anchor_camera=None,
        bottom_depth_search_offset_px=None,
    )

    with open(os.path.join(output_dir, "pose_result.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(result), f, ensure_ascii=False, indent=2)

    return result


def recover_glass_pose_depth_anchor(
    rgb_image: np.ndarray,
    depth_image: np.ndarray,
    object_mask: np.ndarray,
    intrinsics: np.ndarray,
    sam3d_output: dict,
    output_dir: str,
    table_mask: Optional[np.ndarray] = None,
    device: str = "cuda",
    fill_holes: bool = False,
    smooth_iters: int = 0,
    render_min_size: int = 640,
    optimize_steps: int = 120,
    lr_scale: float = 2e-3,
    lr_yaw: float = 2e-3,
    lr_tilt: float = 5e-4,
    lr_shift: float = 1e-3,
    lr_lift: float = 5e-4,
    scale_search_steps: int = 0,
    scale_search_min_ratio: float = 0.60,
    scale_search_max_ratio: float = 1.05,
    scale_only_steps: int = 0,
    max_tangent_shift: float = 0.05,
    shift_reg_weight: float = 0.03,
    shift_reg_reference: float = 1.0,
    early_stop_patience: Optional[int] = None,
    early_stop_min_delta: float = 0.0,
    log_every_n_steps: int = 10,
    max_search_down_px: int = 10,
    support_bottom_band: int = 5,
    local_window_radius_px: int = 1,
    max_depth_deviation_m: float = 0.018,
    overlay_every_n_steps: int = 10,
    alignment_every_n_steps: int = 10,
    refinement_options: Optional[dict] = None,
    table_plane_reference: Optional[dict] = None,
    world_from_camera: Optional[np.ndarray] = None,
    _prepared_context: Optional[dict] = None,
) -> GlassPoseResult:
    options = {
        "max_tilt_deg": 0.0,
        "max_lift_m": 0.0,
        "tilt_reg_weight": 0.02,
        "lift_reg_weight": 0.02,
        "mask_weight": 120.0,
        "iou_weight": 20.0,
        "contact_weight": 80.0,
        "penetration_weight": 120.0,
        "axis_weight": 50.0,
        "penetration_tail_weight": 0.0,
        "scale_reg_weight": 0.003,
        "summary_only": False,
        "scale_min_ratio": 0.5,
        "scale_max_ratio": 1.5,
        "axis_method": "vertex_pca",
        "axis_direction_policy": "silhouette",
        "initial_yaw_count": 1,
        "direction_search": "initial_only",
        "forced_axis_sign": 0,
        "direction_choice": "final_iou",
        "allow_cpu_fallback": True,
    }
    supplied_options = refinement_options or {}
    unknown = set(supplied_options) - set(options)
    if unknown:
        raise ValueError(f"Unknown refinement options: {sorted(unknown)}")
    options.update(supplied_options)
    for key, value in options.items():
        if key not in {
            "summary_only",
            "allow_cpu_fallback",
            "axis_method",
            "axis_direction_policy",
            "direction_search",
            "direction_choice",
            "forced_axis_sign",
        } and (not np.isfinite(value) or float(value) < 0.0):
            raise ValueError(f"Invalid nonnegative refinement option {key}={value}")
    if options["max_tilt_deg"] > 30.0 or options["max_lift_m"] > 0.05:
        raise ValueError("Refinement tilt/lift bounds exceed 30 degrees / 5 cm")
    if not (0 < options["scale_min_ratio"] <= options["scale_max_ratio"]):
        raise ValueError("Invalid scale ratio bounds")
    if options["axis_direction_policy"] not in {
        "silhouette",
        "support_geometry",
        "audit_geometry",
    }:
        raise ValueError("Unknown axis direction policy")
    if not isinstance(options["initial_yaw_count"], int) or not (
        1 <= options["initial_yaw_count"] <= 8
    ):
        raise ValueError("initial_yaw_count must be an integer in 1..8")
    if options["direction_search"] not in {"initial_only", "optimize_both"} or options[
        "forced_axis_sign"
    ] not in {-1, 0, 1}:
        raise ValueError("Invalid direction search / forced sign")
    if options["direction_choice"] not in {
        "final_iou", "validated_final_iou", "support_tiebreak"
    }:
        raise ValueError("Unknown final direction choice")
    if scale_search_steps < 0:
        raise ValueError("scale_search_steps must be non-negative")
    if scale_search_steps > 0 and not (
        0.0 < scale_search_min_ratio <= scale_search_max_ratio
    ):
        raise ValueError("scale search ratios must satisfy 0 < min <= max")
    if scale_only_steps < 0:
        raise ValueError("scale_only_steps must be non-negative")
    if max_tangent_shift <= 0.0 or shift_reg_reference <= 0.0 or shift_reg_weight < 0.0:
        raise ValueError(
            "shift limits/reference must be positive and shift_reg_weight non-negative"
        )
    os.makedirs(output_dir, exist_ok=True)
    optimization_log_path = os.path.join(output_dir, "optimization_trace.jsonl")
    if os.path.exists(optimization_log_path):
        os.remove(optimization_log_path)
    overlay_sequence_dir = os.path.join(output_dir, "overlay_steps")
    os.makedirs(overlay_sequence_dir, exist_ok=True)
    alignment_sequence_dir = os.path.join(output_dir, "alignment_steps")
    os.makedirs(alignment_sequence_dir, exist_ok=True)
    device_t = torch.device(device)

    from language_affordance_grasp.table_reference import parse_reference, initialize_camera_pose_z_only

    reference = parse_reference(table_plane_reference)
    if _prepared_context is None:
        pointmap = backproject_depth_to_pointmap(depth_image, intrinsics)
        if reference is None:
            plane = estimate_table_plane(pointmap, object_mask, table_mask=table_mask)
            contact_point = estimate_contact_point(object_mask, intrinsics, plane)
            bottom_anchor = estimate_bottom_table_depth_anchor(
                pointmap=pointmap, object_mask=object_mask, intrinsics=intrinsics, plane=plane,
                max_search_down_px=max_search_down_px, support_bottom_band=support_bottom_band,
                local_window_radius_px=local_window_radius_px, max_depth_deviation_m=max_depth_deviation_m)
        else:
            if world_from_camera is None:
                raise ValueError("Base table initialization requires the unchanged camera-to-base calibration chain")
            plane, contact_point, bottom_anchor = base_table_initialization_context(
                object_mask, intrinsics, world_from_camera, reference)
        image_end_sign = infer_upright_axis_sign_from_image(object_mask, rgb_image)
    else:
        pointmap = _prepared_context["pointmap"]
        plane = _prepared_context["plane"]
        contact_point = _prepared_context["contact_point"]
        image_end_sign = _prepared_context["image_end_sign"]
        bottom_anchor = _prepared_context["bottom_anchor"]

    if (
        options["direction_search"] == "optimize_both"
        and options["forced_axis_sign"] == 0
    ):
        import shutil

        # Reuse precisely the same cleaned mesh, table, and anchor in both runs.
        clean = cleanup_mesh(
            to_single_trimesh(sam3d_output["glb"]),
            fill_holes=fill_holes,
            smooth_iters=smooth_iters,
        )
        shared = dict(
            pointmap=pointmap,
            plane=plane,
            contact_point=contact_point,
            image_end_sign=image_end_sign,
            bottom_anchor=bottom_anchor,
        )
        common = dict(
            rgb_image=rgb_image,
            depth_image=depth_image,
            object_mask=object_mask,
            intrinsics=intrinsics,
            sam3d_output={"glb": clean},
            table_mask=table_mask,
            device=device,
            fill_holes=False,
            smooth_iters=0,
            render_min_size=render_min_size,
            optimize_steps=optimize_steps,
            lr_scale=lr_scale,
            lr_yaw=lr_yaw,
            lr_tilt=lr_tilt,
            lr_shift=lr_shift,
            lr_lift=lr_lift,
            scale_search_steps=scale_search_steps,
            scale_search_min_ratio=scale_search_min_ratio,
            scale_search_max_ratio=scale_search_max_ratio,
            scale_only_steps=scale_only_steps,
            max_tangent_shift=max_tangent_shift,
            shift_reg_weight=shift_reg_weight,
            shift_reg_reference=shift_reg_reference,
            early_stop_patience=early_stop_patience,
            early_stop_min_delta=early_stop_min_delta,
            log_every_n_steps=log_every_n_steps,
            max_search_down_px=max_search_down_px,
            support_bottom_band=support_bottom_band,
            local_window_radius_px=local_window_radius_px,
            max_depth_deviation_m=max_depth_deviation_m,
            overlay_every_n_steps=overlay_every_n_steps,
            alignment_every_n_steps=alignment_every_n_steps,
            _prepared_context=shared,
            table_plane_reference=reference,
            world_from_camera=world_from_camera,
        )
        comparisons = []
        candidates = []
        render, _, _ = make_silhouette_renderer(
            object_mask.shape, intrinsics, device_t, min_size=max(object_mask.shape)
        )
        for sign, name in ((1, "positive"), (-1, "negative")):
            folder = os.path.join(output_dir, "direction_" + name)
            try:
                result = recover_glass_pose_depth_anchor(
                    output_dir=folder,
                    refinement_options={
                        **options,
                        "direction_search": "initial_only",
                        "forced_axis_sign": sign,
                    },
                    **common,
                )
                mesh = to_single_trimesh(
                    trimesh.load(result.optimized_mesh_camera_ply, process=False)
                )
                m = Meshes(
                    verts=[
                        torch.tensor(
                            np.asarray(mesh.vertices),
                            dtype=torch.float32,
                            device=device_t,
                        )
                    ],
                    faces=[
                        torch.tensor(
                            np.asarray(mesh.faces), dtype=torch.int64, device=device_t
                        )
                    ],
                )
                with torch.no_grad():
                    alpha = render(m)[0, :, :, 3].detach().cpu().numpy()
                pred = alpha > 0.5
                target = object_mask.astype(bool)
                iou = float((pred & target).sum() / max(int((pred | target).sum()), 1))
                with open(
                    os.path.join(folder, "pose_result.json"), encoding="utf-8"
                ) as stream:
                    metadata = json.load(stream)
                item = {
                    "sign": sign,
                    "folder": folder,
                    "final_fullres_iou": iou,
                    "optimization_best_loss": metadata["optimization_best_loss"],
                    "orientation_validation": metadata.get("orientation_validation"),
                    "succeeded": True,
                }
                comparisons.append(item)
                candidates.append((iou, result, folder, metadata))
            except (ValueError, RuntimeError) as exc:
                comparisons.append(
                    {
                        "sign": sign,
                        "folder": folder,
                        "succeeded": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        if not candidates:
            raise ValueError(f"Both axis directions failed: {comparisons}")
        from language_affordance_grasp.pose.axes import choose_direction_index

        selected_index = choose_direction_index(
            [
                {"final_fullres_iou": c[0],
                 "orientation_validation": c[3].get("orientation_validation")}
                for c in candidates
            ],
            options["direction_choice"],
        )
        selected_iou, result, chosen_folder, metadata = candidates[selected_index]
        comparison = {
            "selection": (
                "highest final original-resolution IoU with reliable support breaking ties within 0.03"
                if options["direction_choice"] == "support_tiebreak"
                else "highest final original-resolution IoU after independent full optimization"
            ),
            "orientation_gate": options["direction_choice"],
            "candidates": comparisons,
            "chosen_folder": chosen_folder,
            "chosen_final_fullres_iou": selected_iou,
            "ungated_highest_iou": max(c[0] for c in candidates),
        }
        if options["direction_choice"] == "support_tiebreak":
            comparison["support_iou_tolerance"] = 0.03
            comparison["support_tiebreak_applied"] = selected_iou < max(
                c[0] for c in candidates
            )
        shutil.copytree(chosen_folder, output_dir, dirs_exist_ok=True)

        def rewrite(value):
            if isinstance(value, str) and value.startswith(chosen_folder):
                return output_dir + value[len(chosen_folder) :]
            if isinstance(value, list):
                return [rewrite(v) for v in value]
            if isinstance(value, dict):
                return {k: rewrite(v) for k, v in value.items()}
            return value

        metadata = rewrite(metadata)
        metadata["post_optimization_direction_comparison"] = comparison
        metadata["refinement_options"] = options
        with open(
            os.path.join(output_dir, "pose_result.json"), "w", encoding="utf-8"
        ) as stream:
            json.dump(metadata, stream, ensure_ascii=False, indent=2)
        with open(
            os.path.join(output_dir, "direction_comparison.json"), "w", encoding="utf-8"
        ) as stream:
            json.dump(comparison, stream, ensure_ascii=False, indent=2)
        return GlassPoseResult(**rewrite(asdict(result)))

    def _optimize_on_device(active_device: torch.device):
        mesh_local_inner = to_single_trimesh(sam3d_output["glb"])
        mesh_local_inner = cleanup_mesh(
            mesh_local_inner,
            fill_holes=fill_holes,
            smooth_iters=smooth_iters,
        )
        mesh_p3d_local_inner = trimesh_local_to_pytorch3d(
            mesh_local_inner, active_device
        )
        local_vertices_inner = (
            mesh_p3d_local_inner.verts_packed().detach().cpu().numpy()
        )
        mesh_center_local_inner = local_vertices_inner.mean(axis=0).astype(np.float32)
        axis_local_inner, _, mesh_height_inner = estimate_mesh_axis(
            local_vertices_inner
        )
        from language_affordance_grasp.pose.axes import estimate_geometry_axis

        axis_estimation = estimate_geometry_axis(
            local_vertices_inner,
            mesh_p3d_local_inner.faces_packed().detach().cpu().numpy(),
            method=options["axis_method"],
        )
        if options["axis_method"] != "vertex_pca":
            axis_local_inner = np.asarray(
                axis_estimation["direction"], dtype=np.float32
            )
            mesh_center_local_inner = np.asarray(
                axis_estimation["origin"], dtype=np.float32
            )
            mesh_height_inner = axis_estimation["height"]
        direction_evidence = {"reliable": False, "policy": "silhouette (legacy)"}
        if options["axis_direction_policy"] in {"support_geometry", "audit_geometry"}:
            from language_affordance_grasp.pose.axes import support_direction_evidence

            direction_evidence = support_direction_evidence(
                local_vertices_inner,
                mesh_p3d_local_inner.faces_packed().detach().cpu().numpy(),
                axis_local_inner,
            )
            if (
                not direction_evidence["reliable"]
                and options["axis_direction_policy"] == "support_geometry"
            ):
                raise ValueError(
                    f"Axis direction is ambiguous: {direction_evidence['reason']}"
                )
        table_mesh_camera_inner = make_table_mesh_camera(plane)
        depth_points_camera_inner = sample_pointmap_for_alignment(
            pointmap,
            plane=plane,
            anchor_point_pytorch3d=bottom_anchor.point_pytorch3d,
        )

        bbox_rows, _ = np.where(object_mask)
        bbox_height_px = float(bbox_rows.max() - bbox_rows.min() + 1)
        anchor_depth = float(bottom_anchor.point_camera[2])
        initial_height_m = max(
            (bbox_height_px * anchor_depth) / float(intrinsics[1, 1]), 1e-3
        )
        initial_scale_inner = float(
            np.clip(initial_height_m / mesh_height_inner, 0.02, 5.0)
        )

        renderer_inner, render_shape_inner, _ = make_silhouette_renderer(
            rgb_image.shape[:2],
            intrinsics,
            active_device,
            min_size=render_min_size,
        )
        render_h_inner, render_w_inner = render_shape_inner
        target_mask_np_inner = cv2.resize(
            object_mask.astype(np.uint8),
            (render_w_inner, render_h_inner),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.float32)
        target_mask_t_inner = torch.from_numpy(target_mask_np_inner).to(
            device=active_device
        )
        init_render_device = active_device
        init_renderer, init_render_shape, _ = make_silhouette_renderer(
            rgb_image.shape[:2],
            intrinsics,
            init_render_device,
            min_size=render_min_size,
        )
        init_render_h, init_render_w = init_render_shape
        init_target_mask_np = cv2.resize(
            object_mask.astype(np.uint8),
            (init_render_w, init_render_h),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.float32)
        init_target_mask_t = torch.from_numpy(init_target_mask_np).to(
            device=init_render_device
        )

        plane_normal_t_inner = torch.tensor(
            plane.normal, device=active_device, dtype=torch.float32
        )
        depth_dir_inner, side_dir_inner = camera_depth_side_directions_on_plane(
            plane.normal
        )
        depth_dir_t_inner = torch.tensor(
            depth_dir_inner, device=active_device, dtype=torch.float32
        )
        side_dir_t_inner = torch.tensor(
            side_dir_inner, device=active_device, dtype=torch.float32
        )
        anchor_t_inner = torch.tensor(
            bottom_anchor.point_pytorch3d, device=active_device, dtype=torch.float32
        )
        verts_local_inner = mesh_p3d_local_inner.verts_packed()
        axis_local_t_inner = torch.tensor(
            axis_local_inner, device=active_device, dtype=torch.float32
        )

        candidate_inits = []
        axis_visualization_path = None
        best_init_overlay = None
        best_init_iou = -float("inf")

        initialization_candidates = [
            (sign, 2.0 * math.pi * i / int(options["initial_yaw_count"]))
            for sign in (1.0, -1.0)
            for i in range(int(options["initial_yaw_count"]))
            if options["forced_axis_sign"] == 0 or sign == options["forced_axis_sign"]
        ]
        for direction_idx, (direction_sign, initial_yaw) in enumerate(
            initialization_candidates
        ):
            candidate_axis_local = axis_local_inner * float(direction_sign)
            base_rotation_inner = rotation_from_a_to_b(
                candidate_axis_local, plane.normal
            )
            if initial_yaw:
                seed_yaw_rotation = (
                    _rotation_matrix_from_axis_angle(
                        plane.normal,
                        torch.tensor(initial_yaw, device=active_device),
                        active_device,
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
                base_rotation_inner = seed_yaw_rotation @ base_rotation_inner
            base_rotation_t_inner = torch.tensor(
                base_rotation_inner, device=active_device, dtype=torch.float32
            )

            verts_rs_init = (
                verts_local_inner * initial_scale_inner
            ) @ base_rotation_t_inner.transpose(0, 1)
            verts_rs_init_np = verts_rs_init.detach().cpu().numpy().astype(np.float32)
            contact_frontier_center_rs_init, _ = estimate_mesh_contact_frontier(
                verts_rs_init_np,
                plane.normal,
            )
            contact_frontier_center_local = (
                contact_frontier_center_rs_init
                @ base_rotation_inner
                / max(initial_scale_inner, 1e-8)
            ).astype(np.float32)
            contact_frontier_center_local_t = torch.tensor(
                contact_frontier_center_local, device=active_device, dtype=torch.float32
            )
            contact_frontier_center_rs_init_t = (
                contact_frontier_center_local_t * initial_scale_inner
            ) @ base_rotation_t_inner.transpose(0, 1)
            translation_init = anchor_t_inner - contact_frontier_center_rs_init_t
            verts_world_init = verts_rs_init + translation_init
            verts_world_init_np = (
                verts_world_init.detach().cpu().numpy().astype(np.float32)
            )
            verts_world_init_device = torch.from_numpy(verts_world_init_np).to(
                device=init_render_device, dtype=torch.float32
            )
            mesh_local_init_device = trimesh_local_to_pytorch3d(
                mesh_local_inner, init_render_device
            )
            rendered_init = init_renderer(
                build_optimization_mesh(mesh_local_init_device, verts_world_init_device)
            )
            alpha_init = rendered_init[..., 3][0]
            intersection_init = torch.sum(alpha_init * init_target_mask_t)
            union_init = (
                torch.sum(alpha_init)
                + torch.sum(init_target_mask_t)
                - intersection_init
            )
            init_iou = float(
                ((intersection_init + 1.0) / (union_init + 1.0)).detach().cpu().item()
            )
            init_pred_mask = alpha_init.detach().cpu().numpy()

            translation_init_np = (
                translation_init.detach().cpu().numpy().astype(np.float32)
            )
            center_camera_initial = (
                mesh_center_local_inner * initial_scale_inner
            ) @ base_rotation_inner.T + translation_init_np
            center_uv = project_camera_points_to_pixels(
                center_camera_initial.reshape(1, 3), intrinsics
            )[0]
            center_pt = _to_cv2_point(center_uv, image_shape=rgb_image.shape)
            center_valid = False
            if center_pt is not None:
                cx, cy = center_pt
                if 0 <= cx < object_mask.shape[1] and 0 <= cy < object_mask.shape[0]:
                    dilated_mask = (
                        cv2.dilate(
                            object_mask.astype(np.uint8),
                            np.ones((41, 41), np.uint8),
                            iterations=1,
                        )
                        > 0
                    )
                    center_valid = bool(dilated_mask[cy, cx])
            if not center_valid:
                init_iou = -1e9
            support_alignment = None
            orientation_valid = True
            if direction_evidence.get("reliable"):
                from language_affordance_grasp.pose.axes import (
                    directed_support_alignment,
                )

                support_alignment = directed_support_alignment(
                    base_rotation_inner,
                    direction_evidence["inward_normal_local"],
                    plane.normal,
                )
                orientation_valid = support_alignment > 0.25
                if (
                    not orientation_valid
                    and options["axis_direction_policy"] == "support_geometry"
                ):
                    init_iou = -1e9

            candidate_inits.append(
                {
                    "axis_local": candidate_axis_local.astype(np.float32),
                    "base_rotation": base_rotation_inner.astype(np.float32),
                    "support_center_local": contact_frontier_center_local.astype(
                        np.float32
                    ),
                    "translation_init": translation_init_np,
                    "init_iou": init_iou,
                    "direction_sign": direction_sign,
                    "initial_yaw_radians": initial_yaw,
                    "support_alignment_cosine": support_alignment,
                    "orientation_valid": orientation_valid,
                    "verts_world_init": verts_world_init_np,
                }
            )

            axis_camera_initial = candidate_axis_local @ base_rotation_inner.T
            support_camera_initial = (
                contact_frontier_center_rs_init + translation_init_np
            )
            axis_vis = draw_axis_visualization(
                rgb_image=rgb_image,
                intrinsics=intrinsics,
                center_camera=center_camera_initial,
                axis_camera=axis_camera_initial,
                support_camera=support_camera_initial,
                support_pixels_xy=bottom_anchor.support_pixels_xy,
                sampled_pixels_xy=bottom_anchor.sampled_pixels_xy,
                sampled_points_camera=bottom_anchor.sampled_points_camera,
            )
            init_overlay = create_overlay(
                cv2.resize(
                    rgb_image,
                    (init_render_w, init_render_h),
                    interpolation=cv2.INTER_AREA,
                ),
                init_pred_mask.astype(np.float32),
                init_target_mask_np,
            )
            init_axis_path = os.path.join(
                output_dir, f"sam3d_axis_estimate_dir{direction_idx}.png"
            )
            init_overlay_path = os.path.join(
                output_dir, f"overlay_init_dir{direction_idx}.png"
            )
            Image.fromarray(axis_vis).save(init_axis_path)
            Image.fromarray(init_overlay).save(init_overlay_path)
            if init_iou > best_init_iou:
                best_init_iou = init_iou
                axis_visualization_path = init_axis_path
                best_init_overlay = init_overlay_path

        best_init = max(candidate_inits, key=lambda x: x["init_iou"])
        if best_init["init_iou"] <= -1e8:
            raise ValueError("No physically valid non-inverted initialization")
        direction_selection = {
            "policy": options["axis_direction_policy"],
            "evidence": direction_evidence,
            "candidates": [
                {
                    k: v
                    for k, v in c.items()
                    if k
                    in {
                        "init_iou",
                        "direction_sign",
                        "initial_yaw_radians",
                        "support_alignment_cosine",
                        "orientation_valid",
                    }
                }
                for c in candidate_inits
            ],
            "selected_direction_sign": best_init["direction_sign"],
            "selected_initial_yaw_radians": best_init["initial_yaw_radians"],
        }
        logger.info(
            "Initial axis-direction selection IoUs: {}",
            [round(c["init_iou"], 4) for c in candidate_inits],
        )

        axis_local_inner = best_init["axis_local"]
        base_rotation_inner = best_init["base_rotation"]
        candidate_support_center_local = best_init["support_center_local"]
        base_rotation_t_inner = torch.tensor(
            base_rotation_inner, device=active_device, dtype=torch.float32
        )
        support_center_local_t_inner = torch.tensor(
            candidate_support_center_local, device=active_device, dtype=torch.float32
        )
        translation_init_t_inner = torch.tensor(
            best_init["translation_init"], device=active_device, dtype=torch.float32
        )

        optimization_initial_scale_inner = initial_scale_inner
        scale_search_records: list[dict] = []
        scale_search_overlay_path = None
        if scale_search_steps > 0:
            ratios = np.linspace(
                float(scale_search_min_ratio),
                float(scale_search_max_ratio),
                int(scale_search_steps),
                dtype=np.float64,
            )
            best_scale_search = None
            with torch.no_grad():
                for ratio in ratios:
                    candidate_scale = float(initial_scale_inner * float(ratio))
                    verts_rs_search = (
                        verts_local_inner * candidate_scale
                    ) @ base_rotation_t_inner.transpose(0, 1)
                    support_rs_search = (
                        support_center_local_t_inner * candidate_scale
                    ) @ base_rotation_t_inner.transpose(0, 1)
                    translation_search = anchor_t_inner - support_rs_search
                    verts_world_search = verts_rs_search + translation_search
                    rendered_search = renderer_inner(
                        build_optimization_mesh(
                            mesh_p3d_local_inner, verts_world_search
                        )
                    )
                    alpha_search = rendered_search[..., 3][0]
                    mask_mse_search = F.mse_loss(alpha_search, target_mask_t_inner)
                    intersection_search = torch.sum(alpha_search * target_mask_t_inner)
                    union_search = (
                        torch.sum(alpha_search)
                        + torch.sum(target_mask_t_inner)
                        - intersection_search
                    )
                    loss_iou_search = 1.0 - (intersection_search + 1.0) / (
                        union_search + 1.0
                    )
                    silhouette_loss = 120.0 * mask_mse_search + 20.0 * loss_iou_search
                    record = {
                        "ratio_to_geometric_initial": float(ratio),
                        "scale": candidate_scale,
                        "silhouette_loss": float(silhouette_loss.detach().cpu().item()),
                        "mask_mse": float(mask_mse_search.detach().cpu().item()),
                        "iou": float((1.0 - loss_iou_search).detach().cpu().item()),
                    }
                    scale_search_records.append(record)
                    if (
                        best_scale_search is None
                        or record["silhouette_loss"]
                        < best_scale_search["record"]["silhouette_loss"]
                    ):
                        best_scale_search = {
                            "record": record,
                            "alpha": alpha_search.detach().cpu().numpy(),
                        }
            if best_scale_search is None:
                raise RuntimeError("Scale search did not evaluate any candidates")
            optimization_initial_scale_inner = float(
                best_scale_search["record"]["scale"]
            )
            rgb_resized_search = cv2.resize(
                rgb_image,
                (render_w_inner, render_h_inner),
                interpolation=cv2.INTER_AREA,
            )
            scale_search_overlay = create_overlay(
                rgb_resized_search,
                best_scale_search["alpha"],
                target_mask_np_inner,
            )
            scale_search_overlay_path = os.path.join(
                output_dir, "overlay_scale_search_best.png"
            )
            Image.fromarray(scale_search_overlay).save(scale_search_overlay_path)
            append_jsonl_record(
                optimization_log_path,
                {
                    "event": "scale_search",
                    "geometric_initial_scale": float(initial_scale_inner),
                    "selected_scale": optimization_initial_scale_inner,
                    "selected_ratio": optimization_initial_scale_inner
                    / max(float(initial_scale_inner), 1e-8),
                    "candidates": scale_search_records,
                    "overlay_path": scale_search_overlay_path,
                },
            )

        log_scale = torch.nn.Parameter(
            torch.tensor(
                math.log(optimization_initial_scale_inner),
                device=active_device,
                dtype=torch.float32,
            )
        )
        yaw = torch.nn.Parameter(
            torch.tensor(0.0, device=active_device, dtype=torch.float32)
        )
        depth_shift = torch.nn.Parameter(
            torch.tensor(0.0, device=active_device, dtype=torch.float32)
        )
        side_shift = torch.nn.Parameter(
            torch.tensor(0.0, device=active_device, dtype=torch.float32)
        )
        tilt_u = torch.nn.Parameter(
            torch.tensor(0.0, device=active_device, dtype=torch.float32)
        )
        tilt_v = torch.nn.Parameter(
            torch.tensor(0.0, device=active_device, dtype=torch.float32)
        )
        lift_n = torch.nn.Parameter(
            torch.tensor(0.0, device=active_device, dtype=torch.float32)
        )
        max_tilt = math.radians(float(options["max_tilt_deg"]))
        # Default bounds are zero, preserving the original hard constraints.
        parameter_groups = [
            {"params": [log_scale], "lr": float(lr_scale)},
            {"params": [yaw], "lr": float(lr_yaw)},
            {"params": [depth_shift, side_shift], "lr": float(lr_shift)},
        ]
        if max_tilt > 0.0:
            parameter_groups.append({"params": [tilt_u, tilt_v], "lr": float(lr_tilt)})
        if options["max_lift_m"] > 0.0:
            parameter_groups.append({"params": [lift_n], "lr": float(lr_lift)})
        optimizer = torch.optim.Adam(parameter_groups)

        initialization_audit = None
        if reference is not None:
            # The new operation is applied once to this optimizer candidate's
            # actual initial pose, after its original direction/scale search.
            # It changes only world Z, then re-encodes the pose as the existing
            # camera-frame support anchor. Normal optimization follows unchanged.
            scale0 = float(torch.exp(log_scale).detach().cpu().item())
            translation0 = anchor_t_inner - (
                support_center_local_t_inner * torch.exp(log_scale)
            ) @ base_rotation_t_inner.transpose(0, 1)
            camera_pose0 = np.eye(4, dtype=np.float64)
            camera_pose0[:3, :3] = base_rotation_t_inner.detach().cpu().numpy()
            camera_pose0[:3, 3] = translation0.detach().cpu().numpy()
            camera_pose1, initialization_audit = initialize_camera_pose_z_only(
                local_vertices_inner, camera_pose0, scale0, world_from_camera, reference)
            anchor_after = anchor_t_inner.detach().cpu().numpy().astype(np.float64)
            anchor_after += camera_pose1[:3, 3] - camera_pose0[:3, 3]
            anchor_t_inner = torch.tensor(anchor_after, device=active_device, dtype=torch.float32)
            append_jsonl_record(optimization_log_path, dict(
                event="table_plane_initialization", source="base_reference", audit=initialization_audit))

        best_state_inner = None
        best_loss_inner = float("inf")
        best_step_inner = -1
        stagnant_steps = 0
        axis_local_t_inner = torch.tensor(
            axis_local_inner, device=active_device, dtype=torch.float32
        )

        append_jsonl_record(
            optimization_log_path,
            {
                "event": "optimization_start",
                "device": str(active_device),
                "geometric_initial_scale": float(initial_scale_inner),
                "initial_scale": float(optimization_initial_scale_inner),
                "scale_search_steps": int(scale_search_steps),
                "scale_only_steps": int(scale_only_steps),
                "optimize_steps": int(optimize_steps),
                "lr_scale": float(lr_scale),
                "lr_yaw": float(lr_yaw),
                "lr_tilt": float(lr_tilt),
                "lr_shift": float(lr_shift),
                "lr_lift": float(lr_lift),
                "early_stop_patience": (
                    None if early_stop_patience is None else int(early_stop_patience)
                ),
                "early_stop_min_delta": float(early_stop_min_delta),
                "max_tangent_shift": float(max_tangent_shift),
                "shift_reg_reference": float(shift_reg_reference),
                "refinement_options": options,
                "loss_weights": {
                    "mask": options["mask_weight"],
                    "iou": options["iou_weight"],
                    "contact": options["contact_weight"],
                    "penetration": options["penetration_weight"],
                    "axis": options["axis_weight"],
                    "shift_reg": float(shift_reg_weight),
                    "scale_reg": options["scale_reg_weight"],
                },
            },
        )

        for step in range(optimize_steps):
            optimizer.zero_grad()

            scale = torch.exp(log_scale)
            rot_yaw = _rotation_matrix_from_axis_angle(plane.normal, yaw, active_device)
            rotation = rot_yaw @ base_rotation_t_inner
            if max_tilt > 0.0:
                rotation = (
                    _rotation_matrix_from_axis_angle(
                        plane.tangent_v, tilt_v, active_device
                    )
                    @ _rotation_matrix_from_axis_angle(
                        plane.tangent_u, tilt_u, active_device
                    )
                    @ rotation
                )

            verts_rs = (verts_local_inner * scale) @ rotation.transpose(0, 1)
            support_center_rs = (
                support_center_local_t_inner * scale
            ) @ rotation.transpose(0, 1)
            anchor_target = (
                anchor_t_inner
                + depth_shift * depth_dir_t_inner
                + side_shift * side_dir_t_inner
            )
            if options["max_lift_m"] > 0.0:
                anchor_target = anchor_target + lift_n * plane_normal_t_inner
            translation = anchor_target - support_center_rs

            verts_world = verts_rs + translation
            rendered = renderer_inner(
                build_optimization_mesh(mesh_p3d_local_inner, verts_world)
            )
            alpha = rendered[..., 3][0]

            loss_mask = F.mse_loss(alpha, target_mask_t_inner)
            intersection = torch.sum(alpha * target_mask_t_inner)
            union = torch.sum(alpha) + torch.sum(target_mask_t_inner) - intersection
            loss_iou = 1.0 - (intersection + 1.0) / (union + 1.0)

            signed = verts_world @ plane_normal_t_inner + plane.offset
            min_signed = torch.min(signed)
            bottom_signed = torch.quantile(signed, 0.01)
            axis_world_t = axis_local_t_inner @ rotation.transpose(0, 1)
            axis_world_t = axis_world_t / (torch.linalg.norm(axis_world_t) + 1e-8)
            loss_axis = torch.square(
                1.0 - torch.dot(axis_world_t, plane_normal_t_inner)
            )
            loss_contact = torch.square(bottom_signed)
            loss_penetration = torch.relu(-signed).mean()
            loss_shift = float(shift_reg_weight) * (
                (depth_shift / float(shift_reg_reference)).square()
                + (side_shift / float(shift_reg_reference)).square()
            )
            loss_scale_reg = float(options["scale_reg_weight"]) * torch.square(
                log_scale - math.log(optimization_initial_scale_inner)
            )

            loss = (
                float(options["mask_weight"]) * loss_mask
                + float(options["iou_weight"]) * loss_iou
                + float(options["contact_weight"]) * loss_contact
                + float(options["penetration_weight"]) * loss_penetration
                + float(options["axis_weight"]) * loss_axis
                + loss_shift
                + loss_scale_reg
            )
            loss_tail = float(options["penetration_tail_weight"]) * torch.relu(
                -bottom_signed
            )
            loss_tilt_reg = (
                float(options["tilt_reg_weight"])
                * (tilt_u.square() + tilt_v.square())
                / max(max_tilt**2, 1e-12)
                if max_tilt > 0
                else loss * 0.0
            )
            loss_lift_reg = (
                float(options["lift_reg_weight"])
                * (lift_n / max(float(options["max_lift_m"]), 1e-8)).square()
                if options["max_lift_m"] > 0
                else loss * 0.0
            )
            loss = loss + loss_tail + loss_tilt_reg + loss_lift_reg
            scale_value_current = float(scale.detach().cpu().item())
            log_scale_value_current = float(log_scale.detach().cpu().item())
            yaw_value = float(yaw.detach().cpu().item())
            depth_shift_value = float(depth_shift.detach().cpu().item())
            side_shift_value = float(side_shift.detach().cpu().item())
            anchor_target_value = anchor_target.detach().cpu().numpy()

            loss.backward()
            if step < int(scale_only_steps):
                yaw.grad = None
                depth_shift.grad = None
                side_shift.grad = None
                tilt_u.grad = None
                tilt_v.grad = None
                lift_n.grad = None
            optimizer.step()

            with torch.no_grad():
                log_scale.clamp_(
                    min=math.log(
                        max(
                            initial_scale_inner * float(options["scale_min_ratio"]),
                            1e-8,
                        )
                    ),
                    max=math.log(
                        max(
                            initial_scale_inner * float(options["scale_max_ratio"]),
                            1e-8,
                        )
                    ),
                )
                yaw.clamp_(min=-math.pi, max=math.pi)
                depth_shift.clamp_(
                    min=-float(max_tangent_shift), max=float(max_tangent_shift)
                )
                side_shift.clamp_(
                    min=-float(max_tangent_shift), max=float(max_tangent_shift)
                )
                if max_tilt > 0.0:
                    tilt_norm = torch.sqrt(tilt_u.square() + tilt_v.square())
                    factor = torch.clamp(max_tilt / (tilt_norm + 1e-12), max=1.0)
                    tilt_u.mul_(factor)
                    tilt_v.mul_(factor)
                lift_n.clamp_(
                    min=-float(options["max_lift_m"]), max=float(options["max_lift_m"])
                )

            loss_mask_value = float(loss_mask.detach().cpu().item())
            loss_iou_value = float(loss_iou.detach().cpu().item())
            loss_contact_value = float(loss_contact.detach().cpu().item())
            loss_penetration_value = float(loss_penetration.detach().cpu().item())
            loss_axis_value = float(loss_axis.detach().cpu().item())
            loss_shift_value = float(loss_shift.detach().cpu().item())
            loss_scale_reg_value = float(loss_scale_reg.detach().cpu().item())
            weighted_mask = float(options["mask_weight"]) * loss_mask_value
            weighted_iou = float(options["iou_weight"]) * loss_iou_value
            weighted_contact = float(options["contact_weight"]) * loss_contact_value
            weighted_penetration = (
                float(options["penetration_weight"]) * loss_penetration_value
            )
            weighted_axis = float(options["axis_weight"]) * loss_axis_value
            weighted_shift = loss_shift_value
            weighted_scale_reg = loss_scale_reg_value
            scale_ratio_value = scale_value_current / max(
                float(optimization_initial_scale_inner), 1e-8
            )
            scale_ratio_geometric_value = scale_value_current / max(
                float(initial_scale_inner), 1e-8
            )
            min_signed_value = float(min_signed.detach().cpu().item())
            bottom_signed_value = float(bottom_signed.detach().cpu().item())
            axis_cosine_value = float(
                torch.dot(axis_world_t, plane_normal_t_inner).detach().cpu().item()
            )
            total_loss_value = float(loss.detach().cpu().item())

            append_jsonl_record(
                optimization_log_path,
                {
                    "event": "optimization_step",
                    "device": str(active_device),
                    "step": int(step),
                    "best_step_so_far": int(best_step_inner),
                    "best_loss_so_far": (
                        None
                        if not math.isfinite(best_loss_inner)
                        else float(best_loss_inner)
                    ),
                    "stagnant_steps": int(stagnant_steps),
                    "total_loss": total_loss_value,
                    "metrics": {
                        "iou": float((1.0 - loss_iou).detach().cpu().item()),
                        "mask_mse": loss_mask_value,
                        "min_signed": min_signed_value,
                        "bottom_signed": bottom_signed_value,
                        "axis_cosine": axis_cosine_value,
                    },
                    "params": {
                        "scale": scale_value_current,
                        "scale_ratio": scale_ratio_value,
                        "scale_ratio_to_geometric_initial": scale_ratio_geometric_value,
                        "log_scale": log_scale_value_current,
                        "yaw": yaw_value,
                        "depth_shift": depth_shift_value,
                        "side_shift": side_shift_value,
                        "anchor_target_z": float(anchor_target_value[2]),
                        "shift_u": depth_shift_value,
                        "shift_v": side_shift_value,
                        "tilt_u": float(tilt_u.detach().cpu().item()),
                        "tilt_v": float(tilt_v.detach().cpu().item()),
                        "lift_n": float(lift_n.detach().cpu().item()),
                    },
                    "losses_raw": {
                        "loss_mask": loss_mask_value,
                        "loss_iou": loss_iou_value,
                        "loss_contact": loss_contact_value,
                        "loss_penetration": loss_penetration_value,
                        "loss_axis": loss_axis_value,
                        "loss_shift_reg": loss_shift_value,
                        "loss_scale_reg": loss_scale_reg_value,
                    },
                    "losses_weighted": {
                        "loss_mask": weighted_mask,
                        "loss_iou": weighted_iou,
                        "loss_contact": weighted_contact,
                        "loss_penetration": weighted_penetration,
                        "loss_axis": weighted_axis,
                        "loss_shift_reg": weighted_shift,
                        "loss_scale_reg": weighted_scale_reg,
                        "loss_penetration_tail": float(loss_tail.detach().cpu().item()),
                        "loss_tilt_reg": float(loss_tilt_reg.detach().cpu().item()),
                        "loss_lift_reg": float(loss_lift_reg.detach().cpu().item()),
                    },
                },
            )

            if not options["summary_only"] and (
                step % max(overlay_every_n_steps, 1) == 0 or step == optimize_steps - 1
            ):
                rgb_resized_inner = cv2.resize(
                    rgb_image,
                    (render_w_inner, render_h_inner),
                    interpolation=cv2.INTER_AREA,
                )
                overlay_step = create_overlay(
                    rgb_resized_inner,
                    alpha.detach().cpu().numpy(),
                    target_mask_np_inner,
                )
                Image.fromarray(overlay_step).save(
                    os.path.join(overlay_sequence_dir, f"overlay_step_{step:04d}.png")
                )
            if not options["summary_only"] and (
                step % max(alignment_every_n_steps, 1) == 0
                or step == optimize_steps - 1
            ):
                mesh_step_camera = mesh_local_inner.copy()
                mesh_step_camera.vertices = verts_world.detach().cpu().numpy()
                export_alignment_visualization_ply(
                    os.path.join(
                        alignment_sequence_dir, f"alignment_step_{step:04d}.ply"
                    ),
                    depth_points_camera=depth_points_camera_inner,
                    table_mesh_camera=table_mesh_camera_inner,
                    fitted_mesh_camera=mesh_step_camera,
                )

            loss_value = total_loss_value
            if loss_value < best_loss_inner - float(early_stop_min_delta):
                best_loss_inner = loss_value
                best_step_inner = step
                stagnant_steps = 0
                best_state_inner = {
                    "mesh_local": mesh_local_inner,
                    "scale": float(scale.detach().cpu().item()),
                    "rotation": rotation.detach().cpu().numpy(),
                    "translation": translation.detach().cpu().numpy(),
                    "verts_world": verts_world.detach().cpu().numpy(),
                    "alpha": alpha.detach().cpu().numpy(),
                    "loss_mask": float(loss_mask.detach().cpu().item()),
                    "loss_iou": float(loss_iou.detach().cpu().item()),
                    "min_plane_distance": float(min_signed.detach().cpu().item()),
                    "axis_local": axis_local_inner,
                    "target_mask_np": target_mask_np_inner,
                    "render_shape": (render_h_inner, render_w_inner),
                    "axis_visualization_path": axis_visualization_path,
                    "mesh_center_local": mesh_center_local_inner,
                    "axis_estimation": axis_estimation,
                    "axis_direction_selection": direction_selection,
                    "support_center_local": candidate_support_center_local,
                    "alignment_best_step_path": (
                        None
                        if options["summary_only"]
                        else os.path.join(
                            alignment_sequence_dir, f"alignment_step_{step:04d}.ply"
                        )
                    ),
                    "initial_overlay_path": best_init_overlay,
                    "scale_search_overlay_path": scale_search_overlay_path,
                }
            else:
                stagnant_steps += 1

            if step % max(log_every_n_steps, 1) == 0 or step == optimize_steps - 1:
                logger.info(
                    "depth-anchor glass pose optimization device={} step={} loss={:.6f} mask_mse={:.6f} iou={:.4f} bottom_signed={:.6f}",
                    active_device,
                    step,
                    loss_value,
                    float(loss_mask.detach().cpu().item()),
                    float((1.0 - loss_iou).detach().cpu().item()),
                    float(bottom_signed.detach().cpu().item()),
                )

            if (
                early_stop_patience is not None
                and early_stop_patience > 0
                and stagnant_steps >= early_stop_patience
            ):
                append_jsonl_record(
                    optimization_log_path,
                    {
                        "event": "optimization_early_stop",
                        "device": str(active_device),
                        "step": int(step),
                        "best_step": int(best_step_inner),
                        "best_loss": float(best_loss_inner),
                    },
                )
                logger.info(
                    "depth-anchor glass pose optimization early stop on device={} at step={} best_step={} best_loss={:.6f}",
                    active_device,
                    step,
                    best_step_inner,
                    best_loss_inner,
                )
                break

        if best_state_inner is not None:
            best_state_inner["table_plane_initialization_audit"] = initialization_audit
            best_state_inner["optimization_steps_run"] = step + 1
            best_state_inner["optimization_best_loss"] = float(best_loss_inner)
            best_state_inner["optimization_best_step"] = int(best_step_inner)
            best_state_inner["geometric_initial_scale"] = float(initial_scale_inner)
            best_state_inner["optimization_initial_scale"] = float(
                optimization_initial_scale_inner
            )
        return best_state_inner

    try:
        best_state = _optimize_on_device(device_t)
    except RuntimeError as e:
        if "out of memory" not in str(e).lower() or not options["allow_cpu_fallback"]:
            raise
        logger.warning("CUDA OOM during depth-anchor optimization, retrying on CPU.")
        if device_t.type == "cuda":
            torch.cuda.empty_cache()
        device_t = torch.device("cpu")
        best_state = _optimize_on_device(device_t)

    if best_state is None:
        raise RuntimeError(
            "Depth-anchor glass pose optimization failed to produce a valid state."
        )

    append_jsonl_record(
        optimization_log_path,
        {
            "event": "optimization_end",
            "best_loss": best_state.get("optimization_best_loss"),
            "best_step": best_state.get("optimization_best_step"),
            "geometric_initial_scale": best_state.get("geometric_initial_scale"),
            "optimization_initial_scale": best_state.get("optimization_initial_scale"),
            "final_scale": best_state.get("scale"),
        },
    )

    mesh_local = best_state["mesh_local"]
    rotation_np = best_state["rotation"].astype(np.float32)
    translation_np = best_state["translation"].astype(np.float32)
    scale_value = float(best_state["scale"])

    mesh_world_p3d = mesh_local.copy()
    world_vertices_p3d = best_state["verts_world"]
    mesh_world_p3d.vertices = world_vertices_p3d
    mesh_world_camera = mesh_world_p3d.copy()
    mesh_world_camera.vertices = world_vertices_p3d
    table_mesh_camera = make_table_mesh_camera(plane)

    optimized_mesh_ply = os.path.join(output_dir, "optimized_mesh_pytorch3d.ply")
    optimized_mesh_camera_ply = os.path.join(output_dir, "optimized_mesh_camera.ply")
    optimized_mesh_glb = os.path.join(output_dir, "optimized_mesh_camera.glb")
    table_mesh_camera_ply = os.path.join(output_dir, "table_camera.ply")
    table_mesh_glb = os.path.join(output_dir, "table_camera.glb")
    mesh_world_p3d.export(optimized_mesh_ply)
    mesh_world_camera.export(optimized_mesh_camera_ply)
    mesh_world_camera.export(optimized_mesh_glb)
    table_mesh_camera.export(table_mesh_camera_ply)
    table_mesh_camera.export(table_mesh_glb)
    scene_glb = export_scene_bundle(mesh_world_camera, table_mesh_camera, output_dir)
    alignment_best_step_path = os.path.join(output_dir, "alignment_best_step_0000.ply")
    depth_points_camera = sample_pointmap_for_alignment(
        pointmap,
        plane=plane,
        anchor_point_pytorch3d=bottom_anchor.point_pytorch3d,
    )
    export_alignment_visualization_ply(
        alignment_best_step_path,
        depth_points_camera=depth_points_camera,
        table_mesh_camera=table_mesh_camera,
        fitted_mesh_camera=mesh_world_camera,
    )

    render_h, render_w = best_state["render_shape"]
    target_mask_np = best_state["target_mask_np"]
    rgb_resized = cv2.resize(
        rgb_image, (render_w, render_h), interpolation=cv2.INTER_AREA
    )
    overlay = create_overlay(rgb_resized, best_state["alpha"], target_mask_np)
    overlay_path = os.path.join(output_dir, "overlay.png")
    Image.fromarray(overlay).save(overlay_path)

    mesh_center_camera = (
        best_state["mesh_center_local"] * scale_value
    ) @ rotation_np.T + translation_np
    axis_world = best_state["axis_local"] @ rotation_np.T
    axis_world = axis_world / (np.linalg.norm(axis_world) + 1e-8)
    axis_world_camera = axis_world
    support_center_camera = (
        best_state["support_center_local"] * scale_value
    ) @ rotation_np.T + translation_np
    optimized_axis_vis = draw_axis_visualization(
        rgb_image=rgb_image,
        intrinsics=intrinsics,
        center_camera=mesh_center_camera,
        axis_camera=axis_world_camera,
        support_camera=support_center_camera,
        support_pixels_xy=bottom_anchor.support_pixels_xy,
        sampled_pixels_xy=bottom_anchor.sampled_pixels_xy,
        sampled_points_camera=bottom_anchor.sampled_points_camera,
    )
    optimized_axis_visualization_path = os.path.join(
        output_dir, "optimized_axis_estimate.png"
    )
    Image.fromarray(optimized_axis_vis).save(optimized_axis_visualization_path)

    bottom_depth_debug = rgb_image.copy()
    for u, v in np.round(bottom_anchor.support_pixels_xy).astype(int):
        cv2.circle(bottom_depth_debug, (int(u), int(v)), 2, (0, 255, 0), -1)
    for u, v in np.round(bottom_anchor.sampled_pixels_xy).astype(int):
        cv2.circle(bottom_depth_debug, (int(u), int(v)), 2, (0, 140, 255), -1)
    anchor_uv = project_camera_points_to_pixels(
        bottom_anchor.point_camera.reshape(1, 3), intrinsics
    )[0]
    cv2.circle(
        bottom_depth_debug,
        tuple(np.round(anchor_uv).astype(int).tolist()),
        7,
        (255, 0, 255),
        -1,
    )
    bottom_depth_debug_path = os.path.join(output_dir, "bottom_depth_anchor_debug.png")
    Image.fromarray(bottom_depth_debug).save(bottom_depth_debug_path)

    rotation_t = torch.from_numpy(rotation_np).unsqueeze(0)
    quat_wxyz = matrix_to_quaternion(rotation_t)[0].detach().cpu().numpy().tolist()

    row_major_linear = LOCAL_TO_PYTORCH3D @ (scale_value * rotation_np.T)
    camera_transform = np.eye(4, dtype=np.float32)
    camera_transform[:3, :3] = row_major_linear
    camera_transform[3, :3] = translation_np

    camera_convention_transform = np.eye(4, dtype=np.float32)
    camera_convention_transform[:3, :3] = row_major_linear @ PYTORCH3D_TO_CAMERA
    camera_convention_transform[3, :3] = translation_np @ PYTORCH3D_TO_CAMERA

    result = GlassPoseResult(
        plane_normal_pytorch3d=plane.normal.tolist(),
        plane_offset_pytorch3d=float(plane.offset),
        plane_centroid_pytorch3d=plane.centroid.tolist(),
        contact_point_pytorch3d=contact_point.tolist(),
        contact_point_camera=contact_point.tolist(),
        uniform_scale=scale_value,
        rotation_quaternion_wxyz=quat_wxyz,
        translation_pytorch3d=translation_np.tolist(),
        translation_camera=translation_np.tolist(),
        silhouette_iou=float(1.0 - best_state["loss_iou"]),
        mask_mse=float(best_state["loss_mask"]),
        axis_alignment_cosine=float(np.dot(axis_world, plane.normal)),
        min_plane_distance=float(best_state["min_plane_distance"]),
        camera_transform_row_major=camera_transform.tolist(),
        camera_convention_transform_row_major=camera_convention_transform.tolist(),
        optimized_mesh_ply=optimized_mesh_ply,
        optimized_mesh_camera_ply=optimized_mesh_camera_ply,
        optimized_mesh_glb=optimized_mesh_glb,
        table_mesh_camera_ply=table_mesh_camera_ply,
        table_mesh_glb=table_mesh_glb,
        scene_glb=scene_glb,
        overlay_path=overlay_path,
        axis_visualization_path=best_state["axis_visualization_path"],
        optimized_axis_visualization_path=optimized_axis_visualization_path,
        overlay_sequence_dir=overlay_sequence_dir,
        bottom_depth_debug_path=bottom_depth_debug_path,
        bottom_depth_anchor_camera=bottom_anchor.point_camera.tolist(),
        bottom_depth_search_offset_px=float(bottom_anchor.mean_search_offset_px),
    )

    with open(os.path.join(output_dir, "pose_result.json"), "w", encoding="utf-8") as f:
        payload = asdict(result)
        payload["alignment_sequence_dir"] = alignment_sequence_dir
        payload["alignment_best_step_ply"] = (
            best_state.get("alignment_best_step_path") or alignment_best_step_path
        )
        payload["initial_overlay_path"] = best_state.get("initial_overlay_path")
        payload["scale_search_overlay_path"] = best_state.get(
            "scale_search_overlay_path"
        )
        payload["optimization_best_step"] = best_state.get("optimization_best_step")
        payload["optimization_best_loss"] = best_state.get("optimization_best_loss")
        payload["geometric_initial_scale"] = best_state.get("geometric_initial_scale")
        payload["optimization_initial_scale"] = best_state.get(
            "optimization_initial_scale"
        )
        payload["optimization_steps_run"] = best_state.get("optimization_steps_run")
        payload["refinement_options"] = options
        payload["table_plane_source"] = "base_reference" if reference is not None else "depth_ransac"
        if reference is not None:
            payload["table_plane_initialization_audit"] = best_state["table_plane_initialization_audit"]
        payload["axis_estimation"] = best_state.get("axis_estimation")
        payload["main_axis_camera"] = axis_world_camera.tolist()
        payload["main_axis_origin_camera"] = mesh_center_camera.tolist()
        payload["axis_direction_selection"] = best_state.get("axis_direction_selection")
        if options["axis_direction_policy"] in {
            "support_geometry",
            "audit_geometry",
        } and best_state["axis_direction_selection"]["evidence"].get("reliable"):
            from language_affordance_grasp.pose.axes import directed_support_alignment

            signed_alignment = directed_support_alignment(
                rotation_np,
                best_state["axis_direction_selection"]["evidence"][
                    "inward_normal_local"
                ],
                plane.normal,
            )
            payload["orientation_validation"] = {
                "valid": signed_alignment > 0.25,
                "signed_support_alignment_cosine": signed_alignment,
                "directed_support_angle_deg": float(
                    np.degrees(np.arccos(np.clip(signed_alignment, -1.0, 1.0)))
                ),
            }
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return result
