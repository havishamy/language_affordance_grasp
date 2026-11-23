下面这份可以直接作为 **Codex implementation spec** 使用。我会把论文里明确写到的内容和需要工程补全的部分分开。论文明确说：GLOVER 输出的是连续 2D affordance probability map，不是 binary mask；然后把 visual affordance 通过 RGB-D 相机内参投影到 stereo/3D affordance space；再做 voxel down-sampling、DBSCAN cluster filtering、superquadric recovery；最后把 gripper 建模为 ellipsoid，通过非线性约束优化让 gripper ellipsoid 和 affordance superquadric 对齐，从而得到 7D gripper pose。

---

# GLOVER AGE Module Implementation Spec

## 0. Goal

Implement the **Affordance-Aware Grasping Estimation, AGE** module.

Input:

```python
rgb: np.ndarray              # [H, W, 3], RGB image
depth: np.ndarray            # [H, W], depth aligned with RGB
aff_map: np.ndarray          # [H, W], continuous affordance probability in [0, 1]
intrinsics: CameraIntrinsics # fx, fy, cx, cy
T_base_cam: np.ndarray       # [4, 4], camera-to-robot-base transform
gripper_model: GripperModel  # ellipsoid radii and constraints
```

Output:

```python
grasp_pose: GraspPose
# position in robot base frame: [x, y, z]
# orientation quaternion: [qx, qy, qz, qw]
```

High-level pipeline:

```text
2D visual affordance map
    ↓ project with RGB-D intrinsics
weighted 3D affordance point cloud
    ↓ voxel downsample
downsampled weighted point cloud
    ↓ DBSCAN
filtered high-affordance clusters
    ↓ superquadric recovery
affordance superquadric A
    ↓ gripper ellipsoid fitting / alignment
optimized gripper pose
```

The paper’s Figure 2 explicitly summarizes this AGE path as: voxel down-sampled point cloud → DBSCAN denoising/clustering → recover superquadric A → model gripper as ellipsoid G → estimate grasp pose by aligning A and G.

---

# 1. Data Structures

```python
from dataclasses import dataclass
import numpy as np


@dataclass
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    depth_scale: float = 1.0  # e.g. 0.001 if depth is in millimeters


@dataclass
class WeightedPointCloud:
    points: np.ndarray   # [N, 3]
    weights: np.ndarray  # [N], affordance weights in [0, 1]


@dataclass
class SuperquadricParams:
    center: np.ndarray       # [3]
    rotation: np.ndarray     # [3, 3], local-to-world rotation
    scales: np.ndarray       # [3], a1, a2, a3, all positive
    epsilons: np.ndarray     # [2], eps1, eps2, all positive


@dataclass
class GripperModel:
    ellipsoid_radii: np.ndarray  # [3], rx, ry, rz
    workspace_min: np.ndarray    # [3]
    workspace_max: np.ndarray    # [3]
    table_z: float | None = None
    safety_margin: float = 0.01


@dataclass
class GraspPose:
    position: np.ndarray      # [3]
    quaternion: np.ndarray    # [4], qx, qy, qz, qw
    score: float
```

---

# 2. Step 1: Project 2D Affordance Map into 3D

The 2D affordance map is continuous. Each pixel has a probability-like value:

```text
aff_map[v, u] = how likely this image location is grasp-affordable
```

The paper emphasizes that affordance is represented as a continuous probability map rather than a binary segmentation mask.

For every pixel `(u, v)` with valid depth and sufficiently high affordance weight:

```python
z = depth[v, u] * depth_scale
x = (u - cx) * z / fx
y = (v - cy) * z / fy
```

This gives a 3D point in camera frame:

```python
p_cam = [x, y, z]
```

Then transform it into robot base frame:

```python
p_base = T_base_cam @ [x, y, z, 1]
```

Implementation:

```python
def project_affordance_to_3d(
    depth: np.ndarray,
    aff_map: np.ndarray,
    intr: CameraIntrinsics,
    T_base_cam: np.ndarray,
    aff_threshold: float = 0.2,
    max_points: int | None = 20000,
) -> WeightedPointCloud:
    """
    Convert 2D affordance map + aligned depth into weighted 3D affordance point cloud.

    Returns:
        points: [N, 3], in robot base frame
        weights: [N], corresponding affordance probabilities
    """
    assert depth.shape == aff_map.shape

    H, W = depth.shape

    valid = np.isfinite(depth) & (depth > 0) & np.isfinite(aff_map)
    valid &= aff_map >= aff_threshold

    vs, us = np.where(valid)
    if len(us) == 0:
        raise ValueError("No valid affordance-depth pixels found.")

    weights = aff_map[vs, us].astype(np.float64)
    z = depth[vs, us].astype(np.float64) * intr.depth_scale

    x = (us.astype(np.float64) - intr.cx) * z / intr.fx
    y = (vs.astype(np.float64) - intr.cy) * z / intr.fy

    pts_cam = np.stack([x, y, z], axis=1)

    ones = np.ones((pts_cam.shape[0], 1), dtype=np.float64)
    pts_h = np.concatenate([pts_cam, ones], axis=1)
    pts_base = (T_base_cam @ pts_h.T).T[:, :3]

    # Optional: limit point count by keeping top affordance points.
    if max_points is not None and pts_base.shape[0] > max_points:
        idx = np.argsort(weights)[-max_points:]
        pts_base = pts_base[idx]
        weights = weights[idx]

    return WeightedPointCloud(points=pts_base, weights=weights)
```

Important engineering notes:

```text
1. depth must be aligned with RGB.
2. aff_map must be resized to depth resolution if model output size differs.
3. invalid depth pixels must be removed.
4. For transparent objects, raw depth may be incomplete; this module assumes a valid depth or fused/completed depth is available.
```

---

# 3. Step 2: Voxel Downsampling with Affordance Weights

The paper says AGE first uses voxel down-sampling before DBSCAN clustering.

Reason:

```text
Raw projected affordance points can be dense, noisy, and redundant.
Voxel downsampling reduces computation and smooths local noise.
```

For each voxel:

```text
voxel index = floor(point / voxel_size)
```

Aggregate:

```text
voxel point = weighted average of points inside voxel
voxel weight = mean or max affordance weight inside voxel
```

Recommended:

```text
point = weighted centroid
weight = max weight or mean weight
```

For grasp affordance, `max` keeps sharp high-confidence local evidence; `mean` is smoother. Use `max` initially.

```python
def voxel_downsample_weighted(
    cloud: WeightedPointCloud,
    voxel_size: float = 0.005,
    weight_mode: str = "max",
) -> WeightedPointCloud:
    """
    Voxel downsample weighted point cloud.

    Args:
        voxel_size: in meters, e.g. 0.003 ~ 0.01 for tabletop RGB-D
        weight_mode: "max" or "mean"
    """
    pts = cloud.points
    w = cloud.weights

    if pts.shape[0] == 0:
        raise ValueError("Empty point cloud.")

    voxel_idx = np.floor(pts / voxel_size).astype(np.int64)

    voxel_dict = {}
    for i, key in enumerate(map(tuple, voxel_idx)):
        if key not in voxel_dict:
            voxel_dict[key] = []
        voxel_dict[key].append(i)

    new_pts = []
    new_w = []

    for inds in voxel_dict.values():
        inds = np.asarray(inds, dtype=np.int64)
        local_pts = pts[inds]
        local_w = w[inds]

        # weighted centroid
        denom = np.sum(local_w) + 1e-8
        centroid = np.sum(local_pts * local_w[:, None], axis=0) / denom

        if weight_mode == "max":
            weight = float(np.max(local_w))
        elif weight_mode == "mean":
            weight = float(np.mean(local_w))
        else:
            raise ValueError(f"Unknown weight_mode: {weight_mode}")

        new_pts.append(centroid)
        new_w.append(weight)

    return WeightedPointCloud(
        points=np.asarray(new_pts, dtype=np.float64),
        weights=np.asarray(new_w, dtype=np.float64),
    )
```

---

# 4. Step 3: DBSCAN Clustering and Noise Filtering

The paper says projected stereo affordance may contain multiple clusters, so they use DBSCAN and discard clusters with low mean affordance weights.

DBSCAN motivation:

```text
Affordance map may activate several disconnected regions.
Depth noise may create isolated 3D outliers.
DBSCAN separates dense 3D regions and labels sparse points as noise.
```

Cluster filtering criteria:

```text
1. Remove DBSCAN label = -1.
2. Remove clusters with too few points.
3. Remove clusters whose mean affordance weight is too low.
4. Choose best cluster by:
   score = mean_weight * log(num_points + 1)
   or score = total_weight
```

Implementation:

```python
from sklearn.cluster import DBSCAN


def cluster_and_filter_affordance(
    cloud: WeightedPointCloud,
    eps: float = 0.02,
    min_samples: int = 10,
    min_cluster_points: int = 30,
    min_mean_weight: float = 0.25,
    keep_top_k: int = 1,
) -> list[WeightedPointCloud]:
    """
    Cluster weighted affordance point cloud with DBSCAN.

    Args:
        eps: DBSCAN spatial radius in meters.
        min_samples: DBSCAN minimum density.
        min_cluster_points: discard clusters smaller than this.
        min_mean_weight: discard clusters with low mean affordance.
        keep_top_k: keep top K clusters by score.

    Returns:
        list of filtered WeightedPointCloud clusters.
    """
    pts = cloud.points
    w = cloud.weights

    if pts.shape[0] < min_cluster_points:
        raise ValueError("Too few points before DBSCAN.")

    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(pts)

    clusters = []
    for lab in sorted(set(labels)):
        if lab == -1:
            continue

        inds = np.where(labels == lab)[0]
        if len(inds) < min_cluster_points:
            continue

        mean_w = float(np.mean(w[inds]))
        if mean_w < min_mean_weight:
            continue

        cluster = WeightedPointCloud(points=pts[inds], weights=w[inds])
        score = mean_w * np.log(len(inds) + 1.0)
        clusters.append((score, cluster))

    if not clusters:
        raise ValueError("No valid affordance cluster after DBSCAN filtering.")

    clusters.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in clusters[:keep_top_k]]
```

Recommended initial parameters:

```python
voxel_size = 0.005       # 5 mm
dbscan_eps = 0.02        # 2 cm
dbscan_min_samples = 10
min_cluster_points = 30
min_mean_weight = 0.25
```

For small tabletop tools:

```text
eps: 1~3 cm
voxel_size: 3~8 mm
```

For larger objects:

```text
eps: 3~6 cm
voxel_size: 1~2 cm
```

---

# 5. Step 4: Superquadric Recovery from Filtered 3D Affordance

The paper reconstructs a superquadric from the filtered stereo affordance point cloud. It denotes this affordance superquadric as `A`, and optimizes an 11D parameter vector λ to align `N` weighted 3D affordance points with the superquadric surface.

Use an 11D parameterization:

```text
λ_A =
[
    center_x, center_y, center_z,      # 3
    rot_x, rot_y, rot_z,               # 3, rotation vector or Euler
    scale_x, scale_y, scale_z,         # 3
    epsilon_1, epsilon_2               # 2
]
Total: 11
```

## 5.1 Superquadric inside-outside function

Use standard superellipsoid inside-outside function.

Given world point `p`, transform to superquadric local frame:

```python
q = R.T @ (p - center)
x, y, z = q
```

Then define:

```text
F(q) =
(
    ( |x / a1|^(2 / eps2) + |y / a2|^(2 / eps2) )^(eps2 / eps1)
    + |z / a3|^(2 / eps1)
)
```

Surface condition:

```text
F(q) = 1
```

Interpretation:

```text
F(q) < 1  point is inside superquadric
F(q) = 1  point is on surface
F(q) > 1  point is outside
```

Implementation:

```python
from scipy.spatial.transform import Rotation as R


def superquadric_F(
    points: np.ndarray,
    params: SuperquadricParams,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Compute inside-outside function F for points.

    Args:
        points: [N, 3] world points
        params: superquadric parameters

    Returns:
        F: [N]
    """
    c = params.center
    Rot = params.rotation
    a1, a2, a3 = np.maximum(params.scales, eps)
    e1, e2 = np.maximum(params.epsilons, eps)

    q = (Rot.T @ (points - c).T).T
    x = np.abs(q[:, 0] / a1) + eps
    y = np.abs(q[:, 1] / a2) + eps
    z = np.abs(q[:, 2] / a3) + eps

    term_xy = (x ** (2.0 / e2) + y ** (2.0 / e2)) ** (e2 / e1)
    term_z = z ** (2.0 / e1)

    return term_xy + term_z
```

## 5.2 Weighted fitting objective

The paper’s fitting objective is essentially:

```text
min over λ_A:
    Σ_i ( W_i * sqrt(λ_V) * (F(a_i, λ_A) - 1) )^2
    + β_V(λ_A)
```

where:

```text
a_i = 3D affordance point
W_i = affordance weight
F(a_i, λ_A) - 1 = inside-outside residual
λ_V = volume coefficient discouraging excessive expansion
β_V(λ_A) = volume penalty for robustness to noisy point clouds
```

The paper does not give full implementation details for `λ_V` and `β_V`, so implement them as practical regularizers:

```python
volume = scale_x * scale_y * scale_z
volume_penalty = beta_volume * volume
scale_prior_penalty = beta_scale * ||log(scales / init_scales)||^2
```

Recommended practical objective:

```text
residual_i = sqrt(W_i) * (F(a_i, λ_A) - 1)

loss =
    mean(residual_i^2)
    + beta_volume * volume
    + beta_scale_prior * ||log(scales / init_scales)||^2
    + beta_eps_prior * ||log(epsilons / [1, 1])||^2
```

## 5.3 Initialization using weighted PCA

This is important. Nonlinear superquadric fitting is sensitive to initialization.

Initialize:

```text
center = weighted centroid
rotation = PCA eigenvectors of weighted covariance
scales = half extents in PCA local frame
epsilons = [1.0, 1.0]  # ellipsoid-like initial shape
```

```python
def init_superquadric_from_pca(cloud: WeightedPointCloud) -> SuperquadricParams:
    pts = cloud.points
    w = cloud.weights.astype(np.float64)
    w = w / (np.sum(w) + 1e-8)

    center = np.sum(pts * w[:, None], axis=0)

    X = pts - center
    Cov = (X * w[:, None]).T @ X

    eigvals, eigvecs = np.linalg.eigh(Cov)
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]

    # Ensure right-handed rotation.
    if np.linalg.det(eigvecs) < 0:
        eigvecs[:, -1] *= -1

    local = (eigvecs.T @ X.T).T
    min_local = np.percentile(local, 5, axis=0)
    max_local = np.percentile(local, 95, axis=0)
    scales = 0.5 * (max_local - min_local)
    scales = np.maximum(scales, 0.01)

    return SuperquadricParams(
        center=center,
        rotation=eigvecs,
        scales=scales,
        epsilons=np.array([1.0, 1.0], dtype=np.float64),
    )
```

## 5.4 Optimize superquadric with scipy least_squares

Use rotation vector for optimization.

```python
from scipy.optimize import least_squares


def pack_superquadric(params: SuperquadricParams) -> np.ndarray:
    rotvec = R.from_matrix(params.rotation).as_rotvec()
    log_scales = np.log(params.scales)
    log_eps = np.log(params.epsilons)
    return np.concatenate([params.center, rotvec, log_scales, log_eps])


def unpack_superquadric(x: np.ndarray) -> SuperquadricParams:
    center = x[0:3]
    rotvec = x[3:6]
    scales = np.exp(x[6:9])
    epsilons = np.exp(x[9:11])

    return SuperquadricParams(
        center=center,
        rotation=R.from_rotvec(rotvec).as_matrix(),
        scales=scales,
        epsilons=epsilons,
    )


def fit_superquadric(
    cloud: WeightedPointCloud,
    beta_volume: float = 1e-3,
    beta_scale_prior: float = 1e-2,
    beta_eps_prior: float = 1e-3,
    max_nfev: int = 300,
) -> SuperquadricParams:
    """
    Fit affordance superquadric A to weighted 3D affordance points.
    """
    init = init_superquadric_from_pca(cloud)
    x0 = pack_superquadric(init)

    pts = cloud.points
    weights = cloud.weights
    weights = weights / (np.max(weights) + 1e-8)

    init_log_scales = np.log(init.scales)
    init_log_eps = np.log(np.array([1.0, 1.0]))

    def residual_fn(x: np.ndarray) -> np.ndarray:
        p = unpack_superquadric(x)
        F_val = superquadric_F(pts, p)

        data_res = np.sqrt(weights + 1e-6) * (F_val - 1.0)

        scales = np.exp(x[6:9])
        epsilons = np.exp(x[9:11])
        volume = np.prod(scales)

        # Convert regularization terms into residuals for least_squares.
        volume_res = np.array([np.sqrt(beta_volume) * volume])
        scale_res = np.sqrt(beta_scale_prior) * (x[6:9] - init_log_scales)
        eps_res = np.sqrt(beta_eps_prior) * (x[9:11] - init_log_eps)

        return np.concatenate([data_res, volume_res, scale_res, eps_res])

    # Bounds:
    # center unbounded;
    # rotation vector mildly bounded;
    # scales between 2 mm and 50 cm;
    # epsilons between 0.2 and 2.5.
    lower = np.array([
        -np.inf, -np.inf, -np.inf,
        -np.pi, -np.pi, -np.pi,
        np.log(0.002), np.log(0.002), np.log(0.002),
        np.log(0.2), np.log(0.2),
    ])
    upper = np.array([
        np.inf, np.inf, np.inf,
        np.pi, np.pi, np.pi,
        np.log(0.5), np.log(0.5), np.log(0.5),
        np.log(2.5), np.log(2.5),
    ])

    result = least_squares(
        residual_fn,
        x0,
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=0.1,
        max_nfev=max_nfev,
    )

    return unpack_superquadric(result.x)
```

---

# 6. Step 5: Model the Gripper as an Ellipsoid

The paper says the gripper is similarly denoted as an ellipsoid surface `G`; the gripper pose is a 7D vector:

```text
x = [xg, yg, zg, qx, qy, qz, qw]
```

where translation is gripper position and quaternion is gripper orientation. The goal is to find a pose where gripper ellipsoid `G` aligns with affordance superquadric `A`, subject to reachability and safety constraints.

Implementation idea:

```text
Approximate the gripper’s effective contact region / palm-finger swept volume as an ellipsoid.
Sample L points on the ellipsoid surface.
Transform these points by candidate gripper pose.
Use only the closest half of the ellipsoid surface to the affordance superquadric.
Minimize how far those sampled points are from the superquadric surface.
```

## 6.1 Sample ellipsoid surface points

Ellipsoid local equation:

```text
(x / rx)^2 + (y / ry)^2 + (z / rz)^2 = 1
```

Sample points:

```python
def sample_ellipsoid_surface(
    radii: np.ndarray,
    num_theta: int = 16,
    num_phi: int = 16,
) -> np.ndarray:
    """
    Sample points on local ellipsoid surface.

    Local gripper frame convention:
        +Z or -Z can be chosen as approach axis.
        The implementation should document the chosen convention.
    """
    rx, ry, rz = radii

    points = []
    for i in range(num_theta):
        theta = 2.0 * np.pi * i / num_theta
        for j in range(1, num_phi):
            phi = np.pi * j / num_phi

            x = rx * np.sin(phi) * np.cos(theta)
            y = ry * np.sin(phi) * np.sin(theta)
            z = rz * np.cos(phi)

            points.append([x, y, z])

    return np.asarray(points, dtype=np.float64)
```

## 6.2 Transform gripper ellipsoid points by pose

For optimization stability, optimize 6D pose:

```text
pose variable = [tx, ty, tz, rx, ry, rz]
```

where `[rx, ry, rz]` is rotation vector. Convert to quaternion at the end.

```python
def transform_points_by_pose(
    local_points: np.ndarray,
    pose6: np.ndarray,
) -> np.ndarray:
    t = pose6[0:3]
    rotvec = pose6[3:6]
    Rot = R.from_rotvec(rotvec).as_matrix()
    return (Rot @ local_points.T).T + t
```

---

# 7. Step 6: Select the Closest Half of the Gripper Ellipsoid

The paper says the sampled points `p_i^x` are from the **closest half** of the gripper ellipsoid `G`. This is used to prevent the gripper from penetrating the object, because only the nearest portion of `G` approaches `A`.

Practical implementation:

```text
For a candidate pose:
1. Transform all ellipsoid surface samples to world.
2. Compute distance proxy to affordance superquadric.
3. Keep the half with smallest distance.
```

Simpler robust method:

```python
def select_closest_half_to_superquadric(
    world_points: np.ndarray,
    affordance_sq: SuperquadricParams,
) -> np.ndarray:
    """
    Select half of ellipsoid points closest to superquadric surface.
    """
    F_val = superquadric_F(world_points, affordance_sq)
    surface_residual = np.abs(F_val - 1.0)

    k = max(1, world_points.shape[0] // 2)
    idx = np.argsort(surface_residual)[:k]

    return world_points[idx]
```

Alternative if gripper approach axis is known:

```text
Use the front hemisphere in gripper local frame, e.g. local z < 0.
This is physically cleaner if your gripper convention is fixed.
```

For first implementation, use `closest half by |F - 1|`.

---

# 8. Step 7: Grasp Pose Optimization

The paper formulates pose estimation as nonlinear constrained optimization:

```text
x_hat = argmin_x Σ_i (F(p_i^x, λ_A) - 1)^2
subject to C_i(...) > 0
```

where `p_i^x` are sampled from the closest half of the gripper ellipsoid under pose `x`. Constraints ensure safe poses, such as avoiding self-collision and environmental collision.

## 8.1 Practical objective

Use:

```text
loss =
    surface_alignment_loss
    + workspace_penalty
    + table_collision_penalty
    + pose_prior_penalty
```

Surface alignment:

```text
surface_alignment_loss =
    mean((F_A(p_i^x) - 1)^2)
```

Penalties:

```text
workspace_penalty:
    gripper center must be inside robot workspace

table_collision_penalty:
    sampled gripper points should be above table_z + margin

pose_prior_penalty:
    avoid huge deviation from initial grasp pose
```

## 8.2 Initialize gripper pose

A good initialization is critical.

Use fitted superquadric:

```text
grasp center init = superquadric center
approach direction = one principal axis of superquadric
orientation init = align gripper approach axis with surface normal / principal direction
```

Simple version:

```text
translation = superquadric center
rotation = superquadric rotation
```

Then try multiple candidate rotations around the affordance superquadric principal axes, and optimize each.

```python
def initial_pose_from_superquadric(sq: SuperquadricParams) -> np.ndarray:
    """
    Return pose6 = [tx, ty, tz, rotvec_x, rotvec_y, rotvec_z].
    """
    t = sq.center.copy()
    rotvec = R.from_matrix(sq.rotation).as_rotvec()
    return np.concatenate([t, rotvec])
```

## 8.3 Optimization implementation

```python
from scipy.optimize import minimize


def workspace_penalty(t: np.ndarray, gripper: GripperModel) -> float:
    lower_violation = np.maximum(gripper.workspace_min - t, 0.0)
    upper_violation = np.maximum(t - gripper.workspace_max, 0.0)
    return float(np.sum(lower_violation ** 2) + np.sum(upper_violation ** 2))


def table_penalty(world_points: np.ndarray, gripper: GripperModel) -> float:
    if gripper.table_z is None:
        return 0.0

    min_allowed_z = gripper.table_z + gripper.safety_margin
    violation = np.maximum(min_allowed_z - world_points[:, 2], 0.0)
    return float(np.mean(violation ** 2))


def optimize_gripper_pose(
    affordance_sq: SuperquadricParams,
    gripper: GripperModel,
    init_pose6: np.ndarray | None = None,
    num_theta: int = 16,
    num_phi: int = 16,
) -> GraspPose:
    """
    Align gripper ellipsoid G with affordance superquadric A.
    """
    local_ellipsoid_pts = sample_ellipsoid_surface(
        gripper.ellipsoid_radii,
        num_theta=num_theta,
        num_phi=num_phi,
    )

    if init_pose6 is None:
        init_pose6 = initial_pose_from_superquadric(affordance_sq)

    init_pose6 = init_pose6.astype(np.float64)

    def objective(pose6: np.ndarray) -> float:
        world_pts_all = transform_points_by_pose(local_ellipsoid_pts, pose6)
        world_pts_close = select_closest_half_to_superquadric(
            world_pts_all,
            affordance_sq,
        )

        F_val = superquadric_F(world_pts_close, affordance_sq)
        align_loss = float(np.mean((F_val - 1.0) ** 2))

        t = pose6[0:3]
        ws_loss = workspace_penalty(t, gripper)
        tbl_loss = table_penalty(world_pts_all, gripper)

        # Mild pose prior for numerical stability.
        pose_prior = float(np.sum((pose6 - init_pose6) ** 2))

        return (
            align_loss
            + 100.0 * ws_loss
            + 100.0 * tbl_loss
            + 1e-3 * pose_prior
        )

    result = minimize(
        objective,
        init_pose6,
        method="BFGS",
        options={
            "maxiter": 200,
            "gtol": 1e-6,
        },
    )

    pose6 = result.x
    position = pose6[0:3]
    quat = R.from_rotvec(pose6[3:6]).as_quat()  # [qx, qy, qz, qw]

    return GraspPose(
        position=position,
        quaternion=quat,
        score=float(result.fun),
    )
```

For more physically valid constraints, replace BFGS with SLSQP and add explicit inequality constraints:

```text
workspace_min <= t <= workspace_max
min_z(gripper surface) >= table_z + margin
distance_to_obstacles >= margin
IK reachable == true
```

However, for first implementation, penalty-based optimization is easier and works as a prototype.

---

# 9. Full AGE Pipeline Function

```python
def estimate_affordance_aware_grasp(
    depth: np.ndarray,
    aff_map: np.ndarray,
    intr: CameraIntrinsics,
    T_base_cam: np.ndarray,
    gripper: GripperModel,
    aff_threshold: float = 0.2,
    voxel_size: float = 0.005,
    dbscan_eps: float = 0.02,
    dbscan_min_samples: int = 10,
) -> tuple[GraspPose, SuperquadricParams, WeightedPointCloud]:
    """
    Complete AGE pipeline.

    Returns:
        grasp_pose
        fitted_affordance_superquadric
        selected_affordance_cluster
    """

    # 1. Project 2D affordance to weighted 3D point cloud.
    cloud = project_affordance_to_3d(
        depth=depth,
        aff_map=aff_map,
        intr=intr,
        T_base_cam=T_base_cam,
        aff_threshold=aff_threshold,
    )

    # 2. Voxel downsample.
    cloud_ds = voxel_downsample_weighted(
        cloud,
        voxel_size=voxel_size,
        weight_mode="max",
    )

    # 3. DBSCAN cluster and filter.
    clusters = cluster_and_filter_affordance(
        cloud_ds,
        eps=dbscan_eps,
        min_samples=dbscan_min_samples,
        min_cluster_points=30,
        min_mean_weight=0.25,
        keep_top_k=1,
    )

    selected_cluster = clusters[0]

    # 4. Recover affordance superquadric A.
    affordance_sq = fit_superquadric(selected_cluster)

    # 5. Optimize gripper ellipsoid pose.
    init_pose6 = initial_pose_from_superquadric(affordance_sq)
    grasp_pose = optimize_gripper_pose(
        affordance_sq,
        gripper,
        init_pose6=init_pose6,
    )

    return grasp_pose, affordance_sq, selected_cluster
```

---

# 10. Recommended Debug Visualizations

Codex should implement debug visualization utilities.

## 10.1 Visualize projected affordance cloud

Show:

```text
points colored by affordance weight
```

Using Open3D:

```python
def colorize_weights(weights: np.ndarray) -> np.ndarray:
    w = weights
    w = (w - w.min()) / (w.max() - w.min() + 1e-8)
    colors = np.stack([w, 1.0 - w, np.zeros_like(w)], axis=1)
    return colors
```

## 10.2 Visualize DBSCAN clusters

Show:

```text
noise in gray
different clusters in different colors
selected cluster highlighted
```

## 10.3 Visualize fitted superquadric

Sample superquadric mesh points and render with affordance cloud.

## 10.4 Visualize gripper ellipsoid

Show:

```text
affordance point cloud
fitted superquadric A
optimized gripper ellipsoid G
gripper pose axis frame
```

---

# 11. Important Implementation Caveats

The paper describes the AGE algorithm at a high level but does not provide all low-level engineering choices, such as exact DBSCAN parameters, exact volume penalty form, exact gripper ellipsoid radii, or exact collision constraints. The spec above implements a faithful and practical version of the described method:

```text
Paper-defined core:
    2D affordance → 3D stereo affordance
    voxel downsample
    DBSCAN cluster filtering
    weighted superquadric recovery
    gripper as ellipsoid
    nonlinear constrained alignment optimization

Engineering choices added:
    weighted voxel aggregation
    PCA superquadric initialization
    standard superellipsoid inside-outside function
    practical volume/scale/epsilon regularization
    penalty-based safety constraints
    scipy optimization backend
```

---

# 12. Minimal Dependency List

```text
numpy
scipy
scikit-learn
open3d  # optional but recommended for visualization
```

Install:

```bash
pip install numpy scipy scikit-learn open3d
```

---

# 13. Final Codex Task Prompt

可以直接复制下面这段给 Codex：

```text
Implement an Affordance-Aware Grasping Estimation module based on the GLOVER AGE pipeline.

The module should take:
- aligned depth image [H, W]
- continuous 2D affordance probability map [H, W]
- camera intrinsics fx, fy, cx, cy, depth_scale
- camera-to-robot-base transform T_base_cam [4, 4]
- gripper model represented as an ellipsoid with radii [rx, ry, rz] and workspace/safety constraints

Implement the following pipeline:

1. Project 2D affordance into 3D:
   For each pixel (u, v) with valid depth and aff_map[v, u] >= threshold:
       z = depth[v, u] * depth_scale
       x = (u - cx) * z / fx
       y = (v - cy) * z / fy
       p_cam = [x, y, z]
       p_base = T_base_cam @ [x, y, z, 1]
       weight = aff_map[v, u]
   Return weighted point cloud.

2. Voxel downsample weighted point cloud:
   Use voxel index floor(point / voxel_size).
   For each voxel, output weighted centroid and max or mean affordance weight.

3. DBSCAN clustering:
   Cluster the downsampled 3D affordance points using DBSCAN.
   Remove noise label -1.
   Remove clusters with too few points.
   Remove clusters with low mean affordance weight.
   Choose best cluster by score = mean_weight * log(num_points + 1).

4. Superquadric recovery:
   Fit a superquadric A to the filtered weighted affordance cloud.
   Use 11D parameters:
       center [3]
       rotation vector [3]
       scales [3]
       epsilons [2]
   Use standard superellipsoid inside-outside function:
       F(q) =
       ((|x/a1|^(2/eps2) + |y/a2|^(2/eps2))^(eps2/eps1)
        + |z/a3|^(2/eps1))
   Surface is F = 1.
   Initialize center/rotation/scales with weighted PCA.
   Optimize with scipy.optimize.least_squares:
       residual_i = sqrt(weight_i) * (F(point_i) - 1)
   Add practical regularizers:
       volume penalty
       scale prior penalty
       epsilon prior penalty
   Use robust loss soft_l1.

5. Model gripper as ellipsoid G:
   Sample points on local ellipsoid:
       (x/rx)^2 + (y/ry)^2 + (z/rz)^2 = 1
   Candidate gripper pose is 6D during optimization:
       [tx, ty, tz, rotvec_x, rotvec_y, rotvec_z]
   Convert to quaternion after optimization.

6. Gripper pose optimization:
   Transform gripper ellipsoid samples by candidate pose.
   Select the closest half of the ellipsoid points to superquadric A using smallest |F_A(p) - 1|.
   Minimize:
       mean((F_A(p_close) - 1)^2)
       + workspace penalty
       + table collision penalty
       + small pose prior
   Use scipy.optimize.minimize.
   Output final GraspPose:
       position [3]
       quaternion [qx, qy, qz, qw]
       score

7. Add debug visualization utilities:
   - visualize weighted 3D affordance cloud
   - visualize DBSCAN clusters
   - visualize fitted superquadric
   - visualize optimized gripper ellipsoid and pose

Use clean dataclasses:
- CameraIntrinsics
- WeightedPointCloud
- SuperquadricParams
- GripperModel
- GraspPose

Write robust error handling:
- no valid depth-affordance pixels
- too few points after downsampling
- no valid DBSCAN cluster
- optimizer failure
```
