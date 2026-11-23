# 2D Affordance To 3D Grasp

这部分代码把外部提供的二维 `affordance map` 接到 `sam-3d-objects` 已经恢复出的三维模型和空间位姿后面，用来生成平行夹爪抓取位姿。

## 原理

前提是你已经有：

1. 物体的三维模型。
2. 物体在相机坐标系下的位姿。
3. 与该 RGB 图像对应的相机内参。
4. 同一张 RGB 上预测得到的二维 `affordance map`。

整体流程如下：

1. 在对齐后的物体表面采样三维点，并取每个点对应的表面法向。
2. 用相机内参把这些三维表面点重新投影回图像平面。
3. 在 `affordance map` 上对投影点做双线性采样，给每个三维表面点赋一个 affordance 分数。
4. 保留高分区域，在其局部邻域内做切平面 PCA，估计抓取接触区域的主方向。
5. 用表面法向定义夹爪接近方向，用局部主方向定义手指轴，再由叉乘得到闭合方向。
6. 在闭合方向上估计物体局部厚度，得到平行夹爪开口宽度。
7. 过滤掉超出夹爪几何限制、局部支撑不足或前向碰撞风险过高的候选，输出得分最高的抓取位姿。

## 坐标约定

新模块默认直接消费 `recover_glass_pose.py` 输出的 `optimized_mesh_camera.ply`，因此输出的抓取位姿也在相机坐标系下。

- `center_camera`: 夹爪闭合中心。
- `approach_axis_camera`: 夹爪接近方向。
- `closing_axis_camera`: 两指闭合方向。
- `finger_axis_camera`: 手指长度展开方向。
- `rotation_matrix_camera`: 以上三个单位轴组成的旋转矩阵，列向量依次为 `closing / finger / approach`。

## 输出

运行后会在输出目录下生成：

- `grasp_result.json`: 抓取候选与最佳抓取。
- `affordance_points_camera.ply`: 带 affordance 着色的三维表面点。
- `best_gripper_camera.glb`: 最优平行夹爪示意模型。
- `best_grasp_overlay.png`: 可选，最佳抓取在原图上的投影。

## 运行方式

```bash
python project_affordance_grasp.py \
  --affordance path/to/affordance.npy \
  --intrinsics-json path/to/intrinsics.json \
  --pose-result path/to/pose_result.json \
  --rgb path/to/rgb.png \
  --output-dir path/to/grasp_output
```

如果你已经知道要使用的对齐后网格，也可以不传 `--pose-result`，直接传：

```bash
python project_affordance_grasp.py \
  --affordance path/to/affordance.png \
  --intrinsics-json path/to/intrinsics.json \
  --mesh path/to/optimized_mesh_camera.ply \
  --output-dir path/to/grasp_output
```

## 当前实现的假设与限制

- 当前实现针对平行夹爪，不是多指灵巧手。
- 夹爪拟合是几何启发式，不是基于力闭合或物理仿真。
- 二维 affordance 只会被提升到当前可见表面；被遮挡背面不会直接获得分数。
- 如果物体表面法向质量较差，或者网格存在较大噪声，抓取轴估计会受影响。
- 目前没有接入机械臂逆解和碰撞场景图，只输出物体坐标附近的局部抓取位姿。
