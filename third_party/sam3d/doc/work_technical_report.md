# SAM3D 透明物体位姿恢复与任务感知抓取技术报告

## 1. 工作概述

本阶段工作围绕 `sam-3d-objects` 项目展开，目标是在 SAM3D 单图三维重建能力的基础上，构建一个面向桌面透明/玻璃类物体的三维位姿恢复、尺度与深度对齐、点云/网格导出、以及任务感知 affordance 抓取规划的完整实验链路。

原始 SAM3D Objects 模型能够根据 RGB 图像和目标 mask 生成物体的完整 3D mesh，但该 mesh 默认缺少真实相机坐标系下的度量尺度、桌面接触关系和可直接用于机器人抓取的空间位姿。本工作主要补齐了从“单物体生成模型”到“机器人可用三维表示”的中间层，包括：

1. 利用 RGB-D、目标 mask、相机内参和 SAM3D 输出 mesh，恢复物体在相机坐标系下的桌面对齐位姿。
2. 针对玻璃/透明物体深度不稳定的问题，引入基于桌面深度锚点的 bottom anchor 初始化。
3. 通过 differentiable silhouette rendering 优化尺度、绕桌面法线 yaw、桌面平面内位置，并记录完整优化 trace。
4. 导出对齐后的物体 mesh、桌面 mesh、组合 mesh 和组合 point cloud，为 GraspNet 或后续机器人模块提供输入。
5. 实现 2D affordance map 到 3D mesh 表面的提升，并基于局部几何生成平行夹爪抓取候选。
6. 分析当前 open-loop 几何抓取链路的局限，并提出与 residual RL、VLA 和 object-centric world model 结合的后续路线。

核心代码集中在：

- `sam3d_objects/pipeline/glass_pose_recovery.py`
- `recover_glass_pose_notable_graspnet.py`
- `sam3d_objects/pipeline/affordance_grasp.py`
- `project_affordance_grasp.py`
- `doc/affordance_grasp.md`

代表性实验输出目录包括：

- `fit_case5/debug_iter/`
- `fit_case5/depth_scale/`

其中 `depth_scale` 是在尺度和深度优化参数改进后的实验结果。

## 2. 技术背景与问题定义

### 2.1 SAM3D 输出的局限

SAM3D Objects 生成的 mesh 具有完整形状和纹理，但直接用于机器人任务时存在几个关键缺口：

- 生成 mesh 的尺度不一定与真实物理尺度一致。
- mesh 坐标系是局部坐标系，不直接对应相机坐标或机器人坐标。
- 单图生成不保证物体底部与桌面几何接触一致。
- 透明物体的深度图可能缺失或噪声较大，不能直接从物体区域 depth 得到可靠 3D 点云。
- 即使获得 mesh 和 pose，仍需根据任务语义选择合适的交互区域和夹爪位姿。

因此，本项目的实际问题可以定义为：

> 给定 RGB 图像、深度图、目标 mask、相机内参和 SAM3D mesh，恢复一个具有真实尺度、桌面接触约束和相机坐标表达的 3D 物体模型，并进一步根据 affordance 生成适用于平行夹爪的抓取候选。

### 2.2 透明物体场景的特殊性

本工作重点关注玻璃杯等透明/反光物体。这类对象对机器人感知和抓取尤其困难：

- RGB-D 相机在透明区域容易出现无效深度或错误深度。
- 物体 mask 可以比较准确，但 mask 本身只提供 2D 投影轮廓。
- 真实支撑深度通常不在物体内部，而在物体底部附近的桌面区域。
- 抓取成功高度依赖尺度、深度、桌面接触和夹爪宽度。

因此，本工作没有直接使用物体 mask 内部的 depth 估计物体 3D，而是采用“桌面拟合 + 底部 anchor + silhouette 优化”的方式恢复物体位姿。

## 3. 总体 Pipeline

整体流程如下：

```text
RGB image + depth image + object mask + intrinsics
        ↓
SAM3D inference
        ↓
SAM3D object mesh / glb
        ↓
Depth backprojection and table plane fitting
        ↓
Bottom table-depth anchor estimation
        ↓
Mesh axis estimation and upright alignment
        ↓
Differentiable silhouette optimization
        ↓
Camera-space optimized object mesh + table mesh
        ↓
Combined mesh / point cloud export
        ↓
2D affordance map lifting to 3D mesh
        ↓
Parallel-jaw grasp candidate fitting
```

关键输入包括：

- `fit_case5/rgb.png`
- `fit_case5/depth.png`
- `fit_case5/mask.png`
- `fit_case5/table_mask.png`
- `fit_case5/intrinsics.json`

关键输出包括：

- `pose_result.json`
- `optimization_trace.jsonl`
- `optimized_mesh_camera.ply`
- `optimized_mesh_camera.glb`
- `table_camera.ply`
- `combined_table_object_camera_mesh.ply`
- `combined_table_object_camera_pointcloud.ply`
- `overlay.png`
- `bottom_depth_anchor_debug.png`
- `alignment_steps/*.ply`
- `overlay_steps/*.png`

## 4. 三维位姿恢复模块

### 4.1 深度图反投影

在 `glass_pose_recovery.py` 中，深度图首先通过相机内参反投影为点图：

```text
depth image + intrinsics -> pointmap
```

反投影后的点位于相机坐标系。代码中使用了如下坐标约定：

```python
x = -((u - cx) / fx) * z
y = -((v - cy) / fy) * z
z = depth
```

该坐标约定与后续 PyTorch3D 渲染和相机坐标导出保持一致。

### 4.2 桌面平面估计

桌面平面由 `estimate_table_plane` 估计。其输入是反投影 pointmap、目标 mask，以及可选 table mask。主要步骤为：

1. 过滤无效 depth 点。
2. 膨胀目标 mask，排除目标区域附近的点。
3. 如果提供 table mask，则优先使用 table mask 内的点。
4. 如果没有 table mask，则使用目标下方和周围区域的启发式 ROI。
5. 使用 Open3D RANSAC `segment_plane` 拟合平面。
6. 统一平面法线方向，使其符合桌面上方向约定。
7. 根据平面法线构造两个切向量 `tangent_u` 和 `tangent_v`。

输出的 `PlaneEstimate` 包含：

- `normal`
- `offset`
- `centroid`
- `tangent_u`
- `tangent_v`
- `point_count`
- `corners`

该平面是后续姿态初始化、接触约束、桌面 mesh 生成和深度方向定义的基础。

### 4.3 底部桌面深度锚点估计

透明物体内部 depth 不可靠，因此本工作采用目标 mask 底部附近的桌面深度作为物体放置位置的 anchor。

函数 `estimate_bottom_table_depth_anchor` 的逻辑如下：

1. 从目标 mask 底部提取 support pixels。
2. 对每个 support pixel 向下搜索若干像素。
3. 在局部窗口内读取 pointmap。
4. 过滤无效 depth 点。
5. 只保留接近桌面平面的点。
6. 对候选点进行中位数和四分位过滤，去除异常点。
7. 对剩余候选取均值，得到 `bottom_anchor`。

在 `fit_case5/depth_scale/pose_result.json` 中，本次实验得到的 bottom anchor 为：

```json
"bottom_depth_anchor_camera": [-0.1256702393, -0.2179082036, 0.6706044078]
```

`bottom_depth_search_offset_px` 为 `1.0`，说明有效桌面深度点通常在 mask 底部向下 1 像素处被找到。

### 4.4 SAM3D Mesh 轴线估计与初始方向选择

SAM3D 输出的 mesh 首先被转换为 `trimesh.Trimesh`，并做可选清理：

- 合并 scene geometry。
- 去除重复面。
- 可选 fill holes。
- 可选 Taubin smoothing。

随后根据 mesh 顶点估计局部主轴和高度。主轴用于将物体竖直方向对齐到桌面法线。由于主轴方向存在正负二义性，代码会测试两个方向：

```text
axis_local
-axis_local
```

每个方向都会：

1. 计算从物体主轴到桌面法线的基础旋转 `base_rotation`。
2. 根据初始尺度和旋转估计底部接触 frontier。
3. 将接触 frontier 对齐到底部 depth anchor。
4. 渲染 silhouette。
5. 根据初始 IoU 选择较好的方向。

该过程输出：

- `sam3d_axis_estimate_dir0.png`
- `sam3d_axis_estimate_dir1.png`
- `overlay_init_dir0.png`
- `overlay_init_dir1.png`

### 4.5 初始尺度估计

初始尺度由目标 mask 的 bbox 高度、bottom anchor 深度和相机焦距估计：

```text
initial_height_m = bbox_height_px * anchor_depth / fy
initial_scale = initial_height_m / mesh_height
```

在 `depth_scale` 实验中：

```json
"initial_scale": 0.152689540676843
```

该初值是后续 `log_scale` 优化的起点。

## 5. 可微 Silhouette 优化

### 5.1 优化目标

核心优化函数为 `recover_glass_pose_depth_anchor`。优化变量包括：

- `log_scale`：整体尺度的对数表示。
- `yaw`：绕桌面法线的旋转角。
- `depth_shift`：沿桌面内、接近相机深度方向的平移修正。
- `side_shift`：沿桌面内、与 depth direction 垂直方向的横向平移修正。

优化使用 PyTorch Adam，并通过 PyTorch3D silhouette renderer 将 mesh 渲染到图像平面，与目标 mask 计算损失。

### 5.2 原始 shift 参数的问题

早期版本中，平面内位移由 `shift_u` 和 `shift_v` 表示：

```text
anchor_target = anchor + shift_u * tangent_u + shift_v * tangent_v
```

问题是 `tangent_u/tangent_v` 是由平面法线和一个 seed 向量自动构造的，虽然数学上正确，但不直观。优化 trace 中看到 `shift_u/shift_v` 变化时，很难判断究竟是沿相机深度方向移动，还是横向移动。

### 5.3 depth_shift / side_shift 改进

为提高可解释性，新增了 `camera_depth_side_directions_on_plane`：

```python
def camera_depth_side_directions_on_plane(plane_normal):
    camera_depth_axis = [0, 0, 1]
    depth_dir = camera_depth_axis projected onto table plane
    side_dir = normal × depth_dir
```

改进后的位移表达为：

```text
anchor_target = anchor + depth_shift * depth_dir + side_shift * side_dir
```

这样 trace 中的参数具有直接物理含义：

- `depth_shift`：桌面平面内最接近相机深度方向的移动。
- `side_shift`：桌面平面内横向移动。
- `anchor_target_z`：修正后 anchor 在相机 z 方向上的实际深度。

### 5.4 损失函数

当前 depth-anchor 优化使用以下损失：

```python
loss = (
    120.0 * loss_mask
    + 20.0 * loss_iou
    + 80.0 * loss_contact
    + 120.0 * loss_penetration
    + 50.0 * loss_axis
    + loss_shift
    + loss_scale_reg
)
```

各项含义：

- `loss_mask`：rendered alpha 与目标 mask 的 MSE。
- `loss_iou`：soft silhouette IoU loss。
- `loss_contact`：底部 1% 分位 signed distance 到桌面的平方。
- `loss_penetration`：所有顶点穿过桌面的平均惩罚。
- `loss_axis`：物体主轴与桌面法线对齐惩罚。
- `loss_shift`：`depth_shift/side_shift` 正则。
- `loss_scale_reg`：尺度偏离初始尺度的正则。

### 5.5 尺度优化改进

早期实验显示尺度优化幅度较小，且 trace 中 loss 主要由 2D silhouette IoU 主导。为提高尺度优化空间，本工作进行了以下改动：

1. 将 depth-anchor 默认 `lr_scale` 从 `5e-4` 提高到 `2e-3`。
2. 将 `scale_reg` 权重从 `0.03` 降低到 `0.003`。
3. 将 `log_scale` clamp 从全局 `[0.01, 20.0]` 改为相对初始尺度的 `[0.5, 1.5]`。
4. 在 trace 中新增 `scale_ratio = scale / initial_scale`。

改进后的 clamp：

```python
log_scale.clamp_(
    min=math.log(max(initial_scale_inner * 0.5, 1e-8)),
    max=math.log(max(initial_scale_inner * 1.5, 1e-8)),
)
```

### 5.6 优化 Trace 记录

优化过程写入 `optimization_trace.jsonl`，包含：

- 起始事件：设备、初始尺度、优化步数、学习率、loss 权重。
- 每步事件：loss、IoU、mask MSE、桌面 signed distance、参数值、各项 raw/weighted loss。
- early stop 事件。

新增字段包括：

```json
"scale_ratio": scale / initial_scale,
"depth_shift": ...,
"side_shift": ...,
"anchor_target_z": ...
```

同时保留 `shift_u/shift_v` 作为兼容字段，分别等价于 `depth_shift/side_shift`。

## 6. 实验记录与结果分析

### 6.1 Baseline 实验：debug_iter

实验目录：

```text
fit_case5/debug_iter/
```

关键配置：

```json
"lr_scale": 0.0005,
"lr_yaw": 0.002,
"lr_shift": 0.001,
"early_stop_patience": 40,
"scale_reg": 0.03
```

优化结果：

- 优化记录步数：48。
- early stop 于 step 47。
- 记录的 best step：7。
- best loss：`5.807277679443359`。
- best IoU：`0.7285771369934082`。
- best mask MSE：`0.003111605765298009`。
- best scale：`0.15303713083267212`。
- best yaw：`0.002827341901138425`。

best step 的 weighted loss 构成：

```json
"loss_mask": 0.3733926918,
"loss_iou": 5.4284572601,
"loss_contact": 0.0002315784,
"loss_penetration": 0.0051945286,
"loss_axis": 0.0,
"loss_shift_reg": 0.0000007563,
"loss_scale_reg": 0.0000003035
```

分析结论：

- `loss_iou` 占总 loss 约 93% 以上。
- `loss_mask` 约占 6%。
- 接触、穿透、shift 正则和 scale 正则几乎不起主导作用。
- 优化在早期达到最优，后续继续优化时 IoU 下降、loss 上升。
- 尺度和深度相关参数变化不明显。

### 6.2 改进实验：depth_scale

实验目录：

```text
fit_case5/depth_scale/
```

关键配置：

```json
"lr_scale": 0.002,
"lr_yaw": 0.002,
"lr_shift": 0.001,
"scale_reg": 0.003,
"initial_scale": 0.152689540676843
```

优化结果：

- 优化记录步数：51。
- early stop 于 step 50。
- early stop 记录 best step：10。
- 按实际 total loss 统计，step 15 略低。
- best loss：`5.542059421539307`。
- best IoU：`0.7407321333885193`。
- best mask MSE：`0.0029158550314605236`。
- best scale：`0.15152642130851746`。
- best scale ratio：`0.9923824555161429`。
- best depth shift：`-0.0008515854133293033` m。
- best side shift：`-0.009455070830881596` m。
- best anchor target z：`0.6699395775794983` m。

与 baseline 对比：

| 指标 | debug_iter | depth_scale | 变化 |
| --- | ---: | ---: | ---: |
| best loss | 5.80728 | 5.54206 | 降低 0.26522 |
| best IoU | 0.72858 | 0.74073 | 提升 0.01215 |
| mask MSE | 0.0031116 | 0.0029159 | 降低 0.0001957 |
| final saved scale | 0.15304 | 0.15169 | 变小 |
| bottom anchor z | 0.67060 | 0.67060 | 一致 |
| translation z | 0.69856 | 0.69692 | 变小约 1.64 mm |

分析结论：

- 提高 `lr_scale` 和降低 `scale_reg` 后，scale 确实开始朝变小方向优化。
- `scale_ratio` 最低约 `0.99238`，说明尺度最多缩小约 0.76%。
- `depth_shift` 的变化范围约 1.7 mm。
- `anchor_target_z` 的变化范围约 2.06 mm。
- `side_shift` 的变化更明显，约 8.5 mm。
- 新参数记录让尺度和深度变化更直观。
- 但 loss 仍然主要由 silhouette IoU 主导，接触、穿透和尺度正则仍然很弱。

### 6.3 关于 early_stop_min_delta 的观察

`depth_scale` 中 step 15 的 total loss 比 step 10 略低约 `9e-5`，但 early stop 记录 best step 为 10。原因是：

```text
early_stop_min_delta = 1e-4
```

step 15 的提升小于该阈值，因此未刷新 best state。若希望严格保存绝对最低 loss，可将 `early_stop_min_delta` 设为 `0`。

## 7. 导出面向 GraspNet/机器人使用的三维资产

`recover_glass_pose_notable_graspnet.py` 将 pose recovery 与组合 mesh/point cloud 导出整合到一个脚本中。其主要功能包括：

1. 加载 RGB、depth、object mask、table mask 和 intrinsics。
2. 调用 SAM3D inference 生成物体 mesh。
3. 调用 `recover_glass_pose_depth_anchor` 得到相机坐标系下的对齐 mesh。
4. 导出物体 mesh 和桌面 mesh。
5. 采样组合点云，用于 GraspNet 或后续抓取模块。

在 `fit_case5/depth_scale/pose_result.json` 中，组合点云信息为：

```json
"combined_point_count": 120000
```

其中 table/object 点数按比例分配，用于同时保留目标与支撑面的空间关系。

输出资产包括：

- `optimized_mesh_camera.ply`
- `optimized_mesh_camera.glb`
- `table_camera.ply`
- `table_camera.glb`
- `scene_camera.glb`
- `combined_table_object_camera_mesh.ply`
- `combined_table_object_camera_pointcloud.ply`

这些结果使 SAM3D 生成 mesh 从“视觉重建结果”转换为“机器人几何感知输入”。

## 8. 2D Affordance 到 3D Grasp

### 8.1 模块目标

`affordance_grasp.py` 实现了从外部 2D affordance map 到 3D 抓取候选的转换。该模块假设已有：

1. 对齐到相机坐标系的物体 mesh。
2. 相机内参。
3. 与 RGB 图像对齐的 2D affordance map。
4. 平行夹爪几何参数。

### 8.2 主要流程

流程在 `doc/affordance_grasp.md` 中已有说明，核心步骤为：

1. 在对齐后的 mesh 表面采样三维点。
2. 估计每个采样点的表面法向。
3. 将三维表面点投影回图像平面。
4. 在 2D affordance map 上对投影点进行双线性采样。
5. 得到带 affordance 分数的 3D visible surface points。
6. 保留高分区域作为抓取候选种子。
7. 在局部邻域内做 PCA 估计抓取局部切向 frame。
8. 由表面法向定义 approach axis。
9. 由局部主方向和叉乘定义 closing/finger axes。
10. 根据局部厚度估计夹爪开口宽度。
11. 过滤不满足夹爪几何约束或局部支撑不足的候选。
12. 输出 top-k grasp candidates。

### 8.3 输入输出

入口脚本：

```text
project_affordance_grasp.py
```

典型用法：

```bash
python project_affordance_grasp.py \
  --affordance path/to/affordance.npy \
  --intrinsics-json path/to/intrinsics.json \
  --pose-result path/to/pose_result.json \
  --rgb path/to/rgb.png \
  --output-dir path/to/grasp_output
```

输出包括：

- `grasp_result.json`
- `affordance_points_camera.ply`
- `best_gripper_camera.glb`
- `best_grasp_overlay.png`

每个 grasp candidate 包含：

- `center_camera`
- `approach_axis_camera`
- `closing_axis_camera`
- `finger_axis_camera`
- `rotation_matrix_camera`
- `width`
- `score`
- `affordance_score`
- `contact_left_camera`
- `contact_right_camera`
- `normal_camera`

### 8.4 方法意义

该模块将 2D 任务相关 affordance 与 3D mesh 几何结合起来，使抓取不再只是“几何上能夹住”，而是可以进一步扩展为“根据任务语义选择合适交互区域”。例如：

- 抓杯身而不是杯口。
- 避开易碎区域。
- 根据任务选择把手、侧壁、边缘或底部。
- 将 VLA/VLM 预测的语言条件 affordance 连接到真实 3D grasp candidate。

## 9. 当前问题与技术诊断

### 9.1 Silhouette IoU 仍然主导优化

两组 trace 都显示，虽然 loss 中包含接触、穿透、轴线、shift 和 scale 正则，但实际数值上主要由 `loss_iou` 主导。

在 `depth_scale` 的 best step 中，weighted loss 为：

```json
"loss_mask": 0.3499026038,
"loss_iou": 5.1853573322,
"loss_contact": 0.0003298398,
"loss_penetration": 0.0064672202,
"loss_shift_reg": 0.0000025445,
"loss_scale_reg": 0.0000001754
```

说明：

- `loss_iou` 仍占总 loss 约 93.5%。
- `loss_mask` 约占 6.3%。
- 其他几何项加起来不到 0.2%。

### 9.2 Contact 和 Penetration 约束偏弱

当前 contact loss 为：

```python
loss_contact = bottom_signed ** 2
```

由于 `bottom_signed` 通常是毫米级，平方后数值会变成 `1e-6` 量级，即使乘以 80，仍然很小。

当前 penetration loss 为：

```python
loss_penetration = relu(-signed).mean()
```

该项对所有顶点求 mean，当只有少量底部顶点穿透时，会被大量非穿透顶点稀释。

### 9.3 尺度偏大仍缺少直接惩罚

虽然提高 `lr_scale` 后 scale 开始变小，但如果 overlay 仍表现为模型投影偏大，仅靠 IoU 不一定足够。原因是：

- IoU 有时会鼓励略大的 silhouette 覆盖目标 mask。
- 当前没有专门惩罚 rendered mask 超出 target mask 的 false positive loss。
- 当前没有显式约束 rendered area 与 target area 的比例。

### 9.4 后续建议

下一步建议添加：

1. `false_positive_loss = mean(alpha * (1 - target_mask))`
2. `area_over_loss = relu(sum(alpha) / sum(target_mask) - 1) ** 2`
3. 将 contact loss 改为 Huber 或 `abs(bottom_signed)`。
4. penetration loss 改为只对穿透顶点或底部 quantile 计算。
5. 尺度 coarse search 或 multi-start，避免初始尺度偏大后局部优化不足。

## 10. 与 RL / VLA / World Model 的结合方向

### 10.1 为什么适合结合 Residual RL

当前 pipeline 已经能生成较强的 open-loop grasp prior，但抓取误差可能来自：

- SAM3D mesh 尺度偏差。
- pose recovery 深度偏差。
- mask 与真实物体轮廓不一致。
- affordance map 定位粗糙。
- 真实夹爪接触动力学和几何启发式不一致。

因此不建议让 RL 从零学习抓取，而是采用 residual RL：

```text
baseline grasp g0 = affordance/geometric pipeline 输出
residual policy 输出小修正 δ
corrected grasp g = apply_delta(g0, δ)
机器人执行 g
根据成功/失败更新 residual policy 或 critic
```

### 10.2 Residual RL 输入

输入可以包括：

1. 局部 3D 点云 patch：来自 `optimized_mesh_camera.ply` 或 `affordance_points_camera.ply`。
2. 局部表面法向和 affordance score。
3. 当前 grasp candidate 参数。
4. pose recovery 置信度特征：`silhouette_iou`、`mask_mse`、`scale_ratio`、`depth_shift`、`side_shift`、`bottom_signed`。
5. 任务指令或任务类型 one-hot。
6. 夹爪规格和可达性信息。

### 10.3 Residual RL 输出

建议第一版输出低维修正：

```text
δ = [Δdepth, Δside, Δapproach, Δyaw, Δwidth]
```

其中：

- `Δdepth`：沿桌面深度方向修正抓取中心。
- `Δside`：沿桌面横向修正抓取中心。
- `Δapproach`：沿夹爪 approach 方向修正接近距离。
- `Δyaw`：绕 approach axis 微调夹爪旋转。
- `Δwidth`：修正夹爪开口。

### 10.4 数据采集方案

每条数据建议记录：

```json
{
  "episode_id": "...",
  "rgb_path": "...",
  "depth_path": "...",
  "mask_path": "...",
  "instruction": "grasp the cup body",
  "pose_result_path": "...",
  "optimization_trace_path": "...",
  "grasp_result_path": "...",
  "candidate_id": 0,
  "observation_path": "...",
  "action_delta": [...],
  "executed_grasp": {...},
  "success": true,
  "failure_reason": "slip / collision / miss / IK_fail",
  "reward": 1.0
}
```

采集路线可分三阶段：

1. 离线 critic：采集 top-k candidate 和 residual perturbation 的成功标签，训练 `Q(obs, delta)`。
2. Model-based reranking：对 top-k candidates 和多组 delta 打分，选最高成功概率执行。
3. 在线 fine-tuning：在真实机器人上用少量安全探索继续更新 residual policy。

### 10.5 VLA 的作用

VLA 不一定直接输出机器人低层动作，更适合作为任务语义和 affordance prior：

```text
RGB + instruction -> task-conditioned affordance / contact region / forbidden region
```

然后将 2D affordance 提升到 3D mesh，生成 grasp candidates。这样 VLA 负责“抓哪里、避开哪里、任务要求是什么”，Residual RL 负责“如何修正具体抓取偏差”。

### 10.6 World Model 的作用

World Model 可以先简化为 object-centric grasp outcome model：

```text
输入：物体局部点云 + grasp candidate + residual delta + task
输出：success probability / slip probability / collision probability / post-grasp pose
```

这等价于一个轻量 grasp critic，不需要一开始做完整视频预测世界模型。它可以用于：

- 对 top-k grasp 做 reranking。
- 在虚拟 rollout 中选择 residual action。
- 减少真实机器人试错次数。

## 11. 论文/组会 Story 建议

本项目可以组织成如下 story：

> SAM3D 提供 object-centric 3D geometry，但 open-loop 几何抓取对尺度、深度和接触误差敏感。我们构建了从单视角 SAM3D mesh 到相机坐标系桌面对齐模型的 pipeline，并将 2D affordance 提升到 3D 表面生成任务相关抓取候选。后续通过 residual RL 学习对几何抓取的低维修正，通过 object-centric world model 预测抓取结果，从而减少真实机器人试错并提升透明物体抓取成功率。

可选题目：

```text
Task-conditioned 3D Affordance Grasping from Single-view Generated Object Meshes
```

或：

```text
Residual Policy Learning for Correcting Foundation 3D Reconstruction Bias in Robotic Grasping
```

实验对比可以包括：

- 纯几何抓取。
- SAM3D mesh + 几何 grasp。
- SAM3D mesh + affordance grasp。
- SAM3D mesh + affordance grasp + residual correction。

指标包括：

- grasp success rate。
- task success rate。
- grasp point error。
- 碰撞率。
- 对 pose/scale/depth noise 的鲁棒性。
- 不同任务指令下的交互区域正确率。

## 12. 当前已完成成果总结

### 12.1 工程成果

已完成：

- 单图 SAM3D mesh 与 RGB-D 桌面场景的对齐 pipeline。
- 深度图反投影和桌面平面估计。
- 基于 mask 底部搜索的 table-depth anchor。
- 主轴方向选择和 upright alignment。
- 基于 PyTorch3D silhouette 的可微位姿优化。
- 优化 trace、overlay、alignment PLY 的调试输出。
- 相机坐标系下物体 mesh、桌面 mesh、组合 mesh、组合 point cloud 导出。
- 2D affordance map 到 3D mesh 的投影与抓取候选生成。
- 面向 GraspNet/后续机器人模块的脚本化入口。

### 12.2 算法改进成果

已完成：

- 将平面内不可解释的 `shift_u/shift_v` 改进为 `depth_shift/side_shift`。
- 新增 `scale_ratio`、`depth_shift`、`side_shift`、`anchor_target_z` trace 字段。
- 提高 `lr_scale`，减弱 `scale_reg`，并使用相对尺度 clamp。
- 通过实验验证新设置使 scale 朝更小方向变化，并提升 silhouette IoU。

### 12.3 实验成果

`depth_scale` 相比 `debug_iter`：

- best loss 从 `5.80728` 降到 `5.54206`。
- best IoU 从 `0.72858` 提升到 `0.74073`。
- mask MSE 从 `0.0031116` 降到 `0.0029159`。
- scale 从 `0.15304` 降到约 `0.15169`。
- trace 可以直观看到尺度和深度方向修正。

## 13. 后续工作计划

短期建议：

1. 加入 `false_positive_loss` 和 `area_over_loss`，专门解决模型投影偏大的问题。
2. 增强 contact/penetration loss，使桌面接触和穿透约束真正参与优化。
3. 增加 scale coarse search 或 multi-start。
4. 将 optimization trace 的 best-state 逻辑与 `early_stop_min_delta` 解耦，确保绝对最优 step 可被保存或至少记录。
5. 为 `affordance_grasp.py` 增加更多可视化，包括 top-k grasp overlay 和失败原因统计。

中期建议：

1. 构建 residual grasp correction 数据格式。
2. 实现 observation builder：局部点云、affordance score、grasp candidate、pose quality features。
3. 实现 residual action applier。
4. 训练 grasp critic `Q(obs, delta)`。
5. 用 critic 对 top-k grasp candidates 做 residual reranking。

长期建议：

1. 接入语言条件 affordance 预测，形成 VLA-style task-conditioned interaction prior。
2. 采集真实机器人抓取反馈，训练 residual RL policy。
3. 构建 object-centric world model，预测 grasp success、slip、collision 和 post-grasp pose。
4. 在透明物体、多任务指令、多视角/单视角条件下系统评估。

## 14. 结论

本阶段工作将 SAM3D Objects 从通用单图 3D 生成模型，扩展为可服务机器人抓取任务的三维感知与交互规划 pipeline。通过桌面平面估计、底部深度锚点、silhouette 优化和 affordance-to-grasp 模块，项目已经形成从 RGB-D 输入到相机坐标系 mesh、组合点云和抓取候选的完整闭环。

实验表明，针对尺度和深度参数化的改进能够提升 silhouette 对齐质量，并使优化过程更可解释。然而，当前优化仍主要由 2D IoU 主导，几何接触和尺度偏大问题仍需进一步通过专门 loss 和 residual correction 解决。

后续最有潜力的方向是：将当前几何/affordance pipeline 作为强先验，引入 residual RL 学习抓取偏差修正，并用轻量 object-centric world model 预测抓取结果；同时借鉴 VLA 的任务条件化思想，将语言指令转换为 2D/3D affordance，从而实现任务感知的 3D 交互位置选择和鲁棒抓取。
