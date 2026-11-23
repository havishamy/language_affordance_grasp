# 玻璃杯位姿恢复脚本对接说明

脚本路径：`recover_glass_pose_notable_graspnet.py`

这个脚本用于：输入一张 RGB 图、深度图、物体 mask、相机内参，调用 SAM3D 重建物体，再结合桌面深度约束恢复玻璃杯在相机坐标系下的位姿，并导出 GraspNet 可用的桌面+物体点云。

## 运行命令

```bash
CUDA_VISIBLE_DEVICES=0 python recover_glass_pose_notable_graspnet.py \
  --rgb /path/to/rgb.png \
  --depth /path/to/depth.png \
  --mask /path/to/mask.png \
  --table-mask /path/to/table_mask.png \
  --intrinsics-json /path/to/intrinsics.json \
  --output-dir /path/to/output_dir
```

如果不传参数，脚本默认读取：

```text
/home/dsj/code/sam-3d-objects/fit_case_122_zhui/rgb.png
/home/dsj/code/sam-3d-objects/fit_case_122_zhui/depth.png
/home/dsj/code/sam-3d-objects/fit_case_122_zhui/mask.png
/home/dsj/code/sam-3d-objects/fit_case_122_zhui/table_mask.png
/home/dsj/code/sam-3d-objects/fit_case_122_zhui/intrinsics.json
```

默认输出目录：

```text
/home/dsj/code/sam-3d-objects/fit_case_122_zhui/depth_scale
```

## 输入文件

| 参数 | 含义 | 要求 |
| --- | --- | --- |
| `--rgb` | RGB 彩色图 | `png/jpg`，与深度图和 mask 尺寸一致 |
| `--depth` | 原始深度图 | 默认按毫米深度 PNG 读取 |
| `--mask` | 玻璃杯物体 mask | 白色/非零为物体区域 |
| `--table-mask` | 桌面 mask | 可选；不提供时会自动估计桌面区域，但稳定性较差 |
| `--intrinsics-json` | 相机内参 | 支持 `fx/fy/cx/cy` 或 3x3 `K` |
| `--sam3d-config` | SAM3D 配置 | 默认 `checkpoints/hf/pipeline.yaml` |

内参 JSON 示例：

```json
{
  "fx": 607.92822265625,
  "fy": 607.904541015625,
  "cx": 326.13800048828125,
  "cy": 250.4611053466797
}
```

## 主要输出

输出都在 `--output-dir` 目录下。

| 文件 | 用途 |
| --- | --- |
| `pose_result.json` | 最重要的汇总结果，包含位姿、尺度、评估指标和所有输出路径 |
| `optimized_mesh_camera.ply` | 优化后的物体 mesh，相机坐标系 |
| `optimized_mesh_camera.glb` | 优化后的物体 glb，相机坐标系 |
| `table_camera.ply` | 估计出的桌面 mesh，相机坐标系 |
| `scene_camera.glb` | 物体 + 桌面的场景预览 |
| `combined_table_object_camera_mesh.ply` | 桌面 + 物体合并 mesh，给 GraspNet/下游使用 |
| `combined_table_object_camera_pointcloud.ply` | 桌面 + 物体合并点云，给 GraspNet/下游使用 |
| `overlay.png` | 最终投影轮廓和输入 mask 的叠加图，用于检查对齐质量 |
| `optimized_axis_estimate.png` | 优化后的物体轴向可视化 |
| `bottom_depth_anchor_debug.png` | 底部深度锚点调试图 |
| `alignment_best_step_0000.ply` | 深度点云 + 桌面 + 拟合物体的对齐检查点云 |
| `overlay_steps/` | 优化过程中的 mask overlay 序列 |
| `alignment_steps/` | 优化过程中的点云对齐序列 |

## `pose_result.json` 里常用字段

| 字段 | 含义 |
| --- | --- |
| `translation_camera` | 物体中心在相机坐标系下的位置 |
| `rotation_quaternion_wxyz` | 物体旋转四元数，顺序是 `w, x, y, z` |
| `uniform_scale` | SAM3D mesh 缩放到真实尺度的比例 |
| `camera_transform_row_major` | 物体局部坐标到当前脚本坐标系的 4x4 变换矩阵 |
| `camera_convention_transform_row_major` | 带相机坐标约定转换的 4x4 变换矩阵 |
| `silhouette_iou` | 渲染轮廓和输入 mask 的 IoU，越大越好 |
| `mask_mse` | 渲染 mask 和输入 mask 的误差，越小越好 |
| `combined_pointcloud_camera_ply` | 合并点云输出路径 |
| `combined_point_count` | 合并点云点数 |

## 坐标系说明

输出文件名带 `camera` 的结果都按相机坐标系使用，单位是米。

当前脚本内部深度反投影约定为：

```text
x = - (u - cx) / fx * z
y = - (v - cy) / fy * z
z = depth
```

如果同事自己用 OpenCV 常规公式生成点云：

```text
x = (u - cx) / fx * z
y = (v - cy) / fy * z
z = depth
```

那么和本脚本的 `optimized_mesh_camera.ply` 对比时，需要注意 `x/y` 方向可能相反。

## 注意事项

1. 深度图默认使用 `--depth-scale 0.001`，即毫米转米；如果深度图本身已经是米，需要改成 `--depth-scale 1.0`。
2. `rgb.png`、`depth.png`、`mask.png`、`table_mask.png` 必须是同一相机、同一分辨率、已对齐的图像。
3. `mask.png` 只应该包含玻璃杯本体，桌面不要混进物体 mask。
4. 建议提供 `table_mask.png`，桌面估计会更稳定。
5. 脚本会占用较多 GPU 显存；如果多卡机器上运行，建议手动指定 `CUDA_VISIBLE_DEVICES`。
6. 若 `overlay.png` 中渲染轮廓和输入 mask 偏差很大，优先检查 mask、深度尺度和相机内参。
7. 下游 GraspNet 通常优先读取 `combined_table_object_camera_pointcloud.ply` 或 `combined_table_object_camera_mesh.ply`。
8. 如果要看模型和真实深度图点云的误差，不要直接用整幅 `pointcloud.ply`；应使用 `depth.png + mask.png + intrinsics.json` 重建物体区域点云，再和 `optimized_mesh_camera.ply` 比较。
