# Qwen SAM2 SAM3D 实验项目

使用 Qwen3-VL 定位请求中的三个或四个器皿及其交互部位，SAM2 生成实例与部位 mask，SAM3D 重建几何，再通过深度、桌面和轮廓约束恢复尺度位姿，输出世界坐标下的模型和交互区域。

支持广口瓶、烧杯和一个或两个滴瓶，交互区域分别为瓶盖、瓶身、杯口和胶头。服务器只做感知，提供解算及人工部位恢复接口。

## 项目结构

| 目录 | 职责 |
| --- | --- |
| `src/language_affordance_grasp/models/` | Qwen、SAM2、SAM3D 加载和推理适配 |
| `src/language_affordance_grasp/pipeline/` | 前端、重建和完整实验编排 |
| `src/language_affordance_grasp/pose/` | 主轴、正反方向、尺度和位姿恢复 |
| `src/language_affordance_grasp/api/` | 上传、排队、状态、人工恢复和下载 |
| `configs/` | 项目配置、位姿参数和 SAM3D 推理配置 |
| `third_party/` | 固定版本的 SAM3D、Ultralytics、DINOv2 源码 |
| `environments/` | 运行环境和已验证版本记录 |
| `scripts/` | 启动、检查和完整实验复现工具 |
| `weights/`、`runs/` | 本地权重和实验产物，不纳入 Git |

## 安装与复现

### 1. 克隆并安装

本分支以原实验提交 `ddac17d` 为基准。完整解算使用 Linux x86-64、支持 CUDA 12.1 的 NVIDIA 驱动和 Conda。真实示例验证需要至少 22,000 MiB 空闲显存。安装脚本会在克隆目录的 `.venvs/` 创建环境。

```bash
git clone -b release/reproducible-server-20261202 https://github.com/havishamy/language_affordance_grasp.git lag-repro
cd lag-repro
./scripts/install.sh
```

### 2. 下载并检查模型

先用自己的 Hugging Face 账号申请 SAM 3D Objects 权重的访问权限，再登录下载。Qwen、SAM2、MoGe 和 SAM3D 权重约占 30 GB。[Meta 模型页](https://huggingface.co/facebook/sam-3d-objects)

```bash
.venvs/sam3d/bin/hf auth login
.venvs/sam3d/bin/python scripts/download_weights.py
./scripts/setup.sh
```

权重下载到 `weights/`，脚本会校验文件哈希。离线机器可将准备好的 `weights/` 复制过去并运行 `.venvs/sam3d/bin/python scripts/download_weights.py --verify-only`。CUDA 扩展、权重来源和路径见 [部署说明](docs/deployment.md)。

### 3. 复现四物体解算

仓库内的 `examples/tabletop/` 提供一组真实 RGB-D 和示例坐标系。以下命令会在测试进程中启动 API，实际运行 Qwen、SAM2、SAM3D、位姿恢复和 ZIP 导出。将 `--gpu 0` 换成空闲 GPU 的编号。每次验证使用一个新的输出目录。

```bash
./scripts/verify_experiment.sh \
  --source examples/tabletop \
  --calibration examples/tabletop/calibration.json \
  --destination runs/verification/tabletop \
  --gpu 0 --download-all
```

完成后查看 `runs/verification/tabletop/verification.json` 的 `passed`、四个物体和各部位的投影点统计。`result.json` 包含结果，`all_bundle.zip` 包含完整调试产物。示例坐标系供离线复现，接真实机械臂时使用自己的手眼标定和采集位姿。

### 无 GPU 时验证接口

在有 Python 3.11 的机器上可以先运行 API 测试：

```bash
./scripts/install.sh --cpu
.venvs/cpu/bin/python -m unittest discover -s tests -p 'test_api.py'
```

安装完整环境后，可运行 `./scripts/check.sh` 检查全部测试，或运行原有四物体模拟。模拟使用合成感知和位姿，验证 API、投影、大小排序与打包。真实模型验证使用上一节的 GPU 命令。

```bash
PYTHONPATH=src .venvs/sam3d/bin/python scripts/verify_dual_dropper.py --destination runs/verification/simulated
```

### 滴瓶胶头的定向补救

正常路径先用 Qwen 定位，再用 SAM2 分割。某支滴瓶的胶头定位和分割连续两次未通过校验时，只对该瓶的整瓶框向上扩一次。补救使用原来的前景点和负点重跑 SAM2，然后重新裁图给 Qwen 定位胶头。扩框需要保留原瓶身并限制新增的邻瓶重叠。恢复后仍检查两个胶头掩膜是否重复。每次补救的判断和结果记录在 `output/01_affordance/<滴瓶ID>/bulb/recovery/verification.json`。

### 检查与原版的对应关系

初始发布提交 `4c53b89` 的解算源码、算法参数、启动脚本和仓库内的第三方源码与 `ddac17d` 一致。下列命令可以核对初始发布版本。

```bash
git diff --exit-code ddac17d 4c53b89 -- src configs third_party pyproject.toml .env.example \
  scripts/start_api.sh scripts/run_demo.sh scripts/restart_api.sh scripts/restart_api.py \
  scripts/verify_experiment.sh scripts/verify_experiment.py \
  scripts/replay_postprocessing.py scripts/verify_dual_dropper.py
```

在同一张 RTX 4090 D 上，用同一套环境、权重和这个 RGB-D 示例，依次跑了 `ddac17d` 和初始发布版 `4c53b89`。两次四物体解算和 ZIP 校验均通过，四张物体掩膜和五张操作区掩膜逐像素一致，大小滴管排序一致。两次输出的物体原点相差 0.54–2.28 mm，操作区域点云质心相差 0.44–2.15 mm。GPU 推理和几何求解的数值会随运行波动。

## 运行完整实验

输入为对齐的 RGB、uint16 深度图、相机内参、拍摄时末端位姿，以及方向已确认的手眼标定。示例 JSON 结构见 `examples/`。深度默认单位为毫米。

```bash
./scripts/run_demo.sh \
  --rgb /path/to/capture/rgb.png \
  --depth /path/to/capture/depth.png \
  --intrinsics /path/to/capture/camera.json \
  --world-ee /path/to/capture/T_world_ee.json \
  --calibration configs/calibration.local.json \
  --capture-id capture_001 \
  --gpu 0 \
  --output-dir runs/capture_001
```

添加 `--dry-run` 可查看两个模型进程的命令。Qwen/SAM2 进程结束、释放显存后，才启动 SAM3D 进程；请求中的物体共用一次 SAM3D 模型加载，各实例独立生成与恢复位姿。

`configs/default.yaml` 中的相对路径均相对于项目根目录解析。已验证的提示词、位姿参数和投影参数随代码保存；运行产物中保存配置及计时记录。

默认位姿配置 v6 使用 `support_centerline`：当中心线与清楚的支撑平面冲突时，用该平面重新估计轴；已对齐、缺少平面或候选相互矛盾时保留原中心线。为容纳空心器皿的厚杯底与重建噪声，选轴允许少量点落在平面另一侧。该规则对全部物体统一生效，不使用物体名称选轴，也不增加硬性失败条件。两个正反方向仍独立优化，仅在最终 IoU 相差不超过 0.03 且支撑方向证据可靠时优先朝上；其余情况继续选择最高 IoU。

## API

将 `.env.example` 复制为 `.env.local`，设置自己的 Token、已确认的标定路径和 GPU 编号，然后运行：

```bash
./scripts/start_api.sh
```

默认监听 `127.0.0.1:8000`。单卡机器在 `.env.local` 设置 `LAG_FORCE_GPU=0`。保留 `/v1/complex-demo/jobs` 的上传、状态、结果、下载及人工部位恢复接口，支持现有三物体客户端。请求使用 `Authorization: Bearer <token>`。

本地客户端向 `POST /v1/complex-demo/jobs` 发送 multipart 文件字段 `rgb`、`depth`、`camera` 和 `world_ee`，分别对应 RGB、深度 PNG、相机内参和拍摄时的法兰位姿。用提交返回的 `job_id` 查询 `GET /v1/complex-demo/jobs/<job_id>`，完成后读取 `/result` 或下载 `/bundle?scope=all`。

双滴瓶沿用同一接口和四个文件字段；由以下两个表单 JSON 字段选择四物体解算：

```json
{
  "requested_objects": ["wide_mouth_bottle", "beaker", "dropper_a", "dropper_b"],
  "requested_affordance_regions": {
    "wide_mouth_bottle": ["stopper", "body_grasp"],
    "beaker": ["mouth"],
    "dropper_a": ["bulb"],
    "dropper_b": ["bulb"]
  },
  "minimum_dropper_size_ratio": 1.10
}
```

JSON 数组/对象需作为表单字段的 JSON 字符串发送，`minimum_dropper_size_ratio` 是有限且大于 1 的表单数值。省略两个请求字段或显式传入旧三物体及其区域时，仍执行原单滴瓶流程。四物体请求不会降级为三物体。

`dropper_a/b` 是中性实例 ID，`object_class` 都为 `dropper`。两个模型恢复尺度并导出后，读取各自 `models/{id}_world.ply` 的实际米制顶点，以 float64 计算协方差 PCA，取主轴投影的 1%～99% 分位跨度之积，写入 `dropper_size_ranking`。只有体积代理比达到请求阈值才返回 small/large；该值不代表液体容量。颜色、位置、检测顺序、像素框和 canonical scale 均不参与角色分配。

缺失、重复、退化、大小接近或错误产物引用会使任务失败，错误见任务状态和 `failure.json`，大小诊断见 `dropper_size_ranking.json`。失败或中断任务也可下载 `bundle?scope=all` 调试包，`result` 仍仅对完成任务开放。双实例产物始终保留各自 a/b 路径；总场景为 `models/four_object_scene_world.ply/.glb`，可使用 `artifacts.scene_world_ply/glb` 获取通用引用。旧三物体场景名及旧引用保持兼容。

重启服务时先在原服务终端按 Ctrl+C，或执行 `kill -TERM <当前API进程PID>`，再运行 `./scripts/start_api.sh`。启动脚本读取现有 `.env.local`；手眼标定、单位和 tool0 位姿约定沿用原配置。

### 桌面初始化参考

`POST /v1/complex-demo/jobs` 正式声明可选 multipart 文本字段 `table_plane_reference`。其 JSON 字符串格式见 [examples/table_plane_reference.json](examples/table_plane_reference.json)，当前只接受 base 坐标系、米制、法向 `[0,0,1]`、偏移 0 和仅在初始化中平移 Z 的完整约定。

- **省略字段**：沿用原 depth 桌面 RANSAC 拟合及底部深度锚点。
- **传入合法 base 参考**：通过既有手眼标定和内部相机基转换表示同一 base z=0 平面，使用底沿射线与已知平面的交点；此分支不拟合 depth 桌面，也不执行底部深度搜索。depth 文件仍保留给原观测点云和导出链路。
- 显式空字符串、重复字段、错误 JSON 或不符合约定的请求返回 400/422，不会静默回退。

参考参数随每个任务保存为 `inputs/table_plane_reference.json`，经 worker 和重建子进程传递。每个完整物体的方向、初始尺度确定后、最终优化开始前，在 base 中执行 `delta_z = -min((R0 @ (scale * vertices) + t0).z)`，仅更新初始平移 Z，再转换回原求解相机基。新增步骤内 XY、旋转、尺度及 canonical 顶点不变；没有解算后整景变换、外参补偿或实物尺寸替换。

结果顶层 `table_plane_reference` 原样包含请求约定，并回传 `applied: true` 和每个物体的初始化前后矩阵、尺度、支撑最小 Z。审计来自实际初始化，独立于最终优化位姿；后续正常优化仍会改变其参数，因此不承诺最终网格最低点恰为 z=0。未请求 base 的旧结果不附加该回执。

可使用以下命令安全重启本目录的 API 和内置 worker。脚本会拒绝打断未完成任务，重启后检查认证健康接口及 OpenAPI 字段，并保存 `runs/api_restart_verification.json`：

```bash
./scripts/restart_api.sh --check
./scripts/restart_api.sh
```

已保存采集的真实 base 初始化验证（不控制机械臂）：

```bash
./scripts/verify_experiment.sh --source /path/to/saved_job \
  --destination /path/to/new_verification \
  --calibration configs/calibration.local.json --gpu 0 \
  --table-plane-reference examples/table_plane_reference.json --download-all
```

`scripts/replay_postprocessing.py --reconstruct --gpu 0 --table-plane-reference examples/table_plane_reference.json` 可复用保存的实例、部位及生成网格，重新运行真实位姿初始化/优化；省略 `--reconstruct` 仍只做后处理，不能更换初始化参考。验收范围和四物体真实采集的投影失败记录见 [验收说明](docs/validation.md)。

四物体接口模拟见[无 GPU 时验证接口](#无-gpu-时验证接口)。输出包含 `result.json`、`all_bundle.zip` 和 `verification.json`。测试还覆盖左右交换、透视造成像素框大小反转、scale 反序、错误与旧请求兼容。

## 验证完整解算

在空闲 GPU 上，对一个保存的任务重新执行上传、Qwen、SAM2、三个 SAM3D 生成、位姿恢复、三维导出和结果下载：

```bash
./scripts/verify_experiment.sh \
  --source /path/to/previous_job \
  --destination runs/verification/new_capture \
  --calibration configs/calibration.local.json \
  --gpu 0
```

验证器沿用源任务的三/四物体请求，禁用缓存 mesh 和人工点，检查对应生成模型、非空世界坐标点、变换矩阵、代码加载位置，以及 ZIP 中每个文件的哈希。结果保存在 `verification.json`，`passed: true` 表示该次完整验证通过。

本次重构的两组 GPU6 完整实验均通过，解算耗时为 147.81 秒和 140.96 秒。数值差异、方向稳定性边界和回退检查见 [验收记录](docs/validation.md)。

`scripts/replay_postprocessing.py` 只复用保存的模型产物检查 CPU 投影与导出，其结果明确标记 `postprocessing_only`，不能替代完整生成验证。

## 提交与回退

Git 中保存代码、配置模板、测试、环境说明和第三方版本记录。模型权重、Token、实际标定、虚拟环境和实验数据均排除。第三方来源和许可证见 [第三方说明](THIRD_PARTY_NOTICES.md)。

重构版本在独立目录中开发，原项目可直接继续运行；备份与恢复方法见 [迁移和回退](docs/migration.md)。
