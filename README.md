# Qwen SAM2 SAM3D 实验项目

使用 Qwen3-VL 定位三个器皿及四个交互部位，SAM2 生成实例与部位 mask，SAM3D 重建几何，再通过深度、桌面和轮廓约束恢复尺度位姿，输出世界坐标下的模型和交互区域。

支持广口瓶、烧杯和滴瓶，交互区域分别为瓶盖、瓶身、杯口和胶头。当前运行入口仅包含这条三物体流程，以及人工部位恢复接口。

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

## 环境与权重

使用两个环境：SAM3D Python 3.11 / PyTorch 2.5.1 CUDA 12.1 环境，以及在其基础上增加 Qwen 依赖的环境。安装方法、权重目录和 CUDA 扩展见 [部署说明](docs/deployment.md)。

在当前服务器上，`.venvs/` 和 `weights/` 使用本地链接复用原有环境和权重。链接不会提交到 Git；在另一台机器上需重新准备这些目录或配置对应路径。

检查环境和运行文件，不加载 GPU 模型：

```bash
./scripts/setup.sh
./scripts/check.sh
```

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
  --gpu 6 \
  --output-dir runs/capture_001
```

添加 `--dry-run` 可查看两个模型进程的命令。Qwen/SAM2 进程结束、释放显存后，才启动 SAM3D 进程；三个物体共用一次 SAM3D 模型加载。

`configs/default.yaml` 中的相对路径均相对于项目根目录解析。已验证的提示词、位姿参数和投影参数随代码保存；运行产物中保存配置及计时记录。

## API

将 `.env.example` 复制为 `.env.local`，设置自己的 Token 和已确认的标定路径，然后运行：

```bash
./scripts/start_api.sh
```

默认监听 `127.0.0.1:8000`。保留 `/v1/complex-demo/jobs` 的上传、状态、结果、下载及人工部位恢复接口，支持现有三物体客户端。请求使用 `Authorization: Bearer <token>`。

## 验证完整解算

在空闲 GPU 上，对一个保存的任务重新执行上传、Qwen、SAM2、三个 SAM3D 生成、位姿恢复、三维导出和结果下载：

```bash
./scripts/verify_experiment.sh \
  --source /path/to/previous_job \
  --destination runs/verification/new_capture \
  --calibration configs/calibration.local.json \
  --gpu 6
```

验证器禁用缓存 mesh 和人工点，检查三个生成模型、四组非空世界坐标点、变换矩阵、代码加载位置，以及 ZIP 中每个文件的哈希。结果保存在 `verification.json`，`passed: true` 表示该次完整验证通过。

本次重构的两组 GPU6 完整实验均通过，解算耗时为 147.81 秒和 140.96 秒。数值差异、方向稳定性边界和回退检查见 [验收记录](docs/validation.md)。

`scripts/replay_postprocessing.py` 只复用保存的模型产物检查 CPU 投影与导出，其结果明确标记 `postprocessing_only`，不能替代完整生成验证。

## 提交与回退

Git 中保存代码、配置模板、测试、环境说明和第三方版本记录。模型权重、Token、实际标定、虚拟环境和实验数据均排除。第三方来源和许可证见 [第三方说明](THIRD_PARTY_NOTICES.md)。

重构版本在独立目录中开发，原项目可直接继续运行；备份与恢复方法见 [迁移和回退](docs/migration.md)。
