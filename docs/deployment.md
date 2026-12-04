# 运行环境和权重准备

项目通过两个 Python 进程分开运行 Qwen/SAM2 与 SAM3D。克隆仓库即可获得解算逻辑、第三方源码副本与本地修改。配置和默认资源路径相对于项目根目录解析。

## 安装

完整解算使用 Linux x86-64、Conda、Git 及支持 CUDA 12.1 的 NVIDIA 驱动。用有 GPU 的机器安装，CUDA 扩展会按 PyTorch 2.5.1 / cu121 构建。PyTorch3D 编译时可用 `MAX_JOBS` 限制并行数，例如内存较小时用 `MAX_JOBS=2 ./scripts/install.sh`。

```bash
./scripts/install.sh
```

- `.venvs/sam3d` 是仓库内的 Python 3.11 / CUDA 12.1 Conda 环境，用于 API、SAM3D、位姿优化与导出。基础版本见 `environments/core-constraints.txt`，模型依赖和 Git 提交见 `environments/sam3d-runtime.txt` 与安装脚本。
- `.venvs/qwen-sam` 继承本仓库 SAM3D 环境的 PyTorch，并在自身目录安装 `environments/qwen-sam2.txt` 中的 Qwen 依赖。SAM2 通过项目内的 `third_party/ultralytics/` 加载。
- `environments/sam3d.yaml` 和 `environments/versions.json` 保存原服务器的环境记录。已准备好相同依赖的机器可用 `LAG_PIPELINE_PYTHON`、`LAG_API_PYTHON`、`LAG_QWEN_PYTHON` 指定解释器。

CUDA 和扩展来源见 [PyTorch cu121 安装说明](https://pytorch.org/get-started/previous-versions/) 和 [SAM 3D 官方安装说明](https://github.com/facebookresearch/sam-3d-objects/blob/main/doc/setup.md)。

## 模型权重

先在 [SAM 3D Objects 模型页](https://huggingface.co/facebook/sam-3d-objects) 申请权重访问权限，再下载：

```bash
.venvs/sam3d/bin/hf auth login
.venvs/sam3d/bin/python scripts/download_weights.py
./scripts/setup.sh
```

| 路径 | 上游 |
| --- | --- |
| `weights/qwen3-vl-8b/` | [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) |
| `weights/sam2_t.pt` | [Ultralytics 官方 v8.3.0 权重](https://github.com/ultralytics/assets/releases/tag/v8.3.0) |
| `weights/moge/model.pt` | [MoGe ViT-L](https://huggingface.co/Ruicheng/moge-vitl) |
| `weights/sam3d/*.ckpt` | [Meta SAM 3D Objects](https://huggingface.co/facebook/sam-3d-objects) |

权重约占 30 GB。`environments/weights.sha256` 记录已用于复现的文件及哈希。已有权重时直接放入对应路径，再用 `.venvs/sam3d/bin/python scripts/download_weights.py --verify-only` 验证。下载脚本保留现有文件并报告哈希不匹配的路径。第三方代码和模型各自遵循其发布许可，见 [第三方说明](../THIRD_PARTY_NOTICES.md)。

推理使用本地权重。DINOv2 的实现来自项目内的 `third_party/dinov2`，编码器参数来自 SAM3D checkpoint。

## 标定和配置

真实设备的手眼标定放在 `configs/calibration.local.json`。离线示例使用 `examples/tabletop/calibration.json` 定义演示坐标系，实机输入以实际法兰和光学坐标约定为准。

坐标变换采用 `T_world_cam = T_world_ee @ T_ee_cam`。SAM3D 相机坐标经 `diag(-1,-1,1,1)` 转换到 OpenCV 相机坐标，再转世界坐标。

启动脚本读取 `.env.local`，可按需调整 GPU、API 监听地址、模型和环境路径。运行 `./scripts/setup.sh` 可检查两个解释器、模型文件和关键包版本。完整真推理及 CPU 接口测试命令见 [README](../README.md)。
