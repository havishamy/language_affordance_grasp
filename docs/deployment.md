# 运行环境和权重准备

项目通过两个独立 Python 进程隔离前端与三维生成的显存。源码可以放在任意目录；配置路径相对于项目根目录解析。

## SAM3D 环境

基础 Conda 环境配置位于 `environments/sam3d.yaml`。CUDA 扩展安装步骤保留在 `third_party/sam3d/doc/setup.md`，从该第三方目录执行其中的安装命令。PyTorch3D 与 Kaolin 必须匹配 PyTorch 和 CUDA 版本。

本机使用 Python 3.11、PyTorch 2.5.1+cu121、torchvision 0.20.1+cu121、Open3D 0.18.0、PyTorch3D 0.7.8、Kaolin 0.17.0。MoGe、PyTorch3D 和 gsplat 的源版本在 `environments/versions.json` 中记录。

将准备好的环境链接到 `.venvs/sam3d`，或设置 `LAG_PIPELINE_PYTHON` 和 `LAG_API_PYTHON` 指向该环境的 Python。API 还需要主项目 `pyproject.toml` 中列出的基础依赖。

## Qwen 和 SAM2 环境

在已安装 SAM3D 环境的 Python 上创建一个继承基础包的 venv，安装单独的 Qwen 依赖，避免改变 SAM3D 环境中的 transformers：

```bash
/path/to/sam3d/python -m venv --system-site-packages .venvs/qwen-sam
.venvs/qwen-sam/bin/python -m pip install -r environments/qwen-sam2.txt
```

也可以通过 `LAG_QWEN_PYTHON` 指定已有环境。Ultralytics 源码直接由 `models/sam2.py` 从 `third_party/ultralytics` 加载。

## 权重位置

```text
weights/
├── qwen3-vl-8b/         # Qwen/Qwen3-VL-8B-Instruct 模型及处理器文件
├── sam2_t.pt           # 当前已验证的 SAM2 checkpoint
├── moge/model.pt       # MoGe checkpoint
└── sam3d/
    ├── ss_generator.ckpt
    ├── slat_generator.ckpt
    ├── ss_decoder.ckpt
    ├── slat_decoder_gs.ckpt
    ├── slat_decoder_gs_4.ckpt
    └── slat_decoder_mesh.ckpt
```

SAM3D 权重获取方式见其安装说明。模型访问授权及权重使用条款按对应模型要求处理。Qwen、SAM2、MoGe 和 SAM3D 的模型文件均不纳入源码仓库。

推理仅加载本地文件。DINOv2 使用 `third_party/dinov2`，其编码器参数由 SAM3D checkpoint 加载；配置中的 `pretrained: false` 用于避免重复下载外部初始化参数。

## 标定和配置

实际标定放在 `configs/calibration.local.json`，该文件不会提交。示例标定是未确认的单位矩阵，不能直接用于真机。

坐标变换采用 `T_world_cam = T_world_ee @ T_ee_cam`。SAM3D 相机坐标经 `diag(-1,-1,1,1)` 转换到 OpenCV 相机坐标，再转世界坐标。

启动脚本可读取项目根目录的 `.env.local`，也支持调用前已导出的环境变量。运行 `./scripts/setup.sh` 可以检查两个解释器、模型文件及关键包版本。
