# 迁移与回退

重构项目使用独立目录，保留原项目及其未提交状态。测试输出写入重构项目的 `runs/`，不覆盖历史任务。

## 重构范围

模型适配放入 `models/`，实验编排放入 `pipeline/`，主轴和位姿恢复放入 `pose/`。Qwen 提示词、原位姿优化实现和数值参数保持一致；三维投影保留 80000 点采样、0.35 最低阈值、0.85 分位数及 0.01 米扩展参数。

三物体 API 路径与输入输出契约保留。运行入口不再包含旧滴定、玻璃棒搅拌、YOLO 检测、旧 affordance 网络或 GraspNet 抓取流程。Ultralytics 保留用于 SAM2 的源码接口。

## 原项目备份

备份目录包含 `original_project.tar.gz`、原 Git 状态、未提交补丁、源文件哈希和第三方源码快照。实验产物、环境和权重没有复制；这些目录仍保留在原位置。

检查原项目内容是否与重构前一致：

```bash
python scripts/verify_original.py \
  --backup /path/to/backup \
  --source /path/to/original_project
```

## 回退运行

由于原项目没有被替换，回退时直接使用原项目目录和原启动脚本即可。原有环境、权重、配置及历史结果仍可使用。

如需从备份恢复源码，恢复工具只接受一个不存在的新目录，不覆盖已有项目：

```bash
python scripts/restore_snapshot.py \
  --backup /path/to/backup \
  --destination /path/to/restored_original
```

恢复源码后，模型权重、运行环境和历史任务仍使用原有本地资源。未经完整 GPU 解算与 API 下载验证通过，不将重构版本替换为正式部署。
