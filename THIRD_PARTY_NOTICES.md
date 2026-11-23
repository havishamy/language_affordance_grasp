# 第三方代码来源

第三方源码与业务代码一起保存，仓库内不使用嵌套 Git 仓库。具体提交版本、来源和本地覆盖文件在 `third_party/sources.json` 中记录。

| 目录 | 来源和用途 | 许可证文件 |
| --- | --- | --- |
| `third_party/sam3d` | 本机 SAM3D fork，提供生成模型及推理基础设施 | `third_party/sam3d/LICENSE` |
| `third_party/ultralytics` | 本机 Ultralytics 版本，提供 SAM2 分割 | `third_party/ultralytics/LICENSE` |
| `third_party/dinov2` | DINOv2 图像编码器实现 | `third_party/dinov2/LICENSE` |

`pose/recovery.py` 和 `pose/axes.py` 从本机 SAM3D 工作树迁移，保留其来源记录及算法行为。Ultralytics 的本地模块修改随源码保存，未在本次目录重构中替换为其他版本。

第三方旧安装说明中的明文访问令牌已从整理后的副本移除。模型权重、MoGe 及已安装 CUDA 扩展分别保留其自身来源和使用要求；本项目未将第三方代码或模型重新声明为统一的宽松许可证。
