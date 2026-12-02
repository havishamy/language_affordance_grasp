# 重构验收记录

2026 年 11 月 23 日在 GPU6（RTX 4090 D，24 GB）执行。两组任务均从历史采集的 RGB、深度、相机内参和末端位姿重新开始，重新运行 Qwen、SAM2 及三个 SAM3D 生成，不使用人工点或缓存 mesh。

## 完整实验

| 采集任务 | 新任务 | 解算时间 | 含打包和接口校验 | 结果 |
| --- | --- | ---: | ---: | --- |
| `5f816025` | `d7ebfac6-270e-4890-97c4-8d78744b56f0` | 147.81 秒 | 153.17 秒 | 通过 |
| `bd03b177` | `aa8596e7-83f0-4049-baec-49acd5930612` | 140.96 秒 | 146.59 秒 | 通过 |

两次 API 上传返回 202，结果和下载返回 200。每次均验证三个真实生成模型、四组非空世界坐标交互点、有限且格式正确的变换矩阵、正尺度、双方向独立优化，以及 ZIP CRC 和清单中每个文件的 SHA256。

Qwen/SAM2、SAM3D 推理及位姿恢复均从重构目录加载。最终 `src/` 文件哈希与两次实验记录逐项一致。两次任务的产物在本地 `runs/verification/` 下，`summary.json` 保存汇总数据。

## 离线检查与回退

29 项测试通过，覆盖输入校验、鉴权、队列失败状态、API 退出清理、解释器与 venv 路径、主轴、位姿参数、Qwen 响应解析和真实网格投影。关键 Python 名称检查与自有代码的暂存区空白检查通过。

另执行一组保存场景的 CPU 投影、世界坐标导出和结果打包，独立标记为 `postprocessing_only`。

原项目的 63 个源文件逐项哈希校验无变化。备份已实际解压到独立测试目录，63 个文件全部匹配。原部署没有被替换，恢复运行只需使用原目录与原启动脚本。

## 与历史数值结果的差异

两组的六个物体实例 mask 与历史结果完全一致，IoU 均为 1.0。重新生成的三维网格和拟合结果没有逐数值相同；原恢复算法的 AST 与数值配置保持一致。

第二组滴瓶的方向选择与历史记录不同。历史两个方向的最终全分辨率 IoU 为 0.769635、0.772603，选择负方向；本次为 0.773501、0.772627，选择正方向。候选分数非常接近，这次验证不能证明方向选择在重复运行中稳定。

验收结论限定为本次两组完整解算、接口及产物验证通过，不代表未知场景下的识别、方向或真实米制位姿精度。未通过修改参数或强制使用历史方向来隐藏该差异；用于真机前仍需检查输出叠加图及姿态。

## 单/双滴瓶兼容验证（2026-11-23）

`./scripts/check.sh` 最终通过 44 项测试，用时 20.451 秒。覆盖旧三物体默认/显式请求、四物体完整 API/ZIP、两个大小分配方向、位置交换、近处小瓶像素框更大、canonical scale 顺序与实物大小相反、刚体变换不变性、统一放大两倍体积代理变为八倍，以及缺失、重复、退化、大小接近、非法阈值、错误产物引用和 NPZ 分数不对应。错误引用任务实际进入 failed，result 返回 409，完整调试包仍可下载。修改的 Python 文件通过 Ruff F/E9 检查，`git diff --check` 通过。

使用原真实任务 `b53c302a-cccd-4b16-a3ff-9bcad7b64010` 的保存模型复放 CPU 投影、导出和打包：广口瓶、烧杯和单滴瓶的 model ID、scale、T_world_object、世界网格顶点与原结果一致，变换及顶点最大差异均为 0。这是后处理兼容验证，没有重新运行神经网络。

四物体自包含模拟任务为 `0699e9d4-99be-42a9-ad57-078a5b6eed25`，上传返回 202，结果与 scope=all 下载返回 200；ZIP 共 168 个文件，CRC 检查通过，PLY 使用 binary_little_endian。排序为 dropper_a 小、dropper_b 大，体积代理比 3.35946571366，采用阈值 1.10。神经网络推理和位姿求解被明确标记为 synthetic；其余接口、编排、投影、导出、排序、校验与打包运行项目代码，不证明真实双滴瓶感知精度。

本机产物位于 `/home/dsj/code/dual_dropper_verification_20261123/`：

- `four_object_simulation/result.json`、`all_bundle.zip`、`verification.json`。
- `single_saved_capture_replay/verification.json`、`compatibility_comparison.json`。

本次新增或修改文件清单（用户提供的需求 TXT 保留原样）：

| 范围 | 文件 |
| --- | --- |
| 实例定义和请求校验 | `src/language_affordance_grasp/instances.py`、`validation.py` |
| 大小排序 | `src/language_affordance_grasp/dropper_size.py` |
| 感知与编排 | `src/language_affordance_grasp/pipeline/perception.py`、`reconstruction.py`、`runner.py` |
| 类别参数继承 | `src/language_affordance_grasp/pose/refinement.py` |
| 导出与人工恢复 | `src/language_affordance_grasp/export.py`、`manual.py` |
| API 和打包 | `src/language_affordance_grasp/api/app.py`、`jobs.py`、`contracts.py`、`bundles.py` |
| 验证脚本 | `scripts/verify_dual_dropper.py`、`verify_experiment.py`、`replay_postprocessing.py` |
| 测试 | `tests/test_dual_dropper.py`、`test_api.py` |
| 依赖与说明 | `pyproject.toml`、`README.md`、`docs/validation.md` |

启动及重启方式见 README 的 API 部分。当前服务需要重启才会加载修改后的代码；单滴瓶仍为默认请求。

## 烧杯选轴修复：GPU6 保存网格复算

默认配置更新为 v6：`support_centerline` 加 `support_tiebreak`。支撑平面仅用于纠正冲突轴，允许厚杯底和噪声；无证据、候选冲突或拟合异常时回退旧中心线，不新增解算失败门槛。方向证据只在 IoU 差距不超过 0.03 时参与平局处理，没有可靠方向证据时仍按最高 IoU 选择。

在 8 组真实历史任务的 24 个保存模型上审计：仅三组异常烧杯轴被修正约 89.71°、86.51°、25.70°；其余 21 个轴的方向保持原值，包括全部 16 个瓶子/滴瓶。

按用户指定，在物理 GPU6 上复算下表四组烧杯。只复用已生成且清理后的网格、图像与深度，运行真实位姿优化，不加载或重新推理 Qwen/SAM/SAM3D。旧/新对照均初始化相同随机种子，仍可能有优化数值波动。

| 任务 | 旧方法轮廓 IoU | 新方法轮廓 IoU | 新杯底/桌面夹角 | 结果 |
| --- | ---: | ---: | ---: | --- |
| b6ba50d7 | 0.4946 | 0.7769 | 0.88° | 横倒恢复直立，方向证据有效 |
| b53c302a | 0.7876 | 0.7350 | 4.71° | 横倒恢复直立，方向证据有效 |
| a67e7bca | 0.7418 | 0.7863 | 2.67° | 倾斜轴修正，缺少方向证据也可完成 |
| 6d17426d | 0.8386 | 0.8369 | 0.25° | 正常主轴保留，方向证据有效 |

第二组的二维轮廓分数有所下降，但三维方向恢复正确，不能用二维 IoU 单独评价姿态。所有复算成功，未通过新增硬性拒绝条件掩盖失败。

最终 `./scripts/check.sh` 通过 51 项测试（21.056 秒），包含单/双滴瓶完整模拟链路、矮宽开口几何、噪声/旋转/尺度、正常轴精确保留、缺失/冲突证据回退及正反方向平局处理。

产物位于 `/home/dsj/code/axis_repair_verification_20261123/`：

- `geometry_audit/verification.json`：24 个模型的选轴依据。
- `final_gpu6/verification.json`：四组 GPU6 复算对照。
- `final_gpu6/{job_id}/new/overlay.png`、`beaker_world_mesh.glb`：修复后的叠加图和网格。
- `final_gpu6/{job_id}/scene_world.glb`：替换修复烧杯后的世界场景，供检查几何姿态使用。

复现脚本为 `scripts/verify_axis_repair.py`，例如：

```bash
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=src .venvs/sam3d/bin/python scripts/verify_axis_repair.py \
  --source runs/complex_demo_jobs/b6ba50d7-fd4b-49ef-9334-ef866673d391 \
  --destination /tmp/axis_repair_review --replay --device cuda:0
```

位姿参数文件和算法由每个解算子进程重新加载，新请求即使用 v6。上述模型用于验证本次选轴修复，不代表未知场景下的完整感知精度保证。

## base z=0 初始化双分支（2026-11-24）

新增可选 multipart 字段 `table_plane_reference`，未传时保留原 depth 桌面估计；合法 base 请求不调用 depth 桌面拟合或底部深度搜索。既有标定链和 SAM3D/OpenCV 基转换不变，新增操作位于最终优化前，只改变 base Z。请求文件、worker 命令和逐对象审计均按 job 独立保存。

62 项测试通过（32.073 秒），覆盖 OpenAPI 正式声明、非法/空请求拒绝、两个相机基的平面表达、XY/R/scale 不变、最低支撑 Z、伪造回执拒绝、三/四物体 API/ZIP 回执一致、进程重启持久化、缓存命中仍初始化、无请求不泄漏，以及旧 depth 分支仍调用原拟合与深度锚点。

GPU6 真实三物体任务 `7674e302-ee07-4b3f-ae61-1964d67f82b3` 完整通过，解算 143.16 秒。重新运行 Qwen/SAM2/SAM3D，不使用缓存或人工点。新增初始化步骤的三个物体矩阵仅 `[2,3]` 变化，XY/R 的差异为 0，尺度逐元素相同，支撑最低 Z 均为 0。结果 API、results ZIP 和 scope=all ZIP 校验通过。

必须保留的限制：同一张历史四物体图的真实重算任务 `17278201-8229-4392-acde-dc1c3962ad3e` 未通过，错误为 `dropper_b/bulb` 投影点为空。复用原实例、部位和生成网格重新优化也重现该错误。四个初始化审计本身均有效，但后续模型未覆盖二维胶头区域；没有伪造 completed/抓取点，没有加入 XY、旋转、尺度或外参补偿来隐藏该失败。完整日志、网格、投影和失败调试 ZIP 均保留。

四物体自包含接口模拟任务 `8f0fa035-ce73-43ac-8483-fff9fce70663` 通过，验证请求→worker→真实 Z-only 初始化数学步骤→回执→完整 ZIP，神经网络与后续求解明确为模拟，不作为真实四物体识别/拟合精度证明。

实际 API/内置 worker 已从 PID 2994263 重启到 3400142，认证健康检查和线上 OpenAPI 字段声明通过；记录在 `runs/api_restart_verification.json`。本地应先按需求文件中的不带 `--execute` 命令采集解算并确认回执，再决定实际执行。

重启后的实际服务再次通过认证健康/OpenAPI 检查，非法 base 参数在排队前返回 400（`runs/api_live_verification.json`）。另在 GPU6 上使用原三物体生成网格、不传参考参数重新运行位姿优化、投影和打包，验证旧 depth 分支成功，所有物体仍标记 `depth_ransac`，没有 base 初始化审计或回执泄漏。记录位于下述 `gpu6_legacy_depth/verification.json`。

产物根目录：`/home/dsj/code/base_table_verification_20261124/`。

- `gpu6_three/result.json`、`all_bundle.zip`、`verification.json`：真实三物体成功结果。
- `gpu6_four/verification.json`：真实四物体失败记录；其 job 子目录保留 `all_bundle.zip`。
- `gpu6_cached_four/`：保存网格的真实重初始化及相同投影失败。
- `simulated_four/result.json`、`all_bundle.zip`、`verification.json`：四物体模拟协议验证。
- `gpu6_legacy_depth/verification.json`、`all_bundle.zip`：不传字段时的真实 depth 分支复算。
- `acceptance_summary.json`：测试、部署、成功和失败分开记录的汇总。

主要变更文件：`table_reference.py`（NumPy 数学与审计校验）、`api/app.py`、`api/jobs.py`、`api/contracts.py`、`validation.py`、`pipeline/runner.py`、`pipeline/reconstruction.py`、`pose/recovery.py`、`export.py`；新增 `tests/test_table_reference.py`、`examples/table_plane_reference.json`、`scripts/restart_api.py/.sh`，并扩展原验证脚本和说明。
