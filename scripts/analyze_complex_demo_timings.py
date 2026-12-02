#!/usr/bin/env python3
"""Audit historical timings without running the pipeline or changing job artifacts.

Only status intervals and timestamped log intervals are measured directly.
Artifact completion intervals are explicitly marked as estimates, never GPU timings.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path

LOCAL = timezone(timedelta(hours=8))
OBJECTS = ("wide_mouth_bottle", "beaker", "dropper")
REGIONS = (("wide_mouth_bottle", "stopper"), ("wide_mouth_bottle", "body_grasp"),
           ("beaker", "mouth"), ("dropper", "bulb"))
STAMP = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+).*? - (.*)$")


def epoch(value):
    return datetime.fromisoformat(value).timestamp() if value else None


def iso(value):
    return datetime.fromtimestamp(value, LOCAL).isoformat(timespec="milliseconds") if value is not None else None


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def delta(start, end):
    return end - start if start is not None and end is not None else None


def fmt(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def analyze(root):
    attempts, stages, reconstructions = [], [], []
    for status_path in sorted(root.glob("*/status.json")):
        job_dir = status_path.parent
        status = read_json(status_path)
        history = status.get("attempt_history", [])
        versions = history + [status]
        for index, version in enumerate(versions):
            current = index == len(history)
            start = epoch(version.get("started_at"))
            state = version.get("state")
            end = epoch(version.get("completed_at") if state == "completed" else version.get("failed_at"))
            if end is None:
                end = epoch(version.get("updated_at"))
            if start is None or end is None:
                continue
            key = f"{job_dir.name}:{index + 1}"
            output = job_dir / "output"

            def artifact(relative):
                path = output / relative
                if path.is_file():
                    stamp = path.stat().st_mtime
                    # Recovered attempts overwrite paths. Never borrow later artifacts.
                    if start <= stamp <= end + 0.01:
                        return stamp
                return None

            def add(name, begin, finish, source, obj="", region="", quality="artifact_estimate", note=""):
                if begin is None or finish is None:
                    return None
                if finish < begin - 0.01:
                    raise ValueError(f"Non-monotonic boundary in {key}: {name}")
                seconds = max(0.0, finish - begin)
                stages.append(dict(attempt=key, job_id=job_dir.name, attempt_number=index + 1,
                                   stage=name, object=obj, region=region, seconds=seconds,
                                   start_local=iso(begin), end_local=iso(finish),
                                   quality=quality, source=source, note=note))
                return seconds

            log_path = output / "pipeline.log"
            log = log_path.read_text(encoding="utf-8", errors="replace") if current and log_path.is_file() else ""
            mode = "manual" if "[STAGE] manual_affordance" in log else "model" if log else "unknown"
            if not current:
                mode = "model" if "affordance_validation" in str(version.get("error")) else "unknown"
            row = dict(attempt=key, job_id=job_dir.name, attempt_number=index + 1,
                       capture_id=status.get("metadata", {}).get("capture_id"), mode=mode, state=state,
                       gpu=(re.search(r"Physical GPU: (\d+)", log).group(1)
                            if re.search(r"Physical GPU: (\d+)", log)
                            else status.get("metadata", {}).get("gpu")),
                       started_local=iso(start), ended_local=iso(end), worker_seconds=end - start,
                       preworker_seconds=None, package_status_seconds=None, human_wait_seconds=None,
                       validation_seconds=None, segmentation_seconds=None, affordance_seconds=None,
                       reconstruction_seconds=None, sam3d_startup_load_seconds=None,
                       sam3d_inference_seconds=None, pose_scale_fit_seconds=None,
                       reconstruction_export_seconds=None, projection_export_seconds=None,
                       network_upload_seconds=None, network_download_seconds=None,
                       network_polling_seconds=None, phase_sum_error_seconds=None)
            if index == 0:
                row["preworker_seconds"] = add("api_preworker", epoch(status.get("created_at")), start,
                    "status.created_at -> first started_at", quality="status_measured",
                    note="服务端建任务后的保存/校验/排队；HTTP multipart 解析已发生，不能代表网络上传")
            if current and state == "completed":
                row["package_status_seconds"] = add("api_package_status", end, epoch(status.get("updated_at")),
                    "status.completed_at -> updated_at", quality="status_measured",
                    note="结果打包及状态持久化窗口；不是下载耗时")
            if current and history:
                row["human_wait_seconds"] = add("manual_resume_wait", epoch(history[-1].get("failed_at")),
                    epoch(status.get("resumed_at")), "attempt_history.failed_at -> status.resumed_at",
                    quality="status_measured", note="含人工处理/等待，不计入本次计算和通信")
            intrinsics = artifact("run_inputs/intrinsics_canonical.json")
            row["validation_seconds"] = add("initial_validation", start, intrinsics,
                "status.started_at -> run_inputs/intrinsics_canonical.json mtime")
            previous = intrinsics
            for obj in OBJECTS:
                finish = artifact(f"00_segmentation/{obj}/detections.json")
                add("object_segmentation", previous, finish,
                    "previous artifact completion -> detections.json mtime", obj,
                    note="首物体含标定校验；各物体含进程/conda/模型加载及相邻阶段退出")
                previous = finish
            segmentation_end = previous
            if intrinsics is not None and segmentation_end is not None:
                row["segmentation_seconds"] = segmentation_end - intrinsics

            previous = segmentation_end
            last_affordance = None
            for obj, region in REGIONS:
                base = f"01_affordance/{obj}/{region}"
                prepared = artifact(f"{base}/prepare_metadata.json")
                metadata = artifact(f"{base}/affordance_metadata.json")
                quality = artifact(f"{base}/quality_metrics.json")
                # Manual resume leaves older model outputs behind; filter by attempt time.
                model_outputs = [artifact(f"{base}/model_output/{name}") for name in
                                 ("affordance_heatmap.npy", "affordance_heatmap.png", "affordance_overlay.png")]
                model_end = max((v for v in model_outputs if v is not None), default=None)
                if mode == "manual":
                    add("manual_affordance", previous, quality, "previous artifact -> quality_metrics.json mtime",
                        obj, region, note="四个手工点已提交后的热图生成；不含人工点选时间；首项含mask校验")
                else:
                    add("affordance_prepare", previous, prepared,
                        "previous artifact -> prepare_metadata.json mtime", obj, region,
                        note="首部位含三个mask校验")
                    add("affordance_inference", prepared, model_end,
                        "prepare_metadata.json -> last model_output file mtime", obj, region,
                        note="含环境启动/模型加载/推理/输出保存；无法分离纯GPU推理")
                    add("affordance_remap", model_end, metadata,
                        "last model_output file -> affordance_metadata.json mtime", obj, region)
                    add("affordance_validation", metadata, quality,
                        "affordance_metadata.json -> quality_metrics.json mtime", obj, region)
                if quality is not None:
                    previous = last_affordance = quality
                else:
                    previous = None
            separation = artifact("01_affordance/wide_mouth_bottle/separation_metrics.json")
            if separation is not None:
                add("affordance_separation", last_affordance, separation,
                    "last quality_metrics.json -> separation_metrics.json mtime")
                last_affordance = separation
            if segmentation_end is not None and last_affordance is not None:
                row["affordance_seconds"] = last_affordance - segmentation_end

            blocks = re.split(r"\[STAGE\] object_reconstruction\s*", log)[1:]
            reconstruction_start = last_affordance
            previous = reconstruction_start
            job_reconstruction = []
            for obj, block in zip(OBJECTS, blocks):
                events = []
                for line in block.split("[STAGE]", 1)[0].splitlines():
                    match = STAMP.match(line)
                    if match:
                        timestamp = datetime.strptime(match[1], "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=LOCAL).timestamp()
                        if start <= timestamp <= end:
                            events.append((timestamp, match[2]))

                def event(needle):
                    return next((t for t, message in events if needle in message), None)

                loaded = event("Loading model weights completed!")
                sampling = event("Sampling sparse structure:")
                finished = event("Finished!")
                axis = event("Initial axis-direction selection IoUs:")
                step_zero = event("device=cuda step=0 ")
                trace_end = artifact(f"02_sam3d/{obj}/optimization_trace.jsonl")
                scale_end = artifact(f"02_sam3d/{obj}/overlay_scale_search_best.png")
                pose_end = artifact(f"02_sam3d/{obj}/pose_result.json")
                trace_path = output / f"02_sam3d/{obj}/optimization_trace.jsonl"
                trace = [json.loads(s) for s in trace_path.read_text().splitlines()] if trace_end else []
                steps = [v for v in trace if v.get("event") == "optimization_step"]
                config = next((v for v in trace if v.get("event") == "optimization_start"), {})
                last = next((v for v in reversed(trace) if v.get("event") == "optimization_end"), {})
                init_begin = events[0][0] if events else None
                item = dict(attempt=key, job_id=job_dir.name, object=obj,
                    startup_load_seconds=add("sam3d_startup_load", previous, loaded,
                        "previous phase completion -> model weights completed log", obj,
                        note="含进程启动/import/模型加载；后两物体包含前进程退出间隔"),
                    logged_import_load_seconds=delta(init_begin, loaded),
                    inference_seconds=add("sam3d_inference", loaded, finished,
                        "weights completed -> Finished! logs", obj, quality="log_measured",
                        note="含输入准备；CPU墙钟区间，非CUDA event计时"),
                    sampling_to_finished_seconds=delta(sampling, finished),
                    geometry_init_seconds=add("pose_geometry_init", finished, axis,
                        "Finished! -> axis direction selection logs", obj, quality="log_measured"),
                    scale_search_seconds=add("scale_search", axis, scale_end,
                        "axis direction log -> scale search overlay mtime", obj,
                        note="19候选搜索及相关准备/可视化"),
                    optimizer_setup_first_step_seconds=add("optimizer_setup_first_step", scale_end, step_zero,
                        "scale search overlay mtime -> step=0 log", obj),
                    adam_after_step0_seconds=add("adam_after_step0", step_zero, trace_end,
                        "step=0 log -> optimization_trace.jsonl final mtime", obj,
                        note="不含首步计算，含后续step/日志/可视化；不能视为完整Adam纯计算耗时"),
                    pose_scale_fit_seconds=delta(finished, trace_end),
                    export_seconds=add("reconstruction_export", trace_end, pose_end,
                        "optimization trace final mtime -> final pose_result.json mtime", obj),
                    total_seconds=delta(previous, pose_end),
                    executed_steps=len(steps), last_step=max((v["step"] for v in steps), default=None),
                    best_step=last.get("best_step"), scale_candidates=config.get("scale_search_steps"),
                    scale_only_steps=config.get("scale_only_steps"), planned_steps=config.get("optimize_steps"),
                    initial_scale=last.get("geometric_initial_scale"), final_scale=last.get("final_scale"),
                    quality="mixed_log_and_artifact_estimate")
                item["ms_per_step_after_step0"] = (1000 * item["adam_after_step0_seconds"] / (len(steps) - 1)
                    if item["adam_after_step0_seconds"] is not None and len(steps) > 1 else None)
                reconstructions.append(item)
                job_reconstruction.append(item)
                previous = pose_end
            if len(job_reconstruction) == 3 and previous is not None and reconstruction_start is not None:
                row["reconstruction_seconds"] = previous - reconstruction_start
                for dest, source in (("sam3d_startup_load_seconds", "startup_load_seconds"),
                                     ("sam3d_inference_seconds", "inference_seconds"),
                                     ("pose_scale_fit_seconds", "pose_scale_fit_seconds"),
                                     ("reconstruction_export_seconds", "export_seconds")):
                    values = [v[source] for v in job_reconstruction]
                    row[dest] = sum(values) if all(v is not None for v in values) else None
                row["projection_export_seconds"] = add("projection_export_api_check", previous, end,
                    "dropper final pose_result.json mtime -> status.completed_at",
                    note="含最后进程退出、四部位3D投影、结果导出及API结果校验")
                phase_keys = ("validation_seconds", "segmentation_seconds", "affordance_seconds",
                              "sam3d_startup_load_seconds", "sam3d_inference_seconds", "pose_scale_fit_seconds",
                              "reconstruction_export_seconds", "projection_export_seconds")
                if all(row[k] is not None for k in phase_keys):
                    row["phase_sum_error_seconds"] = sum(row[k] for k in phase_keys) - row["worker_seconds"]
                    if abs(row["phase_sum_error_seconds"]) > 0.02:
                        raise ValueError(f"Phase reconciliation failed: {key}")
            elif current and state == "failed" and last_affordance is not None:
                add("failure_exit", last_affordance, end, "last quality_metrics.json mtime -> status.failed_at")
            error = version.get("error") or {}
            row["error_stage"] = error.get("stage") if isinstance(error, dict) else None
            row["error_code"] = error.get("code") if isinstance(error, dict) else None
            row["notes"] = ("原尝试日志/分割产物被手工重跑覆盖；仅保留可确认属于该尝试的模型输出窗口"
                            if not current else "缺失inputs/output/worker.log；分阶段不可恢复"
                            if not log else "分割和affordance为产物时间估算；不代表纯推理")
            attempts.append(row)
    attempts.sort(key=lambda r: r["started_local"])
    order = {r['attempt']: i for i, r in enumerate(attempts)}
    reconstructions.sort(key=lambda r: (order[r['attempt']], OBJECTS.index(r['object'])))
    return attempts, stages, reconstructions


def stats(rows, keys, group):
    result = []
    for key in keys:
        values = [r[key] for r in rows if isinstance(r.get(key), (float, int))]
        if values:
            result.append(dict(group=group, metric=key, n=len(values), mean=statistics.mean(values),
                               median=statistics.median(values), min=min(values), max=max(values),
                               sample_std=statistics.stdev(values) if len(values) > 1 else None))
    return result


def write_csv(path, rows):
    if rows:
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def plot(path, rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, ax = plt.subplots(figsize=(11, 4.5), layout="constrained")
    left = [0.0] * len(rows)
    for key, label, color in (
        ("validation_seconds", "Initial checks", "#94a3b8"),
        ("segmentation_seconds", "Segmentation (estimate)", "#3b82f6"),
        ("affordance_seconds", "Affordance (estimate)", "#10b981"),
        ("sam3d_startup_load_seconds", "SAM3D startup / load / gaps", "#f59e0b"),
        ("sam3d_inference_seconds", "SAM3D inference window", "#8b5cf6"),
        ("pose_scale_fit_seconds", "Pose / scale fitting (estimate)", "#ef4444"),
        ("reconstruction_export_seconds", "3D export (estimate)", "#fda4af"),
        ("projection_export_seconds", "Projection / export / checks", "#64748b")):
        values = [r[key] for r in rows]
        ax.barh(range(len(rows)), values, left=left, label=label, color=color)
        left = [x + y for x, y in zip(left, values)]
    for i, row in enumerate(rows):
        ax.text(left[i] + 2, i, f'{row["worker_seconds"]:.1f}s', va="center", fontsize=9)
    ax.set_yticks(range(len(rows)), [r["job_id"][:8] + (" (manual resume)" if r["mode"] == "manual" else "") for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, max(left) * 1.16)
    ax.set_xlabel("Wall time (seconds); artifact intervals are estimates")
    ax.set_title("Complex demo: four successful compute attempts")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return True


def report(root, destination, attempts, stages, objects, summaries, chart):
    success = [r for r in attempts if r["state"] == "completed"]
    automatic = [r for r in success if r["mode"] == "model"]
    automatic_keys = {r['attempt'] for r in automatic}
    automatic_objects = [r for r in objects if r['attempt'] in automatic_keys]
    fit_average = lambda key: sum(r[key] for r in automatic_objects) / len(automatic)
    mean = lambda key: statistics.mean(r[key] for r in automatic)
    lines = ["# complex_demo 历史耗时统计", "", f"统计目录：`{root}`。生成时间：{datetime.now(LOCAL).isoformat(timespec='seconds')}。",
        "", f"发现 {len(set(r['job_id'] for r in attempts))} 个任务、{len(attempts)} 次执行尝试：{len(success)} 次完成（{len(automatic)} 次自动、{len(success)-len(automatic)} 次人工恢复），{len(attempts)-len(success)} 次失败。",
        "启动脚本启动统一 API；本报告仅统计 complex_demo_jobs，不纳入同服务的 api_jobs/stirring_jobs。没有重跑模型，也没有修改服务、历史产物或现有业务代码。",
        "", "## 统计口径与可信度", "",
        "- 所有时间单位为秒，日期按 Asia/Shanghai（UTC+8）。总耗时取每次 started_at 到 completed_at/failed_at。completed_at 在结果打包之前，打包/状态更新另列。",
        "- **直接记录**：status 的时间戳差；SAM3D 带毫秒时间戳日志之间的墙钟区间。它们仍不是 CUDA event 计时。",
        "- **估算**：旧脚本的 [STAGE] 没有时间戳。用相邻产物 mtime 作完成边界，包含环境/进程启动、加载、输出保存以及边界间的退出时间。历史文件若被复制且没有保留 mtime，或被后续修改，这些估算将失效。",
        "- 分割：intrinsics_canonical.json → 三个 detections.json；首物体含标定校验。affordance：最后一个 detections.json → 最后 quality/separation；含三个 mask 校验。",
        "- SAM3D 启动/加载：上个产物完成 → Loading model weights completed!，含 conda/import/加载及相邻进程间隔。推理：weights completed → Finished!，含少量输入准备。",
        "- 位姿尺度求解：Finished! → optimization_trace.jsonl 最终 mtime，含几何/深度锚点初始化、轴向选择、19 候选尺度搜索、Adam 迭代。重建导出与投影导出另列。各成功尝试的非重叠阶段总和已与 worker 总耗时核对。",
        "- 同一任务重跑按 attempt_history 分开。0ce85727 首次尝试的 worker/pipeline 日志、分割等已被覆盖，仅留下部分原始模型输出，缺失阶段留空，不用新产物补旧时间。87bc697f 只剩 status.json。",
        "", "## 每次执行尝试", "", "|任务/尝试|开始（本地）|方式/状态|计算耗时|分割≈|affordance≈|3D重建合计≈|说明|", "|---|---|---|---:|---:|---:|---:|---|"]
    for r in attempts:
        note = "烧杯 mouth 校验失败，后续未执行" if r['job_id'].startswith('91440') or (r['job_id'].startswith('0ce8') and r['attempt_number'] == 1) else "仅status，无法分阶段" if r['job_id'].startswith('87bc') else "人工点后重跑" if r['mode'] == 'manual' else "自动完成"
        lines.append(f"|{r['job_id'][:8]}/{r['attempt_number']}|{r['started_local'][:19].replace('T', ' ')}|{r['mode']}/{r['state']}|{fmt(r['worker_seconds'])}|{fmt(r['segmentation_seconds'])}|{fmt(r['affordance_seconds'])}|{fmt(r['reconstruction_seconds'])}|{note}|")
    lines += ["", "失败任务未到达的步骤不记为 0；其耗时不混入成功任务平均值。人工恢复的 affordance 时间仅为四张热图生成，不含人工操作。", "", "## 成功尝试的非重叠分解", "",
        "|任务/尝试|初始校验≈|分割≈|affordance≈|SAM3D启动/加载≈|SAM3D推理窗口|位姿尺度求解≈|3D导出≈|投影/导出/校验≈|计算总计|", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    keys = ("validation_seconds", "segmentation_seconds", "affordance_seconds", "sam3d_startup_load_seconds", "sam3d_inference_seconds", "pose_scale_fit_seconds", "reconstruction_export_seconds", "projection_export_seconds", "worker_seconds")
    for r in success:
        lines.append(f"|{r['job_id'][:8]}/{r['attempt_number']}|" + "|".join(fmt(r[k]) for k in keys) + "|")
    lines += ["|自动完成均值（n=3）|" + "|".join(fmt(mean(k)) for k in keys) + "|", "",
        f"自动成功三次平均 **{mean('worker_seconds'):.2f} s（{mean('worker_seconds')/60:.2f} min）**；三物体重建合计约 {mean('reconstruction_seconds'):.2f} s，占总计算时间 {100*mean('reconstruction_seconds')/mean('worker_seconds'):.1f}%。",
        f"其中 SAM3D 启动/加载/进程间隔约 {mean('sam3d_startup_load_seconds'):.2f} s，占 {100*mean('sam3d_startup_load_seconds')/mean('worker_seconds'):.1f}%；SAM3D 推理窗口约 {mean('sam3d_inference_seconds'):.2f} s；位姿尺度求解整个窗口约 {mean('pose_scale_fit_seconds'):.2f} s。",
        f"位姿尺度求解再分解：几何/锚点/轴向初始化平均合计 {fit_average('geometry_init_seconds'):.2f} s，19候选尺度搜索及准备约 {fit_average('scale_search_seconds'):.2f} s，优化器准备及首步约 {fit_average('optimizer_setup_first_step_seconds'):.2f} s，Adam后续迭代窗口约 {fit_average('adam_after_step0_seconds'):.2f} s；每物体后续迭代约 {statistics.mean(r['ms_per_step_after_step0'] for r in automatic_objects):.2f} ms/step，含日志和可视化。",
        "这些样本来自不同场景/GPU，样本数小，不能解释为硬件基准或因果加速比。",
        "", "## 分割与 affordance 明细", "",
        "分割逐物体估算（首物体含标定校验，各项含环境和模型加载）：", "",
        "|任务/尝试|广口瓶≈|烧杯≈|滴瓶≈|", "|---|---:|---:|---:|"]
    for r in attempts:
        vals = {s['object']: s['seconds'] for s in stages if s['attempt'] == r['attempt'] and s['stage'] == 'object_segmentation'}
        lines.append(f"|{r['job_id'][:8]}/{r['attempt_number']}|" + "|".join(fmt(vals.get(o)) for o in OBJECTS) + "|")
    lines += ["", "模型 affordance 调用窗口（输入准备完成 → 模型三个输出文件全部写入；含启动/加载/推理/保存，非纯模型耗时）：", "",
        "|任务/尝试|瓶塞≈|瓶身≈|烧杯口≈|滴瓶胶头≈|", "|---|---:|---:|---:|---:|"]
    for r in attempts:
        vals = {(s['object'],s['region']):s['seconds'] for s in stages if s['attempt'] == r['attempt'] and s['stage'] == 'affordance_inference'}
        lines.append(f"|{r['job_id'][:8]}/{r['attempt_number']}|" + "|".join(fmt(vals.get(k)) for k in REGIONS) + "|")
    lines += ["", "预处理、remap、各部位校验、分离检查的逐项时间与起止证据见 stages.csv。0ce85727/1 的保留模型文件只支持以上三次调用窗口，其分割总耗时不可恢复。",
        "", "## SAM3D、尺度搜索及位姿迭代明细", "",
        "|任务|物体|启动/加载≈|推理窗口|几何初始化|尺度搜索≈|Adam后续迭代≈|实际步数/计划|最佳step|求解合计≈|", "|---|---|---:|---:|---:|---:|---:|---|---:|---:|"]
    for o in objects:
        lines.append(f"|{o['job_id'][:8]}|{o['object']}|{fmt(o['startup_load_seconds'])}|{fmt(o['inference_seconds'])}|{fmt(o['geometry_init_seconds'])}|{fmt(o['scale_search_seconds'])}|{fmt(o['adam_after_step0_seconds'])}|{o['executed_steps']}/{o['planned_steps']}|{o['best_step']}|{fmt(o['pose_scale_fit_seconds'])}|")
    lines += ["", "每物体尺度候选为 19 个，前 15 个 Adam step 只优化尺度，之后联合优化 log-scale、yaw、depth_shift、side_shift；计划上限 120 步，部分提前停止。当前 depth-anchor 分支把轴向对齐和深度锚点设为硬约束，lr_tilt/lr_lift 仅为接口兼容保留，不是自由优化变量。step 从 0 开始，因此停止于 step=45 表示实际执行 46 步。最佳 step 与实际停止 step 不同。",
        "Adam 列取 step=0 日志到 trace 最终写入，排除了首步已完成的计算，含日志及可视化输出；其耗时是后续迭代窗口估算。trace 本身未记录每步时间，不能准确拆开前 15 步和后续联合阶段，也不能分配独立的旋转/平移/尺度耗时。详细步数、每步平均窗口、初始/最终尺度及边界见 reconstruction_objects.csv。",
        "", "## 与本地通信、打包和人工等待", "",
        "**网络上传、结果下载、轮询 RTT 和客户端端到端耗时均不可从现存服务端产物恢复，统计为未知。** 没有发现相关客户端请求计时日志；上传字节数或 zip 大小不能换算网络耗时。",
        "FastAPI 的 multipart 解析在进入接口和 create_job 前已经发生。created_at→started_at 仅包括服务端保存已解析上传、校验、排队和线程调度，不能用作网络上传耗时。completed_at 在 build_complex_bundle 之前记录，updated_at 才是打包后状态更新时间；这个差值也不是下载时间。",
        "", "|任务/尝试|服务端建任务到启动|打包/状态更新窗口|失败到人工恢复入队|网络上传/下载/轮询|", "|---|---:|---:|---:|---|"]
    for r in attempts:
        lines.append(f"|{r['job_id'][:8]}/{r['attempt_number']}|{fmt(r['preworker_seconds'],4)}|{fmt(r['package_status_seconds'],4)}|{fmt(r['human_wait_seconds'],4)}|未知|")
    resumed = next((r for r in success if r['human_wait_seconds'] is not None), None)
    if resumed:
        job_attempts = [r for r in attempts if r['job_id'] == resumed['job_id']]
        lifecycle = epoch(resumed['ended_local']) + resumed['package_status_seconds'] - epoch(job_attempts[0]['started_local']) + job_attempts[0]['preworker_seconds']
        lines += ["", f"0ce85727：首次失败计算 {job_attempts[0]['worker_seconds']:.2f} s；等待人工恢复 {resumed['human_wait_seconds']:.2f} s（{resumed['human_wait_seconds']/60:.2f} min）；重跑计算 {resumed['worker_seconds']:.2f} s。两次实际计算合计 {sum(r['worker_seconds'] for r in job_attempts):.2f} s；建任务到最终可用约 {lifecycle:.2f} s，包含人工等待。"]
    lines += ["", "## 汇总统计", "", "以下只统计三次自动完成任务；完整四次成功及12个物体的统计见 summary_statistics.csv。std 为样本标准差。", "",
        "|指标|n|均值|中位数|最小|最大|std|", "|---|---:|---:|---:|---:|---:|---:|"]
    for s in summaries:
        if s['group'] == 'automatic_success':
            lines.append(f"|{s['metric']}|{s['n']}|" + "|".join(fmt(s[k]) for k in ('mean','median','min','max','sample_std')) + "|")
    if chart:
        lines += ["", "![成功尝试耗时分解](timing_breakdown.png)"]
    lines += ["", "## 后续精确计时所需记录", "",
        "1. run_stage 为每次尝试、stage/object/region 记录 UTC 起止、perf_counter_ns 持续时间与退出码；每次尝试独立保存日志，避免覆盖。",
        "2. SAM3D 在模型构造、inference、几何初始化、尺度搜索、前15步、联合优化前后分别计时。GPU 真实完成时间需 CUDA event 或计时边界同步，不能仅用异步调用返回时间。",
        "3. API 分别记录接收请求、保存/校验完成、入队、worker启动、计算结束、打包完成。客户端记录上传请求与202响应、每次轮询RTT、下载首字节/末字节和最终结果可用时间；RTT本身仍包含服务端处理。",
        "", "本次仅生成离线统计器和统计文件，上述埋点为后续建议，尚未写入运行代码。", "",
        "数据文件：attempts.csv（每次尝试）、stages.csv（逐步骤和证据边界）、reconstruction_objects.csv（逐物体求解）、summary_statistics.csv（分组统计）、timing_analysis.json（未舍入数据）。所有CSV采用UTF-8 BOM，可直接用Excel打开。", ""]
    (destination / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    repo = Path(__file__).resolve().parents[1]
    parser.add_argument("--root", type=Path, default=repo / "runs/complex_demo_jobs")
    parser.add_argument("--output-dir", type=Path, default=repo / "runs/complex_demo_timing_analysis")
    args = parser.parse_args()
    root, destination = args.root.resolve(), args.output_dir.resolve()
    if destination == root or root in destination.parents:
        parser.error("Keep analysis output outside the source job tree")
    attempts, stages, objects = analyze(root)
    success = [r for r in attempts if r['state'] == 'completed']
    automatic = [r for r in success if r['mode'] == 'model']
    if not automatic:
        parser.error("No automatic completed attempts available for this report")
    metrics = ("worker_seconds", "segmentation_seconds", "affordance_seconds", "reconstruction_seconds",
               "sam3d_startup_load_seconds", "sam3d_inference_seconds", "pose_scale_fit_seconds",
               "reconstruction_export_seconds", "projection_export_seconds", "package_status_seconds")
    summaries = stats(automatic, metrics, "automatic_success") + stats(success, metrics, "all_success")
    object_metrics = ("startup_load_seconds", "inference_seconds", "geometry_init_seconds", "scale_search_seconds",
                      "adam_after_step0_seconds", "pose_scale_fit_seconds", "executed_steps", "ms_per_step_after_step0")
    summaries += stats(objects, object_metrics, "all_success_objects")
    automatic_keys = {r['attempt'] for r in automatic}
    summaries += stats([r for r in objects if r['attempt'] in automatic_keys], object_metrics, "automatic_success_objects")
    for obj in OBJECTS:
        summaries += stats([r for r in objects if r['object'] == obj], object_metrics, obj)
    destination.mkdir(parents=True, exist_ok=True)
    for name, rows in (("attempts", attempts), ("stages", stages), ("reconstruction_objects", objects), ("summary_statistics", summaries)):
        write_csv(destination / f"{name}.csv", rows)
    (destination / "timing_analysis.json").write_text(json.dumps(dict(
        source_root=str(root), timezone="Asia/Shanghai", attempts=attempts, stages=stages,
        reconstruction_objects=objects, summary_statistics=summaries), ensure_ascii=False, indent=2), encoding="utf-8")
    chart = plot(destination / "timing_breakdown.png", success)
    report(root, destination, attempts, stages, objects, summaries, chart)
    print(json.dumps(dict(output_dir=str(destination), jobs=len(set(r['job_id'] for r in attempts)),
                          attempts=len(attempts), completed=len(success), object_runs=len(objects),
                          phase_max_error_seconds=max(abs(r['phase_sum_error_seconds'] or 0) for r in success)), indent=2))


if __name__ == "__main__":
    main()
