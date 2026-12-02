from __future__ import annotations
from contextlib import asynccontextmanager

import hmac
import json
import math
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    UploadFile,
    Request,
)
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image as PILImage

from .settings import ApiSettings
from .jobs import JobManager
from .bundles import build_complex_bundle
from language_affordance_grasp.table_reference import parse_reference
from language_affordance_grasp.utils import write_json, utc_now, save_upload
from language_affordance_grasp.validation import (
    ContractError,
    validate_inputs,
    validate_request_shape,
    validate_minimum_dropper_size_ratio,
)
from language_affordance_grasp.instances import (
    SINGLE_OBJECTS,
    DUAL_OBJECTS,
    region_pairs,
)

Workflow = Literal["complex_demo"]
MANUAL_AFFORDANCE_POINT_PATHS = (
    ("wide_mouth_bottle", "stopper"),
    ("wide_mouth_bottle", "body_grasp"),
    ("beaker", "mouth"),
    ("dropper", "bulb"),
)


def _decode_request_json(value: str, label: str) -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=400, detail=f"{label} must be valid JSON: {exc}"
        ) from exc


def _validate_common_form(depth_scale: float, gpu: int | None) -> None:
    if not (0.0 < depth_scale <= 1.0):
        raise HTTPException(status_code=400, detail="depth_scale must be in (0, 1]")
    if gpu is not None and not (0 <= gpu <= 63):
        raise HTTPException(
            status_code=400, detail="gpu must be a non-negative physical GPU index"
        )


def _normalize_manual_affordance_points(
    payload: Any, width: int, height: int, objects=SINGLE_OBJECTS
) -> dict[str, dict[str, list[float]]]:
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=400, detail="Manual affordance payload must be a JSON object"
        )
    normalized: dict[str, dict[str, list[float]]] = {}
    for object_name, region_name in region_pairs(objects):
        object_points = payload.get(object_name)
        point = (
            object_points.get(region_name) if isinstance(object_points, dict) else None
        )
        if not isinstance(point, list) or len(point) != 2:
            raise HTTPException(
                status_code=400,
                detail=f"{object_name}.{region_name} must be [u, v]",
            )
        try:
            u, v = float(point[0]), float(point[1])
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"{object_name}.{region_name} must contain numeric coordinates",
            ) from exc
        if not math.isfinite(u) or not math.isfinite(v):
            raise HTTPException(
                status_code=400,
                detail=f"{object_name}.{region_name} contains NaN or Inf",
            )
        if not (0.0 <= u < width and 0.0 <= v < height):
            raise HTTPException(
                status_code=400,
                detail=f"{object_name}.{region_name}={[u, v]} is outside the {width}x{height} image",
            )
        normalized.setdefault(object_name, {})[region_name] = [u, v]
    return normalized


def _manual_resume_prerequisites(job_dir: Path, objects=SINGLE_OBJECTS) -> list[str]:
    missing: list[str] = []
    for relative in (
        "inputs/rgb.png",
        "inputs/depth.png",
        "inputs/camera.json",
        "inputs/T_world_ee.json",
    ):
        if not (job_dir / relative).is_file():
            missing.append(relative)
    for object_name in objects:
        relative = f"output/00_segmentation/{object_name}/mask.png"
        path = job_dir / relative
        if not path.is_file():
            missing.append(relative)
            continue
        try:
            if PILImage.open(path).convert("L").getbbox() is None:
                missing.append(f"{relative} (empty)")
        except OSError:
            missing.append(f"{relative} (unreadable)")
    validation = job_dir / "output/00_segmentation/instance_validation.json"
    if validation.is_file():
        try:
            if (
                json.loads(validation.read_text(encoding="utf-8")).get("valid")
                is not True
            ):
                missing.append(
                    "distinct object instances (manual affordance points cannot repair duplicate instances)"
                )
        except (OSError, ValueError):
            missing.append("readable object instance validation")
    return missing


def _manual_affordance_ui_html(job_id: str, objects=SINGLE_OBJECTS) -> str:
    template = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Manual Affordance Points</title>
  <style>
    body { font-family: sans-serif; margin: 20px; background: #17191d; color: #eee; }
    main { max-width: 980px; margin: auto; }
    canvas { max-width: 100%; height: auto; border: 1px solid #555; cursor: crosshair; }
    button, select { margin: 5px 4px 5px 0; padding: 8px 12px; }
    #steps li.active { color: #ffe066; font-weight: bold; }
    #steps li.done { color: #8ce99a; }
    #status { white-space: pre-wrap; padding: 10px; background: #24272d; }
  </style>
</head>
<body><main>
  <h2>人工指定四个 Affordance 点</h2>
  <p>依次点击：广口瓶塞、广口瓶身抓取点、烧杯口、滴管胶头。坐标使用原始图像像素。</p>
  <label>底图：</label>
  <select id="view">
    <option value="rgb">原始 RGB</option>
    <option value="wide_mouth_bottle">广口瓶分割</option>
    <option value="beaker">烧杯分割</option>
    <option value="dropper">滴管分割</option>
  </select>
  <button id="undo">撤销</button><button id="reset">重置</button>
  <ol id="steps"></ol>
  <canvas id="canvas"></canvas><br>
  <button id="submit" disabled>提交并继续三维计算</button>
  <div id="status">正在载入…</div>
<script>
const jobId = "__JOB_ID__";
const base = `/v1/complex-demo/jobs/${jobId}/manual-affordances`;
const specs = [
  ["wide_mouth_bottle", "stopper", "广口瓶塞", "#ff6b6b"],
  ["wide_mouth_bottle", "body_grasp", "广口瓶身抓取点", "#ffa94d"],
  ["beaker", "mouth", "烧杯口", "#74c0fc"],
  ["dropper", "bulb", "滴管胶头", "#da77f2"]
];
const fragment = new URLSearchParams(location.hash.slice(1));
let token = fragment.get("token") || prompt("请输入 LAG_API_TOKEN");
let points = [];
let background = new Image();
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const statusBox = document.getElementById("status");
const headers = () => ({Authorization: `Bearer ${token}`});

function renderSteps() {
  const list = document.getElementById("steps");
  list.innerHTML = "";
  specs.forEach((spec, index) => {
    const li = document.createElement("li");
    li.textContent = points[index] ? `${spec[2]}: (${points[index][0].toFixed(1)}, ${points[index][1].toFixed(1)})` : spec[2];
    li.className = points[index] ? "done" : (index === points.length ? "active" : "");
    list.appendChild(li);
  });
  document.getElementById("submit").disabled = points.length !== specs.length;
}

function draw() {
  if (!background.naturalWidth) return;
  ctx.drawImage(background, 0, 0, canvas.width, canvas.height);
  points.forEach((point, index) => {
    ctx.beginPath(); ctx.arc(point[0], point[1], 8, 0, Math.PI * 2);
    ctx.fillStyle = specs[index][3]; ctx.fill();
    ctx.lineWidth = 2; ctx.strokeStyle = "white"; ctx.stroke();
    ctx.font = "16px sans-serif"; ctx.fillStyle = "white";
    ctx.fillText(`${index + 1}. ${specs[index][2]}`, point[0] + 10, Math.max(18, point[1] - 10));
  });
}

async function loadView() {
  const kind = document.getElementById("view").value;
  const response = await fetch(`${base}/image/${kind}`, {headers: headers()});
  if (!response.ok) throw new Error(await response.text());
  const blob = await response.blob();
  background = new Image();
  background.onload = () => { canvas.width = background.naturalWidth; canvas.height = background.naturalHeight; draw(); };
  background.src = URL.createObjectURL(blob);
}

canvas.addEventListener("click", event => {
  if (points.length >= specs.length) return;
  const rect = canvas.getBoundingClientRect();
  points.push([(event.clientX - rect.left) * canvas.width / rect.width, (event.clientY - rect.top) * canvas.height / rect.height]);
  renderSteps(); draw();
});
document.getElementById("view").addEventListener("change", () => loadView().catch(error => statusBox.textContent = error));
document.getElementById("undo").onclick = () => { points.pop(); renderSteps(); draw(); };
document.getElementById("reset").onclick = () => { points = []; renderSteps(); draw(); };
document.getElementById("submit").onclick = async () => {
  const payload = {};
  specs.forEach((spec, index) => { payload[spec[0]] ||= {}; payload[spec[0]][spec[1]] = points[index]; });
  statusBox.textContent = "正在提交…";
  const response = await fetch(base, {method: "POST", headers: {...headers(), "Content-Type": "application/json"}, body: JSON.stringify(payload)});
  const body = await response.json();
  if (!response.ok) { statusBox.textContent = JSON.stringify(body, null, 2); return; }
  statusBox.textContent = `已重新入队：${body.job_id}\n状态：${body.state}`;
  document.getElementById("submit").disabled = true;
};

(async () => {
  try {
    const response = await fetch(base, {headers: headers()});
    const info = await response.json();
    if (!response.ok) throw new Error(JSON.stringify(info));
    statusBox.textContent = `任务状态：${info.state}\n图像尺寸：${info.image.width}x${info.image.height}`;
    renderSteps(); await loadView();
  } catch (error) { statusBox.textContent = String(error); }
})();
</script></main></body></html>"""
    if list(objects) == DUAL_OBJECTS:
        template = template.replace(
            "人工指定四个 Affordance 点", "人工指定五个 Affordance 点"
        )
        template = template.replace("滴管胶头。坐标", "滴瓶 a 胶头、滴瓶 b 胶头。坐标")
        template = template.replace(
            '<option value="dropper">滴管分割</option>',
            '<option value="dropper_a">滴瓶 a 分割</option><option value="dropper_b">滴瓶 b 分割</option>',
        )
        template = template.replace(
            '["dropper", "bulb", "滴管胶头", "#da77f2"]',
            '["dropper_a", "bulb", "滴瓶 a 胶头", "#da77f2"],\n  ["dropper_b", "bulb", "滴瓶 b 胶头", "#7864ff"]',
        )
    return template.replace("__JOB_ID__", job_id)


async def _save_four_uploads(
    settings: ApiSettings,
    manager: JobManager,
    workflow: Workflow,
    job_id: str,
    rgb: UploadFile,
    depth: UploadFile,
    camera: UploadFile,
    world_ee: UploadFile,
) -> dict[str, int]:
    input_dir = manager.job_dir(workflow, job_id) / "inputs"
    return {
        "rgb": await save_upload(rgb, input_dir / "rgb.png", settings.max_image_bytes),
        "depth": await save_upload(
            depth, input_dir / "depth.png", settings.max_image_bytes
        ),
        "camera": await save_upload(
            camera, input_dir / "camera.json", settings.max_json_bytes
        ),
        "world_ee": await save_upload(
            world_ee, input_dir / "T_world_ee.json", settings.max_json_bytes
        ),
    }


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    settings = settings or ApiSettings.from_env()
    manager_holder: dict[str, JobManager] = {}

    async def authorize(authorization: str | None = Header(default=None)) -> None:
        expected = f"Bearer {settings.api_token}"
        if (
            not settings.api_token
            or authorization is None
            or (not hmac.compare_digest(authorization, expected))
        ):
            raise HTTPException(
                status_code=401, detail="Invalid or missing bearer token"
            )

    async def manager() -> JobManager:
        return manager_holder["manager"]

    @asynccontextmanager
    async def lifespan(application):
        settings.validate()
        manager_holder["manager"] = JobManager(settings)
        try:
            yield
        finally:
            manager_holder["manager"].close()

    app = FastAPI(title="Qwen SAM2 SAM3D API", version="0.2.0", lifespan=lifespan)

    @app.get("/health")
    async def health(_: None = Depends(authorize)) -> dict[str, Any]:
        return {
            "ok": True,
            "time": utc_now(),
            "calibration_path": str(settings.calibration_path),
            "complex_demo_run_root": str(settings.complex_run_root),
            "worker_count": 1,
            "queue": "complex_demo_only",
        }

    @app.post("/v1/complex-demo/jobs", status_code=202)
    async def submit_complex_job(
        request: Request,
        rgb: UploadFile = File(...),
        depth: UploadFile = File(...),
        camera: UploadFile = File(...),
        world_ee: UploadFile = File(...),
        depth_scale: float = Form(0.001),
        capture_id: str = Form(...),
        requested_objects: str = Form('["wide_mouth_bottle","beaker","dropper"]'),
        requested_affordance_regions: str = Form(
            '{"wide_mouth_bottle":["stopper","body_grasp"],"beaker":["mouth"],"dropper":["bulb"]}'
        ),
        gpu: int | None = Form(None),
        minimum_dropper_size_ratio: float = Form(1.10),
        table_plane_reference: str | None = Form(None),
        _: None = Depends(authorize),
        jobs: JobManager = Depends(manager),
    ) -> dict[str, Any]:
        _validate_common_form(depth_scale, gpu)
        objects = _decode_request_json(requested_objects, "requested_objects")
        regions = _decode_request_json(
            requested_affordance_regions, "requested_affordance_regions"
        )
        try:
            validate_request_shape(objects, regions)
            ratio = validate_minimum_dropper_size_ratio(minimum_dropper_size_ratio)
        except ContractError as exc:
            raise HTTPException(status_code=400, detail=exc.payload) from exc
        metadata = {
            "capture_id": capture_id,
            "depth_scale": depth_scale,
            "requested_objects": objects,
            "requested_affordance_regions": regions,
            "gpu": gpu,
        }
        try:
            # Optional Form(None) may coerce an explicit empty string to None.
            # Preserve the distinction: omitted means legacy, supplied-invalid
            # must fail rather than silently choosing the depth branch.
            form = await request.form()
            if "table_plane_reference" in form:
                values = form.getlist("table_plane_reference")
                if len(values) != 1 or not isinstance(values[0], str):
                    raise ValueError("Supply one JSON text field table_plane_reference")
                table_plane_reference = values[0]
            if (
                table_plane_reference is not None
                and len(table_plane_reference.encode()) > settings.max_json_bytes
            ):
                raise ValueError("table_plane_reference exceeds JSON input limit")
            reference = parse_reference(table_plane_reference)
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail={
                    "stage": "input_validation",
                    "code": "INVALID_TABLE_PLANE_REFERENCE",
                    "message": str(exc),
                },
            ) from exc
        if reference is not None:
            metadata["table_plane_reference"] = reference
        if objects == DUAL_OBJECTS:
            metadata["minimum_dropper_size_ratio"] = ratio
        job = jobs.create_job("complex_demo", metadata)
        job_id = job["job_id"]
        try:
            sizes = await _save_four_uploads(
                settings, jobs, "complex_demo", job_id, rgb, depth, camera, world_ee
            )
            input_dir = jobs.job_dir("complex_demo", job_id) / "inputs"
            if reference is not None:
                write_json(input_dir / "table_plane_reference.json", reference)
            validate_inputs(
                SimpleNamespace(
                    rgb=str(input_dir / "rgb.png"),
                    depth=str(input_dir / "depth.png"),
                    intrinsics=str(input_dir / "camera.json"),
                    world_ee=str(input_dir / "T_world_ee.json"),
                    depth_scale=depth_scale,
                    capture_id=capture_id,
                    requested_objects_json=requested_objects,
                    requested_affordance_regions_json=requested_affordance_regions,
                    minimum_dropper_size_ratio=ratio,
                    table_plane_reference=str(input_dir / "table_plane_reference.json")
                    if reference is not None
                    else None,
                    output=None,
                )
            )
        except ContractError as exc:
            jobs.remove_failed_upload("complex_demo", job_id)
            raise HTTPException(status_code=400, detail=exc.payload) from exc
        except Exception:
            jobs.remove_failed_upload("complex_demo", job_id)
            raise
        jobs.update("complex_demo", job_id, upload_sizes=sizes)
        queued = jobs.enqueue("complex_demo", job_id)
        return {"job_id": queued["job_id"], "state": queued["state"]}

    @app.get("/v1/complex-demo/jobs/{job_id}")
    async def get_complex_job(
        job_id: str, _: None = Depends(authorize), jobs: JobManager = Depends(manager)
    ) -> dict[str, Any]:
        try:
            return jobs.get("complex_demo", job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc

    @app.get(
        "/v1/complex-demo/jobs/{job_id}/manual-affordances/ui",
        response_class=HTMLResponse,
    )
    async def manual_affordance_ui(
        job_id: str, jobs: JobManager = Depends(manager)
    ) -> HTMLResponse:
        try:
            normalized_job_id = str(uuid.UUID(job_id))
            job = jobs.get("complex_demo", normalized_job_id)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc
        return HTMLResponse(
            _manual_affordance_ui_html(
                normalized_job_id, job["metadata"]["requested_objects"]
            )
        )

    @app.get("/v1/complex-demo/jobs/{job_id}/manual-affordances")
    async def get_manual_affordance_context(
        job_id: str, _: None = Depends(authorize), jobs: JobManager = Depends(manager)
    ) -> dict[str, Any]:
        try:
            job = jobs.get("complex_demo", job_id)
            job_dir = jobs.job_dir("complex_demo", job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc
        rgb_path = job_dir / "inputs" / "rgb.png"
        if not rgb_path.is_file():
            raise HTTPException(status_code=409, detail="Job is missing inputs/rgb.png")
        with PILImage.open(rgb_path) as image:
            width, height = image.size
        objects = job["metadata"]["requested_objects"]
        missing = _manual_resume_prerequisites(job_dir, objects)
        return {
            "job_id": job_id,
            "state": job.get("state"),
            "can_resume": job.get("state") in {"failed", "interrupted"}
            and (not missing),
            "blocking_prerequisites": missing,
            "image": {"width": width, "height": height},
            "required_points": [
                {"object": object_name, "region": region_name}
                for object_name, region_name in region_pairs(objects)
            ],
            "current_points": job.get("metadata", {}).get("manual_affordance_points"),
            "images": {
                kind: f"/v1/complex-demo/jobs/{job_id}/manual-affordances/image/{kind}"
                for kind in ("rgb", *objects)
            },
            "ui": f"/v1/complex-demo/jobs/{job_id}/manual-affordances/ui",
        }

    @app.get("/v1/complex-demo/jobs/{job_id}/manual-affordances/image/{kind}")
    async def get_manual_affordance_image(
        job_id: str,
        kind: str,
        _: None = Depends(authorize),
        jobs: JobManager = Depends(manager),
    ) -> FileResponse:
        try:
            job = jobs.get("complex_demo", job_id)
            job_dir = jobs.job_dir("complex_demo", job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc
        paths = {"rgb": job_dir / "inputs/rgb.png"}
        paths.update(
            {
                name: job_dir / "output/00_segmentation" / name / "overlay.png"
                for name in job["metadata"]["requested_objects"]
            }
        )
        path = paths.get(kind)
        if path is None:
            raise HTTPException(
                status_code=400,
                detail=f"kind must be one of {list(paths)}",
            )
        if not path.is_file():
            raise HTTPException(
                status_code=404, detail=f"Image is not available: {kind}"
            )
        return FileResponse(
            path, media_type="image/png", filename=f"{job_id}_{kind}.png"
        )

    @app.post("/v1/complex-demo/jobs/{job_id}/manual-affordances", status_code=202)
    async def submit_manual_affordances(
        job_id: str,
        payload: dict[str, Any],
        _: None = Depends(authorize),
        jobs: JobManager = Depends(manager),
    ) -> dict[str, Any]:
        try:
            job = jobs.get("complex_demo", job_id)
            job_dir = jobs.job_dir("complex_demo", job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc
        if job.get("state") not in {"failed", "interrupted"}:
            raise HTTPException(
                status_code=409,
                detail=f"Job state is {job.get('state')}; only failed/interrupted jobs can resume",
            )
        objects = job["metadata"]["requested_objects"]
        missing = _manual_resume_prerequisites(job_dir, objects)
        if missing:
            raise HTTPException(
                status_code=409,
                detail={
                    "message": "Job cannot resume after affordance override",
                    "missing": missing,
                },
            )
        with PILImage.open(job_dir / "inputs" / "rgb.png") as image:
            width, height = image.size
        points = _normalize_manual_affordance_points(payload, width, height, objects)
        write_json(job_dir / "inputs" / "manual_affordance_points.json", points)
        try:
            queued = jobs.resume_complex_with_manual_affordances(job_id, points)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {
            "job_id": queued["job_id"],
            "state": queued["state"],
            "affordance_source": "manual",
            "manual_affordance_points": points,
        }

    @app.get("/v1/complex-demo/jobs/{job_id}/result")
    async def get_complex_result(
        job_id: str, _: None = Depends(authorize), jobs: JobManager = Depends(manager)
    ) -> dict[str, Any]:
        try:
            job = jobs.get("complex_demo", job_id)
            result_path = (
                jobs.job_dir("complex_demo", job_id) / "output" / "result.json"
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc
        if job["state"] != "completed":
            raise HTTPException(status_code=409, detail=f"Job state is {job['state']}")
        if not result_path.is_file():
            raise HTTPException(
                status_code=500, detail="Completed job is missing result.json"
            )
        return json.loads(result_path.read_text(encoding="utf-8"))

    @app.get("/v1/complex-demo/jobs/{job_id}/bundle")
    async def download_complex_bundle(
        job_id: str,
        scope: str = "results",
        _: None = Depends(authorize),
        jobs: JobManager = Depends(manager),
    ) -> FileResponse:
        try:
            job = jobs.get("complex_demo", job_id)
            job_dir = jobs.job_dir("complex_demo", job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc
        if job["state"] != "completed" and not (
            scope == "all" and job["state"] in {"failed", "interrupted"}
        ):
            raise HTTPException(status_code=409, detail=f"Job state is {job['state']}")
        bundle = build_complex_bundle(job_dir, scope)
        return FileResponse(
            bundle,
            media_type="application/zip",
            filename=f"complex_demo_{job_id}_{scope}.zip",
        )

    return app


app = create_app()
