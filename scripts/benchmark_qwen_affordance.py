"""Offline, reproducible Qwen grounding -> SAM2 part-mask feasibility experiment.

This script reads saved captures and never submits API jobs or robot commands.
Reference clicks are used only for evaluation, never for model prompts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "runs/qwen_affordance_eval_20261117"
MODEL = ROOT.parent / "model_cache/Qwen3-VL-8B-Instruct"
PARTS = {
    "wide_mouth_bottle.stopper": "广口玻璃瓶顶部的瓶塞或瓶盖。仅包括塞子或盖子的可见材料，排除下方玻璃瓶颈和瓶身。",
    "wide_mouth_bottle.body_grasp": "广口玻璃瓶可供夹爪抓持的瓶身中段表面区域。选择瓶身中部的一段，排除顶部瓶塞、细瓶颈、瓶肩和最底部。",
    "beaker.mouth": "烧杯最顶部开口周围的薄口沿。需要定位口沿材料，不要定位下方杯壁、杯底或把整个烧杯作为目标。",
    "dropper.bulb": "玻璃滴瓶或滴管顶部的橡胶胶头。仅包括橡胶材料，排除下方玻璃瓶颈和玻璃瓶身。",
}
OBJECTS = {
    "wide_mouth_bottle.instance": "带瓶塞或瓶盖的广口玻璃瓶完整实例，包含瓶塞、瓶颈、瓶身和瓶底。不要选择顶部带橡胶胶头的滴瓶，也不要选择敞口烧杯。",
    "beaker.instance": "顶部敞口的玻璃烧杯完整实例，包含口沿、全部杯壁和杯底。不要选择有瓶盖或胶头的玻璃瓶。",
    "dropper.instance": "顶部带橡胶胶头的玻璃滴瓶完整实例，包含顶部橡胶胶头、玻璃瓶颈、整个玻璃瓶身和瓶底。不要仅定位橡胶胶头。",
}
COLORS = [(255, 90, 70), (255, 170, 20), (40, 220, 100), (190, 80, 255)]


def dump(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def result_dir(args) -> Path:
    if args.task == "objects":
        return args.output / "objects"
    return args.output / ("grounding" if args.mode == "crop" else "grounding_full")


def prepare(run: Path) -> None:
    captures = []
    seen = set()
    for rgb in sorted((ROOT / "runs/complex_demo_jobs").glob("*/inputs/rgb.png")):
        job = rgb.parent.parent
        digest = hashlib.sha256(rgb.read_bytes()).hexdigest()
        if digest in seen:
            continue
        masks = {obj: job / "output/00_segmentation" / obj / "mask.png"
                 for obj in ("wide_mouth_bottle", "beaker", "dropper")}
        if not all(p.exists() for p in masks.values()):
            continue
        seen.add(digest)
        image = Image.open(rgb).convert("RGB")
        w, h = image.size
        manual_path = job / "inputs/manual_affordance_points.json"
        manual = json.loads(manual_path.read_text()) if manual_path.exists() else {}
        sample = {"id": job.name, "rgb": str(rgb), "sha256": digest,
                  "size_wh": [w, h], "objects": {}, "manual_reference_only": manual}
        for obj, mask_path in masks.items():
            mask = np.asarray(Image.open(mask_path).convert("L")) > 0
            ys, xs = np.where(mask)
            if not len(xs):
                raise ValueError(f"Empty saved instance mask: {mask_path}")
            px = max(16, round((xs.max() - xs.min() + 1) * .15))
            py = max(16, round((ys.max() - ys.min() + 1) * .15))
            box = [max(0, int(xs.min()) - px), max(0, int(ys.min()) - py),
                   min(w, int(xs.max()) + 1 + px), min(h, int(ys.max()) + 1 + py)]
            crop_path = run / "inputs" / job.name / f"{obj}.png"
            crop_path.parent.mkdir(parents=True, exist_ok=True)
            image.crop(box).save(crop_path)
            sample["objects"][obj] = {"mask": str(mask_path), "crop": str(crop_path),
                                      "crop_xyxy": box}
        captures.append(sample)
    if not captures:
        raise ValueError("No saved three-object captures available")
    dump(run / "manifest.json", {"samples": captures, "parts": PARTS,
         "reference_policy": "Saved human clicks are never included in model input. No pixel-level ground-truth part masks are available."})
    sheet = Image.new("RGB", (640 * 2, 510 * ((len(captures) + 1) // 2)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, s in enumerate(captures):
        x, y = (i % 2) * 640, (i // 2) * 510
        sheet.paste(Image.open(s["rgb"]).convert("RGB"), (x, y + 30))
        draw.text((x + 8, y + 8), s["id"], fill="black")
    sheet.save(run / "input_scenes.jpg")
    print(json.dumps({"samples": len(captures), "part_queries": len(captures) * len(PARTS)}), flush=True)


def parse_response(text: str) -> dict:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = text.find("{"), text.rfind("}")
    encoded = text[start:end + 1]
    syntax_repair = False
    try:
        result = json.loads(encoded)
    except json.JSONDecodeError:
        fixed, n = re.subn(
            r'("negative_points_2d"\s*:\s*)(\[[\d\s.,]+\](?:\s*,\s*\[[\d\s.,]+\])+)(\s*\})',
            r'\1[\2]\3', encoded)
        if n != 1:
            raise
        result = json.loads(fixed)
        syntax_repair = True
    if not isinstance(result.get("found"), bool):
        raise ValueError("Missing boolean found")
    if not result["found"]:
        return result
    for key, n in (("bbox_2d", 4), ("point_2d", 2)):
        a = np.asarray(result[key], dtype=float)
        if a.shape != (n,) or not np.isfinite(a).all() or np.any(a < 0) or np.any(a > 1000):
            raise ValueError(f"Invalid normalized {key}: {result.get(key)}")
    x1, y1, x2, y2 = result["bbox_2d"]
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Empty/reversed bbox")
    negatives = np.asarray(result.get("negative_points_2d", []), dtype=float)
    repaired = False
    while negatives.ndim > 2 and negatives.shape[0] == 1:
        negatives = negatives[0]
        repaired = True
    if negatives.size and (negatives.ndim != 2 or negatives.shape[1] != 2 or
                           not np.isfinite(negatives).all() or np.any(negatives < 0) or np.any(negatives > 1000)):
        raise ValueError("Invalid negative point coordinates")
    if repaired:
        result["negative_points_2d"] = negatives.tolist()
        result["schema_normalization"] = "Removed redundant singleton dimensions from negative points; coordinates unchanged."
    if syntax_repair:
        result["schema_normalization"] = "Wrapped adjacent negative-point pairs in the missing outer list; coordinates unchanged."
    return result


def ground(args) -> None:
    import torch
    import transformers
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    run = args.output
    manifest = json.loads((run / "manifest.json").read_text())
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no CPU fallback for this GPU benchmark")
    free, total = torch.cuda.mem_get_info()
    minimum = 10 if args.quantization == "nf4" else 21
    if free < minimum * 1024 ** 3:
        raise RuntimeError(f"Need >={minimum} GiB free for {args.quantization} 8B test; currently {free / 1024**3:.2f}")
    torch.cuda.set_per_process_memory_fraction(.90)
    torch.manual_seed(0)
    torch.set_num_threads(8)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    quantization_kwargs = {}
    if args.quantization == "nf4":
        quantization_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["visual", "lm_head"])
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa", local_files_only=True, **quantization_kwargs).eval()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True,
        min_pixels=256 * 32 * 32, max_pixels=1024 * 32 * 32)
    stats = {"model": str(args.model), "torch": torch.__version__,
             "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(),
             "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "dtype": "bfloat16",
             "attention": "sdpa", "quantization": args.quantization, "batch_size": 1,
             "quantized_linear_layers": sum(type(m).__name__ == "Linear4bit" for m in model.modules()),
             "quantized_visual_layers": [n for n,m in model.named_modules() if "visual" in n and type(m).__name__ == "Linear4bit"],
             "device_map": {k: str(v) for k,v in model.hf_device_map.items()},
             "pixel_limits": [256 * 32 * 32, 1024 * 32 * 32], "max_new_tokens": 256,
             "load_seconds": load_seconds, "free_before_bytes": free, "total_bytes": total,
             "allocated_after_load_bytes": torch.cuda.memory_allocated(),
             "reserved_after_load_bytes": torch.cuda.memory_reserved(), "queries": []}
    target = result_dir(args)
    print("MODEL_LOADED " + json.dumps({k: v for k, v in stats.items() if k != "queries"}), flush=True)
    dump(target / "runtime.json", stats)
    for sample in manifest["samples"][:args.limit]:
        for key, description in (OBJECTS if args.task == "objects" else PARTS).items():
            obj, part = key.split(".")
            instance = sample["objects"][obj]
            crop_box = instance["crop_xyxy"] if args.mode == "crop" else [0, 0, *sample["size_wh"]]
            image_path = instance["crop"] if args.mode == "crop" else sample["rgb"]
            image = Image.open(image_path).convert("RGB")
            prompt = (
                "请在图像中定位以下部位：" + description +
                "\n仅返回一个JSON对象，不要解释："
                '{"found":true,"bbox_2d":[x1,y1,x2,y2],"point_2d":[x,y],'
                '"negative_points_2d":[[x,y],[x,y]]}。'
                "bbox_2d为仅包围目标部位的紧致外接框。point_2d是位于目标可见材料上的一个前景点。"
                "negative_points_2d最多给两个明确不属于目标的附近点，用于排除其他对象或相邻部位。"
                + ("烧杯口沿需排除中间空洞和下方杯壁。" if args.task == "parts" else "完整器皿实例应保留其内部透明区域。") +
                "所有坐标均相对于当前输入图像，使用0到1000的归一化坐标，顺序是x再y。"
                '如果不可见或无法定位，返回{"found":false}。')
            output = target / sample["id"] / key
            prediction_path = output / "prediction.json"
            if prediction_path.exists() and not args.overwrite:
                continue
            inputs = processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "image", "image": image},
                  {"type": "text", "text": prompt}]}], tokenize=True,
                add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=256, do_sample=False)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            new_tokens = generated[0, inputs["input_ids"].shape[1]:]
            text = processor.decode(new_tokens, skip_special_tokens=True)
            result = {"sample": sample["id"], "part": key, "mode": args.mode,
                      "image": image_path, "crop_xyxy": crop_box, "prompt": prompt,
                      "raw_response": text, "inference_seconds": seconds,
                      "input_tokens": int(inputs["input_ids"].shape[1]),
                      "output_tokens": int(len(new_tokens)),
                      "image_grid_thw": inputs["image_grid_thw"].tolist(),
                      "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                      "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
            try:
                parsed = parse_response(text)
                result["parsed"] = parsed
                if parsed["found"]:
                    w, h = image.size
                    scale = np.asarray([w, h], dtype=float) / 1000
                    box = (np.asarray(parsed["bbox_2d"]).reshape(2, 2) * scale).reshape(4)
                    point = np.asarray(parsed["point_2d"]) * scale
                    negatives = (np.asarray(parsed.get("negative_points_2d", []), dtype=float).reshape(-1, 2) * scale).tolist()
                    offset = np.asarray(crop_box[:2])
                    result.update(bbox_crop_xyxy=box.tolist(), point_crop_uv=point.tolist(),
                        negative_points_crop_uv=negatives,
                        bbox_original_xyxy=(box.reshape(2, 2) + offset).reshape(4).tolist(),
                        point_original_uv=(point + offset).tolist())
                    reference = sample["manual_reference_only"].get(obj, {}).get(part)
                    if reference is not None:
                        result["reference_manual_uv"] = reference
                        result["distance_point_to_manual_px"] = float(np.linalg.norm(point + offset - reference))
                        result["distance_box_center_to_manual_px"] = float(np.linalg.norm(box.reshape(2, 2).mean(0) + offset - reference))
                    drawing = image.copy()
                    draw = ImageDraw.Draw(drawing)
                    draw.rectangle(box.tolist(), outline="red", width=2)
                    x, y = point
                    draw.ellipse([x-3,y-3,x+3,y+3], fill="lime")
                    for x, y in negatives:
                        draw.ellipse([x-3,y-3,x+3,y+3], fill="blue")
                    output.mkdir(parents=True, exist_ok=True)
                    drawing.save(output / "grounding.png")
            except Exception as exc:
                result["parse_error"] = f"{type(exc).__name__}: {exc}"
            dump(prediction_path, result)
            stats["queries"].append({"sample": sample["id"], "part": key,
                "seconds": seconds, "output_tokens": len(new_tokens),
                "peak_allocated_bytes": result["peak_allocated_bytes"],
                "peak_reserved_bytes": result["peak_reserved_bytes"]})
            dump(target / "runtime.json", stats)
            print("QUERY " + json.dumps({"sample": sample["id"], "part": key,
                "seconds": round(seconds, 3), "response": text,
                "peak_GiB": round(result["peak_allocated_bytes"] / 1024**3, 3)}, ensure_ascii=False), flush=True)
            del inputs, generated, new_tokens


def reparse(args) -> None:
    """Recover only structurally unambiguous singleton-array formatting errors."""
    source = result_dir(args)
    count = 0
    for path in sorted(source.glob("*/*/prediction.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "parse_error" not in data:
            continue
        try:
            parsed = parse_response(data["raw_response"])
        except (ValueError, KeyError, TypeError) as exc:
            print(f"UNRECOVERED {path}: {exc}", flush=True)
            continue
        if not parsed.get("found"):
            continue
        w, h = Image.open(data["image"]).size
        scale = np.asarray([w, h]) / 1000
        offset = np.asarray(data["crop_xyxy"][:2])
        box = np.asarray(parsed["bbox_2d"]).reshape(2, 2) * scale
        point = np.asarray(parsed["point_2d"]) * scale
        data.update(parsed=parsed, original_parse_error=data.pop("parse_error"),
                    bbox_crop_xyxy=box.reshape(4).tolist(), point_crop_uv=point.tolist(),
                    negative_points_crop_uv=(np.asarray(parsed.get("negative_points_2d", [])).reshape(-1, 2) * scale).tolist(),
                    bbox_original_xyxy=(box + offset).reshape(4).tolist(),
                    point_original_uv=(point + offset).tolist())
        dump(path, data)
        count += 1
    print(json.dumps({"structural_recoveries": count}), flush=True)


def segment(args) -> None:
    os.environ.setdefault("YOLO_CONFIG_DIR", str(args.output / ".config"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    sys.path.insert(0, str(ROOT.parent / "ultralytics"))
    import torch
    from ultralytics import SAM

    torch.set_num_threads(8)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    start = time.perf_counter()
    sam = SAM(str(ROOT.parent / "ultralytics/apply/sam2_t.pt"))
    manifest = json.loads((args.output / "manifest.json").read_text())
    samples = {s["id"]: s for s in manifest["samples"]}
    source = result_dir(args)
    runtime = {"model": str(ROOT.parent / "ultralytics/apply/sam2_t.pt"),
               "gpu": torch.cuda.get_device_name(), "queries": []}
    runtime_path = source / "segmentation_runtime.json"
    if runtime_path.exists() and not args.overwrite:
        runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
    for path in sorted(source.glob("*/*/prediction.json")):
        prediction = json.loads(path.read_text())
        if (path.parent / "segmentation.json").exists() and not args.overwrite:
            continue
        if not prediction.get("parsed", {}).get("found") or "parse_error" in prediction:
            continue
        sample = samples[prediction["sample"]]
        obj = prediction["part"].split(".")[0]
        image = Image.open(prediction["image"]).convert("RGB")
        x0, y0, x1, y1 = prediction["crop_xyxy"]
        target = np.asarray(Image.open(sample["objects"][obj]["mask"]).convert("L")) > 0
        record = {"part": prediction["part"], "sample": prediction["sample"]}
        for variant in ("box_only", "box_points"):
            points = [prediction["point_crop_uv"]] + prediction["negative_points_crop_uv"]
            kwargs = {} if variant == "box_only" else {
                "points": [points], "labels": [[1] + [0] * (len(points) - 1)]}
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            begin = time.perf_counter()
            results = sam.predict(source=image, bboxes=[prediction["bbox_crop_xyxy"]],
                device=0, imgsz=1024, conf=0.0, verbose=False, save=False, **kwargs)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - begin
            result = results[0]
            crop_mask = np.zeros((image.height, image.width), dtype=bool)
            sam_score = None
            if result.masks is not None and len(result.masks.data):
                selected = int(result.boxes.conf.argmax())
                crop_mask = result.masks.data[selected].cpu().numpy().astype(bool)
                sam_score = float(result.boxes.conf[selected])
            full = np.zeros((sample["size_wh"][1], sample["size_wh"][0]), dtype=bool)
            full[y0:y1, x0:x1] = crop_mask
            clipped = full.copy() if args.task == "objects" else full & target
            Image.fromarray(full.astype(np.uint8) * 255).save(path.parent / f"mask_{variant}_raw.png")
            Image.fromarray(clipped.astype(np.uint8) * 255).save(path.parent / f"mask_{variant}_instance.png")
            if variant == "box_points":
                np.save(path.parent / "affordance_heatmap.npy", clipped.astype(np.float32))
            rgb = np.asarray(Image.open(sample["rgb"]).convert("RGB")).copy()
            keys = list(OBJECTS if args.task == "objects" else PARTS)
            color = np.asarray(COLORS[keys.index(prediction["part"])])
            rgb[full] = (rgb[full] * .45 + color * .55).astype(np.uint8)
            cv2.rectangle(rgb, tuple(np.rint(prediction["bbox_original_xyxy"][:2]).astype(int)),
                          tuple(np.rint(prediction["bbox_original_xyxy"][2:]).astype(int)), tuple(int(c) for c in color), 1)
            Image.fromarray(rgb).save(path.parent / f"overlay_{variant}.png")
            record[variant] = {"seconds": seconds, "sam_score_uncalibrated": sam_score,
                "raw_area_px": int(full.sum()), "inside_instance_area_px": int(clipped.sum()),
                "outside_instance_fraction": float((full & ~target).sum() / max(int(full.sum()), 1)),
                "fraction_of_instance": float(clipped.sum() / max(int(target.sum()), 1)),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
            if args.task == "objects":
                record[variant]["yolo_iou_reference_only"] = float((full & target).sum() / max(int((full | target).sum()), 1))
                record[variant]["mask_source"] = "SAM2 from Qwen whole-image prompts; YOLO mask not used for inference or clipping"
        dump(path.parent / "segmentation.json", record)
        runtime["queries"].append(record)
        dump(source / "segmentation_runtime.json", runtime)
        print("SEGMENT " + json.dumps(record), flush=True)
    print("SEGMENT_COMPLETE seconds=" + str(time.perf_counter() - start), flush=True)


def prepare_sam_parts(args) -> None:
    """Prepare part crops from newly predicted SAM instances, never YOLO masks."""
    import shutil

    manifest_path = args.output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("instance_source") and not args.overwrite:
        print("SAM-derived part manifest already prepared; preserving original reference manifest.", flush=True)
        return
    dump(args.output / "manifest_before_sam.json", manifest)
    checks = []
    for sample in manifest["samples"]:
        rgb = Image.open(sample["rgb"]).convert("RGB")
        w, h = rgb.size
        for obj in ("wide_mouth_bottle", "beaker", "dropper"):
            directory = args.output / "objects" / sample["id"] / f"{obj}.instance"
            prediction = json.loads((directory / "prediction.json").read_text(encoding="utf-8"))
            mask_path = directory / "mask_box_points_raw.png"
            mask = np.asarray(Image.open(mask_path).convert("L")) > 0
            ys, xs = np.where(mask)
            if len(xs) < 100:
                raise ValueError(f"SAM instance missing/too small: {sample['id']} {obj}")
            box = prediction["bbox_original_xyxy"]
            fill_w = (xs.max() - xs.min() + 1) / max(box[2] - box[0], 1)
            fill_h = (ys.max() - ys.min() + 1) / max(box[3] - box[1], 1)
            quality = {"sample": sample["id"], "object": obj, "area_px": int(mask.sum()),
                       "box_width_coverage": float(fill_w), "box_height_coverage": float(fill_h),
                       "valid": bool(fill_w >= .45 and fill_h >= .45)}
            checks.append(quality)
            if not quality["valid"]:
                dump(args.output / "sam_instance_checks.json", checks)
                raise ValueError(f"SAM mask does not cover whole object: {quality}")
            reference = sample["objects"][obj]["mask"]
            px = max(16, round((xs.max() - xs.min() + 1) * .15))
            py = max(16, round((ys.max() - ys.min() + 1) * .15))
            crop = [max(0, int(xs.min()) - px), max(0, int(ys.min()) - py),
                    min(w, int(xs.max()) + 1 + px), min(h, int(ys.max()) + 1 + py)]
            out = args.output / "sam_inputs" / sample["id"] / obj
            out.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(mask_path, out / "mask.png")
            rgb.crop(crop).save(out / "crop.png")
            sample["objects"][obj] = {"mask": str(out / "mask.png"), "crop": str(out / "crop.png"),
                "crop_xyxy": crop, "source": "SAM2 prompted by Qwen full-scene localization",
                "yolo_reference_only": reference}
    manifest["instance_source"] = "Qwen full-scene grounding -> SAM2 instance segmentation; no YOLO inference or masks in part inference"
    dump(manifest_path, manifest)
    dump(args.output / "sam_instance_checks.json", checks)
    print(json.dumps({"sam_instances": len(checks), "valid": sum(x['valid'] for x in checks)}), flush=True)


def render(args) -> None:
    manifest = json.loads((args.output / "manifest.json").read_text())
    source = result_dir(args)
    sheet = Image.new("RGB", (4 * 420, len(manifest["samples"]) * 360), "white")
    draw = ImageDraw.Draw(sheet)
    for row, sample in enumerate(manifest["samples"]):
        full = np.asarray(Image.open(sample["rgb"]).convert("RGB")).copy()
        for col, key in enumerate(PARTS):
            obj = key.split(".")[0]
            path = source / sample["id"] / key
            mask_path = path / "mask_box_points_raw.png"
            tile = Image.open(path / "overlay_box_points.png").convert("RGB") if mask_path.exists() else Image.open(sample["rgb"]).convert("RGB")
            crop = sample["objects"][obj]["crop_xyxy"]
            tile = tile.crop(crop)
            tile.thumbnail((400, 300))
            x, y = col * 420 + 10, row * 360
            sheet.paste(tile, (x + (400 - tile.width) // 2, y + 50))
            draw.text((x, y + 8), sample["id"][:8] + " " + key, fill="black")
            if mask_path.exists():
                mask = np.asarray(Image.open(mask_path).convert("L")) > 0
                color = np.asarray(COLORS[col])
                full[mask] = (full[mask] * .45 + color * .55).astype(np.uint8)
        Image.fromarray(full).save(source / sample["id"] / "four_parts_overlay.png")
    sheet.save(source / "part_segmentation_contact_sheet.jpg")
    print(str(source / "part_segmentation_contact_sheet.jpg"))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "ground", "reparse", "segment", "prepare-sam-parts", "render"])
    parser.add_argument("--output", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--mode", choices=["crop", "full"], default="crop")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--quantization", choices=["bf16", "nf4"], default="bf16")
    parser.add_argument("--task", choices=["parts", "objects"], default="parts")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.task == "objects":
        args.mode = "full"
    {"prepare": lambda a: prepare(a.output), "ground": ground, "reparse": reparse,
     "segment": segment, "prepare-sam-parts": prepare_sam_parts, "render": render}[args.action](args)


if __name__ == "__main__":
    main()
