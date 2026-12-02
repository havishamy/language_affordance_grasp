"""Qwen3-VL language grounding and SAM2 masks for the complex-demo contract.

One short-lived process owns both models and exits before SAM3D starts.
No YOLO weights, historical captures, or manual points are used for prediction.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
from PIL import Image

from language_affordance_grasp.complex_demo_export import ContractError, write_json

OBJECTS = ("wide_mouth_bottle", "beaker", "dropper")
PARTS = (("wide_mouth_bottle", "stopper"), ("wide_mouth_bottle", "body_grasp"),
         ("beaker", "mouth"), ("dropper", "bulb"))
OBJECT_PROMPT_VERSION = "appearance_positive_v2"
DESCRIPTIONS = {
    "wide_mouth_bottle": "顶部有白色圆形硬质平盖的小玻璃瓶。",
    "beaker": "顶部敞口、无盖的玻璃烧杯。",
    "dropper": "顶部有红色长条橡胶胶头的大玻璃瓶。",
    "stopper": "玻璃瓶顶部的瓶塞或瓶盖可见区域，排除下方玻璃瓶颈和瓶身。",
    "body_grasp": "瓶盖以下、瓶底以上的瓶身中部玻璃表面区域，排除瓶盖、瓶颈与底部。这里只定位可见部位，不需要判断机械臂可达性或夹爪尺寸。",
    "mouth": "烧杯顶部开口周围的口沿区域，排除下方杯壁与杯底；前景点应位于可见口沿材料上，排除点可位于中间空洞。",
    "bulb": "滴瓶或滴管顶部的橡胶胶头，排除下方玻璃瓶颈与瓶身。",
}


def object_grounding_prompt(descriptions):
    """Positive appearance descriptions; no image positions or reference clicks."""
    return ("按顶部附件的外观区分图中的三个器皿：\n" +
        "\n".join(f"{obj}：{descriptions[obj]}" for obj in ("wide_mouth_bottle", "dropper", "beaker")) +
        '\n请分别定位这三个完整实例。JSON顶层键必须是wide_mouth_bottle、dropper、beaker。'
        '每个键的值格式为{"found":true,"bbox_2d":[x1,y1,x2,y2],'
        '"point_2d":[x,y],"negative_points_2d":[]}。'
        '所有坐标相对当前整图，使用0到1000归一化坐标，顺序x、y。'
        'bbox必须包含从顶部附件到底部的完整器皿，前景点选在瓶身或杯壁可见表面。'
        '看不到目标则found=false。只输出JSON。')


def parse_json(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Qwen did not return a JSON object")
    encoded = text[start:end + 1]
    # Recover only missing list wrappers around literal coordinate pairs.
    normalized = re.sub(
        r'("negative_points_2d"\s*:\s*)(\[[\d\s.,]+\](?:\s*,\s*\[[\d\s.,]+\])+)(\s*\})',
        r'\1[\2]\3', encoded)
    result = json.loads(normalized)
    if not isinstance(result, dict):
        raise ValueError("Qwen response must be an object")
    return result, normalized != encoded


def coordinates(item, size):
    if not isinstance(item, dict) or item.get("found") is not True:
        raise ValueError("Requested object/part was not found")
    box = np.asarray(item.get("bbox_2d"), dtype=float)
    point = np.asarray(item.get("point_2d"), dtype=float)
    if box.shape != (4,) or point.shape != (2,):
        raise ValueError("Expected bbox_2d=[x1,y1,x2,y2] and point_2d=[x,y]")
    for values in (box, point):
        if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1000):
            raise ValueError("Coordinates must be finite and normalized to 0..1000")
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("Empty or reversed bounding box")
    negatives = np.asarray(item.get("negative_points_2d", []), dtype=float)
    original_shape = negatives.shape
    while negatives.ndim > 2 and negatives.shape[0] == 1:
        negatives = negatives[0]
    negatives = negatives.reshape(-1, 2)
    if len(negatives) > 2 or not np.isfinite(negatives).all() or np.any(negatives < 0) or np.any(negatives > 1000):
        raise ValueError("Invalid negative points")
    scale = np.asarray(size, dtype=float) / 1000
    return {"bbox_xyxy": (box.reshape(2, 2) * scale).reshape(4).tolist(),
            "point_uv": np.minimum(point * scale, np.asarray(size) - 1).tolist(),
            "negative_points_uv": np.minimum(negatives * scale, np.asarray(size) - 1).tolist(),
            "coordinate_schema_normalized": len(original_shape) > 2}


def mask_bbox(mask):
    y, x = np.where(mask)
    if not len(x):
        raise ValueError("Empty mask")
    return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]


def distinct_instances(masks, maximum_iou=.85):
    pairs = []
    for i, a in enumerate(OBJECTS):
        for b in OBJECTS[i + 1:]:
            intersection = int((masks[a] & masks[b]).sum())
            iou = float(intersection / max(int((masks[a] | masks[b]).sum()), 1))
            containment = float(intersection / max(min(int(masks[a].sum()), int(masks[b].sum())), 1))
            pairs.append({"objects": [a, b], "iou": iou, "intersection_over_smaller": containment})
    return {"valid": all(p["iou"] <= maximum_iou and p["intersection_over_smaller"] <= .9 for p in pairs),
            "max_iou": maximum_iou, "pairs": pairs}


def validate_saved_instances(root, rgb_path):
    with Image.open(rgb_path) as image:
        size = image.size
    masks = {}
    for obj in OBJECTS:
        path = root / "00_segmentation" / obj / "mask.png"
        mask = np.asarray(Image.open(path).convert("L")) > 0
        if mask.shape != (size[1], size[0]) or int(mask.sum()) < 100:
            raise ContractError("object_segmentation", "INVALID_OBJECT_MASK", f"Invalid saved mask: {path}", obj)
        masks[obj] = mask
    check = distinct_instances(masks)
    write_json(root / "00_segmentation/instance_validation.json", check)
    if not check["valid"]:
        raise ContractError("object_segmentation", "QWEN_SAM_INVALID_INSTANCES",
            "Manual affordance points cannot repair duplicate object instances")
    return check


class Perception:
    def __init__(self, args):
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

        self.args, self.torch = args, torch
        self.root = Path(args.output_dir)
        self.rgb = Image.open(args.rgb).convert("RGB")
        self.array = np.asarray(self.rgb)
        self.records = []
        self.stage, self.obj, self.region = "perception_model_load", None, None
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in the Qwen/SAM environment")
        free, _ = torch.cuda.mem_get_info()
        minimum = 10 if args.quantization == "nf4" else 21
        if free < minimum * 1024**3:
            raise RuntimeError(f"Qwen {args.quantization} requires >= {minimum} GiB free; available {free / 1024**3:.2f}")
        torch.set_num_threads(8)
        torch.manual_seed(0)
        torch.cuda.set_per_process_memory_fraction(.90)
        torch.cuda.reset_peak_memory_stats()
        options = {}
        if args.quantization == "nf4":
            options["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True,
                bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["visual", "lm_head"])
        started = time.perf_counter()
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(args.model,
            dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa",
            local_files_only=True, **options).eval()
        self.processor = AutoProcessor.from_pretrained(args.model, local_files_only=True,
            min_pixels=262144, max_pixels=1048576)
        self.records.append({"stage": self.stage, "seconds": time.perf_counter() - started})
        os.environ.setdefault("YOLO_CONFIG_DIR", str(self.root / ".config"))
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        sys.path.insert(0, str(Path(args.sam_repo).resolve()))
        from ultralytics import SAM
        self.sam = SAM(args.sam_checkpoint)

    def query(self, image, prompt, directory, attempt, tokens=256):
        inputs = self.processor.apply_chat_template([{"role": "user", "content": [
            {"type": "image", "image": image}, {"type": "text", "text": prompt}]}],
            tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda")
        self.torch.cuda.synchronize()
        started = time.perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, do_sample=False, max_new_tokens=tokens)
        self.torch.cuda.synchronize()
        raw = self.processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        record = {"stage": self.stage, "object": self.obj, "region": self.region,
            "attempt": attempt, "prompt": prompt, "raw_response": raw,
            "seconds": time.perf_counter() - started,
            "peak_allocated_bytes": self.torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": self.torch.cuda.max_memory_reserved()}
        write_json(directory / f"attempt_{attempt}.json", record)
        self.records.append({k: v for k, v in record.items() if k not in {"prompt", "raw_response"}})
        print(json.dumps(self.records[-1], ensure_ascii=False), flush=True)
        return parse_json(raw)

    def segment(self, image, prediction):
        points = [prediction["point_uv"], *prediction["negative_points_uv"]]
        result = self.sam.predict(source=image, bboxes=[prediction["bbox_xyxy"]],
            points=[points], labels=[[1] + [0] * (len(points) - 1)], device=0,
            imgsz=1024, conf=0., verbose=False, save=False)[0]
        if result.masks is None or not len(result.masks.data):
            raise ValueError("SAM2 returned no mask")
        selected = int(result.boxes.conf.argmax())
        mask = result.masks.data[selected].cpu().numpy().astype(bool)
        if mask.shape != (image.height, image.width):
            raise ValueError("SAM2 mask shape does not match its source image")
        return mask, float(result.boxes.conf[selected])

    def save_overlay(self, path, mask, color):
        overlay = self.array.copy()
        overlay[mask] = (overlay[mask] * .5 + np.asarray(color) * .5).astype(np.uint8)
        Image.fromarray(overlay).save(path)

    def objects(self):
        self.stage = "object_grounding"
        prompt = object_grounding_prompt({obj: getattr(self.args, obj + '_description') for obj in OBJECTS})
        last = None
        for attempt in range(1, 3):
            try:
                parsed, repaired = self.query(self.rgb, prompt, self.root / "00_segmentation/qwen_objects", attempt, 768)
                predictions = {obj: coordinates(parsed[obj], self.rgb.size) for obj in OBJECTS}
                self.stage = "object_segmentation"
                masks = {}
                for i, obj in enumerate(OBJECTS):
                    self.obj = obj
                    mask, score = self.segment(self.rgb, predictions[obj])
                    if int(mask.sum()) < 100:
                        raise ValueError(f"Object mask too small: {obj}")
                    masks[obj] = mask
                    directory = self.root / "00_segmentation" / obj
                    directory.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(mask.astype(np.uint8) * 255).save(directory / "mask.png")
                    Image.fromarray(mask.astype(np.uint8) * 255).save(directory / "mask_prob.png")
                    self.save_overlay(directory / "overlay.png", mask, [(255,150,40),(70,220,120),(50,180,255)][i])
                    write_json(directory / "detections.json", {"source": "qwen_sam", "object": obj,
                        "object_prompt_version": OBJECT_PROMPT_VERSION,
                        "object_description": getattr(self.args, obj + '_description'),
                        "confidence_type": "SAM mask quality, not object-class probability",
                        "detections": [{"class_name": obj, "confidence": score, "bbox_xyxy": mask_bbox(mask)}],
                        "qwen": predictions[obj], "schema_normalized": repaired or predictions[obj]["coordinate_schema_normalized"],
                        "qwen_model": self.args.model, "quantization": self.args.quantization})
                check = distinct_instances(masks)
                write_json(self.root / "00_segmentation/instance_validation.json", check)
                if not check["valid"]:
                    raise ValueError(f"Duplicate object instances: {check['pairs']}")
                self.obj = None
                return masks
            except (KeyError, TypeError, ValueError) as exc:
                last = exc
                self.stage, self.obj = "object_grounding", None
                prompt += "\n上次输出无效：" + str(exc) + "。重新检查三个实例的身份，不要重复选择同一个物体。"
        raise ContractError("object_segmentation", "QWEN_SAM_INVALID_INSTANCES", str(last))

    def parts(self, masks):
        generated = {}
        for index, (obj, region) in enumerate(PARTS):
            self.stage, self.obj, self.region = "affordance_grounding", obj, region
            mask = masks[obj]
            x1, y1, x2, y2 = mask_bbox(mask)
            px, py = max(16, round((x2 - x1) * .15)), max(16, round((y2 - y1) * .15))
            box = [max(0,x1-px), max(0,y1-py), min(self.rgb.width,x2+px), min(self.rgb.height,y2+py)]
            crop = self.rgb.crop(box)
            directory = self.root / "01_affordance" / obj / region
            directory.mkdir(parents=True, exist_ok=True)
            crop.save(directory / "model_input.png")
            instruction = getattr(self.args, region + "_instruction")
            prompt = (f"请在当前器皿图像中定位这个部位：{DESCRIPTIONS[region]}\n用户任务：{instruction}\n"
                '仅输出JSON：{"found":true,"bbox_2d":[x1,y1,x2,y2],"point_2d":[x,y],"negative_points_2d":[[x,y],[x,y]]}。'
                '坐标相对于当前裁剪图，0..1000归一化，顺序x、y。框紧贴目标部位，前景点在可见材料上，排除点最多两个。'
                '这里只定位部位，无需判断机器人能否执行动作。如果部位不可见，返回{"found":false}。')
            last = None
            for attempt in range(1, 3):
                try:
                    parsed, repaired = self.query(crop, prompt, directory / "qwen", attempt)
                    prediction = coordinates(parsed, crop.size)
                    self.stage = "affordance_segmentation"
                    local, score = self.segment(crop, prediction)
                    full = np.zeros(mask.shape, dtype=bool)
                    full[box[1]:box[3], box[0]:box[2]] = local
                    full &= mask
                    if int(full.sum()) < 5:
                        raise ValueError("Part mask is empty or outside its object instance")
                    break
                except (KeyError, TypeError, ValueError) as exc:
                    last = exc
                    self.stage = "affordance_grounding"
                    prompt += f"\n请重新观察可见部位。上一轮输出不可用：{exc}。"
            else:
                raise ContractError("affordance_validation", "QWEN_SAM_PART_NOT_FOUND", str(last), obj, region)
            generated[obj, region] = full
            heatmap = full.astype(np.float32)
            np.save(directory / "affordance_heatmap.npy", heatmap)
            Image.fromarray(full.astype(np.uint8) * 255).save(directory / "affordance_heatmap.png")
            Image.fromarray(full.astype(np.uint8) * 255).save(directory / "mask.png")
            self.save_overlay(directory / "affordance_overlay.png", full,
                [(255,255,255),(255,130,30),(255,215,0),(255,0,255)][index])
            ys, xs = np.where(full)
            metadata = {"source": "qwen_sam", "object": obj, "region": region,
                "qwen_model": self.args.model, "quantization": self.args.quantization,
                "sam_checkpoint": self.args.sam_checkpoint, "crop_bbox_xyxy": box,
                "qwen_coordinates_in_crop": prediction, "schema_normalized": repaired or prediction["coordinate_schema_normalized"],
                "center_uv": [float(xs.mean()), float(ys.mean())], "area_px": int(full.sum()),
                "sam_mask_quality_uncalibrated": score, "valid": True, "validation_bypassed": False,
                "validation": "nonempty finite mask constrained to its object instance; not a calibrated accuracy estimate",
                "heatmap_path": str(directory / "affordance_heatmap.npy"), "instruction": instruction}
            write_json(directory / "affordance_metadata.json", metadata)
            write_json(directory / "quality_metrics.json", metadata)
        first, second = generated["wide_mouth_bottle", "stopper"], generated["wide_mouth_bottle", "body_grasp"]
        iou = float((first & second).sum() / max(int((first | second).sum()), 1))
        check = {"source": "qwen_sam", "top_region_iou": iou, "max_iou": .5, "valid": iou <= .5}
        write_json(self.root / "01_affordance/wide_mouth_bottle/separation_metrics.json", check)
        if not check["valid"]:
            raise ContractError("affordance_validation", "AFFORDANCE_REGIONS_NOT_SEPARATED",
                f"Stopper/body masks overlap: {iou:.3f}", "wide_mouth_bottle", "stopper_vs_body_grasp")

    def run(self):
        masks = self.objects()
        if not self.args.objects_only:
            self.parts(masks)
        write_json(self.root / "perception.json", {"backend": "qwen_sam",
            "object_prompt_version": OBJECT_PROMPT_VERSION,
            "qwen_model": self.args.model, "quantization": self.args.quantization,
            "sam_checkpoint": self.args.sam_checkpoint, "objects_only": self.args.objects_only,
            "peak_allocated_bytes": self.torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": self.torch.cuda.max_memory_reserved(), "timings": self.records,
            "region_representation": "Qwen-prompted SAM masks; beaker opening may be filled",
            "complete": True})


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="/home/dsj/code/model_cache/Qwen3-VL-8B-Instruct")
    parser.add_argument("--quantization", choices=["nf4", "bf16"], default="nf4")
    parser.add_argument("--sam-repo", default="/home/dsj/code/ultralytics")
    parser.add_argument("--sam-checkpoint", default="/home/dsj/code/ultralytics/apply/sam2_t.pt")
    parser.add_argument("--objects-only", action="store_true")
    parser.add_argument("--validate-masks-only", action="store_true")
    for name in OBJECTS:
        parser.add_argument("--" + name.replace("_", "-") + "-description",
            default=os.environ.get("LAG_" + name.upper() + "_DESCRIPTION", DESCRIPTIONS[name]))
    for name in ("stopper", "body_grasp", "mouth", "bulb"):
        parser.add_argument("--" + name.replace("_", "-") + "-instruction", default=DESCRIPTIONS[name])
    args = parser.parse_args()
    root = Path(args.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    args.output_dir = str(root)
    runner = None
    try:
        if args.validate_masks_only:
            validate_saved_instances(root, args.rgb)
            (root / "failure.json").unlink(missing_ok=True)
            return
        (root / "failure.json").unlink(missing_ok=True)
        write_json(root / "perception.json", {"backend": "qwen_sam", "complete": False,
            "object_prompt_version": OBJECT_PROMPT_VERSION,
            "qwen_model": args.model, "quantization": args.quantization,
            "sam_checkpoint": args.sam_checkpoint})
        runner = Perception(args)
        runner.run()
    except Exception as exc:
        if isinstance(exc, ContractError):
            error = exc.payload
        else:
            error = {"stage": runner.stage if runner else "perception_model_load",
                "object": runner.obj if runner else None, "region": runner.region if runner else None,
                "code": "QWEN_SAM_FAILED", "message": f"{type(exc).__name__}: {exc}"}
        write_json(root / "failure.json", error)
        raise


if __name__ == "__main__":
    main()
