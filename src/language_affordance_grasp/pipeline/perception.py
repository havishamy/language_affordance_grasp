"""Qwen3-VL language grounding and SAM2 masks for the complex-demo contract.

One short-lived process owns both models and exits before SAM3D starts.
No YOLO weights, historical captures, or manual points are used for prediction.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image

from language_affordance_grasp.validation import (
    ContractError,
    OBJECT_COLORS,
    REGION_COLORS,
    validate_request_shape,
)
from language_affordance_grasp.instances import (
    SINGLE_OBJECTS,
    DUAL_OBJECTS,
    object_class,
    region_pairs,
    affordances_for,
)
from language_affordance_grasp.utils import write_json
from language_affordance_grasp.models.qwen import QwenModel
from language_affordance_grasp.models.sam2 import SAM2Model

OBJECTS = ("wide_mouth_bottle", "beaker", "dropper")
PARTS = (
    ("wide_mouth_bottle", "stopper"),
    ("wide_mouth_bottle", "body_grasp"),
    ("beaker", "mouth"),
    ("dropper", "bulb"),
)
OBJECT_PROMPT_VERSION = "appearance_positive_v3"
DUAL_OBJECT_PROMPT_VERSION = "dual_instance_size_v3"
DESCRIPTIONS = {
    "wide_mouth_bottle": "顶部有白色橡胶塞的小玻璃广口瓶，塞顶呈白色圆形平面。",
    "beaker": "顶部敞口、无盖的玻璃烧杯。",
    "dropper": "顶部有红色长条橡胶胶头的大玻璃瓶。",
    "stopper": "玻璃瓶顶部的瓶塞或瓶盖可见区域，排除下方玻璃瓶颈和瓶身。",
    "body_grasp": "瓶盖以下、瓶底以上的瓶身中部玻璃表面区域，排除瓶盖、瓶颈与底部。这里只定位可见部位，不需要判断机械臂可达性或夹爪尺寸。",
    "mouth": "烧杯顶部开口周围的口沿区域，排除下方杯壁与杯底；前景点应位于可见口沿材料上，排除点可位于中间空洞。",
    "bulb": "滴瓶或滴管顶部的橡胶胶头，排除下方玻璃瓶颈与瓶身。",
}


def object_grounding_prompt(descriptions, objects=OBJECTS):
    """Positive appearance descriptions; no image positions or reference clicks."""
    if list(objects) == DUAL_OBJECTS:
        return (
            "请定位图中的四个完整器皿实例：\n"
            + "\n".join(
                f"{name}（类别{object_class(name)}）：{descriptions[name]}"
                for name in objects
            )
            + "\ndropper_a和dropper_b必须是两个不同的完整胶头滴瓶，各自包含胶头、瓶颈、瓶身和瓶底。"
            "a/b只是中性实例ID，任意分配后保持独立；不要判断大小角色，不要根据瓶身颜色、液体颜色、位置或标签推断用途。"
            "不得把同一瓶子重复输出，也不要把一个瓶子的胶头和瓶身分成两个实例。"
            "JSON顶层键必须是wide_mouth_bottle、beaker、dropper_a、dropper_b。"
            '每个键的值格式为{"found":true,"bbox_2d":[x1,y1,x2,y2],'
            '"point_2d":[x,y],"negative_points_2d":[]}。'
            "所有坐标相对当前整图，使用0到1000归一化坐标，顺序x、y。"
            "bbox必须包含从顶部附件到底部的完整器皿，前景点选在该实例可见表面。"
            "看不到目标则found=false；若只看到一个滴瓶，另一个必须found=false。只输出JSON。"
        )
    return (
        "按顶部附件的外观区分图中的三个器皿：\n"
        + "\n".join(
            f"{obj}：{descriptions[obj]}"
            for obj in ("wide_mouth_bottle", "dropper", "beaker")
        )
        + "\n请分别定位这三个完整实例。JSON顶层键必须是wide_mouth_bottle、dropper、beaker。"
        '每个键的值格式为{"found":true,"bbox_2d":[x1,y1,x2,y2],'
        '"point_2d":[x,y],"negative_points_2d":[]}。'
        "所有坐标相对当前整图，使用0到1000归一化坐标，顺序x、y。"
        "bbox必须包含从顶部附件到底部的完整器皿，前景点选在瓶身或杯壁可见表面。"
        "看不到目标则found=false。只输出JSON。"
    )


def parse_json(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Qwen did not return a JSON object")
    encoded = text[start : end + 1]
    # Recover only missing list wrappers around literal coordinate pairs.
    normalized = re.sub(
        r'("negative_points_2d"\s*:\s*)(\[[\d\s.,]+\](?:\s*,\s*\[[\d\s.,]+\])+)(\s*\})',
        r"\1[\2]\3",
        encoded,
    )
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
    if (
        len(negatives) > 2
        or not np.isfinite(negatives).all()
        or np.any(negatives < 0)
        or np.any(negatives > 1000)
    ):
        raise ValueError("Invalid negative points")
    scale = np.asarray(size, dtype=float) / 1000
    return {
        "bbox_xyxy": (box.reshape(2, 2) * scale).reshape(4).tolist(),
        "point_uv": np.minimum(point * scale, np.asarray(size) - 1).tolist(),
        "negative_points_uv": np.minimum(
            negatives * scale, np.asarray(size) - 1
        ).tolist(),
        "coordinate_schema_normalized": len(original_shape) > 2,
    }


def mask_bbox(mask):
    y, x = np.where(mask)
    if not len(x):
        raise ValueError("Empty mask")
    return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]


def distinct_instances(masks, maximum_iou=0.85):
    pairs = []
    objects = list(masks)
    for i, a in enumerate(objects):
        for b in objects[i + 1 :]:
            intersection = int((masks[a] & masks[b]).sum())
            iou = float(intersection / max(int((masks[a] | masks[b]).sum()), 1))
            containment = float(
                intersection / max(min(int(masks[a].sum()), int(masks[b].sum())), 1)
            )
            pairs.append(
                {
                    "objects": [a, b],
                    "iou": iou,
                    "intersection_over_smaller": containment,
                }
            )
    return {
        "valid": all(
            p["iou"] <= maximum_iou and p["intersection_over_smaller"] <= 0.9
            for p in pairs
        ),
        "max_iou": maximum_iou,
        "pairs": pairs,
    }


def validate_saved_instances(root, rgb_path, objects=OBJECTS):
    with Image.open(rgb_path) as image:
        size = image.size
    masks = {}
    for obj in objects:
        path = root / "00_segmentation" / obj / "mask.png"
        mask = np.asarray(Image.open(path).convert("L")) > 0
        if mask.shape != (size[1], size[0]) or int(mask.sum()) < 100:
            raise ContractError(
                "object_segmentation",
                "INVALID_OBJECT_MASK",
                f"Invalid saved mask: {path}",
                obj,
            )
        masks[obj] = mask
    check = distinct_instances(masks)
    write_json(root / "00_segmentation/instance_validation.json", check)
    if not check["valid"]:
        raise ContractError(
            "object_segmentation",
            "QWEN_SAM_INVALID_INSTANCES",
            "Manual affordance points cannot repair duplicate object instances",
        )
    return check


class Perception:
    def __init__(self, args):
        self.args = args
        self.instance_ids = json.loads(
            getattr(args, "requested_objects_json", json.dumps(SINGLE_OBJECTS))
        )
        validate_request_shape(self.instance_ids, affordances_for(self.instance_ids))
        self.part_ids = region_pairs(self.instance_ids)
        self.dual = self.instance_ids == DUAL_OBJECTS
        self.root = Path(args.output_dir)
        self.rgb = Image.open(args.rgb).convert("RGB")
        self.array = np.asarray(self.rgb)
        self.records = []
        self.stage, self.obj, self.region = "perception_model_load", None, None
        self.qwen = QwenModel(args)
        self.torch = self.qwen.torch
        self.records.append({"stage": self.stage, "seconds": self.qwen.load_seconds})
        self.sam = SAM2Model(args)

    def query(self, image, prompt, directory, attempt, tokens=256):
        raw, measured = self.qwen.query(image, prompt, tokens)
        record = {
            "stage": self.stage,
            "object": self.obj,
            "region": self.region,
            "attempt": attempt,
            "prompt": prompt,
            "raw_response": raw,
            **measured,
        }
        write_json(directory / f"attempt_{attempt}.json", record)
        self.records.append(
            {k: v for k, v in record.items() if k not in {"prompt", "raw_response"}}
        )
        print(json.dumps(self.records[-1], ensure_ascii=False), flush=True)
        return parse_json(raw)

    def segment(self, image, prediction):
        return self.sam.segment(image, prediction)

    def save_overlay(self, path, mask, color):
        overlay = self.array.copy()
        overlay[mask] = (overlay[mask] * 0.5 + np.asarray(color) * 0.5).astype(np.uint8)
        Image.fromarray(overlay).save(path)

    def save_object_mask(self, directory, obj, mask):
        image = Image.fromarray(mask.astype(np.uint8) * 255)
        image.save(directory / "mask.png")
        image.save(directory / "mask_prob.png")
        self.save_overlay(directory / "overlay.png", mask, OBJECT_COLORS[obj])

    def objects(self):
        self.stage = "object_grounding"
        descriptions = {
            obj: getattr(self.args, object_class(obj) + "_description")
            for obj in self.instance_ids
        }
        if self.dual:
            descriptions.update(
                dropper_a="顶部有红色橡胶胶头的完整玻璃滴瓶，两个不同实例中的一个。",
                dropper_b="顶部有红色橡胶胶头的完整玻璃滴瓶，必须与dropper_a为不同实例。",
            )
        prompt = object_grounding_prompt(descriptions, self.instance_ids)
        last = None
        for attempt in range(1, 3):
            try:
                parsed, repaired = self.query(
                    self.rgb,
                    prompt,
                    self.root / "00_segmentation/qwen_objects",
                    attempt,
                    1024 if self.dual else 768,
                )
                predictions = {
                    obj: coordinates(parsed[obj], self.rgb.size)
                    for obj in self.instance_ids
                }
                if self.dual:
                    for name, peer in (
                        ("dropper_a", "dropper_b"),
                        ("dropper_b", "dropper_a"),
                    ):
                        predictions[name]["negative_points_uv"] = [
                            predictions[peer]["point_uv"],
                            *predictions[name]["negative_points_uv"][:1],
                        ]
                self.stage = "object_segmentation"
                masks = {}
                for obj in self.instance_ids:
                    self.obj = obj
                    mask, score = self.segment(self.rgb, predictions[obj])
                    if int(mask.sum()) < 100:
                        raise ValueError(f"Object mask too small: {obj}")
                    masks[obj] = mask
                    directory = self.root / "00_segmentation" / obj
                    directory.mkdir(parents=True, exist_ok=True)
                    self.save_object_mask(directory, obj, mask)
                    write_json(
                        directory / "detections.json",
                        {
                            "source": "qwen_sam",
                            "object": obj,
                            "instance_id": obj,
                            "object_class": object_class(obj),
                            "object_prompt_version": DUAL_OBJECT_PROMPT_VERSION
                            if self.dual
                            else OBJECT_PROMPT_VERSION,
                            "object_description": descriptions[obj],
                            "confidence_type": "SAM mask quality, not object-class probability",
                            "detections": [
                                {
                                    "class_name": object_class(obj),
                                    "instance_id": obj,
                                    "confidence": score,
                                    "bbox_xyxy": mask_bbox(mask),
                                }
                            ],
                            "qwen": predictions[obj],
                            "schema_normalized": repaired
                            or predictions[obj]["coordinate_schema_normalized"],
                            "qwen_model": self.args.model,
                            "quantization": self.args.quantization,
                        },
                    )
                check = distinct_instances(masks)
                write_json(
                    self.root / "00_segmentation/instance_validation.json", check
                )
                if not check["valid"]:
                    raise ValueError(f"Duplicate object instances: {check['pairs']}")
                self.obj = None
                return masks
            except (KeyError, TypeError, ValueError) as exc:
                last = exc
                self.stage, self.obj = "object_grounding", None
                prompt += (
                    "\n上次输出无效："
                    + str(exc)
                    + f"。重新检查{len(self.instance_ids)}个实例的身份，不要重复选择同一个物体。"
                )
        raise ContractError(
            "object_segmentation", "QWEN_SAM_INVALID_INSTANCES", str(last)
        )

    def predict_part(self, obj, region, mask, directory):
        self.stage, self.obj, self.region = "affordance_grounding", obj, region
        x1, y1, x2, y2 = mask_bbox(mask)
        px, py = max(16, round((x2 - x1) * 0.15)), max(16, round((y2 - y1) * 0.15))
        box = [
            max(0, x1 - px),
            max(0, y1 - py),
            min(self.rgb.width, x2 + px),
            min(self.rgb.height, y2 + py),
        ]
        crop = self.rgb.crop(box)
        directory.mkdir(parents=True, exist_ok=True)
        crop.save(directory / "model_input.png")
        instruction = getattr(self.args, region + "_instruction")
        description = (
            "滴瓶或滴管顶部的红色橡胶胶头，排除下方玻璃瓶颈与瓶身。"
            if self.dual and region == "bulb"
            else DESCRIPTIONS[region]
        )
        prompt = (
            f"请在当前器皿图像中定位这个部位：{description}\n用户任务：{instruction}\n"
            '仅输出JSON：{"found":true,"bbox_2d":[x1,y1,x2,y2],"point_2d":[x,y],"negative_points_2d":[[x,y],[x,y]]}。'
            "坐标相对于当前裁剪图，0..1000归一化，顺序x、y。框紧贴目标部位，前景点在可见材料上，排除点最多两个。"
            '这里只定位部位，无需判断机器人能否执行动作。如果部位不可见，返回{"found":false}。'
        )
        last = None
        for attempt in range(1, 3):
            try:
                parsed, repaired = self.query(crop, prompt, directory / "qwen", attempt)
                prediction = coordinates(parsed, crop.size)
                self.stage = "affordance_segmentation"
                local, score = self.segment(crop, prediction)
                full = np.zeros(mask.shape, dtype=bool)
                full[box[1] : box[3], box[0] : box[2]] = local
                full &= mask
                if int(full.sum()) < 5:
                    raise ValueError(
                        "Part mask is empty or outside its object instance"
                    )
                break
            except (KeyError, TypeError, ValueError) as exc:
                last = exc
                self.stage = "affordance_grounding"
                prompt += f"\n请重新观察可见部位。上一轮输出不可用：{exc}。"
        else:
            raise ContractError(
                "affordance_validation",
                "QWEN_SAM_PART_NOT_FOUND",
                str(last),
                obj,
                region,
            )
        ys, xs = np.where(full)
        metadata = {
            "source": "qwen_sam",
            "object": obj,
            "instance_id": obj,
            "object_class": object_class(obj),
            "region": region,
            "qwen_model": self.args.model,
            "quantization": self.args.quantization,
            "sam_checkpoint": self.args.sam_checkpoint,
            "crop_bbox_xyxy": box,
            "qwen_coordinates_in_crop": prediction,
            "schema_normalized": repaired or prediction["coordinate_schema_normalized"],
            "center_uv": [float(xs.mean()), float(ys.mean())],
            "area_px": int(full.sum()),
            "sam_mask_quality_uncalibrated": score,
            "valid": True,
            "validation_bypassed": False,
            "validation": "nonempty finite mask constrained to its object instance; not a calibrated accuracy estimate",
            "heatmap_path": str(
                self.root / "01_affordance" / obj / region / "affordance_heatmap.npy"
            ),
            "instruction": instruction,
        }
        return full, metadata

    def recover_dropper_bulb(self, obj, masks, directory, original_error):
        object_dir = self.root / "00_segmentation" / obj
        detections = json.loads((object_dir / "detections.json").read_text())
        old = masks[obj]
        x1, y1, x2, y2 = mask_bbox(old)
        height = y2 - y1
        padding = max(6, round(0.22 * (x2 - x1)))
        extension = max(20, math.ceil(0.5 * height))
        expanded_box = [
            max(0, x1 - padding),
            max(0, y1 - extension),
            min(self.rgb.width, x2 + padding),
            min(self.rgb.height, y2 + 3),
        ]
        work = directory / "recovery"
        report = work / "verification.json"
        audit = {
            "accepted": False,
            "original_error": str(original_error),
            "original_mask_bbox_xyxy": [x1, y1, x2, y2],
            "expanded_bbox_xyxy": expanded_box,
        }
        self.stage = "dropper_bulb_recovery"
        try:
            candidate, score = self.segment(
                self.rgb, {**detections["qwen"], "bbox_xyxy": expanded_box}
            )
            bbox = mask_bbox(candidate)
            old_area = int(old.sum())
            coverage = int((old & candidate).sum()) / old_area
            rise = y1 - bbox[1]
            area_ratio = int(candidate.sum()) / old_area
            added_peer_overlap = max(
                (
                    (int((candidate & peer).sum()) - int((old & peer).sum()))
                    / max(1, int(peer.sum()))
                    for name, peer in masks.items()
                    if name != obj
                ),
                default=0.0,
            )
            audit.update(
                candidate_bbox_xyxy=bbox,
                rise_px=rise,
                old_mask_coverage=coverage,
                area_ratio=area_ratio,
                added_peer_overlap_fraction=added_peer_overlap,
            )
            if not (
                rise >= max(8, round(0.05 * height))
                and coverage >= 0.97
                and 1.0 < area_ratio <= 1.65
                and added_peer_overlap <= 0.025
            ):
                raise ValueError(
                    "Expanded mask failed body or neighboring-instance checks"
                )
            instances = distinct_instances({**masks, obj: candidate})
            if not instances["valid"]:
                raise ValueError("Expanded mask would invalidate the object instances")
            full, metadata = self.predict_part(obj, "bulb", candidate, work)
        except (ContractError, ValueError) as exc:
            audit["reason"] = str(exc)
            write_json(report, audit)
            raise original_error from exc

        self.save_object_mask(object_dir, obj, candidate)
        detections["detections"][0].update(bbox_xyxy=bbox, confidence=score)
        detections["dropper_bulb_recovery"] = str(report)
        write_json(object_dir / "detections.json", detections)
        write_json(
            self.root / "00_segmentation" / "instance_validation.json", instances
        )
        masks[obj] = candidate
        audit["accepted"] = True
        write_json(report, audit)
        metadata["dropper_bulb_recovery"] = str(report)
        metadata["model_input_path"] = str(work / "model_input.png")
        return full, metadata

    def parts(self, masks):
        generated = {}
        recovered_bulb = False
        for obj, region in self.part_ids:
            directory = self.root / "01_affordance" / obj / region
            try:
                full, metadata = self.predict_part(obj, region, masks[obj], directory)
            except ContractError as exc:
                if (
                    exc.payload["code"] != "QWEN_SAM_PART_NOT_FOUND"
                    or region != "bulb"
                    or object_class(obj) != "dropper"
                ):
                    raise
                full, metadata = self.recover_dropper_bulb(obj, masks, directory, exc)
                recovered_bulb = True
            generated[obj, region] = full
            heatmap = full.astype(np.float32)
            np.save(directory / "affordance_heatmap.npy", heatmap)
            Image.fromarray(full.astype(np.uint8) * 255).save(
                directory / "affordance_heatmap.png"
            )
            Image.fromarray(full.astype(np.uint8) * 255).save(directory / "mask.png")
            self.save_overlay(
                directory / "affordance_overlay.png",
                full,
                REGION_COLORS[obj, region],
            )
            write_json(directory / "affordance_metadata.json", metadata)
            write_json(directory / "quality_metrics.json", metadata)
        if recovered_bulb and self.dual:
            a = generated["dropper_a", "bulb"]
            b = generated["dropper_b", "bulb"]
            overlap = int((a & b).sum()) / min(int(a.sum()), int(b.sum()))
            if overlap > 0.20:
                raise ContractError(
                    "affordance_validation",
                    "DUPLICATE_DROPPER_BULB_MASKS",
                    f"Dropper bulb masks overlap after recovery: {overlap:.3f}",
                    region="bulb",
                )
        first, second = (
            generated["wide_mouth_bottle", "stopper"],
            generated["wide_mouth_bottle", "body_grasp"],
        )
        iou = float((first & second).sum() / max(int((first | second).sum()), 1))
        check = {
            "source": "qwen_sam",
            "top_region_iou": iou,
            "max_iou": 0.5,
            "valid": iou <= 0.5,
        }
        write_json(
            self.root / "01_affordance/wide_mouth_bottle/separation_metrics.json", check
        )
        if not check["valid"]:
            raise ContractError(
                "affordance_validation",
                "AFFORDANCE_REGIONS_NOT_SEPARATED",
                f"Stopper/body masks overlap: {iou:.3f}",
                "wide_mouth_bottle",
                "stopper_vs_body_grasp",
            )

    def run(self):
        masks = self.objects()
        if not self.args.objects_only:
            self.parts(masks)
        write_json(
            self.root / "perception.json",
            {
                "backend": "qwen_sam",
                "object_prompt_version": DUAL_OBJECT_PROMPT_VERSION
                if self.dual
                else OBJECT_PROMPT_VERSION,
                "requested_objects": self.instance_ids,
                "instance_classes": {
                    obj: object_class(obj) for obj in self.instance_ids
                },
                "qwen_model": self.args.model,
                "quantization": self.args.quantization,
                "sam_checkpoint": self.args.sam_checkpoint,
                "objects_only": self.args.objects_only,
                "sam2_code_source": self.sam.code_source,
                "peak_allocated_bytes": self.torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": self.torch.cuda.max_memory_reserved(),
                "timings": self.records,
                "region_representation": "Qwen-prompted SAM masks; beaker opening may be filled",
                "complete": True,
            },
        )


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--quantization", choices=["nf4", "bf16"], default="nf4")
    parser.add_argument("--sam-repo", required=True)
    parser.add_argument("--sam-checkpoint", required=True)
    parser.add_argument("--objects-only", action="store_true")
    parser.add_argument("--validate-masks-only", action="store_true")
    parser.add_argument("--requested-objects-json", default=json.dumps(SINGLE_OBJECTS))
    for name in OBJECTS:
        parser.add_argument(
            "--" + name.replace("_", "-") + "-description",
            default=os.environ.get(
                "LAG_" + name.upper() + "_DESCRIPTION", DESCRIPTIONS[name]
            ),
        )
    for name in ("stopper", "body_grasp", "mouth", "bulb"):
        parser.add_argument(
            "--" + name.replace("_", "-") + "-instruction", default=DESCRIPTIONS[name]
        )
    args = parser.parse_args()
    root = Path(args.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    args.output_dir = str(root)
    runner = None
    try:
        if args.validate_masks_only:
            objects = json.loads(args.requested_objects_json)
            validate_request_shape(objects, affordances_for(objects))
            validate_saved_instances(root, args.rgb, objects)
            (root / "failure.json").unlink(missing_ok=True)
            return
        (root / "failure.json").unlink(missing_ok=True)
        write_json(
            root / "perception.json",
            {
                "backend": "qwen_sam",
                "complete": False,
                "object_prompt_version": DUAL_OBJECT_PROMPT_VERSION
                if json.loads(args.requested_objects_json) == DUAL_OBJECTS
                else OBJECT_PROMPT_VERSION,
                "qwen_model": args.model,
                "quantization": args.quantization,
                "sam_checkpoint": args.sam_checkpoint,
            },
        )
        runner = Perception(args)
        runner.run()
    except Exception as exc:
        if isinstance(exc, ContractError):
            error = exc.payload
        else:
            error = {
                "stage": runner.stage if runner else "perception_model_load",
                "object": runner.obj if runner else None,
                "region": runner.region if runner else None,
                "code": "QWEN_SAM_FAILED",
                "message": f"{type(exc).__name__}: {exc}",
            }
        write_json(root / "failure.json", error)
        raise


if __name__ == "__main__":
    main()
