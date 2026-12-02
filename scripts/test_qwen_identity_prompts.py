"""Compare object identity prompts on saved images, with evaluation-only visual anchors.

Never submits robot/API jobs. Anchors are not passed to Qwen or SAM.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from language_affordance_grasp.qwen_sam import (
    DESCRIPTIONS, OBJECTS, Perception, coordinates, distinct_instances, mask_bbox)
from language_affordance_grasp.complex_demo_export import write_json

# Manually inspected visible body and top-material points. Evaluation only;
# these are sparse identity/coverage checks, not pixel-level ground truth.
SAMPLES = [
    ('61705ba2-5ea2-42b6-b0bb-79dff0bc7064', 'screen',
     {'wide_mouth_bottle': [[310,365],[325,300]], 'dropper': [[170,250],[160,110]], 'beaker': [[480,280]]}),
    ('6e965876-cddf-49df-92c2-c7e482462dce', 'screen',
     {'wide_mouth_bottle': [[340,210],[355,140]], 'dropper': [[170,250],[160,110]], 'beaker': [[480,280]]}),
    ('e7df7aef-f86c-4a1d-a8a5-e12ad0c57123', 'screen',
     {'wide_mouth_bottle': [[135,215],[120,140]], 'dropper': [[305,210],[325,65]], 'beaker': [[450,280]]}),
    ('862e22ae-4a25-4218-93be-ec22d8e18306', 'screen',
     {'wide_mouth_bottle': [[220,150],[215,82]], 'dropper': [[420,190],[475,50]], 'beaker': [[230,330]]}),
    ('544b602f-de5b-40e6-85f3-de535ad3a836', 'verification',
     {'wide_mouth_bottle': [[135,215],[120,140]], 'dropper': [[305,210],[325,65]], 'beaker': [[450,280]]}),
    ('0ce85727-1005-4687-a363-819a63749e90', 'verification',
     {'wide_mouth_bottle': [[430,300],[455,260]], 'dropper': [[220,210],[220,75]], 'beaker': [[510,90]]}),
]
ALIASES = {'white_flat_cap_bottle': 'wide_mouth_bottle',
           'red_rubber_bulb_bottle': 'dropper', 'open_glass_beaker': 'beaker'}


def prompt_for(variant):
    schema = ('每个键的值格式为{"found":true,"bbox_2d":[x1,y1,x2,y2],'
              '"point_2d":[x,y],"negative_points_2d":[]}。'
              '所有坐标相对当前整图，使用0到1000归一化坐标，顺序x、y。'
              'bbox必须包含从顶部附件到底部的完整器皿，前景点选在瓶身或杯壁可见表面。'
              '看不到目标则found=false。只输出JSON。')
    if variant == 'baseline':
        record = ROOT / 'runs/complex_demo_jobs/61705ba2-5ea2-42b6-b0bb-79dff0bc7064/output/00_segmentation/qwen_objects/attempt_1.json'
        return json.loads(record.read_text())['prompt'], {obj: obj for obj in OBJECTS}
    if variant == 'concise_class':
        return ('按顶部附件的外观区分图中的三个器皿：\n'
                'wide_mouth_bottle：顶部有白色圆形硬质平盖的小玻璃瓶。\n'
                'dropper：顶部有红色长条橡胶胶头的大玻璃瓶。\n'
                'beaker：顶部敞口、无盖的玻璃烧杯。\n'
                '请分别定位这三个完整实例。JSON顶层键必须是wide_mouth_bottle、dropper、beaker。'
                + schema), {obj: obj for obj in OBJECTS}
    if variant == 'appearance_alias':
        return ('观察图中器皿顶部的可见材料，按下列外观名称分别定位完整实例：\n'
                'white_flat_cap_bottle：顶部带白色圆形硬质平盖的玻璃瓶，包含白盖和整个玻璃瓶身。\n'
                'red_rubber_bulb_bottle：顶部带红色长条橡胶胶头的玻璃瓶，包含红色胶头和整个玻璃瓶身。\n'
                'open_glass_beaker：顶部敞口的玻璃烧杯，包含口沿、杯壁和杯底。\n'
                '只根据图中外观分配名称，每个完整器皿只分配一次。'
                'JSON顶层键必须是white_flat_cap_bottle、red_rubber_bulb_bottle、open_glass_beaker。'
                + schema), ALIASES
    raise ValueError(variant)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--split', choices=['screen','verification'], default='screen')
    p.add_argument('--variants', nargs='+', default=['baseline','concise_class','appearance_alias'])
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    samples = [s for s in SAMPLES if s[1] == a.split]
    write_json(a.output / 'manifest.json', {
        'split': a.split, 'samples': samples, 'variants': a.variants,
        'physical_gpu': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'evaluation': 'Manually inspected sparse body and top-material anchors, never included in model input; no pixel ground truth',
        'prompts': {v: prompt_for(v)[0] for v in a.variants}})
    first = ROOT / 'runs/complex_demo_jobs' / samples[0][0] / 'inputs/rgb.png'
    args = SimpleNamespace(rgb=str(first), output_dir=str(a.output),
        model=str(ROOT.parent / 'model_cache/Qwen3-VL-8B-Instruct'), quantization='nf4',
        sam_repo=str(ROOT.parent / 'ultralytics'), sam_checkpoint=str(ROOT.parent / 'ultralytics/apply/sam2_t.pt'))
    for obj in OBJECTS:
        setattr(args, obj + '_description', DESCRIPTIONS[obj])
    runner = Perception(args)
    write_json(a.output / 'runtime.json', {
        'physical_gpu': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'gpu': runner.torch.cuda.get_device_name(), 'model': args.model,
        'quantization': args.quantization, 'sam_checkpoint': args.sam_checkpoint,
        'decoding': 'do_sample=False', 'model_load': runner.records})
    rows = []
    started = time.perf_counter()
    for sample, split, anchors in samples:
        runner.rgb = Image.open(ROOT / 'runs/complex_demo_jobs' / sample / 'inputs/rgb.png').convert('RGB')
        runner.array = np.asarray(runner.rgb)
        for variant in a.variants:
            directory = a.output / sample / variant
            row = dict(sample=sample, variant=variant, split=split)
            try:
                runner.stage, runner.obj, runner.region = 'object_grounding', None, None
                prompt, aliases = prompt_for(variant)
                parsed, _ = runner.query(runner.rgb, prompt, directory / 'qwen', 1, 768)
                predictions = {obj: coordinates(parsed[key], runner.rgb.size) for key, obj in aliases.items()}
                masks, metrics = {}, {}
                for obj in OBJECTS:
                    mask, score = runner.segment(runner.rgb, predictions[obj])
                    masks[obj] = mask
                    out = directory / obj
                    out.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(mask.astype(np.uint8)*255).save(out/'mask.png')
                    runner.save_overlay(out/'overlay.png', mask, {'wide_mouth_bottle':(255,150,40),'beaker':(70,220,120),'dropper':(50,180,255)}[obj])
                    hits = [bool(mask[y,x]) for x,y in anchors[obj]]
                    other_body_hits = {other:bool(mask[points[0][1],points[0][0]])
                                       for other,points in anchors.items() if other != obj}
                    metrics[obj] = dict(body_identity_correct=hits[0] and not any(other_body_hits.values()),
                        anchor_hits=hits, other_body_hits=other_body_hits, bbox=mask_bbox(mask),
                        area=int(mask.sum()), sam_score=score, prediction=predictions[obj])
                row.update(objects=metrics, distinct=distinct_instances(masks))
                row['all_identities_correct'] = all(v['body_identity_correct'] for v in metrics.values()) and row['distinct']['valid']
                row['all_anchors_covered'] = all(all(v['anchor_hits']) for v in metrics.values())
                write_json(directory / 'evaluation.json', row)
            except Exception as exc:
                row.update(error=f'{type(exc).__name__}: {exc}',all_identities_correct=False,all_anchors_covered=False)
            rows.append(row)
            write_json(a.output / 'results.json', dict(rows=rows, elapsed_seconds=time.perf_counter()-started))
            print('CASE_RESULT '+json.dumps(row,ensure_ascii=False),flush=True)
    summary = {v:dict(cases=sum(r['variant']==v for r in rows),
                      identities_correct=sum(r['variant']==v and r['all_identities_correct'] for r in rows),
                      full_anchor_coverage=sum(r['variant']==v and r['all_anchors_covered'] for r in rows))
               for v in a.variants}
    write_json(a.output / 'summary.json', summary)
    print('SUMMARY '+json.dumps(summary),flush=True)


if __name__ == '__main__':
    main()
