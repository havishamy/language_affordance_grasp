"""Regressions from real Qwen outputs and complex-demo backend routing."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
from PIL import Image

from language_affordance_grasp.qwen_sam import (
    DESCRIPTIONS, OBJECTS, coordinates, distinct_instances,
    object_grounding_prompt, parse_json, validate_saved_instances)
from language_affordance_grasp.complex_demo_export import ContractError

ROOT = Path(__file__).resolve().parents[1]


class QwenResponseTests(unittest.TestCase):
    def test_object_prompt_keeps_custom_appearance_assigned_to_its_class(self):
        descriptions={**{obj:DESCRIPTIONS[obj] for obj in OBJECTS},
                      'wide_mouth_bottle':'顶部带黑色圆盖的矮玻璃瓶。'}
        prompt=object_grounding_prompt(descriptions)
        self.assertIn('wide_mouth_bottle：顶部带黑色圆盖的矮玻璃瓶。',prompt)
        self.assertNotIn('白色',prompt)
        self.assertIn('dropper：'+DESCRIPTIONS['dropper'],prompt)
        self.assertIn('bbox必须包含从顶部附件到底部的完整器皿',prompt)

    def test_observed_missing_outer_list_keeps_coordinates(self):
        raw = '{"found":true,"bbox_2d":[410,93,875,445],"point_2d":[638,238],"negative_points_2d":[410,410],[783,410]}'
        result, repaired = parse_json(raw)
        self.assertTrue(repaired)
        self.assertEqual(result['negative_points_2d'], [[410,410],[783,410]])
        converted = coordinates(result, (640, 480))
        np.testing.assert_allclose(converted['point_uv'], [408.32,114.24])

    def test_observed_extra_list_and_image_boundary(self):
        data = {'found':True,'bbox_2d':[0,0,1000,1000],'point_2d':[1000,1000],
                'negative_points_2d':[[[300,200],[400,300]]]}
        result = coordinates(data, (640,480))
        self.assertEqual(result['point_uv'], [639,479])
        self.assertTrue(result['coordinate_schema_normalized'])
        self.assertEqual(len(result['negative_points_uv']), 2)

    def test_missing_and_nonfinite_results_are_not_fabricated(self):
        with self.assertRaises(ValueError):
            coordinates({'found':False}, (640,480))
        with self.assertRaises(ValueError):
            coordinates({'found':True,'bbox_2d':[0,0,1000,1000],
                         'point_2d':[float('nan'),20]}, (640,480))

    def test_contained_duplicate_instances_are_rejected(self):
        small = np.zeros((30,30),bool); small[1:8,1:8] = True
        large = np.zeros_like(small); large[1:15,1:15] = True
        beaker = np.zeros_like(small); beaker[20:28,20:28] = True
        result = distinct_instances({'wide_mouth_bottle':small,'beaker':beaker,'dropper':large})
        self.assertFalse(result['valid'])
        pair = result['pairs'][1]
        self.assertLess(pair['iou'], .85)
        self.assertEqual(pair['intersection_over_smaller'], 1.)

    def test_manual_saved_masks_cannot_bypass_duplicate_check(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'runs',prefix='qwen-manual-') as tmp:
            root = Path(tmp)
            image = root/'rgb.png'
            Image.new('RGB',(64,64)).save(image)
            masks = {name:np.zeros((64,64),np.uint8) for name in ('wide_mouth_bottle','beaker','dropper')}
            masks['wide_mouth_bottle'][1:21,1:21] = 255
            masks['dropper'][1:31,1:31] = 255
            masks['beaker'][40:60,40:60] = 255
            for obj, mask in masks.items():
                p = root/'00_segmentation'/obj/'mask.png'
                p.parent.mkdir(parents=True)
                Image.fromarray(mask).save(p)
            with self.assertRaises(ContractError) as error:
                validate_saved_instances(root,image)
            self.assertEqual(error.exception.payload['code'],'QWEN_SAM_INVALID_INSTANCES')
            self.assertFalse(json.loads((root/'00_segmentation/instance_validation.json').read_text())['valid'])


class PipelineRoutingTests(unittest.TestCase):
    def run_dry(self, backend, manual=False):
        with tempfile.TemporaryDirectory(dir=ROOT/'runs', prefix='qwen-routing-') as tmp:
            directory = Path(tmp)
            image = directory/'rgb.png'
            Image.new('RGB',(32,32)).save(image)
            depth = directory/'depth.png'
            Image.new('I;16',(32,32)).save(depth)
            camera = directory/'camera.json'; camera.write_text('{}')
            calibration = directory/'calibration.json'; calibration.write_text('{}')
            pose = directory/'pose.json'; pose.write_text('{}')
            out = directory/'output'
            command = ['bash',str(ROOT/'scripts/run_complex_demo_three_object.sh'),
                '--rgb',str(image),'--depth',str(depth),'--intrinsics',str(camera),
                '--calibration',str(calibration),'--world-ee',str(pose),
                '--capture-id','routing-test','--output-dir',str(out),'--dry-run']
            if manual:
                points = {'wide_mouth_bottle':{'stopper':[5,5],'body_grasp':[5,15]},
                          'beaker':{'mouth':[15,5]},'dropper':{'bulb':[25,5]}}
                command += ['--manual-affordance-points-json',json.dumps(points)]
                for obj in points:
                    p = out/'00_segmentation'/obj/'mask.png'
                    p.parent.mkdir(parents=True)
                    Image.new('L',(32,32),255).save(p)
            environment = {**os.environ,'LAG_PERCEPTION_BACKEND':backend,'LAG_OPTIMIZED_INFERENCE':'1'}
            result = subprocess.run(command,env=environment,text=True,capture_output=True,timeout=30)
            self.assertEqual(result.returncode,0,result.stderr + result.stdout)
            return result.stdout

    def test_default_replacement_omits_yolo_and_chem_hova(self):
        output = self.run_dry('qwen_sam')
        self.assertIn('language_affordance_grasp.qwen_sam',output)
        self.assertNotIn('yolo_mask_export.py',output)
        self.assertNotIn('complex_demo_batch affordance',output)
        self.assertIn('complex_demo_batch sam3d',output)

    def test_legacy_fallback_keeps_existing_pipeline(self):
        output = self.run_dry('legacy')
        self.assertIn('yolo_mask_export.py',output)
        self.assertIn('complex_demo_batch affordance',output)
        self.assertNotIn('language_affordance_grasp.qwen_sam',output)

    def test_manual_recovery_reuses_masks_and_skips_models(self):
        output = self.run_dry('qwen_sam',manual=True)
        self.assertIn('reusing existing object masks',output)
        self.assertIn('affordance_roi manual',output)
        self.assertIn('--validate-masks-only',output)
        self.assertNotIn('--sam-checkpoint',output)
        self.assertNotIn('yolo_mask_export.py',output)


if __name__ == '__main__':
    unittest.main()
