"""Freeze one category-independent axis experiment and its scene-held-out split."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import trimesh

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from language_affordance_grasp.complex_demo_export import quaternion_wxyz_to_matrix

RUN=ROOT/'runs/axis_method_study_20261118'
OLD=ROOT/'runs/pose_optimizer_study_20261118'
LOCAL=np.asarray([[1,0,0],[0,0,1],[0,-1,0]],float)


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    manifest=copy.deepcopy(json.loads((OLD/'manifest.json').read_text()))
    source=json.loads((OLD/'e2e_generated_gpu6/benchmark.json').read_text())
    job=Path(source['api_job_dir'])
    for obj in ('wide_mouth_bottle','beaker','dropper'):
        out=job/'output/02_sam3d'/obj
        pose=json.loads((out/'pose_result.json').read_text())
        mesh=trimesh.load(out/'optimized_mesh_camera.ply',process=False)
        R=quaternion_wxyz_to_matrix(pose['rotation_quaternion_wxyz']);s=pose['uniform_scale'];t=np.asarray(pose['translation_pytorch3d'])
        camera=np.asarray(mesh.vertices).copy();raw=((camera-t)@R)/s@LOCAL.T
        rebuilt=((raw@LOCAL)*s)@R.T+t
        assert np.max(abs(rebuilt-camera))<1e-6
        mesh.vertices=raw
        dest=RUN/'models'/f'latest_{obj}_generator_frame.ply';dest.parent.mkdir(exist_ok=True)
        mesh.export(dest)
        manifest['cases'].append({'id':'latest_'+obj,'object':obj,'group':'layout_c','split':'screen',
            'rgb':str(job/'inputs/rgb.png'),'depth':str(job/'inputs/depth.png'),
            'mask':str(job/'output/00_segmentation'/obj/'mask.png'),
            'intrinsics':str(job/'inputs/camera.json'),'mesh':str(dest),'mesh_frame':'sam3d_generator'})
    manifest['axis_policy']='All methods get identical geometry, mask and refinement settings. No object/category name enters axis estimation.'
    (RUN/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    params=json.loads((ROOT/'configs/pose_refinement.json').read_text())['parameters']
    profiles={}
    for name,method in [('legacy','vertex_pca'),('surface_pca','surface_pca'),('trimmed_pca','trimmed_pca'),
                        ('slice_centerline','slice_centerline'),('support_plane','support_plane'),('consensus','consensus')]:
        profiles[name]=copy.deepcopy(params)
        profiles[name].setdefault('refinement_options',{})['axis_method']=method
    (RUN/'profiles.json').write_text(json.dumps(profiles,indent=2)+'\n')
    print(json.dumps({'cases':len(manifest['cases']),'screen':sum(c['split']=='screen' for c in manifest['cases']),
                     'validation':sum(c['split']=='validation' for c in manifest['cases']),'axis_methods':len(profiles)}))


if __name__=='__main__':main()
