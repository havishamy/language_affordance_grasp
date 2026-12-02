"""Configurable refinement of cached SAM3D meshes, without generative inference."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
LEGACY_PARAMETERS = dict(render_min_size=640,optimize_steps=120,lr_scale=.002,lr_yaw=.002,
    lr_tilt=.0005,lr_shift=.0002,lr_lift=.0005,scale_search_steps=19,
    scale_search_min_ratio=.60,scale_search_max_ratio=1.05,scale_only_steps=15,
    max_tangent_shift=.005,shift_reg_weight=.05,shift_reg_reference=.005,
    early_stop_patience=40,early_stop_min_delta=.0001,log_every_n_steps=5)
OPTION_KEYS = {'max_tilt_deg','max_lift_m','tilt_reg_weight','lift_reg_weight',
    'mask_weight','iou_weight','contact_weight','penetration_weight','axis_weight',
    'penetration_tail_weight','scale_reg_weight','summary_only','scale_min_ratio','scale_max_ratio','axis_method',
    'axis_direction_policy','initial_yaw_count','direction_search','forced_axis_sign','direction_choice','allow_cpu_fallback'}
EXTRA_KEYS = {'overlay_every_n_steps','alignment_every_n_steps','max_search_down_px',
    'support_bottom_band','local_window_radius_px','max_depth_deviation_m','refinement_options'}


def validate_parameters(parameters):
    if not isinstance(parameters,dict):
        raise ValueError('Refinement parameters must be an object')
    unknown=set(parameters)-set(LEGACY_PARAMETERS)-EXTRA_KEYS
    if unknown:raise ValueError(f'Unknown refinement parameters: {sorted(unknown)}')
    for key,value in parameters.items():
        if key=='refinement_options':continue
        if value is None and key=='early_stop_patience':continue
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
            raise ValueError(f'Invalid refinement parameter {key}={value!r}')
    for key in ('render_min_size','optimize_steps','log_every_n_steps'):
        if key in parameters and (not isinstance(parameters[key],int) or parameters[key]<1):
            raise ValueError(f'{key} must be a positive integer')
    if parameters.get('max_tangent_shift',1)<=0 or parameters.get('shift_reg_reference',1)<=0:
        raise ValueError('Shift bound/reference must be positive')
    options=parameters.get('refinement_options',{})
    if not isinstance(options,dict) or set(options)-OPTION_KEYS:
        raise ValueError('Unknown or invalid refinement_options')
    for key,value in options.items():
        if key=='axis_method':
            if value not in ('vertex_pca','surface_pca','trimmed_pca','slice_centerline','support_plane','consensus'):
                raise ValueError('Unknown axis_method')
        elif key=='axis_direction_policy':
            if value not in ('silhouette','support_geometry','audit_geometry'):raise ValueError('Unknown axis_direction_policy')
        elif key=='direction_search':
            if value not in ('initial_only','optimize_both'):raise ValueError('Unknown direction_search')
        elif key=='direction_choice':
            if value not in ('final_iou','validated_final_iou'):raise ValueError('Unknown direction_choice')
        elif key=='forced_axis_sign':
            if value not in (-1,0,1):raise ValueError('Invalid forced_axis_sign')
        elif key in ('summary_only','allow_cpu_fallback'):
            if not isinstance(value,bool):raise ValueError(f'{key} must be a boolean')
        elif isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
            raise ValueError(f'Invalid refinement option {key}={value!r}')
    if options.get('max_tilt_deg',0)>30 or options.get('max_lift_m',0)>.05:
        raise ValueError('Refinement bounds exceed 30 degrees / 5 cm')
    if options.get('scale_min_ratio',.5)<=0 or options.get('scale_min_ratio',.5)>options.get('scale_max_ratio',1.5):
        raise ValueError('Invalid refinement scale range')
    if 'initial_yaw_count' in options and (not isinstance(options['initial_yaw_count'],int) or not 1<=options['initial_yaw_count']<=8):
        raise ValueError('initial_yaw_count must be in 1..8')
    return copy.deepcopy(parameters)


def load_profile(path=None,mode='selected'):
    if mode=='legacy':return {'name':'legacy','parameters':copy.deepcopy(LEGACY_PARAMETERS),'source':'built-in'}
    chosen=Path(path) if path else ROOT/'configs/pose_refinement.json'
    if not chosen.exists() and path is None:
        return {'name':'legacy','parameters':copy.deepcopy(LEGACY_PARAMETERS),'source':'built-in (no selected profile)'}
    data=json.loads(chosen.read_text(encoding='utf-8'))
    validate_parameters(data.get('parameters'))
    for obj,overrides in data.get('object_overrides',{}).items():
        if obj not in ('wide_mouth_bottle','beaker','dropper'):raise ValueError(f'Unsupported object override {obj}')
        validate_parameters(overrides)
        if {'axis_method','axis_direction_policy','direction_search','direction_choice','forced_axis_sign','initial_yaw_count'} & set(overrides.get('refinement_options',{})):
            raise ValueError('axis_method must be global; object-specific axis selection is not supported')
    data['source']=str(chosen.resolve())
    data['sha256']=hashlib.sha256(chosen.read_bytes()).hexdigest()
    return data


def refinement_kwargs(profile,obj=None):
    values={**LEGACY_PARAMETERS,**profile['parameters']}
    overrides=profile.get('object_overrides',{}).get(obj,{})
    if {'axis_method','axis_direction_policy','direction_search','direction_choice','forced_axis_sign','initial_yaw_count'} & set(overrides.get('refinement_options',{})):
        raise ValueError('axis_method must be global for every object')
    options={**values.get('refinement_options',{}),**overrides.get('refinement_options',{})}
    values.update(overrides)
    if options:values['refinement_options']=options
    return validate_parameters(values)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('rgb','depth','mask','intrinsics','mesh','output-dir'):p.add_argument('--'+arg,required=True)
    p.add_argument('--mesh-frame',choices=['sam3d_generator','sam3d_canonical','camera'],default='sam3d_generator')
    p.add_argument('--pose-json',help='Required to remove a saved camera-frame fitted transform')
    p.add_argument('--depth-scale',type=float,default=.001)
    p.add_argument('--table-mask')
    p.add_argument('--sam3d-repo',default='/home/dsj/code/sam-3d-objects')
    p.add_argument('--refinement-config',default=os.environ.get('LAG_POSE_REFINEMENT_CONFIG'))
    p.add_argument('--profile',choices=['selected','legacy'],default=os.environ.get('LAG_POSE_REFINEMENT_PROFILE','selected'))
    p.add_argument('--object',choices=['wide_mouth_bottle','beaker','dropper'])
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    profile=load_profile(a.refinement_config,a.profile)
    sys.path.insert(0,a.sam3d_repo)
    import numpy as np
    import trimesh
    from language_affordance_grasp.complex_demo_export import quaternion_wxyz_to_matrix,write_json
    from sam3d_objects.pipeline import glass_pose_recovery as recovery
    mesh=recovery.to_single_trimesh(trimesh.load(a.mesh,process=False))
    if a.mesh_frame=='camera':
        if not a.pose_json:p.error('--pose-json is required for camera-frame mesh input')
        pose=json.loads(Path(a.pose_json).read_text())
        rotation=quaternion_wxyz_to_matrix(pose['rotation_quaternion_wxyz'])
        points=((np.asarray(mesh.vertices)-np.asarray(pose['translation_pytorch3d']))@rotation)/float(pose['uniform_scale'])
        mesh.vertices=points@recovery.LOCAL_TO_PYTORCH3D.T
    elif a.mesh_frame=='sam3d_canonical':
        mesh.vertices=np.asarray(mesh.vertices)@recovery.LOCAL_TO_PYTORCH3D.T
    recovery.recover_glass_pose_depth_anchor(recovery.load_rgb_image(a.rgb),
        recovery.load_depth_image(a.depth,a.depth_scale),recovery.load_binary_mask(a.mask),
        recovery.load_intrinsics(a.intrinsics),{'glb':mesh},a.output_dir,
        table_mask=recovery.load_binary_mask(a.table_mask) if a.table_mask else None,
        device=a.device,**refinement_kwargs(profile,a.object))
    write_json(Path(a.output_dir)/'refinement_profile.json',profile)


if __name__=='__main__':main()
