"""Reproducible refinement-only sweeps on fixed SAM3D meshes and 2D masks.

No SAM3D/Qwen weights are loaded. Historical fitted transforms are inverted to
recover generator-frame geometry and are never passed as optimizer initial poses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
from PIL import Image
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RUN = ROOT / "runs/pose_optimizer_study_20261118"
SAM_REPO = ROOT.parent / "sam-3d-objects"
OBJECTS = ("wide_mouth_bottle", "beaker", "dropper")
LOCAL = np.asarray([[1,0,0],[0,0,1],[0,-1,0]], dtype=float)
LEGACY = dict(render_min_size=640, optimize_steps=120, lr_scale=.002, lr_yaw=.002,
    lr_tilt=.0005, lr_shift=.0002, lr_lift=.0005, scale_search_steps=19,
    scale_search_min_ratio=.60, scale_search_max_ratio=1.05, scale_only_steps=15,
    max_tangent_shift=.005, shift_reg_weight=.05, shift_reg_reference=.005,
    early_stop_patience=40, early_stop_min_delta=.0001, log_every_n_steps=10000)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def profile(base=None, **kwargs):
    d = {**(base or LEGACY), **kwargs}
    d["refinement_options"] = {"summary_only": True, **d.get("refinement_options", {})}
    return d


def configurations():
    summary = profile()
    fast = profile(render_min_size=384, optimize_steps=80, scale_search_steps=7,
        scale_search_min_ratio=.75, scale_search_max_ratio=1.20, scale_only_steps=5,
        lr_scale=.004, lr_yaw=.004, lr_shift=.0006,
        early_stop_patience=15, early_stop_min_delta=.0003)
    shift = profile(fast, max_tangent_shift=.015, shift_reg_reference=.015)
    return {
        "legacy": {**LEGACY, "refinement_options": {}},
        "summary": summary,
        "resolution384": profile(render_min_size=384),
        "fast80": fast,
        "fast60": profile(fast, render_min_size=320, optimize_steps=60,
            lr_scale=.006, lr_yaw=.006, lr_shift=.001, early_stop_patience=12),
        "fast40": profile(fast, render_min_size=256, optimize_steps=40, scale_search_steps=5,
            scale_only_steps=3, lr_scale=.008, lr_yaw=.008, lr_shift=.0015, early_stop_patience=8),
        "shift15": shift,
        "shift30": profile(shift, max_tangent_shift=.03, shift_reg_reference=.03),
        "tilt5": profile(shift, lr_tilt=.002,
            refinement_options={"max_tilt_deg":5., "tilt_reg_weight":.05}),
        "tilt8_lift5": profile(shift, lr_tilt=.002, lr_lift=.0003,
            refinement_options={"max_tilt_deg":8., "max_lift_m":.005,
                "contact_weight":3000., "penetration_tail_weight":200.,
                "tilt_reg_weight":.05, "lift_reg_weight":.05}),
        "contact_lift5": profile(shift, lr_lift=.0003,
            refinement_options={"max_lift_m":.005, "contact_weight":5000.,
                "penetration_tail_weight":200., "lift_reg_weight":.05}),
        "iou30": profile(shift, refinement_options={"mask_weight":60., "iou_weight":30.}),
    }


def prepare(args):
    from language_affordance_grasp.complex_demo_export import quaternion_wxyz_to_matrix
    model_job = ROOT / "runs/qwen_sam_integration_20261117/e2e_api/complex_jobs/7d4b232b-55c8-4bc8-9493-3bf58dce93e3"
    models = {}
    roundtrips = []
    for obj in OBJECTS:
        source = model_job / "output/02_sam3d" / obj
        pose = json.loads((source / "pose_result.json").read_text())
        mesh = trimesh.load(source / "optimized_mesh_camera.ply", process=False)
        camera = np.asarray(mesh.vertices).copy()
        rotation = quaternion_wxyz_to_matrix(pose["rotation_quaternion_wxyz"])
        translation = np.asarray(pose["translation_pytorch3d"])
        scale = pose["uniform_scale"]
        original = ((camera - translation) @ rotation) / scale @ LOCAL.T
        rebuilt = ((original @ LOCAL) * scale) @ rotation.T + translation
        error = float(np.max(np.abs(rebuilt - camera)))
        if error > 1e-6:
            raise ValueError(f"Generator mesh round-trip failed: {obj} {error}")
        mesh.vertices = original
        path = args.output / "models" / f"{obj}_generator_frame.ply"
        path.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(path)
        models[obj] = str(path)
        roundtrips.append({"object":obj,"max_roundtrip_error_m":error,
            "source_mesh":str(source / "optimized_mesh_camera.ply"),
            "source_pose_only_used_to_remove_existing_transform":True})
    cases = []
    for job in sorted((ROOT / "runs/complex_demo_jobs").iterdir()):
        if not (job / "inputs/rgb.png").exists():
            continue
        sid = job.name
        if sid.startswith(("0ce85727", "91440b5c")):
            split, group = "validation", "layout_a"
        elif sid.startswith(("7bbe259d", "862e22ae")):
            split, group = "screen", "layout_b"
        elif sid.startswith("0fd4a576"):
            split, group = "screen", "layout_c"
        else:
            continue
        for obj in OBJECTS:
            if sid.startswith("0fd4a576"):
                mask = model_job / "output/00_segmentation" / obj / "mask.png"
            elif sid.startswith("0ce85727"):
                mask = ROOT / "runs/qwen_sam_integration_20261117/frontend_v2/00_segmentation" / obj / "mask.png"
            else:
                mask = ROOT / "runs/qwen_affordance_eval_20261117/sam_instances_bf16/sam_inputs" / sid / obj / "mask.png"
            if not mask.exists():
                raise FileNotFoundError(mask)
            rgb = job / "inputs/rgb.png"
            cases.append({"id":sid[:8]+"_"+obj,"object":obj,"split":split,"group":group,
                "rgb":str(rgb),"depth":str(job/"inputs/depth.png"),"mask":str(mask),
                "intrinsics":str(job/"inputs/camera.json"),"mesh":models[obj],
                "mesh_frame":"sam3d_generator", "rgb_sha256":hashlib.sha256(rgb.read_bytes()).hexdigest()})
    write(args.output / "manifest.json", {"cases":cases,"mesh_roundtrips":roundtrips,
        "split_policy":"layout_a held out; layout_b/c screen. Related captures stay in the same split.",
        "warning":"No metric pose/scale ground truth; measure image fit, table constraints, and stability only."})
    write(args.output / "profiles.json", configurations())
    print(json.dumps({"cases":len(cases),"screen":sum(c['split']=='screen' for c in cases),
        "validation":sum(c['split']=='validation' for c in cases),"profiles":len(configurations())}),flush=True)


def evaluate(recovery, result, mask, K, device):
    import torch
    vertices = np.asarray(trimesh.load(result.optimized_mesh_camera_ply, process=False).vertices)
    mesh = trimesh.load(result.optimized_mesh_camera_ply, process=False)
    renderer, shape, _ = recovery.make_silhouette_renderer(mask.shape, K, device, min_size=max(mask.shape))
    data = recovery.Meshes(verts=[torch.tensor(vertices,dtype=torch.float32,device=device)],
        faces=[torch.tensor(np.asarray(mesh.faces),dtype=torch.int64,device=device)])
    with torch.inference_mode():
        alpha = renderer(data)[0,:,:,3].cpu().numpy()
    pred = alpha > .5
    truth = mask.astype(bool)
    intersection = int((pred & truth).sum())
    union = max(int((pred | truth).sum()),1)
    kernel = np.ones((3,3),np.uint8)
    bp = pred ^ cv2.erode(pred.astype(np.uint8),kernel).astype(bool)
    bt = truth ^ cv2.erode(truth.astype(np.uint8),kernel).astype(bool)
    dtp = cv2.distanceTransform((~bp).astype(np.uint8),cv2.DIST_L2,5)
    dtt = cv2.distanceTransform((~bt).astype(np.uint8),cv2.DIST_L2,5)
    precision=float((dtt[bp]<=2).mean()) if bp.any() else 0.
    recall=float((dtp[bt]<=2).mean()) if bt.any() else 0.
    distance=float((dtt[bp].mean()+dtp[bt].mean())/2) if bp.any() and bt.any() else 1000.
    signed=vertices @ np.asarray(result.plane_normal_pytorch3d)+result.plane_offset_pytorch3d
    return {"fullres_iou":intersection/union,"boundary_f1_2px":2*precision*recall/max(precision+recall,1e-12),
        "boundary_distance_px":distance,"min_plane_mm":float(signed.min()*1000),
        "p01_plane_mm":float(np.quantile(signed,.01)*1000),
        "below_plane_3mm_fraction":float((signed<-.003).mean()),
        "tilt_deg":float(np.degrees(np.arccos(np.clip(result.axis_alignment_cosine,-1,1)))),
        "height_along_normal_m":float(np.ptp(signed)),
        "scale":result.uniform_scale,"center_camera_m":vertices.mean(0).tolist()}


def run(args):
    import torch
    import open3d as o3d
    from loguru import logger
    sys.path.insert(0,str(SAM_REPO))
    from sam3d_objects.pipeline import glass_pose_recovery as recovery
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refinement benchmark will not silently use CPU")
    if torch.cuda.mem_get_info()[0] < 2 * 1024**3:
        raise RuntimeError("Need at least 2 GiB free for GPU refinement benchmarking; no CPU timing substitution")
    torch.set_num_threads(8)
    logger.remove()
    torch.cuda.set_per_process_memory_fraction(.85)
    manifest=json.loads((args.manifest or args.output/'manifest.json').read_text(encoding='utf-8'))
    profiles=json.loads((args.output/'profiles.json').read_text(encoding='utf-8'))
    names=args.profiles.split(',') if args.profiles else list(profiles)
    cases=[c for c in manifest['cases'] if args.split=='all' or c['split']==args.split]
    if args.case_ids:
        cases=[c for c in cases if c['id'] in args.case_ids.split(',')]
    metadata={"torch":torch.__version__,"gpu":torch.cuda.get_device_name(),
        "physical_gpu":os.environ.get('CUDA_VISIBLE_DEVICES'),"sam_repo":str(SAM_REPO),
        "helper_sha256":hashlib.sha256(Path(recovery.__file__).read_bytes()).hexdigest(),
        "evaluation_resolution":"original mask dimensions for every profile","seed":42}
    write(args.output/'runtime_environment.json',metadata)
    # Warm up CUDA rasterization once; neither initialization nor its output enters timings.
    if cases:
        c=cases[0];mesh=trimesh.load(c['mesh'],process=False)
        torch.manual_seed(42);np.random.seed(42);o3d.utility.random.seed(42)
        warm={**LEGACY,"optimize_steps":2,"scale_search_steps":0,"refinement_options":{"summary_only":True,"allow_cpu_fallback":False}}
        recovery.recover_glass_pose_depth_anchor(recovery.load_rgb_image(c['rgb']),
            recovery.load_depth_image(c['depth'],.001),recovery.load_binary_mask(c['mask']),
            recovery.load_intrinsics(c['intrinsics']),{'glb':mesh},str(args.output/'warmup'),device='cuda',**warm)
    jobs=[(c,n,r) for c in cases for n in names for r in range(args.repeats)]
    random.Random(42).shuffle(jobs)
    for case,name,repeat in jobs:
        out=args.output/'fits'/case['split']/case['id']/name/f'repeat_{repeat}'
        record_path=out/'evaluation.json'
        if record_path.exists() and not args.overwrite:
            continue
        rgb=recovery.load_rgb_image(case['rgb']);depth=recovery.load_depth_image(case['depth'],case.get('depth_scale',.001))
        mask=recovery.load_binary_mask(case['mask']);K=recovery.load_intrinsics(case['intrinsics'])
        mesh=trimesh.load(case['mesh'],process=False)
        if case.get('mesh_frame')!='sam3d_generator':
            raise ValueError('Manifest meshes must explicitly use sam3d_generator coordinates')
        torch.manual_seed(42);np.random.seed(42);o3d.utility.random.seed(42)
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
        started=time.perf_counter()
        record={'case':case['id'],'object':case['object'],'group':case['group'],'split':case['split'],
            'profile':name,'repeat':repeat,'parameters':profiles[name], 'success':False}
        try:
            parameters={**profiles[name], 'refinement_options':{**profiles[name].get('refinement_options',{}),'allow_cpu_fallback':False}}
            result=recovery.recover_glass_pose_depth_anchor(rgb,depth,mask,K,{'glb':mesh},str(out),
                table_mask=recovery.load_binary_mask(case['table_mask']) if case.get('table_mask') else None,
                device='cuda',**parameters)
            torch.cuda.synchronize()
            record['seconds']=time.perf_counter()-started
            record['peak_allocated_gib']=torch.cuda.max_memory_allocated()/1024**3
            payload=json.loads((out/'pose_result.json').read_text())
            record.update(steps_run=payload.get('optimization_steps_run'),best_step=payload['optimization_best_step'],
                objective_loss=payload['optimization_best_loss'])
            record.update(evaluate(recovery,result,mask,K,torch.device('cuda')))
            record['success']=True
            if payload.get('orientation_validation') is not None:
                record['orientation_validation']=payload['orientation_validation']
                if payload['orientation_validation'].get('valid') is False:
                    record['success']=False
                    record['error']='Selected mesh is inverted by directed support audit'
        except Exception as exc:
            record.update(seconds=time.perf_counter()-started,error=f'{type(exc).__name__}: {exc}')
        write(record_path,record)
        print(json.dumps({k:record.get(k) for k in ('case','profile','repeat','seconds','fullres_iou','boundary_f1_2px','p01_plane_mm','tilt_deg','success','error')}),flush=True)
        if not record['success'] and args.fail_fast:
            raise RuntimeError(record['error'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run'])
    parser.add_argument('--output',type=Path,default=RUN)
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--split',choices=['screen','validation','all'],default='screen')
    parser.add_argument('--profiles')
    parser.add_argument('--case-ids')
    parser.add_argument('--repeats',type=int,default=1)
    parser.add_argument('--overwrite',action='store_true')
    parser.add_argument('--fail-fast',action='store_true')
    args=parser.parse_args();args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=True)
    {'prepare':prepare,'run':run}[args.action](args)


if __name__=='__main__':
    main()
