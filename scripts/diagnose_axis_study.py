"""Mesh-internal geometry checks, axis corrections, and mesh/cloud consistency."""
import json
from pathlib import Path
import sys

import numpy as np
import trimesh

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT.parent/'sam-3d-objects'))
from language_affordance_grasp.complex_demo_export import quaternion_wxyz_to_matrix
from sam3d_objects.pipeline.geometry_axes import estimate_geometry_axis,sample_geometry,METHODS

RUN=ROOT/'runs/axis_method_study_20261118'
LOCAL=np.asarray([[1,0,0],[0,0,1],[0,-1,0]],float)


def angle(a,b):
    a=np.asarray(a);a=a/np.linalg.norm(a);b=np.asarray(b);b=b/np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(abs(a@b),0,1))))


def main():
    manifest=json.loads((RUN/'manifest.json').read_text())
    cases={c['id']:c for c in manifest['cases']}
    references={};cloud_rows=[];all_method_rows=[]
    for case in manifest['cases']:
        path=case['mesh']
        if path in references:continue
        m=trimesh.load(path,process=False);v=np.asarray(m.vertices)@LOCAL
        center=estimate_geometry_axis(v,m.faces,'slice_centerline')
        plane=estimate_geometry_axis(v,m.faces,'support_plane')
        references[path]={'centerline':center,'support':plane,
            'support_has_planar_candidate':not bool(plane['diagnostics'].get('fallback'))}
        points=sample_geometry(v,m.faces,count=60000)
        rng=np.random.default_rng(123)
        noisy=points+rng.normal(size=points.shape)*np.linalg.norm(np.ptp(v,axis=0))*.002
        clean_axis=estimate_geometry_axis(points,method='slice_centerline')
        noisy_axis=estimate_geometry_axis(noisy,method='slice_centerline')
        for method in METHODS:
            ma=estimate_geometry_axis(v,m.faces,method)
            ca=estimate_geometry_axis(points,method=method)
            all_method_rows.append({'mesh':path,'method':method,
                'mesh_vs_cloud_angle_deg':angle(ma['direction'],ca['direction']),
                'mesh_effective_method':ma['effective_method'],'cloud_effective_method':ca['effective_method']})
        cloud_rows.append({'mesh':path,'mesh_vs_cloud_angle_deg':angle(center['direction'],clean_axis['direction']),
            'mesh_vs_noisy_cloud_angle_deg':angle(center['direction'],noisy_axis['direction']),
            'noise_sigma_relative_to_diagonal':.002})
    for record_path in RUN.glob('fits/*/*/*/repeat_*/evaluation.json'):
        r=json.loads(record_path.read_text());c=cases[r['case']]
        pose=json.loads((record_path.parent/'pose_result.json').read_text())
        R=quaternion_wxyz_to_matrix(pose['rotation_quaternion_wxyz']);n=np.asarray(pose['plane_normal_pytorch3d'])
        ref=references[c['mesh']]
        r['reference_centerline_tilt_deg']=angle(np.asarray(ref['centerline']['direction'])@R.T,n)
        r['reference_support_plane_tilt_deg']=angle(np.asarray(ref['support']['direction'])@R.T,n) if ref['support_has_planar_candidate'] else None
        r['axis_effective_method']=pose.get('axis_estimation',{}).get('effective_method')
        record_path.write_text(json.dumps(r,indent=2)+'\n')
    stats={}
    for split in ('screen','validation'):
        rows=[json.loads(p.read_text()) for p in (RUN/'fits'/split).glob('*/*/repeat_*/evaluation.json')]
        stats[split]={}
        for name in sorted({r['profile'] for r in rows}):
            a=[r for r in rows if r['profile']==name]
            support=[r['reference_support_plane_tilt_deg'] for r in a if r['reference_support_plane_tilt_deg'] is not None]
            stats[split][name]={'centerline_tilt_mean_deg':float(np.mean([r['reference_centerline_tilt_deg'] for r in a])),
                'support_plane_tilt_mean_deg':float(np.mean(support)) if support else None,
                'support_plane_observations':len(support)}
    output={'reference_scope':'Axes are estimated from mesh geometry, not independently measured ground truth.',
        'statistics':stats,'cloud_consistency':cloud_rows,'all_methods_point_cloud_comparison':all_method_rows}
    (RUN/'geometry_diagnostics.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))


if __name__=='__main__':main()
