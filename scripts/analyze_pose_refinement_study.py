"""Paired refinement comparisons, Pareto plots, CSV, and a frozen profile proposal."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'runs/pose_optimizer_study_20261118'


def write(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def analyze(args):
    rows=[json.loads(p.read_text()) for p in sorted((args.output/'fits'/args.split).glob('*/*/repeat_*/evaluation.json'))]
    successful=[r for r in rows if r['success']]
    by_profile={}
    for r in successful:
        by_profile.setdefault(r['profile'],{}).setdefault(r['case'],[]).append(r)
    baseline=by_profile.get('legacy',{})
    if not baseline:
        raise ValueError('Need legacy results for paired comparisons')
    def average(records,key):
        return float(np.mean([r[key] for r in records]))
    def median_case(records,key):
        return float(np.median([r[key] for r in records]))
    aggregates=[]
    manifest=json.loads((args.output/'manifest.json').read_text())
    expected=sum(c['split']==args.split for c in manifest['cases'])
    for name,cases in sorted(by_profile.items()):
        paired=sorted(set(cases)&set(baseline))
        if not paired:continue
        time_ratios=[median_case(baseline[c],'seconds')/median_case(cases[c],'seconds') for c in paired]
        diou=[average(cases[c],'fullres_iou')-average(baseline[c],'fullres_iou') for c in paired]
        df1=[average(cases[c],'boundary_f1_2px')-average(baseline[c],'boundary_f1_2px') for c in paired]
        p01_worse=[abs(average(cases[c],'p01_plane_mm'))-abs(average(baseline[c],'p01_plane_mm')) for c in paired]
        penetration_worse=[average(baseline[c],'min_plane_mm')-average(cases[c],'min_plane_mm') for c in paired]
        all_records=[r for group in cases.values() for r in group]
        aggregate={'profile':name,'cases':len(cases),'runs':len(all_records),
            'mean_seconds':average(all_records,'seconds'),'median_seconds':median_case(all_records,'seconds'),
            'p90_seconds':float(np.quantile([r['seconds'] for r in all_records],.9)),
            'std_seconds':float(np.std([r['seconds'] for r in all_records])),
            'median_paired_speedup':float(np.median(time_ratios)),
            'mean_iou':average(all_records,'fullres_iou'),'mean_boundary_f1':average(all_records,'boundary_f1_2px'),
            'mean_iou_delta':float(np.mean(diou)),'worst_iou_delta':float(min(diou)),
            'mean_boundary_f1_delta':float(np.mean(df1)),
            'iou_wins':sum(d>0 for d in diou),'iou_losses_gt_002':sum(d<-.02 for d in diou),
            'mean_abs_p01_plane_mm':float(np.mean([abs(r['p01_plane_mm']) for r in all_records])),
            'worst_contact_abs_regression_mm':max(p01_worse),
            'worst_min_plane_regression_mm':max(penetration_worse),
            'max_tilt_deg':max(r['tilt_deg'] for r in all_records)}
        aggregate['quality_gate_passed']=bool(len(paired)==expected and
            aggregate['mean_iou_delta']>=-.005 and aggregate['worst_iou_delta']>=-.03 and
            aggregate['mean_boundary_f1_delta']>=-.01 and
            aggregate['worst_contact_abs_regression_mm']<=2. and
            aggregate['worst_min_plane_regression_mm']<=2.)
        aggregate['objects']={obj:{'mean_iou':average([r for r in all_records if r['object']==obj],'fullres_iou'),
            'mean_seconds':average([r for r in all_records if r['object']==obj],'seconds')}
            for obj in ('wide_mouth_bottle','beaker','dropper') if any(r['object']==obj for r in all_records)}
        aggregates.append(aggregate)
    stats={'split':args.split,'expected_cases':expected,'saved_runs':len(rows),
        'failed_runs':[r for r in rows if not r['success']],
        'gate_definition':{'mean_iou_delta_min':-.005,'worst_case_iou_delta_min':-.03,
            'mean_boundary_f1_delta_min':-.01,'max_contact_abs_regression_mm':2.,'max_min_plane_regression_mm':2.},
        'ground_truth_pose_available':False,'profiles':aggregates}
    write(args.output/f'{args.split}_statistics.json',stats)
    fieldnames=['profile','case','object','repeat','seconds','fullres_iou','boundary_f1_2px','boundary_distance_px',
        'min_plane_mm','p01_plane_mm','tilt_deg','scale','steps_run','best_step','success']
    with (args.output/f'{args.split}_runs.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fieldnames,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    for a in aggregates:
        ax.scatter(a['mean_seconds'],a['mean_iou'],c='tab:green' if a['quality_gate_passed'] else 'tab:orange')
        ax.annotate(a['profile'],(a['mean_seconds'],a['mean_iou']),xytext=(5,5),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Mean refinement wall time (s; model generation excluded)',ylabel='Original-resolution mask IoU',
        title=f'Pose refinement / {args.split}: speed and constrained image fit')
    ax.grid(alpha=.25)
    fig.savefig(args.output/f'{args.split}_speed_quality.png',dpi=180);plt.close(fig)
    for a in sorted(aggregates,key=lambda a:a['mean_seconds']):
        print(json.dumps({k:a[k] for k in ('profile','cases','mean_seconds','median_paired_speedup','mean_iou',
            'mean_iou_delta','worst_iou_delta','mean_boundary_f1_delta','worst_contact_abs_regression_mm',
            'worst_min_plane_regression_mm','quality_gate_passed')},ensure_ascii=False))
    if args.propose:
        if args.split!='screen':raise ValueError('Selection must use only screen data')
        eligible=[a for a in aggregates if a['quality_gate_passed'] and a['profile']!='legacy']
        if not eligible:raise ValueError('No candidate passed image-fit/physical regression gates')
        # Retain candidates within one percentage point of the best mean IoU;
        # choose the fastest inside that band rather than trading arbitrary scores.
        best_iou=max(a['mean_iou'] for a in eligible)
        near_best=[a for a in eligible if a['mean_iou']>=best_iou-.01]
        fastest=min(near_best,key=lambda a:a['mean_seconds'])
        similar_cost=[a for a in near_best if a['mean_seconds']<=fastest['mean_seconds']*1.15]
        winner=min(similar_cost,key=lambda a:a['mean_abs_p01_plane_mm'])
        profiles=json.loads((args.output/'profiles.json').read_text())
        proposal={'name':winner['profile'],'parameters':profiles[winner['profile']],
            'fast_alternative':fastest['profile'],
            'selection_rule':'Within 0.01 IoU of best eligible screen mean, within 15% of fastest in that band, minimize table-contact residual.',
            'selection_split':'screen','selection_cases':expected,'screen_statistics':winner,
            'validation_required':True,'quality_definition':'mask fit and table consistency; no metric pose ground truth'}
        write(args.output/'frozen_proposal.json',proposal)
        print('FROZEN_PROPOSAL',winner['profile'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=DEFAULT)
    p.add_argument('--split',choices=['screen','validation'],default='screen')
    p.add_argument('--propose',action='store_true')
    args=p.parse_args();analyze(args)
