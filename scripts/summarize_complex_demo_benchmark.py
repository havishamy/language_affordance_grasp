#!/usr/bin/env python3
"""Summarize measured replay timings and compare outputs against frozen baselines."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import statistics

import numpy as np
from PIL import Image

OBJECTS = ('wide_mouth_bottle', 'beaker', 'dropper')
REGIONS = (('wide_mouth_bottle','stopper'), ('wide_mouth_bottle','body_grasp'),
           ('beaker','mouth'), ('dropper','bulb'))


def read(path):
    return json.loads(path.read_text())


def stage_seconds(output):
    stages = defaultdict(float)
    active = None
    for line in (output / 'stage_timings.jsonl').read_text().splitlines():
        item = json.loads(line)
        if item['event'] == 'stage_start':
            active = item
        elif active is not None:
            assert (active['stage'],active['object'],active['region']) == (item['stage'],item['object'],item['region'])
            stages[item['stage']] += item['unix_time'] - active['unix_time']
            active = None
    return dict(stages)


def compare(reference, candidate):
    masks, heatmaps, poses, regions = {}, {}, {}, {}
    for obj in OBJECTS:
        path = Path('00_segmentation') / obj / 'mask.png'
        a, b = np.array(Image.open(reference / path)), np.array(Image.open(candidate / path))
        masks[obj] = dict(exactly_equal=bool(np.array_equal(a,b)),
            different_pixels=int(np.count_nonzero(a != b)))
        pa = read(reference / '02_sam3d' / obj / 'pose_result.json')
        pb = read(candidate / '02_sam3d' / obj / 'pose_result.json')
        def optimizer_settings(root):
            records=[json.loads(s) for s in (root/'02_sam3d'/obj/'optimization_trace.jsonl').read_text().splitlines()]
            config=next(r for r in records if r['event']=='optimization_start')
            # These are geometry-derived outputs, not tunable settings.
            return {k:v for k,v in config.items() if k not in {'initial_scale','geometric_initial_scale'}}
        assert optimizer_settings(reference)==optimizer_settings(candidate), 'Optimization settings changed'
        poses[obj] = dict(reference_iou=pa['silhouette_iou'], optimized_iou=pb['silhouette_iou'],
            iou_delta=pb['silhouette_iou']-pa['silhouette_iou'],
            scale_relative_percent=100*(pb['uniform_scale']/pa['uniform_scale']-1),
            translation_delta_mm=float(np.linalg.norm(np.array(pb['translation_camera'])-pa['translation_camera'])*1000))
    a, b = read(reference / 'result.json'), read(candidate / 'result.json')
    for obj, region in REGIONS:
        relative = Path('01_affordance') / obj / region / 'model_output/affordance_heatmap.npy'
        if (reference / relative).is_file() and (candidate / relative).is_file():
            x,y = np.load(reference / relative),np.load(candidate / relative)
            heatmaps[f'{obj}/{region}'] = dict(exactly_equal=bool(np.array_equal(x,y)),
                max_absolute_difference=float(np.max(np.abs(x-y))))
        x = np.asarray(a['objects'][obj]['affordance_regions'][region]['points_world'])
        y = np.asarray(b['objects'][obj]['affordance_regions'][region]['points_world'])
        regions[f'{obj}/{region}'] = dict(reference_points=len(x),optimized_points=len(y),
            mean_center_delta_mm=float(np.linalg.norm(x.mean(axis=0)-y.mean(axis=0))*1000))
    return dict(masks=masks,heatmaps=heatmaps,poses=poses,regions=regions,
        segmentation_and_affordance_exact=all(v['exactly_equal'] for v in [*masks.values(),*heatmaps.values()]))


def verify_meshes(output):
    import trimesh
    result = read(output / 'result.json')
    details = {}
    for obj, item in result['objects'].items():
        transform = np.asarray(item['T_world_object'])
        assert transform.shape == (4,4) and np.isfinite(transform).all()
        rotation = transform[:3,:3]
        assert np.allclose(rotation.T@rotation,np.eye(3),atol=1e-5)
        assert np.isclose(np.linalg.det(rotation),1,atol=1e-5)
        assert np.isfinite(item['scale']).all() and np.all(np.asarray(item['scale'])>0)
        mesh = trimesh.load(str(output / item['model_mesh_world_artifact']),process=False)
        assert len(mesh.vertices)>0 and len(mesh.faces)>0 and np.isfinite(mesh.vertices).all()
        for region in item['affordance_regions'].values():
            points = np.asarray(region['points_world'])
            assert points.ndim == 2 and points.shape[1] == 3 and len(points)>0 and np.isfinite(points).all()
        details[obj] = dict(vertices=len(mesh.vertices),faces=len(mesh.faces),
            region_point_counts={k:len(v['points_world']) for k,v in item['affordance_regions'].items()})
    return details


def plot_pairs(root, by_name, comparisons):
    if not comparisons:
        return False
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    names=[mode+'_'+suffix for suffix in comparisons for mode in ('baseline','optimized')]
    rows=[by_name[name] for name in names]
    fig,ax=plt.subplots(figsize=(11,4.8),layout='constrained')
    left=np.zeros(len(rows))
    for key,label,color in [('yolo_seconds','YOLO','#3b82f6'),
                            ('affordance_seconds','Affordance','#10b981'),
                            ('sam3d_startup_load_seconds','SAM3D startup / loading','#f59e0b'),
                            ('sam3d_remaining','SAM3D inference / fitting / export','#8b5cf6'),
                            ('other','Checks / projection / other','#64748b')]:
        values=[]
        for r in rows:
            if key=='sam3d_remaining':value=r['sam3d_seconds']-r['sam3d_startup_load_seconds']
            elif key=='other':value=r['pipeline_seconds']-sum(r[k] for k in ['yolo_seconds','affordance_seconds','sam3d_seconds'])
            else:value=r[key]
            values.append(value)
        ax.barh(range(len(rows)),values,left=left,label=label,color=color)
        left+=values
    for i,r in enumerate(rows):ax.text(left[i]+2,i,f"{r['pipeline_seconds']:.1f}s",va='center',fontsize=9)
    ax.set_yticks(range(len(rows)),names)
    ax.invert_yaxis();ax.set_xlim(0,max(left)*1.16)
    ax.set_xlabel('Measured wall time (seconds); same saved inputs on GPU 4')
    ax.set_title('Complex demo: baseline versus optimized pipeline')
    ax.legend(loc='upper center',bbox_to_anchor=(0.5,-0.18),ncol=2,frameon=False,fontsize=8)
    fig.savefig(root/'timing_comparison.png',dpi=170);plt.close(fig)
    return True


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    args=p.parse_args()
    root=args.root.resolve()
    records=[]
    paths={}
    for path in sorted(root.glob('*/benchmark.json')):
        record=read(path)
        if 'exit_code' not in record:
            continue
        job_dir=Path(record.get('api_job_dir',path.parent))
        output=job_dir/'output'
        name=path.parent.name
        paths[name]=output
        stages=stage_seconds(output)
        record.update(name=name,stages=stages,output_dir=str(output),
            yolo_seconds=sum(v for k,v in stages.items() if k.startswith('object_segmentation')),
            affordance_seconds=sum(v for k,v in stages.items() if (k.startswith('affordance_') and k!='affordance_projection') or k=='manual_affordance'),
            sam3d_seconds=sum(v for k,v in stages.items() if k in {'object_reconstruction','sam3d_batch'}))
        if not record.get('contract_valid'):
            # The rejected outer stage has no stage_end. Do not report its
            # missing duration, or the unexecuted SAM3D stage, as zero seconds.
            record['affordance_seconds']=None
            record['sam3d_seconds']=None
        if record.get('contract_valid'):
            record['mesh_validation']=verify_meshes(output)
        if (output/'model_timings.jsonl').is_file():
            record['model_timings']=[json.loads(line) for line in (output/'model_timings.jsonl').read_text().splitlines()]
        if record.get('contract_valid'):
            # Identical boundaries for both implementations: shell launches the
            # reconstruction process -> SAM3D logs that all weights are ready.
            starts=[json.loads(line)['unix_time'] for line in (output/'stage_timings.jsonl').read_text().splitlines()
                    if json.loads(line)['event']=='stage_start' and json.loads(line)['stage'] in {'object_reconstruction','sam3d_batch'}]
            ready=[]
            for line in (job_dir/'worker.log').read_text().splitlines():
                if 'Loading model weights completed!' in line:
                    stamp=re.match(r'^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+)',line)
                    if stamp:
                        ready.append(datetime.strptime(stamp[1],'%Y-%m-%d %H:%M:%S.%f').replace(tzinfo=timezone(timedelta(hours=8))).timestamp())
            assert len(starts)==len(ready)
            record['sam3d_model_load_count']=len(ready)
            record['sam3d_startup_load_seconds']=sum(b-a for a,b in zip(starts,ready))
            if name.startswith('optimized_'):
                assert len(ready)==1, 'SAM3D must load only once'
        if name.startswith('optimized_'):
            yolo=read(output/'yolo_timings.json')
            assert yolo['model_load_count']==1 and yolo['forward_count']==1 and yolo['objects']==3
            assert not yolo['debug_feature_maps']
            record['yolo_timings']=yolo
            if not record.get('metadata',{}).get('manual_affordance_points') and 'model_timings' in record:
                # The ASGI record has no metadata, but still runs model affordances.
                aff_loads=[x for x in record['model_timings'] if x['stage']=='affordance_model_load']
                if not name.endswith('_manual'):
                    assert len(aff_loads)==1
        records.append(record)
    comparisons={}
    for suffix in ['0fd4a576','862e22ae']:
        a,b=f'baseline_{suffix}',f'optimized_{suffix}'
        if a in paths and b in paths:
            comparisons[suffix]=compare(paths[a],paths[b])
            assert comparisons[suffix]['segmentation_and_affordance_exact'], comparisons[suffix]
    (root/'comparison_results.json').write_text(json.dumps(dict(runs=records,paired_comparisons=comparisons),indent=2,ensure_ascii=False))
    columns=['name','source_job','gpu','exit_code','contract_valid','yolo_seconds','affordance_seconds',
             'sam3d_seconds','pipeline_seconds','bundle_seconds','total_seconds',
             'sam3d_model_load_count','sam3d_startup_load_seconds']
    with (root/'timing_comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(records)
    by_name={r['name']:r for r in records}
    chart=plot_pairs(root,by_name,comparisons)
    lines=['# 三段推理优化实测与链路回归','',
        '优化范围：YOLO一次加载/一次前向导出三类mask，关闭中间特征图写盘；affordance一次加载视觉网络与文本编码器，顺序处理四个部位；SAM3D一次加载，按原种子顺序处理三物体。',
        '权重、输入分辨率、阈值、质量校验、优化步数/损失、投影和结果契约保持原有设置。旧源码快照见source_before，模型之间仍用独立进程隔离显存。',
        '', '## 实测耗时（秒）','',
        '|实验|YOLO|Affordance整段|SAM3D含位姿求解|计算链路|打包/状态|合计|结果|',
        '|---|---:|---:|---:|---:|---:|---:|---|']
    for r in records:
        label='完成，契约/几何检查通过' if r.get('contract_valid') else '原失败样本正确拦截' if r.get('expected_failure_verified') else '失败'
        f=lambda k:f"{r[k]:.2f}" if r.get(k) is not None else '—'
        lines.append('|'+r['name']+'|'+'|'.join(f(k) for k in columns[5:11])+'|'+label+'|')
    lines += ['', '阶段按本次stage_timings.jsonl起止实测，区别于此前历史文件mtime估算。Affordance列不含mask校验；SAM3D列包含加载、三个物体推理、几何/位姿尺度求解及导出，不能称作纯加载时间。合计包含结果校验、打包，ASGI案例还包含本机接口调用与轮询；不代表真实网络传输耗时。',
              'GPU 4为共享设备，其他进程与缓存/频率变化可能影响时间；本次结果不是独占GPU硬件基准。']
    for suffix,data in comparisons.items():
        a,b=by_name['baseline_'+suffix],by_name['optimized_'+suffix]
        lines += ['',f'## 同输入对照 {suffix}','',
            f"计算链路 {a['pipeline_seconds']:.2f} → {b['pipeline_seconds']:.2f} 秒，减少 {(1-b['pipeline_seconds']/a['pipeline_seconds'])*100:.1f}%，加速 {a['pipeline_seconds']/b['pipeline_seconds']:.2f} 倍。",
            '三个分割mask和四张原始affordance热图逐元素完全一致；三个物体模型、四个world区域均非空且为有限值，变换矩阵通过正交性检查。',
            f"SAM3D加载次数 {a['sam3d_model_load_count']} → {b['sam3d_model_load_count']}；从启动各重建进程到模型就绪的累计时间 {a['sam3d_startup_load_seconds']:.2f} → {b['sam3d_startup_load_seconds']:.2f} 秒（包含解释器/import/初始化及加载，口径相同）。",
            '', '|物体|原版IoU|优化版IoU|尺度变化%|相机平移差mm|','|---|---:|---:|---:|---:|']
        for obj,v in data['poses'].items():
            lines.append(f"|{obj}|{v['reference_iou']:.6f}|{v['optimized_iou']:.6f}|{v['scale_relative_percent']:.4f}|{v['translation_delta_mm']:.4f}|")
        lines += ['', '三维数值不要求逐位一致：原流程的Open3D RANSAC和NumPy采样没有固定种子，GPU生成/网格计算也可能非确定。上表是本次输出差异，不是物理精度或相对真值误差；未采用修改阈值、跳过校验或减少迭代来使任务通过。四个区域的点数和均值中心差异见comparison_results.json。']
    paired=list(comparisons)
    if paired:
        a=statistics.mean(by_name['baseline_'+s]['pipeline_seconds'] for s in paired)
        b=statistics.mean(by_name['optimized_'+s]['pipeline_seconds'] for s in paired)
        lines += ['',f'同输入配对样本n={len(paired)}，平均计算耗时 {a:.2f} → {b:.2f} 秒，减少 {(1-b/a)*100:.1f}%。']
    if chart:
        lines += ['','![同输入优化前后耗时](timing_comparison.png)']
    lines += ['', '## 链路与失败保护','',
        'CLI重放从RGB/depth/camera/T_world_ee开始，完成分割→mask校验→affordance→部位/分离校验→SAM3D→位姿尺度优化→四区域投影→world导出→API结果契约校验→results包。',
        '标记isolated_asgi_api的案例通过隔离的FastAPI TestClient实际上传四个输入文件，启动真实队列/worker和GPU子进程，再轮询状态、读取结果接口和下载ZIP，检查ZIP CRC。测试目录隔离于历史任务和运行中的服务，不启动机器人动作。',
        '保存手工点的案例只在二维affordance使用历史手工点，仍重新分割、重建、优化和投影；三个自动成功样本不会使用手工覆盖。原失败样本应在原affordance校验处拒绝，不能进入SAM3D。',
        '', '## 使用','',
        '原API入口仍调用scripts/run_complex_demo_three_object.sh；优化默认启用。LAG_OPTIMIZED_INFERENCE=0可切回逐物体执行路径（YOLO调试写图仍默认关闭）。不需要重载API模型，模型由阶段子进程加载；本次未重启运行中的API服务。',
        '新增stage_timings.jsonl、model_timings.jsonl、yolo_timings.json。批量阶段保留具体object/region失败信息，shell错误处理不会覆盖这些错误。',
        '', '原历史产物没有覆盖。benchmark_complex_demo.py用于重放，summarize_complex_demo_benchmark.py用于生成本报告和CSV；optimized_source_sha256.json记录优化源码/标定哈希。', '']
    optimized_success=[r for r in records if r['name'].startswith('optimized_') and r.get('contract_valid')]
    rejected=[r for r in records if r.get('expected_failure_verified')]
    lines[2:2]=[f"本次完成 {len(optimized_success)} 个已有成功任务的优化版完整回归，以及 {len(rejected)} 个原失败样本的拒绝检查；另有 {len(comparisons)} 组同输入原版/优化版配对实测。",'']
    api_cases=[r['name'] for r in records if r.get('mode')=='isolated_asgi_api' and r.get('contract_valid')]
    lines += ['API完整接口验证案例：'+', '.join(api_cases)+'。','']
    (root/'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(dict(completed_runs=len(records),paired_cases=len(comparisons),report=str(root/'REPORT.md')),indent=2))


if __name__=='__main__':
    main()
