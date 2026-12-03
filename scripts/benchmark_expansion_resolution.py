"""Validation-only resolution probe; never changes training, test or serving artifacts."""
import json
import platform
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.train_expansion_v4 import atomic_json, sha256_file, windows_keepawake
from scripts.full_workflow import acquire_gpu_workflow


def main():
    name='expansion_v4_20261021_retry1'
    folder=ROOT/'runs/expansion_v4_resolution_20261022'
    if folder.exists():raise FileExistsError('Refusing to overwrite resolution benchmark')
    report=json.loads((ROOT/'runs'/f'{name}_evaluation/report.json').read_text(encoding='utf-8'))
    baselines=[r for r in report['runs'] if r['role']=='expanded' and r['split']=='val']
    if len(baselines)!=2:raise ValueError('Missing paired 640 validation baselines')
    lease=acquire_gpu_workflow()
    try:
        folder.mkdir(parents=True)
        import torch
        torch.set_num_threads(4);torch.backends.cudnn.enabled=False
        from ultralytics import YOLO
        rows=[]
        with windows_keepawake():
            for key,label in [('yolov8n','YOLOv8'),('yolo11n','YOLO11')]:
                before=next(r for r in baselines if r['model']==label)
                weights=ROOT/'runs'/f'{key}_{name}/weights/best.pt'
                if sha256_file(weights)!=before['checkpointSha256']:raise ValueError('Weights changed since evaluation')
                atomic_json(folder/'status.json',{'state':'running','model':label,'split':'val','imgsz':960})
                metrics=YOLO(str(weights)).val(data=str(ROOT/'datasets/shwd_construction_v4/data.yaml'),
                    split='val',imgsz=960,batch=1,workers=0,device='0',half=False,conf=.001,iou=.7,
                    max_det=300,rect=False,plots=False,save_json=True,project=str(folder),name=key,exist_ok=False)
                after={'precision':float(metrics.box.mp),'recall':float(metrics.box.mr),
                       'map50':float(metrics.box.map50),'map5095':float(metrics.box.map)}
                row={'model':label,'split':'val','datasetManifestSha':report['datasetManifestSha'],
                     'checkpointSha256':before['checkpointSha256'],'beforeImgsize':640,'afterImgsize':960,
                     'before':before['aggregate'],'after':after,
                     'changes':{k:100*(v-before['aggregate'][k]) for k,v in after.items()},
                     'speed960':metrics.speed,'hardware':torch.cuda.get_device_name(0),
                     'python':platform.python_version()}
                rows.append(row)
                atomic_json(folder/'report.json',{'runs':rows,'scope':'validation-only resolution probe',
                    'limitations':['Evaluator P/R are not fixed-confidence safety measures.',
                    'No new test result, no checkpoint update, no camera configuration change.',
                    'No measurement of physical camera FPS or head-covering false positives.']})
                if sha256_file(weights)!=before['checkpointSha256']:raise ValueError('Weights changed during probe')
        atomic_json(folder/'status.json',{'state':'completed','split':'val','imgsz':960})
        lines=['# Validation-only: 640 vs 960','',
               'Same checkpoints and frozen v4 validation images. This is not a new Test result.','',
               '| Model | Metric | 640 | 960 | Change (percentage points) |','|---|---|---:|---:|---:|']
        for row in rows:
            for metric,after in row['after'].items():
                lines.append(f"| {row['model']} | {metric} | {100*row['before'][metric]:.2f}% | {100*after:.2f}% | {row['changes'][metric]:+.2f} |")
        lines+=['','Larger images can increase processing cost. No automatic camera activation; no claim that head-covering errors are fixed.']
        published=ROOT/'docs/reports'
        (published/'expansion-v4-resolution-val-20261022.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        atomic_json(published/'expansion-v4-resolution-val-20261022.json',json.loads((folder/'report.json').read_text(encoding='utf-8')))
    except BaseException as exc:
        if folder.exists():atomic_json(folder/'status.json',{'state':'failed','error':str(exc)})
        raise
    finally:lease.close()


if __name__=='__main__':main()
