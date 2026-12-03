"""Compare frozen baseline and expansion checkpoints on identical v4 cohorts."""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.quality_metrics import assess_run
from scripts.train_expansion_v4 import atomic_json, sha256_file, validate_dataset

STRETCH_TARGETS = {'precision':.97,'recall':.97,'f1_macro':.97,'map50':.98,'map5095':.70,
                   'operating_person_recall':.98,'operating_hat_precision':.97,'small_objects_ap':.60}


def assess_stretch(row):
    measured = {m['id']:m.get('value') for m in row['assessment']['rows']}
    return [{'metric':key,'value':measured.get(key),'target':target,
             'status':'missing' if measured.get(key) is None else 'pass' if measured[key]>=target else 'fail'}
            for key,target in STRETCH_TARGETS.items()]


def make_comparison(rows):
    pairs = []
    for model in ('YOLOv8', 'YOLO11'):
        for split in ('val', 'test'):
            before = next((r for r in rows if r['model']==model and r['split']==split and r['role']=='baseline'), None)
            after = next((r for r in rows if r['model']==model and r['split']==split and r['role']=='expanded'), None)
            if not before or not after:
                continue
            if before['datasetManifestSha'] != after['datasetManifestSha']:
                raise ValueError('Cannot compare different evaluation cohorts')
            changes = {}
            for key in ('precision','recall','map50','map5095'):
                a, b = before['aggregate'].get(key), after['aggregate'].get(key)
                changes[key] = None if a is None or b is None else {
                    'before':a,'after':b,'deltaPercentagePoints':100*(b-a),
                    'direction':'better' if b>a else 'worse' if b<a else 'equal'}
            pairs.append({'model':model,'split':split,'cohort':'v4-combined','changes':changes})
    return pairs


def write_report(out, rows, manifest_sha):
    result = {'generatedAt':datetime.now(timezone.utc).isoformat(), 'datasetManifestSha':manifest_sha,
              'cohort':'v4-combined', 'runs':rows,'comparisons':make_comparison(rows),
              'stretchTargets': STRETCH_TARGETS,
              'stretchAssessments':[{'model':r['model'],'role':r['role'],'split':r['split'],
                                     'rows':assess_stretch(r)} for r in rows],
              'limitations':[
                  'Historical SHWD test was previously observed; fresh GDUT additions are not a substitute for an independently collected construction camera test.',
                  'Upstream labels have AI visual samples and geometry checks, not a full independent human audit.',
                  'Book/box/cloth/ordinary-hat coverage is not established; no claim that all head-cover false positives are fixed.',
                  'FPS is reciprocal model processing latency, not measured physical camera FPS.',
                  'Requested 5-10 percentage-point uplift is a goal, not a guarantee; rates cannot exceed 100%.']}
    atomic_json(out/'report.json', result)
    lines=['# Danh gia bo sung SHWD + GDUT v4','',f'Manifest SHA256: `{manifest_sha}`','',
           'Cac model duoc do tren cung tap val/test v4. Khong chon checkpoint hoac confidence bang test.','']
    import csv
    with (out/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);writer.writerow(['model','role','split','metric','value','target','status'])
        for r in rows:
            lines += [f"## {r['model']} / {r['role']} / {r['split']}",'',
                      '| Metric | Value | Status |','|---|---:|---|']
            for m in r['assessment']['rows']:
                value=m.get('value')
                lines.append(f"| {m['id']} | {value if value is not None else 'unknown'} | {m['status']} |")
                writer.writerow([r['model'],r['role'],r['split'],m['id'],value,m.get('target'),m['status']])
            lines += ['', '### Stretch goals (not guaranteed)', '', '| Metric | Value | Target | Status |', '|---|---:|---:|---|']
            for m in assess_stretch(r):
                lines.append(f"| {m['metric']} | {m['value']} | {m['target']} | {m['status']} |")
                writer.writerow([r['model'],r['role'],r['split'],'stretch_'+m['metric'],m['value'],m['target'],m['status']])
            for cohort,details in r.get('cohorts',{}).items():
                lines += ['', f'### {cohort} / {details["images"]} images','',details['note'],'']
                for key,value in details['coco'].items():
                    if key not in ('ap50','ap50_95'):continue
                    lines.append(f'- COCO {key}: {value}')
                    writer.writerow([r['model'],r['role'],r['split']+'-'+cohort,key,value,'','measured'])
                for cls,values in details['fixedMetrics']['perClass'].items():
                    for key in ('precision','recall','f1'):
                        writer.writerow([r['model'],r['role'],r['split']+'-'+cohort,cls+'_'+key,values.get(key),'','measured'])
    lines += ['', '## Before / after on the same combined v4 split', '',
              '| Model | Split | Metric | Before | After | Change (percentage points) | Direction |',
              '|---|---|---|---:|---:|---:|---|']
    for pair in result['comparisons']:
        for metric,change in pair['changes'].items():
            if change is not None:
                lines.append(f"| {pair['model']} | {pair['split']} | {metric} | {100*change['before']:.2f}% | {100*change['after']:.2f}% | {change['deltaPercentagePoints']:+.2f} | {change['direction']} |")
    lines += ['', '## Limitations', '', *['- '+s for s in result['limitations']]]
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    try:
        from docx import Document
    except ImportError:
        result['wordStatus']='python-docx unavailable; Markdown/CSV/JSON available'
        atomic_json(out/'report.json',result)
    else:
        doc=Document();doc.add_heading('Danh gia SHWD + GDUT v4',0)
        doc.add_paragraph('Manifest SHA256: '+manifest_sha)
        for r in rows:
            doc.add_heading(f"{r['model']} / {r['role']} / {r['split']}",1)
            table=doc.add_table(rows=1,cols=3);table.style='Table Grid'
            for cell,text in zip(table.rows[0].cells,['Metric','Value','Status']):cell.text=text
            for m in r['assessment']['rows']:
                cells=table.add_row().cells
                for cell,text in zip(cells,[m['id'],str(m.get('value','unknown')),m['status']]):cell.text=text
            doc.add_heading('Stretch goals (not guaranteed)',2)
            for m in assess_stretch(r):
                doc.add_paragraph(f"{m['metric']}: {m['value']} / target {m['target']} / {m['status']}")
            for cohort,details in r.get('cohorts',{}).items():
                doc.add_heading(f'{cohort} / {details["images"]} images',2)
                doc.add_paragraph(details['note'])
                doc.add_paragraph('COCO AP50: '+str(details['coco']['ap50'])+'; AP50-95: '+str(details['coco']['ap50_95']))
                for cls,values in details['fixedMetrics']['perClass'].items():
                    doc.add_paragraph(cls+': '+', '.join(k+'='+str(values.get(k)) for k in ('precision','recall','f1')))
        from docx.shared import RGBColor
        doc.add_heading('Before / after on identical combined v4 splits',1)
        for pair in result['comparisons']:
            doc.add_heading(f"{pair['model']} / {pair['split']}",2)
            for metric,change in pair['changes'].items():
                if change is None:continue
                paragraph=doc.add_paragraph(f"{metric}: {100*change['before']:.2f}% -> {100*change['after']:.2f}% / ")
                delta=paragraph.add_run(f"{change['deltaPercentagePoints']:+.2f} percentage points ({change['direction']})")
                delta.font.color.rgb=RGBColor.from_string({'better':'166534','worse':'B91C1C','equal':'475569'}[change['direction']])
        for s in result['limitations']:doc.add_paragraph(s)
        doc.save(out/'report.docx')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--name',required=True)
    p.add_argument('--v8-baseline',type=Path,required=True);p.add_argument('--v11-baseline',type=Path,required=True)
    p.add_argument('--device',default='0');p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    meta=validate_dataset(args.dataset)
    state=json.loads((ROOT/'runs'/f'{args.name}_status.json').read_text(encoding='utf-8'))
    if state.get('state')!='completed':raise ValueError('Paired training has not completed')
    if args.output.exists():raise FileExistsError('Refusing to overwrite evaluation directory')
    args.output.mkdir(parents=True)
    from scripts.full_workflow import acquire_gpu_workflow
    lease=acquire_gpu_workflow()
    try:
        import torch
        torch.set_num_threads(4);torch.backends.cudnn.enabled=False
        from ultralytics import YOLO
        from scripts.detection_details import analyze
        rows=[]
        sources=[('YOLOv8','baseline',args.v8_baseline),('YOLOv8','expanded',ROOT/'runs'/f'yolov8n_{args.name}/weights/best.pt'),
                 ('YOLO11','baseline',args.v11_baseline),('YOLO11','expanded',ROOT/'runs'/f'yolo11n_{args.name}/weights/best.pt')]
        for name,role,weights in sources:
            sha=sha256_file(weights)
            model=YOLO(str(weights));folder=args.output/f'{name.lower()}-{role}';folder.mkdir()
            val_aggregate=None
            for split in ('val','test'):
                atomic_json(args.output/'status.json',{'state':'evaluating','model':name,'role':role,'split':split})
                metrics=model.val(data=str((args.dataset/'data.yaml').resolve()),split=split,imgsz=640,batch=1,
                                  workers=0,device=args.device,half=False,conf=.001,iou=.7,max_det=300,rect=False,
                                  plots=True,save_json=True,project=str(folder.resolve()),name=split,exist_ok=False)
                latency=sum(metrics.speed[k] for k in ('preprocess','inference','postprocess'))
                aggregate={'precision':float(metrics.box.mp),'recall':float(metrics.box.mr),'map50':float(metrics.box.map50),
                           'map5095':float(metrics.box.map),'latencyMs':latency,'fps':1000/latency if latency>0 else None}
                per_class={}
                for pos,idx in enumerate(metrics.box.ap_class_index):
                    values=metrics.box.class_result(pos)
                    per_class[('hat','person')[int(idx)]]=dict(zip(('precision','recall','map50','map5095'),map(float,values)))
                detail_path=folder/f'details-{split}'
                analyze(dataset=str(args.dataset.resolve()),predictions=str(folder/split/'predictions.json'),split=split,
                        output=str(detail_path),weights_sha256=sha,
                        calibration=str(folder/'details-val/calibration.json') if split=='test' else None)
                details=json.loads((detail_path/'details.json').read_text(encoding='utf-8'))
                item={'id':f'{name}-{role}-{split}-v4','model':name,'role':role,'split':split,'cohort':'v4-combined',
                      'datasetManifestSha':meta['manifest_sha'],'checkpointSha256':sha,'aggregate':aggregate,'perClass':per_class,
                      'speed':metrics.speed,'metadata':{'scope':'v4-combined, original + fresh additions','hardware':torch.cuda.get_device_name(0) if torch.cuda.is_available() and args.device!='cpu' else platform.processor()}}
                for key in ('smallObjects','confusion','operatingPoint','fixedMetrics'):item[key]=details.get(key)
                predictions=json.loads((folder/split/'predictions.json').read_text(encoding='utf-8'))
                manifest=json.loads((args.dataset/'manifest.json').read_text(encoding='utf-8'))
                cohorts={}
                for cohort,is_new in [('historical',False),('new',True)]:
                    view=args.output/'cohorts'/cohort
                    names=set()
                    for record in manifest:
                        if record['split']!=split or record['is_new']!=is_new:continue
                        names.add(Path(record['image']).name)
                        for field in ('image','label'):
                            source=args.dataset/record[field];dest=view/record[field]
                            dest.parent.mkdir(parents=True,exist_ok=True)
                            if not dest.exists():os.link(source,dest)
                    filtered=folder/f'{cohort}-{split}-predictions.json'
                    atomic_json(filtered,[r for r in predictions if r['file_name'] in names])
                    cohort_result=analyze(dataset=str(view.resolve()),predictions=str(filtered),split=split,
                        output=str(folder/f'{cohort}-{split}-details'),weights_sha256=sha,
                        calibration=str(folder/'details-val/calibration.json'))
                    cohorts[cohort]={'images':len(names),**cohort_result,
                                     'note':'Test uses frozen combined-validation confidence; validation subsets calibrate within validation only.'}
                item['cohorts']=cohorts
                if split=='test':item.update(valAggregate=val_aggregate,pairedSha256=sha)
                else:val_aggregate=aggregate
                assessed=assess_run(item)
                item['assessment']=assessed
                rows.append(item)
                write_report(args.output,rows,meta['manifest_sha'])
            if sha256_file(weights)!=sha:raise RuntimeError('Checkpoint changed during evaluation')
        test_rows=[r for r in rows if r['role']=='expanded' and r['split']=='test']
        atomic_json(args.output/'status.json',{'state':'completed',
                    'targetMet':len(test_rows)==2 and all(r['assessment']['summary']['accepted'] for r in test_rows),
                    'stretchTargetMet':len(test_rows)==2 and all(m['status']=='pass' for r in test_rows for m in assess_stretch(r))})
    except BaseException as exc:
        atomic_json(args.output/'status.json',{'state':'failed','error':str(exc)});raise
    finally:lease.close()


if __name__=='__main__':main()
