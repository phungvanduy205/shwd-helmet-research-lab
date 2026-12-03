"""Select v5 checkpoints on Validation, then measure the frozen choice on Test."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_expansion_v4 import atomic_json, sha256_file


def select_candidate(baseline, candidates):
    """Require higher AP50 and at most 0.2pp regression on two safety measures."""
    valid = []
    if baseline.get('split') != 'val' or baseline['commonConfidence'].get('confidence') != .25:
        raise ValueError('Baseline must use Validation and the shared confidence')
    before = baseline['commonConfidence']['perClass']
    for row in candidates:
        if row.get('split') != 'val' or row.get('model') != baseline.get('model'):
            raise ValueError('Checkpoint selection requires same-model Validation rows')
        if row.get('datasetManifestSha') != baseline.get('datasetManifestSha') or row.get('imgsz') != baseline.get('imgsz'):
            raise ValueError('Unfair checkpoint comparison')
        if row['commonConfidence'].get('confidence') != .25:
            raise ValueError('Mismatched operating confidence')
        after = row['commonConfidence']['perClass']
        values = [row['aggregate']['map50'],row['commonConfidence']['macroF1'],
                  after['hat']['precision'],after['person']['recall']]
        if any(not isinstance(v,(int,float)) or isinstance(v,bool) or not math.isfinite(v) or not 0<=v<=1 for v in values):
            raise ValueError('Invalid candidate metrics')
        if (row['aggregate']['map50'] > baseline['aggregate']['map50'] and
                after['hat']['precision'] >= before['hat']['precision'] - .002 and
                after['person']['recall'] >= before['person']['recall'] - .002):
            valid.append(row)
    return max(valid, key=lambda r: (r['commonConfidence']['macroF1'], r['aggregate']['map50'])) if valid else None


def common_confidence(predictions, split):
    from scripts.detection_details import (load_dataset_gt, load_and_validate_predictions,
                                          evaluate_threshold_class_aware, compute_class_agnostic_confusion)
    _, names, dimensions, annotations = load_dataset_gt(str(ROOT/'datasets/shwd_construction_v4'),split)
    detections, _ = load_and_validate_predictions(str(predictions), names, dimensions)
    per_class, precision, recall, f1 = evaluate_threshold_class_aware(detections,annotations,.25)
    return {'confidence':.25,'perClass':per_class,'macroPrecision':precision,'macroRecall':recall,'macroF1':f1,
            'confusion':{'labels':['hat','person','background'],'rows':'predicted','columns':'true',
                         'confidence':.25,'counts':compute_class_agnostic_confusion(detections,annotations,.25)}}


def evaluate(args, output, digest):
    from ultralytics import YOLO
    from scripts.detection_details import analyze
    from scripts.optimize_training_v5 import MODELS, source_weights, write_status, DATASET
    folder = output/'evaluation'
    if folder.exists():
        raise FileExistsError('Refusing to overwrite final evaluation')
    folder.mkdir()
    report = {'datasetManifestSha':digest,'imgsz':960,'rows':[],'selections':{},
              'servingChanged':False,'policy':'Chọn trên Val: AP50 tăng, Precision mũ/Recall đầu không mũ giảm tối đa 0,2 phần trăm tuyệt đối tại cùng confidence 0,25.',
              'limitations':['Test là tập v4 đã quan sát trước đây, chưa phải bộ camera mới độc lập.',
                            'Chưa kiểm toán đầy đủ các nhóm vở, vải, mũ thường hoặc mũ xe máy.',
                            'Chưa đánh giá toàn bộ pipeline camera với CLIP; FPS camera thật chưa đo.',
                            'Các thay đổi huấn luyện được kết hợp, chưa tách được đóng góp của từng thay đổi.']}
    resolution = json.loads((ROOT/'runs/expansion_v4_resolution_20261022/report.json').read_text(encoding='utf-8'))

    def measure(model, label, weights, split, reuse=None, calibration=None):
        sha = sha256_file(weights)
        write_status(args, state='running',phase='evaluating', model=model, split=split, candidate=label)
        if reuse:
            prediction_path = ROOT/f'runs/expansion_v4_resolution_20261022/{model}/predictions.json'
            if reuse['checkpointSha256'] != sha or reuse['datasetManifestSha'] != digest:
                raise ValueError('Invalid reused Validation predictions')
            aggregate, speed = reuse['after'], reuse['speed960']
        else:
            metrics = YOLO(str(weights)).val(data=str(DATASET/'data.yaml'),split=split,imgsz=960,
                        batch=1,workers=0,device='0',half=False,conf=.001,iou=.7,max_det=300,
                        rect=False,augment=False,save_json=True,plots=True,
                        project=str(folder),name=label+'-'+split,exist_ok=False)
            aggregate = {'precision':float(metrics.box.mp),'recall':float(metrics.box.mr),
                         'map50':float(metrics.box.map50),'map5095':float(metrics.box.map)}
            speed = metrics.speed
            prediction_path = folder/(label+'-'+split)/'predictions.json'
        detail_dir = folder/(label+'-'+split+'-details')
        details = analyze(dataset=str(DATASET),predictions=str(prediction_path),split=split,
                          output=str(detail_dir),weights_sha256=sha,calibration=calibration)
        row = {'model':model,'label':label,'split':split,'imgsz':960,'datasetManifestSha':digest,
               'checkpointSha256':sha,'weights':str(weights.relative_to(ROOT)),
               'aggregate':aggregate,'speed':speed,'detailsDirectory':str(detail_dir.relative_to(ROOT)),
               'commonConfidence':common_confidence(prediction_path,split)}
        for field in ('fixedMetrics','operatingPoint','confusion','smallObjects'):
            row[field] = details[field]
        report['rows'].append(row)
        atomic_json(folder/'report.json',report)
        return row

    # Lock checkpoint choices for BOTH models before inspecting any Test row.
    for model, name in MODELS.items():
        base = next(r for r in resolution['runs'] if r['model']==name)
        baseline = measure(model,model+'-baseline',source_weights(model),'val',reuse=base)
        candidates, seen = [], set()
        for checkpoint in ('best.pt','best-safety.pt'):
            weights = ROOT/'runs'/(model+'_'+args.name)/'weights'/checkpoint
            sha = sha256_file(weights)
            if sha in seen:
                continue
            seen.add(sha)
            candidates.append(measure(model,model+'-'+weights.stem,weights,'val'))
        winner = select_candidate(baseline,candidates)
        report['selections'][model] = {'label':winner['label'] if winner else None,
                    'weights':winner['weights'] if winner else None,
                    'checkpointSha256':winner['checkpointSha256'] if winner else None,
                    'state':'validation_improved' if winner else 'no_acceptable_improvement'}
        atomic_json(folder/'report.json',report)
    atomic_json(folder/'frozen-selections.json', report['selections'])
    for model in MODELS:
        selected = report['selections'][model]
        if not selected['weights']:
            continue
        for role,label,weights in [('baseline',model+'-baseline',source_weights(model)),
                                   ('candidate',selected['label'],ROOT/selected['weights'])]:
            val = next(r for r in report['rows'] if r['label']==label and r['split']=='val')
            if sha256_file(weights) != val['checkpointSha256']:
                raise ValueError('Checkpoint changed after Validation selection')
            measure(model,label,weights,'test',calibration=str(ROOT/val['detailsDirectory']/'calibration.json'))
    atomic_json(folder/'report.json',report)
    report['accuracyTargets'] = {}
    for model, selection in report['selections'].items():
        candidate = next((r for r in report['rows'] if r['model']==model and r['split']=='test'
                          and r['label']==selection['label']),None)
        if candidate is None:
            report['accuracyTargets'][model] = {'measured':False,'met':None,'reason':'Chưa có bản được chọn để đo Test'}
            continue
        a,f = candidate['aggregate'],candidate['commonConfidence']
        pairs = [('precision',a['precision'],.97),('recall',a['recall'],.97),('map50',a['map50'],.98),
                 ('map5095',a['map5095'],.70),('macroF1',f['macroF1'],.97),
                 ('hatPrecisionConf25',f['perClass']['hat']['precision'],.97),
                 ('headRecallConf25',f['perClass']['person']['recall'],.98),
                 ('smallAP',candidate['smallObjects']['ap'],.60)]
        checks = [{'metric':k,'value':v,'target':t,'status':'missing' if v is None else 'pass' if v>=t else 'fail'} for k,v,t in pairs]
        report['accuracyTargets'][model] = {'measured':True,'met':all(c['status']=='pass' for c in checks),'rows':checks}
    atomic_json(folder/'report.json',report)
    publish(report,args.name)
    import subprocess
    subprocess.run([str(args.report_python),'-X','utf8',str(Path(__file__).resolve()),'--export-docx',
                    str(ROOT/'docs/reports'/(args.name+'-evaluation.json'))],check=True,cwd=ROOT)
    write_status(args,state='completed',phase='completed',evaluationCompleted=True,
                 acceptableValidationModels=sum(bool(x['weights']) for x in report['selections'].values()))


def publish(report,name):
    import csv
    destination = ROOT/'docs/reports'
    atomic_json(destination/(name+'-evaluation.json'),report)
    lines = ['# High-resolution hard-example finetuning', '',report['policy'],'',
             '| Model | Role | Split | P | R | AP50 | AP50-95 | Hat P @.25 | Hat R @.25 | No-helmet P @.25 | No-helmet R @.25 | Macro F1 @.25 |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    with (destination/(name+'-evaluation.csv')).open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['model','label','split','precision','recall','map50','map5095','hatPrecisionConf25',
                         'hatRecallConf25','noHelmetPrecisionConf25','noHelmetRecallConf25','macroF1Conf25'])
        for row in report['rows']:
            f = row['commonConfidence']
            values = [row['aggregate']['precision'],row['aggregate']['recall'],row['aggregate']['map50'],
                      row['aggregate']['map5095'],f['perClass']['hat']['precision'],f['perClass']['hat']['recall'],
                      f['perClass']['person']['precision'],f['perClass']['person']['recall'],f['macroF1']]
            writer.writerow([row['model'],row['label'],row['split'],*values])
            lines.append('| '+' | '.join([row['model'],row['label'],row['split'],*[f'{100*v:.2f}%' for v in values]])+' |')
    lines += ['', '## Selections', *[f'- {model}: {value["state"]}' for model,value in report['selections'].items()],
              '', '## Limitations', *['- '+x for x in report['limitations']]]
    (destination/(name+'-evaluation.md')).write_text('\n'.join(lines)+'\n',encoding='utf-8')


def export_docx(path):
    from docx import Document
    from docx.shared import RGBColor, Mm
    report=json.loads(path.read_text(encoding='utf-8'))
    doc=Document()
    doc.sections[0].page_width=Mm(210)
    doc.sections[0].page_height=Mm(297)
    doc.add_heading('Kết quả tối ưu nhận dạng mũ bảo hộ v5',0)
    doc.add_paragraph('Manifest SHA256: '+report['datasetManifestSha'])
    doc.add_paragraph('Cùng độ phân giải 960. Chọn checkpoint trên Validation trước khi đo Test. Camera chưa thay trọng số.')
    for model in report['selections']:
        doc.add_heading({'yolo11n':'YOLO11','yolov8n':'YOLOv8'}.get(model,model),1)
        doc.add_paragraph('Trạng thái: '+report['selections'][model]['state'])
        for split in ('val','test'):
            rows=[r for r in report['rows'] if r['model']==model and r['split']==split]
            if not rows:continue
            baseline=next(r for r in rows if r['label'].endswith('-baseline'))
            doc.add_heading(split.upper(),2)
            for row in rows:
                doc.add_heading(row['label'],3)
                values={'Precision tổng hợp':row['aggregate']['precision'],'Recall tổng hợp':row['aggregate']['recall'],
                        'mAP50':row['aggregate']['map50'],'mAP50-95':row['aggregate']['map5095'],
                        'Precision mũ @0.25':row['commonConfidence']['perClass']['hat']['precision'],
                        'Recall mũ @0.25':row['commonConfidence']['perClass']['hat']['recall'],
                        'Precision đầu không mũ @0.25':row['commonConfidence']['perClass']['person']['precision'],
                        'Recall đầu không mũ @0.25':row['commonConfidence']['perClass']['person']['recall'],
                        'Macro F1 @0.25':row['commonConfidence']['macroF1']}
                base={'Precision tổng hợp':baseline['aggregate']['precision'],'Recall tổng hợp':baseline['aggregate']['recall'],
                      'mAP50':baseline['aggregate']['map50'],'mAP50-95':baseline['aggregate']['map5095'],
                      'Precision mũ @0.25':baseline['commonConfidence']['perClass']['hat']['precision'],
                      'Recall mũ @0.25':baseline['commonConfidence']['perClass']['hat']['recall'],
                      'Precision đầu không mũ @0.25':baseline['commonConfidence']['perClass']['person']['precision'],
                      'Recall đầu không mũ @0.25':baseline['commonConfidence']['perClass']['person']['recall'],
                      'Macro F1 @0.25':baseline['commonConfidence']['macroF1']}
                for key,val in values.items():
                    p=doc.add_paragraph(f'{key}: {100*val:.2f}%')
                    if row is not baseline:
                        delta=100*(val-base[key])
                        run=p.add_run(f' ({delta:+.2f} phần trăm tuyệt đối so với mốc)')
                        run.font.color.rgb=RGBColor.from_string('166534' if delta>.005 else 'B91C1C' if delta<-.005 else '475569')
                doc.add_paragraph('Checkpoint SHA256: '+row['checkpointSha256'])
                small=row['smallObjects']['ap']
                doc.add_paragraph('AP vật thể nhỏ: '+('Chưa đo' if small is None else f'{100*small:.2f}%'))
                table=doc.add_table(rows=1,cols=3)
                table.style='Table Grid'
                for cell,label in zip(table.rows[0].cells,['Lớp','FP @0.25','FN @0.25']):cell.text=label
                for cls in ('hat','person'):
                    counts=row['commonConfidence']['perClass'][cls]
                    for cell,text in zip(table.add_row().cells,[cls,str(counts['fp']),str(counts['fn'])]):cell.text=text
                confusion=row['commonConfidence'].get('confusion')
                if confusion:
                    doc.add_paragraph('Ma trận nhầm lẫn @0.25 (hàng: dự đoán; cột: nhãn thật)')
                    matrix=doc.add_table(rows=1,cols=4)
                    matrix.style='Table Grid'
                    for cell,label in zip(matrix.rows[0].cells,['Dự đoán / Nhãn thật',*confusion['labels']]):cell.text=label
                    for label,counts in zip(confusion['labels'],confusion['counts']):
                        for cell,text in zip(matrix.add_row().cells,[label,*map(str,counts)]):cell.text=text
        target=report.get('accuracyTargets',{}).get(model,{})
        doc.add_heading('Đối chiếu mục tiêu độ chính xác trên Test',2)
        if not target.get('measured'):
            doc.add_paragraph('Chưa có kết quả Test của bản được chọn; chưa thể kết luận đạt mục tiêu.')
        else:
            doc.add_paragraph('Đạt tất cả mục tiêu độ chính xác: '+('Có' if target['met'] else 'Chưa đạt'))
            for check in target['rows']:
                actual='Chưa đo' if check['value'] is None else f"{100*check['value']:.2f}%"
                doc.add_paragraph(f"{check['metric']}: {actual} / mục tiêu ≥ {100*check['target']:.2f}% ({check['status']})")
    doc.add_heading('Giới hạn kết quả',1)
    for limit in report['limitations']:doc.add_paragraph(limit)
    doc.save(path.with_suffix('.docx'))
    import zipfile
    import xml.etree.ElementTree as ET
    with zipfile.ZipFile(path.with_suffix('.docx')) as archive:
        if archive.testzip() is not None:
            raise ValueError('Word archive CRC check failed')
        ET.fromstring(archive.read('word/document.xml'))


if __name__ == '__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--export-docx':
        export_docx(Path(sys.argv[2]))
    else:
        raise SystemExit('Use optimize_training_v5.py --phase train for the locked workflow.')
