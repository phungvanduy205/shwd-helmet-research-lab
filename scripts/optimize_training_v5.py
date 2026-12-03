"""Frozen-data, train-only hard mining and high-resolution paired finetuning."""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
import shutil
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.full_workflow import acquire_gpu_workflow
from scripts.train_expansion_v4 import atomic_json, sha256_file, validate_dataset, verify_ontology, windows_keepawake

DATASET = ROOT / 'datasets/shwd_construction_v4'
ANCHOR = ROOT / 'runs/expansion_v4_20261021_retry1_evaluation/report.json'
MODELS = {'yolo11n': 'YOLO11', 'yolov8n': 'YOLOv8'}


def source_weights(model):
    return ROOT / f'runs/{model}_expansion_v4_20261021_retry1/weights/best.pt'


def context():
    anchors = json.loads(ANCHOR.read_text(encoding='utf-8'))
    digest = sha256_file(DATASET / 'manifest.json')
    if digest != anchors['datasetManifestSha']:
        raise ValueError('Frozen dataset changed')
    manifest = json.loads((DATASET / 'manifest.json').read_text(encoding='utf-8'))
    hashes = {}
    for model, label in MODELS.items():
        anchor = next(r for r in anchors['runs'] if r['model'] == label and r['role'] == 'expanded' and r['split'] == 'val')
        hashes[model] = sha256_file(source_weights(model))
        if hashes[model] != anchor['checkpointSha256']:
            raise ValueError('Source checkpoint changed')
    return digest, manifest, hashes


def write_status(args, **values):
    path = ROOT / 'docs/model-quality' / args.name / 'status.json'
    previous = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    previous.update(values, updatedAt=datetime.now(timezone.utc).isoformat(),
                    experiment=args.name, dataset='SHWD+GDUT-v4', device='0', servingChanged=False)
    atomic_json(path, previous)


def should_record_epoch(trainer):
    from scripts.epoch_telemetry import _is_final_eval_call
    return not _is_final_eval_call() and 0 <= trainer.epoch < trainer.epochs


def parse_gt(row):
    result = []
    for line in (DATASET / row['label']).read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        cls, xc, yc, bw, bh = map(float, line.split())
        w, h = row['width'], row['height']
        result.append({'class_id': int(cls), 'box': [(xc-bw/2)*w, (yc-bh/2)*h, (xc+bw/2)*w, (yc+bh/2)*h]})
    return result


def mine(args, out, digest, manifest, hashes):
    from scripts.optimization_sampling import score_image, select_hard_examples
    inventory_path = out / 'sampling.json'
    if inventory_path.exists():
        raise FileExistsError('Refusing to overwrite sampling')
    write_status(args, state='running', phase='auditing', model=None)
    validate_dataset(DATASET)
    rows = sorted([r for r in manifest if r['split'] == 'train'], key=lambda r: r['id'])
    paths = {str((DATASET/r['image']).resolve()).lower(): r for r in rows}
    if len(paths) != len(rows):
        raise ValueError('Duplicate train image paths')
    source = out / 'mining-source.txt'
    source.write_text('\n'.join((DATASET/r['image']).resolve().as_posix() for r in rows)+'\n', encoding='utf-8')
    combined = {r['id']: dict(id=r['id'], group=r['group'], split='train',
                             conflicts=0, missed_hat=0, missed_head=0, false_hat=0, score=0.0) for r in rows}
    gt = {r['id']: parse_gt(r) for r in rows}
    from ultralytics import YOLO
    import torch
    for model in MODELS:
        write_status(args, phase='mining', model=model, processed=0, total=len(rows))
        yolo = YOLO(str(source_weights(model)))
        verify_ontology(yolo.names, source_weights(model))
        seen, predictions = set(), {}
        for i, prediction in enumerate(yolo.predict(source=str(source), imgsz=960, batch=2, conf=.25,
                                                    iou=.7, max_det=300, rect=False, half=False,
                                                    device='0', stream=True, verbose=False), 1):
            path = str(Path(prediction.path).resolve()).lower()
            if path not in paths or path in seen:
                raise ValueError('Foreign or duplicate prediction')
            seen.add(path)
            row = paths[path]
            pred = [{'box': box, 'class_id': int(cls), 'confidence': conf}
                    for box, cls, conf in zip(prediction.boxes.xyxy.cpu().tolist(),
                                               prediction.boxes.cls.cpu().tolist(),
                                               prediction.boxes.conf.cpu().tolist())]
            scores = score_image(pred, gt[row['id']])
            predictions[row['id']] = pred
            for field in ('conflicts', 'missed_hat', 'missed_head', 'false_hat'):
                combined[row['id']][field] = max(combined[row['id']][field], scores[field])
            c = combined[row['id']]
            c['score'] = 4*c['conflicts'] + 2*c['missed_hat'] + c['false_hat'] + .25*c['missed_head']
            if i % 50 == 0 or i == len(rows):
                write_status(args, phase='mining', processed=i, total=len(rows))
        if seen != set(paths):
            raise ValueError('Incomplete train inference coverage')
        atomic_json(out/f'{model}-train-predictions.json', predictions)
        del yolo, prediction
        gc.collect()
        torch.cuda.empty_cache()
    selected = select_hard_examples(list(combined.values()), limit=256, max_per_group=8)
    atomic_json(inventory_path, {'datasetManifestSha': digest, 'sourceWeightsSha256': hashes,
                'trainImages': len(rows), 'selected': selected, 'scores': list(combined.values()),
                'selection': {'limit': 256, 'maxPerGroup': 8, 'extraRepeats': 2},
                'caution': 'Errors relative to existing labels; not fully manually verified or subtype annotated.'})
    create_review_sheet(out, rows, selected, gt)
    write_status(args, state='awaiting_review', phase='mining_completed', selected=len(selected),
                 processed=len(rows), total=len(rows))


def create_review_sheet(out, rows, selected, ground_truth):
    from PIL import Image, ImageDraw
    lookup = {r['id']: r for r in rows}
    for start in range(0, min(48, len(selected)), 16):
        sheet = Image.new('RGB', (1280, 1000), '#f5f5f5')
        draw = ImageDraw.Draw(sheet)
        for idx, record in enumerate(selected[start:start+16]):
            row = lookup[record['id']]
            image = Image.open(DATASET/row['image']).convert('RGB')
            imdraw = ImageDraw.Draw(image)
            for obj in ground_truth[row['id']]:
                imdraw.rectangle(obj['box'], outline='orange' if obj['class_id'] == 0 else 'red', width=2)
            image.thumbnail((312, 218))
            x, y = (idx % 4)*320, (idx//4)*250
            sheet.paste(image, (x, y))
            draw.text((x+3, y+221), f"{row['id']} conflict={record['conflicts']} misshat={record['missed_hat']}", fill='black')
        sheet.save(out/f'review-{start//16+1}.jpg')


def prepare_sampling(out, manifest, digest, hashes):
    sampling_path = out / 'sampling.json'
    sampling = json.loads(sampling_path.read_text(encoding='utf-8'))
    review = json.loads((out/'review.json').read_text(encoding='utf-8'))
    if review.get('samplingSha256') != sha256_file(sampling_path) or review.get('approvedForTraining') is not True:
        raise ValueError('Sampling review missing or stale')
    if sampling['datasetManifestSha'] != digest or sampling['sourceWeightsSha256'] != hashes:
        raise ValueError('Sampling provenance changed')
    approved = review.get('approvedIds')
    excluded = review.get('excludeIds', [])
    if (not isinstance(approved, list) or any(not isinstance(i, str) for i in approved)):
        raise ValueError('Approved ids must be a list of strings from the visual review')
    if not isinstance(excluded, list) or any(not isinstance(i, str) for i in excluded):
        raise ValueError('Excluded ids must be a list of strings')
    candidate_ids = {r['id'] for r in sampling['selected']}
    approved_ids = set(approved)
    exclusions = set(excluded)
    if not approved_ids <= candidate_ids or not exclusions <= candidate_ids:
        raise ValueError('Review id is not a selected candidate')
    if approved_ids & exclusions:
        raise ValueError('Approved and excluded ids overlap')
    rows = [r for r in manifest if r['split'] == 'train']
    train_ids = {r['id'] for r in rows}
    # Only visually approved samples may be repeated. Unreviewed candidates stay out.
    selected_ids = [r['id'] for r in sampling['selected'] if r['id'] in approved_ids]
    if len(set(selected_ids)) != len(selected_ids) or not set(selected_ids) <= train_ids:
        raise ValueError('Duplicate or non-train sampling image')
    lookup = {r['id']: r for r in rows}
    text = [(DATASET/r['image']).resolve().as_posix() for r in rows]
    text += [(DATASET/lookup[i]['image']).resolve().as_posix() for i in selected_ids]*2
    train_file = out/'train.txt'
    if train_file.exists():
        if train_file.read_text(encoding='utf-8') != '\n'.join(text)+'\n':
            raise ValueError('Sampling list changed')
    else:
        train_file.write_text('\n'.join(text)+'\n', encoding='utf-8')
    import yaml
    config = out/'data.yaml'
    value = dict(train=train_file.resolve().as_posix(), val=(DATASET/'images/val').as_posix(),
                 test=(DATASET/'images/test').as_posix(), names={0:'hat', 1:'person'})
    if config.exists() and yaml.safe_load(config.read_text()) != value:
        raise ValueError('Training config changed')
    config.write_text(yaml.safe_dump(value, sort_keys=False), encoding='utf-8')
    return config


def train(args, out, digest, manifest, hashes):
    smoke = args.phase == 'smoke'
    if smoke:
        if 'smoke' not in args.name:
            raise ValueError('Smoke experiment must have a separate smoke name')
        rows = [r for r in manifest if r['split']=='train' and r['class_counts']['0']>0 and r['class_counts']['1']>0][:12]
        if len(rows) != 12:
            raise ValueError('Insufficient train images for smoke check')
        import yaml
        for split, items in [('train',rows[:8]),('val',rows[8:])]:
            (out/(split+'.txt')).write_text('\n'.join((DATASET/r['image']).resolve().as_posix() for r in items)+'\n',encoding='utf-8')
        config = out/'data.yaml'
        config.write_text(yaml.safe_dump({'train':(out/'train.txt').as_posix(),'val':(out/'val.txt').as_posix(),
                                         'names':{0:'hat',1:'person'}},sort_keys=False),encoding='utf-8')
    else:
        config = prepare_sampling(out, manifest, digest, hashes)
        validate_dataset(DATASET)
    import polars as pl
    if pl.read_csv(b'epoch,loss\n1,0.5\n').height != 1:
        raise RuntimeError('Checkpoint dependency check failed')
    from scripts.epoch_telemetry import attach_epoch_telemetry
    from scripts.train_hard_examples import KnownBareHeadOcclusion
    from ultralytics import YOLO
    import torch
    run_names = {key: key+'_'+args.name for key in MODELS}
    keys = ['yolo11n'] if smoke else list(MODELS)
    for key in keys:
        if (ROOT/'runs'/run_names[key]).exists():
            raise FileExistsError('Refusing to overwrite training run '+run_names[key])
    if not smoke:
        atomic_json(ROOT/'backend/training-progress-source.json', {'experiment':args.name, 'runs':run_names})
    completed = {}
    for key in keys:
        write_status(args, state='running', phase='training', model=key, name=run_names[key], epoch=0,
                     total=args.epochs, datasetManifestSha=digest, sourceWeightsSha256=hashes[key])
        yolo = YOLO(str(source_weights(key)))
        verify_ontology(yolo.names, source_weights(key))
        attach_epoch_telemetry(yolo)
        occlusion = KnownBareHeadOcclusion(probability=.95 if smoke else .15)

        def install(trainer):
            ds = trainer.train_loader.dataset
            def attach():
                transforms = ds.transforms.transforms
                if not any(isinstance(t, KnownBareHeadOcclusion) for t in transforms):
                    where = next(i for i, t in enumerate(transforms) if type(t).__name__ == 'Format')
                    transforms.insert(where, occlusion)
            attach()
            close = ds.close_mosaic
            def close_mosaic(hyp):
                close(hyp)
                attach()
            ds.close_mosaic = close_mosaic

        def update(trainer):
            if not should_record_epoch(trainer):
                return
            metrics = {k:float(v) for k,v in trainer.metrics.items() if math.isfinite(float(v))}
            values = trainer.loss_items.values() if isinstance(trainer.loss_items, dict) else [trainer.loss_items]
            if not metrics or any(not torch.isfinite(x).all() for x in values):
                raise RuntimeError('Non-finite or absent training metrics')
            write_status(args, epoch=trainer.epoch+1, total=args.epochs, metrics=metrics,
                         occlusionsApplied=occlusion.applied, phase='training')

        best_safety = [-1.0]
        def save_safety(trainer):
            box = trainer.validator.metrics.box
            indexes = list(map(int, box.ap_class_index))
            if 0 not in indexes or 1 not in indexes:
                return
            hat_precision = float(box.p[indexes.index(0)])
            head_recall = float(box.r[indexes.index(1)])
            score = .5 * (hat_precision + head_recall)
            if not math.isfinite(score) or score <= best_safety[0]:
                return
            best_safety[0] = score
            shutil.copy2(trainer.last, Path(trainer.save_dir)/'weights/best-safety.pt')
            atomic_json(Path(trainer.save_dir)/'safety-selection.json',
                        {'epoch':trainer.epoch+1, 'score':score, 'hatPrecision':hat_precision,
                         'headRecall':head_recall,
                         'scope':'Validation evaluator confidence, surrogate only; not fixed-confidence acceptance'})

        yolo.add_callback('on_train_start', install)
        yolo.add_callback('on_fit_epoch_end', update)
        yolo.add_callback('on_model_save', save_safety)
        yolo.train(data=str(config), imgsz=960, epochs=args.epochs, batch=2, workers=0, device='0',
                   optimizer='AdamW', lr0=.0003, lrf=.1, cos_lr=True, weight_decay=.0005,
                   warmup_epochs=1, seed=42, deterministic=True, amp=False, patience=args.epochs,
                   mosaic=.1, close_mosaic=0 if smoke else 2, mixup=0, copy_paste=0, scale=.3, hsv_s=.4,
                   project=str(ROOT/'runs'), name=run_names[key], exist_ok=False,
                   save_period=2, plots=True, cache=False)
        folder = ROOT/'runs'/run_names[key]
        if not (folder/'weights/best.pt').is_file() or sha256_file(source_weights(key)) != hashes[key]:
            raise ValueError('Missing checkpoint or changed source')
        if smoke:
            atomic_json(out/'smoke-result.json',{'completed':True,'sourceWeightsUnchanged':True,
                        'trainingImages':8,'validationImagesFromTrain':4,'heldoutImagesUsed':0,
                        'occlusionsApplied':occlusion.applied,
                        'bestSafetyCheckpointExists':(folder/'weights/best-safety.pt').is_file(),
                        'notQualityEvidence':True})
            write_status(args,state='completed',phase='completed')
            return
        atomic_json(folder/'shwd-run.json', {'completed':True, 'name':run_names[key], 'model':key,
                    'dataset':'SHWD+GDUT-v4-hard-sampling-v5', 'datasetManifestSha':digest,
                    'sourceWeightsSha256':hashes[key], 'checkpointSha256':sha256_file(folder/'weights/best.pt'),
                    'imgsz':960, 'epochs':args.epochs, 'samplingSha256':sha256_file(out/'sampling.json'),
                    'reviewSha256':sha256_file(out/'review.json'),
                    'trainingSettings':vars(yolo.trainer.args),
                    'occlusion':{'synthetic':True, 'probability':.15, 'applied':occlusion.applied}})
        completed[key] = {'trainingComplete':True, 'run':run_names[key]}
        atomic_json(ROOT/'docs/model-quality'/args.name/'result.json', {'models':completed})
        del yolo
        gc.collect()
        torch.cuda.empty_cache()
    write_status(args, state='completed', phase='completed', epoch=args.epochs, total=args.epochs)
    from scripts.evaluate_optimization_v5 import evaluate
    evaluate(args, out, digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['mine','train','smoke'], required=True)
    parser.add_argument('--name', default='optimization_v5_20261022')
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--report-python', type=Path, default=Path(shutil.which('python') or sys.executable))
    args = parser.parse_args()
    if not args.name.replace('_','').isalnum() or args.epochs < (1 if args.phase=='smoke' else 3):
        parser.error('Invalid name or epoch budget')
    digest, manifest, hashes = context()
    out = ROOT/'runs'/args.name
    lease = acquire_gpu_workflow()
    try:
        out.mkdir(parents=True, exist_ok=True)
        import torch
        torch.set_num_threads(4)
        torch.backends.cudnn.enabled = False
        with windows_keepawake():
            (mine if args.phase == 'mine' else train)(args, out, digest, manifest, hashes)
        if sha256_file(DATASET/'manifest.json') != digest:
            raise ValueError('Dataset changed during experiment')
    except BaseException as exc:
        write_status(args, state='failed', phase=args.phase, error=str(exc))
        raise
    finally:
        lease.close()


if __name__ == '__main__':
    main()
