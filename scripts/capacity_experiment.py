"""Bounded inactive YOLO11s training and matched frozen-Val/HTTP diagnosis."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path

from scripts.full_workflow import acquire_gpu_workflow, atomic_json
from scripts.train_p2_frozen_experiment import output_path, sha, validate_catalog

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_SHA = 'fa9bada692f2020edb6de63d2ac2a95b781eba5e063797ce1c2707b01e4c545c'
PRETRAINED_SHA = '85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5'


def data_config(dataset):
    return {'train': (dataset / 'images/train').as_posix(),
            'val': (dataset / 'images/val').as_posix(),
            'nc': 2, 'names': {0: 'hat', 1: 'person'}}


def options(output, hours=1.5):
    if type(hours) not in (int, float) or not math.isfinite(hours) or not 0 < hours <= 4:
        raise ValueError('Training budget must be in (0, 4] hours')
    return dict(data=str(output / 'data.yaml'), project=str(output.parent), name=output.name,
                epochs=20, time=hours, batch=2, imgsz=960, device='0', workers=0,
                optimizer='AdamW', lr0=.001, lrf=.05, warmup_epochs=2, warmup_bias_lr=.01,
                mosaic=0., close_mosaic=0, scale=.25, translate=.05, mixup=0., copy_paste=0.,
                max_det=400, split='val', save_period=1, save=True, plots=False,
                exist_ok=True, resume=False, cache=False, seed=42, deterministic=True,
                patience=8, verbose=False)


def check_paths(train, val, expected_train, expected_val):
    normalize = lambda paths: Counter(str(Path(p).resolve()).casefold() for p in paths)
    actual_train, actual_val = normalize(train), normalize(val)
    if (actual_train != normalize(expected_train) or actual_val != normalize(expected_val)
            or actual_train.keys() & actual_val.keys()):
        raise ValueError('Actual loader differs from frozen split catalogues')


def check_ontology(names):
    if names != {0: 'hat', 1: 'person'}:
        raise ValueError('Not a trained SHWD head/hat checkpoint')


def evaluate(output, candidate, report, save):
    import torch
    from ultralytics import YOLO
    from scripts.evaluate_scale_matched_training import compare_raw, combined_http_annotations, complete_http_gate
    from scripts.evaluate_smallhead_hard_cases import run_http
    from scripts.evaluate_smallhead_pilot_val import fixed_predictions
    from scripts.score_frozen_predictions import score_cache

    dataset = ROOT / 'datasets/shwd_reviewed_v11'
    active = json.loads((ROOT / 'backend/models/active.json').read_text(encoding='utf-8'))['models']
    weights = {name: ROOT / active[name]['weights'] for name in ('yolov8', 'yolo11')}
    for name, path in weights.items():
        if sha(path) != active[name]['sha256']:
            raise ValueError('Active weight hash mismatch')
    weights['yolo11s'] = candidate
    expected = {Path(r['image']).name for r in json.loads((dataset / 'manifest.json').read_text()) if r['split'] == 'val'}
    if len(expected) != 1500:
        raise ValueError('Frozen Val coverage mismatch')
    report.update(status='evaluating', fixedVal={}, comparisons={})
    save()
    for name, path in weights.items():
        model = YOLO(str(path))
        check_ontology(model.names)
        seen, predictions = set(), []
        for result in model.predict(source=str(dataset / 'images/val'), stream=True, conf=.35,
                iou=.7, imgsz=960, rect=False, max_det=400, batch=1, device='0', verbose=False, save=False):
            filename = Path(result.path).name
            if filename not in expected or filename in seen:
                raise ValueError('Unexpected or duplicate Val image')
            seen.add(filename)
            predictions.extend(fixed_predictions(result))
        if seen != expected:
            raise ValueError('Incomplete Val coverage')
        cache = output / (name + '-predictions.json')
        atomic_json(cache, predictions)
        score = score_cache(dataset, 'val', cache, .35, MANIFEST_SHA)
        report['fixedVal'][name] = {'weightsSha256': sha(path), 'completedImages': len(seen), 'scored': score}
        save()
        print(json.dumps({'model': name, 'perClass': score['metrics']['per_class']}), flush=True)
        del model, result
        gc.collect()
        torch.cuda.empty_cache()
    report['comparisons']['yolo11s_vs_yolo11'] = compare_raw(
        report['fixedVal']['yolo11']['scored']['metrics'], report['fixedVal']['yolo11s']['scored']['metrics'])
    save()
    # Even a failed raw gate gets real HTTP diagnosis; never promote on raw metrics alone.
    annotations = combined_http_annotations(
        ROOT / 'docs/model-quality/expanded-hard-construction-20261105/audited-regions-with-dimensions-20261105.json',
        ROOT / 'docs/model-quality/p2-extra-scenes-20261110/reviewed-regions.json')
    annotation_path = output / 'reviewed-regions.json'
    atomic_json(annotation_path, annotations)
    http = run_http({'yolo11_baseline': weights['yolo11'], 'yolo11s_candidate': candidate},
                    annotation_path, output / 'http', '0', {'SHWD_AMBIGUOUS_HAT_GUARD': 'on'})
    report['httpGate'] = complete_http_gate(http['models']['yolo11_baseline']['rows'],
        http['models']['yolo11s_candidate']['rows'], set(annotations['cases']))
    report['httpReport'] = str(output / 'http/report.json')
    report['activationApproved'] = False
    report['remainingGate'] = 'Full matched frozen HTTP Val and unseen crowded scenes required if raw and hard gates pass.'
    comparison = report['comparisons']['yolo11s_vs_yolo11']
    report['decision'] = ('REJECTED' if comparison['noPerClassRegression'] is not True
                          or comparison['target']['allClassesMet'] is not True
                          or report['httpGate']['passed'] is not True else 'REQUIRES_FULL_HTTP_VAL')
    save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='yolo11s_capacity_frozen_20261110')
    parser.add_argument('--hours', type=float, default=1.5)
    args = parser.parse_args()
    output = output_path(ROOT, args.name)
    settings = options(output, args.hours)
    lease = acquire_gpu_workflow()
    dataset = ROOT / 'datasets/shwd_reviewed_v11'
    manifest = dataset / 'manifest.json'
    source = ROOT / 'weights/yolo11s.pt'
    if sha(manifest) != MANIFEST_SHA or sha(source) != PRETRAINED_SHA:
        raise ValueError('Frozen catalogue or official pretrained identity mismatch')
    rows = json.loads(manifest.read_text(encoding='utf-8'))
    catalogue = validate_catalog(rows, dataset)
    protected = [manifest, ROOT / 'backend/models/active.json', source,
                 ROOT / 'backend/verifier/config.json']
    protected.extend((ROOT / 'backend').glob('*.py'))
    hashes = {str(p): sha(p) for p in protected}
    output.mkdir(parents=True, exist_ok=False)
    import yaml
    (output / 'data.yaml').write_text(yaml.safe_dump(data_config(dataset), sort_keys=False), encoding='utf-8')
    hashes[str(output / 'data.yaml')] = sha(output / 'data.yaml')
    report = {'status': 'starting', 'architecture': 'yolo11s', 'sourceHashes': hashes,
              'sourceUrl': 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt',
              'hypothesis': 'Higher detector capacity with scale-preserving training; combined capacity/recipe experiment, not isolated causal proof.',
              'catalogue': catalogue, 'training': settings, 'testEvaluated': False,
              'activationApproved': False, 'activeChanged': False,
              'startedAt': datetime.now(timezone.utc).isoformat()}
    def save():
        report['updatedAt'] = datetime.now(timezone.utc).isoformat()
        atomic_json(output / 'capacity-report.json', report)
    save()
    os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'backend/ultralytics-settings'))
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    model = YOLO(str(source))
    expected = {split: [str(dataset / r['image']) for r in rows if r['split'] == split] for split in ('train', 'val')}
    def loaders(trainer):
        check_paths(trainer.train_loader.dataset.im_files, trainer.test_loader.dataset.im_files,
                    expected['train'], expected['val'])
        report['loadersVerified'] = True
        save()
    def progress(trainer):
        report.update(status='training', epoch=trainer.epoch + 1,
                      metrics={k: float(v) for k, v in trainer.metrics.items()})
        save()
    model.add_callback('on_train_start', loaders)
    model.add_callback('on_fit_epoch_end', progress)
    try:
        model.train(**settings)
        check_ontology(model.names)
        candidate = output / 'weights/best.pt'
        report.update(trainingCompleted=True, candidateWeightsSha256=sha(candidate),
                      epochsCompleted=model.trainer.epoch + 1)
        save()
        del model
        gc.collect()
        torch.cuda.empty_cache()
        evaluate(output, candidate, report, save)
        report['status'] = 'completed'
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        report['changedProtectedInputs'] = [p for p, digest in hashes.items() if sha(Path(p)) != digest]
        if report['changedProtectedInputs']:
            report.update(status='failed', activationApproved=False)
        save()


if __name__ == '__main__':
    main()
