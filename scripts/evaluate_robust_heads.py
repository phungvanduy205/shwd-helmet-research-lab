"""Local, paired validation of context-aware head proposals; never activates serving."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import load_model, project_binary_detections, weight_path
from backend.head_cascade import add_mirrored_proposals, associate_with_baseline, classify_proposals, match_detections_to_ground_truth
from backend.head_proposals import propose_heads
from backend.helmet_verifier import load_verifier
from backend.supervised_head import load_clip_encoder, validate_head_params
from scripts.evaluate_head_detectors import aggregate_metrics, compute_metrics, file_sha256, parse_ground_truth, hold_gpu_lease


def metrics_for(detections, ground_truth):
    return compute_metrics(detections, ground_truth,
                           match_detections_to_ground_truth(detections, ground_truth))


def relabel(detections, confidence, threshold):
    selected = []
    for detection in detections:
        if detection['confidence'] < confidence:
            continue
        item = copy.deepcopy(detection)
        if 'classification' not in item:
            selected.append(item)
            continue
        probability = item['classification']['pHardhat']
        item['classId'] = 0 if probability >= threshold else 1
        item['label'] = 'hat' if item['classId'] == 0 else 'person'
        item['classification'].update(threshold=threshold, predictedLabel=item['classId'],
                                      predictedName=item['label'])
        item['classProbability'] = probability if item['classId'] == 0 else 1 - probability
        selected.append(item)
    return selected


def associated_candidate(record, args):
    if args.association_mode == 'legacy':
        return record['candidate']
    return associate_with_baseline(
        record['baseline'], record['candidate'],
        candidate_confidence=args.association_confidence,
        min_candidate_side=args.association_min_side,
        semantic_threshold=args.association_semantic_threshold,
        max_added=args.association_max_added,
    )


def compare_gate(baseline, candidate):
    checks = {}
    for metric in ('loc_precision', 'loc_recall', 'r_0', 'r_1'):
        before, after = baseline[metric], candidate[metric]
        checks[metric] = before is not None and after is not None and after >= before - .02
    checks['false_hardhat'] = candidate['total_false_hardhat'] <= baseline['total_false_hardhat']
    return all(checks.values()), checks


def calibrate(cache, args):
    if cache['split'] != 'val':
        raise ValueError('Threshold selection is allowed only on validation')
    result = {}
    for key, images in cache['models'].items():
        tune, holdout = images[:len(images)//2], images[len(images)//2:]
        if not tune or not holdout:
            raise ValueError('Both validation calibration and confirmation cohorts are required')
        base_tune = aggregate_metrics([metrics_for(r['baseline'], r['ground_truth']) for r in tune])
        base_holdout = aggregate_metrics([metrics_for(r['baseline'], r['ground_truth']) for r in holdout])
        candidates = []
        for confidence in (.15, .25, .35, .45, .55, .65):
            for threshold in (.35, .45, .53, .65, .75):
                totals = aggregate_metrics([metrics_for(relabel(associated_candidate(r, args), confidence, threshold),
                                                       r['ground_truth']) for r in tune])
                passed, checks = compare_gate(base_tune, totals)
                candidates.append({'confidence': confidence, 'threshold': threshold, 'totals': totals,
                                   'passed': passed, 'checks': checks})
        # Only the calibration half selects the operating point. Never choose on confirmation or Test.
        candidates.sort(key=lambda r: (not r['passed'], r['totals']['total_false_hardhat'],
                                       -(r['totals']['f1_0'] or 0), -(r['totals']['f1_1'] or 0)))
        chosen = candidates[0]
        confirmed = aggregate_metrics([
            metrics_for(relabel(associated_candidate(r, args), chosen['confidence'], chosen['threshold']), r['ground_truth'])
            for r in holdout])
        confirmed_pass, checks = compare_gate(base_holdout, confirmed)
        result[key] = {'selected_on': 'first validation half only', 'calibrationImages': len(tune),
                       'confirmationImages': len(holdout), 'baselineCalibration': base_tune,
                       'selected': chosen, 'baselineConfirmation': base_holdout,
                       'confirmation': confirmed, 'confirmationPassed': confirmed_pass,
                       'confirmationChecks': checks, 'candidates': candidates,
                       'accepted': chosen['passed'] and confirmed_pass}
    return {'servingActivated': False, 'independentTest': False, 'models': result,
            'limitations': 'Old serving checkpoints saw some reassigned v6 images; diagnostic only. '
                           'Neither crop metrics nor static timing imply physical camera performance.'}


def collect(args, output):
    from backend.head_cascade import refine_clipped_proposals

    torch.set_num_threads(2)
    torch.backends.cudnn.enabled = False
    use_gpu = args.device != 'cpu'
    def synchronize():
        if use_gpu:
            torch.cuda.synchronize()
    dataset = ROOT / 'datasets/shwd_9000_v6'
    head = Path(args.head).resolve()
    params = validate_head_params(json.loads(head.read_text(encoding='utf-8')))
    sources = {'head': head, 'manifest': dataset/'manifest.json',
               'csv': dataset/'reports/split_manifest.csv',
               'registry': ROOT/'backend/models/active.json',
               'verifier': ROOT/'backend/verifier/config.json'}
    sources.update({key: weight_path(key) for key in ('yolov8', 'yolo11')})
    sources.update({f'code_{name}': ROOT/'backend'/f'{name}.py'
                    for name in ('head_cascade', 'head_proposals', 'supervised_head')})
    sources['evaluator'] = Path(__file__).resolve()
    hashes = {key: file_sha256(path) for key, path in sources.items()}
    if (params['dataset_manifest_sha256'] != hashes['manifest'] or
            params['source_manifest_sha256'] != hashes['csv'] or not all(hashes.values())):
        raise ValueError('Dataset/classifier provenance mismatch or a missing source')
    with sources['csv'].open(encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    for split, count in (('train', 6300), ('val', 1350), ('test', 1350)):
        if sum(r['split'] == split for r in rows) != count:
            raise ValueError('Dataset split count mismatch')
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate source image identifiers')
    selected = [r for r in rows if r['split'] == args.split]
    random.Random(42).shuffle(selected)
    selected = selected[:args.limit] if args.limit else selected
    encoder, preprocess, clip_sha, _ = load_clip_encoder(ROOT, device=args.device)
    if params['encoder_sha256'] != clip_sha:
        raise ValueError('CLIP encoder provenance mismatch')
    verifier = load_verifier(ROOT)
    if not callable(getattr(verifier, 'verify', None)):
        raise ValueError('A real serving verifier is required')
    output.mkdir(parents=True, exist_ok=False)
    cache = {'split': args.split, 'contexts': args.contexts, 'refine': args.refine,
             'imgsz': args.imgsz, 'minimumConfidence': args.minimum_confidence,
             'device': args.device, 'mirrorPass': args.mirror_pass,
             'requireConfirmedTiles': args.require_confirmed_tiles, 'sources': hashes,
             'association': {'mode': args.association_mode, 'confidence': args.association_confidence,
                             'min_side': args.association_min_side,
                             'semantic_threshold': args.association_semantic_threshold,
                             'max_added': args.association_max_added},
             'servingActivated': False, 'independentTest': False, 'models': {}}
    for key in ('yolov8', 'yolo11'):
        model = load_model(key)
        records = []
        for index, row in enumerate(selected):
            paths = [(dataset/row[field]).resolve() for field in ('output_image', 'output_label')]
            if any(not p.is_relative_to(dataset.resolve()) for p in paths):
                raise ValueError('Source path escapes dataset')
            with Image.open(paths[0]) as original:
                image = original.convert('RGB')
            ground_truth = parse_ground_truth(paths[1], image.width, image.height)
            synchronize()
            started = time.perf_counter()
            prediction = model.predict(image, conf=.35, imgsz=640, rect=False, iou=.7,
                                       max_det=300, device=args.device, verbose=False)[0]
            raw = [{'classId': int(c), 'rawClassId': int(c), 'label': 'hat' if int(c) == 0 else 'person',
                    'confidence': float(s), 'box': b}
                   for b, c, s in zip(prediction.boxes.xyxy.tolist(), prediction.boxes.cls.tolist(),
                                      prediction.boxes.conf.tolist())]
            baseline = project_binary_detections(verifier.verify(image, raw), image.width, image.height)
            synchronize()
            baseline_ms = (time.perf_counter()-started)*1000
            started = time.perf_counter()
            props = propose_heads(model, image, imgsz=args.imgsz, conf=.05,
                                  min_score=args.minimum_confidence, device=args.device)['detections']
            if args.mirror_pass:
                props = add_mirrored_proposals(model, image, props, confidence=args.minimum_confidence,
                                               device=args.device)
            if args.refine:
                props = refine_clipped_proposals(model, image, props, device=args.device,
                                                  imgsz=640, confidence=args.minimum_confidence,
                                                  require_confirmation=args.require_confirmed_tiles)
            candidate = classify_proposals(image, props, encoder, preprocess, params, device=args.device,
                                           context_expansions=args.contexts, batch_size=16)
            synchronize()
            record = {'id': row['id'], 'ground_truth': ground_truth, 'baseline': baseline,
                      'candidate': candidate, 'baselineMs': baseline_ms,
                      'candidateMs': (time.perf_counter()-started)*1000}
            records.append(record)
            with (output/'images.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps({'model': key, **record}, allow_nan=False)+'\n')
            if (index+1) % 8 == 0:
                print(f'{key} {index+1}/{len(selected)}', flush=True)
        cache['models'][key] = records
    if any(file_sha256(path) != hashes[key] for key, path in sources.items()):
        raise RuntimeError('Source changed during evaluation')
    (output/'cache.json').write_text(json.dumps(cache, indent=2, allow_nan=False), encoding='utf-8')
    return cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--head', default='runs/supervised_head_colour_v6_20261022/head.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--limit', type=int, default=64)
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--contexts', type=lambda text: [float(v) for v in text.split(',')],
                        default=[.12, .25, .4, .6])
    parser.add_argument('--refine', action='store_true')
    parser.add_argument('--mirror-pass', action='store_true')
    parser.add_argument('--require-confirmed-tiles', action='store_true')
    parser.add_argument('--minimum-confidence', type=float, default=.25)
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), default='cpu')
    parser.add_argument('--association-mode', choices=('legacy', 'associated'), default='legacy')
    parser.add_argument('--association-confidence', type=float, default=.35)
    parser.add_argument('--association-min-side', type=float, default=48.)
    parser.add_argument('--association-semantic-threshold', type=float, default=.53)
    parser.add_argument('--association-max-added', type=int, default=64)
    args = parser.parse_args()
    if args.limit < 0 or args.imgsz < 320:
        parser.error('Invalid limit/resolution')
    if not math.isfinite(args.minimum_confidence) or not .05 <= args.minimum_confidence <= 1:
        parser.error('Minimum confidence must be in [.05, 1]')
    if args.require_confirmed_tiles and not args.refine:
        parser.error('--require-confirmed-tiles requires --refine')
    if not (0 <= args.association_confidence <= 1 and args.association_min_side >= 0
            and 0 <= args.association_semantic_threshold <= 1 and args.association_max_added >= 0):
        parser.error('Invalid association parameters')
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    dataset = (ROOT/'datasets/shwd_9000_v6').resolve()
    if dataset in output.parents or output in dataset.parents or output == dataset:
        raise ValueError('Output overlaps dataset')
    with hold_gpu_lease(args.device != 'cpu'):
        cache = collect(args, output)
    if args.split == 'val':
        summary = calibrate(cache, args)
        (output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
        print(json.dumps({k: {'selected': {f: v['selected'][f] for f in ('confidence','threshold','passed')},
                              'confirmationPassed': v['confirmationPassed']} for k,v in summary['models'].items()}),flush=True)


if __name__ == '__main__':
    main()
