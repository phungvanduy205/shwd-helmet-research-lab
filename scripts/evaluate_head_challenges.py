"""Paired development regressions for real and synthetic non-hardhat coverings."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app import load_model, project_binary_detections, weight_path
from backend.head_cascade import add_mirrored_proposals, classify_proposals, refine_clipped_proposals
from backend.head_proposals import propose_heads
from backend.helmet_verifier import load_verifier
from backend.supervised_head import load_clip_encoder, validate_head_params
from scripts.evaluate_head_detectors import file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--require-confirmed-tiles', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to((ROOT/'runs').resolve()):
        raise ValueError('Use a new output directory inside runs')
    torch.set_num_threads(2)
    head = ROOT/'runs/supervised_head_colour_v6_20261022/head.json'
    params = validate_head_params(json.loads(head.read_text(encoding='utf-8')))
    source = ROOT/'docs/model-quality/occlusion-challenge-v1/cases.json'
    cases = json.loads(source.read_text(encoding='utf-8'))
    cases.append({'id': 'user_cloth', 'image': str(ROOT/'docs/model-quality/cloth-20261021/camera-panel-crop.png'),
                  'expected_hat_count': 0, 'kind': 'screenshot_crop'})
    cases.append({'id': 'user_notebook', 'image': str(ROOT/'docs/model-quality/notebook-20261020/camera-crop.png'),
                  'expected_hat_count': 0, 'kind': 'screenshot_crop'})
    sources = {'head': head, 'cases': source, 'registry': ROOT/'backend/models/active.json',
               'verifier': ROOT/'backend/verifier/config.json'}
    sources.update({key: weight_path(key) for key in ('yolov8', 'yolo11')})
    sources.update({f'code_{name}': ROOT/'backend'/f'{name}.py'
                    for name in ('head_cascade', 'head_proposals', 'supervised_head')})
    for case in cases:
        path = Path(case['image']).resolve()
        if not path.is_relative_to(ROOT) or case['expected_hat_count'] != 0:
            raise ValueError('Invalid non-hardhat challenge source')
        sources[f"image_{case['id']}"] = path
    hashes = {key: file_sha256(path) for key, path in sources.items()}
    if not all(hashes.values()):
        raise ValueError('Missing source')
    encoder, preprocess, sha, _ = load_clip_encoder(ROOT, device='cpu')
    if sha != params['encoder_sha256']:
        raise ValueError('Classifier encoder mismatch')
    verifier = load_verifier(ROOT)
    if not callable(getattr(verifier, 'verify', None)):
        raise ValueError('Baseline requires actual verifier')
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for key in ('yolov8', 'yolo11'):
        model = load_model(key)
        records = []
        for case in cases:
            with Image.open(case['image']) as original:
                image = original.convert('RGB')
            started = time.perf_counter()
            raw = model.predict(image, conf=.35, imgsz=640, rect=False, iou=.7,
                                max_det=300, device='cpu', verbose=False)[0]
            detections = [{'classId': int(c), 'rawClassId': int(c), 'box': b, 'confidence': s,
                           'label': 'hat' if c == 0 else 'person'}
                          for b, c, s in zip(raw.boxes.xyxy.tolist(), raw.boxes.cls.tolist(), raw.boxes.conf.tolist())]
            baseline = project_binary_detections(verifier.verify(image, detections), image.width, image.height)
            baseline_ms = (time.perf_counter()-started)*1000
            started = time.perf_counter()
            props = propose_heads(model, image, imgsz=960, conf=.05, min_score=.15, device='cpu')['detections']
            props = add_mirrored_proposals(model, image, props, confidence=.15)
            props = refine_clipped_proposals(model, image, props, confidence=.15,
                                             require_confirmation=args.require_confirmed_tiles)
            candidate = classify_proposals(image, props, encoder, preprocess, params,
                                           context_expansions=[.12, .25, .4, .6], batch_size=16)
            record = {'id': case['id'], 'kind': case['kind'], 'expectedHardhats': 0,
                      'baseline': baseline, 'candidate': candidate, 'baselineMs': baseline_ms,
                      'candidateMs': (time.perf_counter()-started)*1000,
                      'baselineFalseHardhats': sum(d['classId'] == 0 for d in baseline),
                      'candidateFalseHardhats': sum(d['classId'] == 0 for d in candidate)}
            records.append(record)
            with (output/'cases.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps({'model': key, **record}, allow_nan=False)+'\n')
            print(key, case['id'], record['baselineFalseHardhats'], '->', record['candidateFalseHardhats'], flush=True)
        results[key] = {'cases': records,
                        'baselineFalseHardhats': sum(r['baselineFalseHardhats'] for r in records),
                        'candidateFalseHardhats': sum(r['candidateFalseHardhats'] for r in records)}
    if any(file_sha256(path) != hashes[key] for key, path in sources.items()):
        raise RuntimeError('Sources changed during evaluation')
    summary = {'servingActivated': False, 'independentTest': False, 'sources': hashes,
               'parameters': {'baselineConfidence': .35, 'candidateConfidence': .15,
                              'contexts': [.12, .25, .4, .6], 'mirror': True, 'refine': True,
                              'requireConfirmedTiles': args.require_confirmed_tiles},
               'models': results,
               'limitations': 'Development regressions, including synthetic relatives and screenshot crops. '
                              'No complete head annotations here; zero false hardhats does not prove head recall. '
                              'Different detector operating thresholds; not a matched-threshold benchmark.'}
    (output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
