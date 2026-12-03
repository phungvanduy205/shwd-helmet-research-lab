"""Measure resolution/TTA candidates on frozen Validation, without touching Test."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.full_workflow import acquire_gpu_workflow
from scripts.train_expansion_v4 import atomic_json, sha256_file, windows_keepawake


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='optimization_v5_probe_20261022')
    args = parser.parse_args()
    if not args.name.replace('_', '').isalnum():
        parser.error('Name must be a simple experiment identifier')
    out = ROOT / 'runs' / args.name
    if out.exists():
        raise FileExistsError('Refusing to overwrite probe')
    source = json.loads((ROOT / 'runs/expansion_v4_20261021_retry1_evaluation/report.json').read_text(encoding='utf-8'))
    dataset = ROOT / 'datasets/shwd_construction_v4'
    manifest_sha = sha256_file(dataset / 'manifest.json')
    if manifest_sha != source['datasetManifestSha']:
        raise ValueError('Frozen dataset manifest changed')
    bases = {r['model']: r for r in source['runs'] if r['role'] == 'expanded' and r['split'] == 'val'}
    if set(bases) != {'YOLOv8', 'YOLO11'}:
        raise ValueError('Missing paired Validation anchors')
    lease = acquire_gpu_workflow()
    out.mkdir()
    rows = []
    status = {'state': 'running', 'split': 'val', 'completed': 0, 'expected': 6,
              'testUsed': False, 'servingChanged': False, 'datasetManifestSha': manifest_sha}

    def publish():
        status['updatedAt'] = datetime.now(timezone.utc).isoformat()
        atomic_json(out / 'status.json', status)
        atomic_json(out / 'report.json', {'scope': 'Validation-only configuration search',
                    'datasetManifestSha': manifest_sha, 'rows': rows,
                    'testUsed': False, 'servingChanged': False,
                    'limitations': ['Validation is used for configuration selection, not independent acceptance.',
                                    'These metrics do not verify head-covering subtypes.',
                                    'Larger images and TTA may cost more latency.']})

    try:
        import torch
        torch.set_num_threads(4)
        torch.backends.cudnn.enabled = False
        from ultralytics import YOLO
        from scripts.detection_details import analyze
        with windows_keepawake():
            for size, augment in [(1280, False), (960, True), (1536, False)]:
                for model, key in [('YOLO11', 'yolo11n'), ('YOLOv8', 'yolov8n')]:
                    base = bases[model]
                    weights = ROOT / f'runs/{key}_expansion_v4_20261021_retry1/weights/best.pt'
                    digest = sha256_file(weights)
                    if digest != base['checkpointSha256']:
                        raise ValueError('Checkpoint changed since anchor measurement')
                    label = f'{key}-{size}' + ('-tta' if augment else '')
                    status.update(model=model, imgsz=size, augment=augment, stage='inference')
                    publish()
                    start = time.monotonic()
                    metrics = YOLO(str(weights)).val(
                        data=str(dataset / 'data.yaml'), split='val', imgsz=size, batch=1,
                        workers=0, device='0', half=False, conf=.001, iou=.7, max_det=300,
                        rect=False, augment=augment, plots=False, save_json=True,
                        project=str(out), name=label, exist_ok=False)
                    status['stage'] = 'diagnostics'
                    publish()
                    details = analyze(dataset=str(dataset), predictions=str(out / label / 'predictions.json'),
                                      split='val', output=str(out / (label + '-details')), weights_sha256=digest)
                    aggregate = dict(precision=float(metrics.box.mp), recall=float(metrics.box.mr),
                                     map50=float(metrics.box.map50), map5095=float(metrics.box.map))
                    row = dict(model=model, split='val', imgsz=size, augment=augment,
                               checkpointSha256=digest, aggregate=aggregate,
                               baseline640=base['aggregate'],
                               deltaPercentagePoints={k: 100 * (v - base['aggregate'][k]) for k, v in aggregate.items()},
                               speed=metrics.speed, wallSeconds=time.monotonic() - start,
                               hardware=torch.cuda.get_device_name(0),
                               predictions=str((out / label / 'predictions.json').relative_to(ROOT)))
                    for field in ('fixedMetrics', 'operatingPoint', 'smallObjects', 'confusion'):
                        row[field] = details[field]
                    rows.append(row)
                    if sha256_file(weights) != digest or sha256_file(dataset / 'manifest.json') != manifest_sha:
                        raise ValueError('Frozen provenance changed during probe')
                    status['completed'] = len(rows)
                    publish()
        status.update(state='completed', stage='completed')
        publish()
        report_dir = ROOT / 'docs/reports'
        atomic_json(report_dir / (args.name + '.json'), json.loads((out / 'report.json').read_text(encoding='utf-8')))
        lines = ['# Validation configuration search', '',
                 'Same frozen v4 checkpoints and Validation images. Test and camera are unchanged.', '',
                 '| Model | Size | TTA | Precision | Recall | AP50 | AP50-95 | AP50 change vs 640 |',
                 '|---|---:|---|---:|---:|---:|---:|---:|']
        for r in rows:
            a = r['aggregate']
            lines.append(f"| {r['model']} | {r['imgsz']} | {r['augment']} | {100*a['precision']:.2f}% | "
                         f"{100*a['recall']:.2f}% | {100*a['map50']:.2f}% | {100*a['map5095']:.2f}% | "
                         f"{r['deltaPercentagePoints']['map50']:+.2f} percentage points |")
        lines += ['', 'Configuration selection on Validation is not new independent Test evidence.',
                  'Per-class fixed-confidence and confusion diagnostics are available in the JSON.',
                  'This search does not establish recognition of books, caps, cloth or motorcycle helmets.']
        (report_dir / (args.name + '.md')).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    except BaseException as exc:
        status.update(state='failed', error=str(exc))
        publish()
        raise
    finally:
        lease.close()


if __name__ == '__main__':
    main()
