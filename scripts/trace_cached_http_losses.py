"""Trace per-head losses from a frozen HTTP journal without running inference."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.evaluate_smallhead_http_val import predictions_from_http
from scripts.full_workflow import atomic_json
from scripts.render_smallhead_expansion_review import sha
from scripts.summarize_v11_cached_predictions import (
    PRODUCTION_V11_MANIFEST_SHA, compute_iou, compute_metrics_for_subset,
    evaluate_matches, load_and_validate_manifest, load_and_validate_val_ground_truth,
)

ROOT = Path(__file__).resolve().parents[1]


def localization_matches(ground_truth, predictions):
    available = {g['id']: g for g in ground_truth}
    matches = {}
    for prediction in sorted(predictions, key=lambda p: (
            -p['score'], p['category_id'], *p['bbox'], p['orig_idx'])):
        overlaps = [(compute_iou(prediction['bbox'], g['bbox']), gid)
                    for gid, g in available.items()]
        eligible = [(overlap, gid) for overlap, gid in overlaps if overlap >= .5]
        if eligible:
            _, gid = min(eligible, key=lambda item: (-item[0], item[1]))
            matches[gid] = prediction
            del available[gid]
    return matches


def transitions(ids, before, after):
    result = {key: [] for key in ('kept_correct', 'lost_correct',
                                  'gained_correct', 'still_incorrect')}
    for gid in ids:
        pair = before[gid]['class_matched'], after[gid]['class_matched']
        name = {(True, True): 'kept_correct', (True, False): 'lost_correct',
                (False, True): 'gained_correct', (False, False): 'still_incorrect'}[pair]
        result[name].append(gid)
    return result


def loss_reason(detection):
    if detection is None:
        return 'no_final_localization_stage_unknown'
    verification = detection.get('verification') or {}
    if verification.get('reason'):
        return 'final_verification:' + verification['reason']
    classification = detection.get('classification') or {}
    if classification.get('predictedName'):
        return 'final_classifier:' + classification['predictedName']
    return 'final_downgrade_stage_unknown'


def validate_catalog_identity(frozen_rows, resolved_rows):
    byte_pairs = lambda records: Counter((r['sha256'], r['label_sha256']) for r in records)
    if (any(r['split'] != 'val' for r in resolved_rows)
            or byte_pairs(resolved_rows) != byte_pairs([r for r in frozen_rows if r['split'] == 'val'])):
        raise ValueError('Recorded catalogue is not the same frozen Val image/label bytes')


def run(journal, source_report, output):
    if output.exists() or not output.resolve().is_relative_to(ROOT):
        raise ValueError('Use a new in-project evidence output')
    dataset = ROOT / 'datasets/shwd_reviewed_v11'
    manifest = dataset / 'manifest.json'
    rows, digest = load_and_validate_manifest(
        manifest, expected_manifest_sha256=PRODUCTION_V11_MANIFEST_SHA)
    # The recorded HTTP replay resolves immutable source files by its own
    # catalogue; preserve those exact rows while validating the same frozen
    # bytes. Filenames alone are not a safe identity (JPG/PNG case differs).
    resolved_catalog = source_report.parent / 'resolved-val-catalog' / 'manifest.json'
    resolved_rows = json.loads(resolved_catalog.read_text(encoding='utf-8'))
    validate_catalog_identity(rows, resolved_rows)
    images, annotations = load_and_validate_val_ground_truth(resolved_rows, dataset)
    inputs = {str(p): sha(p) for p in (journal, source_report, manifest, resolved_catalog)}
    previous = json.loads(source_report.read_text(encoding='utf-8'))
    if (previous.get('status') != 'completed' or previous.get('confidence') != .35
            or previous.get('matchingIoU') != .5 or previous.get('validationImages') != len(images)
            or previous.get('modes', {}).get('on', {}).get('status') != 'completed'):
        raise ValueError('Source HTTP run is not the complete fixed-confidence guard-on Val')
    journal_rows = [json.loads(line) for line in journal.read_text(encoding='utf-8').splitlines()
                    if line.strip()]
    predictions_from_http(journal_rows, set(images))
    expected_sha = {Path(row['image']).name: row['sha256'] for row in resolved_rows}
    predictions, states, metrics = {}, {}, {}
    for stage in ('rawDetections', 'detections'):
        converted = []
        for row in journal_rows:
            if row['inputSha256'] != expected_sha[row['case']]:
                raise ValueError('Journal image differs from frozen Val')
            if row.get('uploadRejected') or row.get('serviceFailed'):
                continue
            for det in row['response'][stage]:
                if det['confidence'] < .35:
                    continue
                item = predictions_from_http([{'case': row['case'], 'contractPassed': True,
                    'response': {'detections': [det]}}], {row['case']})[0]
                item.update(orig_idx=len(converted), detection=det)
                converted.append(item)
        predictions[stage] = converted
        gt_state, pred_state = evaluate_matches(images, converted, .35)
        states[stage] = gt_state
        metrics[stage] = compute_metrics_for_subset(list(images.values()), converted,
                                                    gt_state, pred_state)
    final_by_name = {name: [] for name in images}
    for prediction in predictions['detections']:
        final_by_name[prediction['file_name']].append(prediction)
    final_locations = {}
    for name, image in images.items():
        final_locations.update(localization_matches(image['annotations'], final_by_name[name]))
    partitions, loss_rows = {}, []
    for cid, name in ((1, 'hat'), (2, 'person')):
        class_gt = [g for g in annotations if g['category_id'] == cid]
        partition = transitions([g['id'] for g in class_gt], states['rawDetections'], states['detections'])
        lost_ids = set(partition['lost_correct'])
        lost = [g for g in class_gt if g['id'] in lost_ids]
        reasons, bins = Counter(), Counter()
        for gt in lost:
            final = final_locations.get(gt['id'])
            det = final['detection'] if final else None
            reason = ('one_to_one_assignment_changed' if final and final['category_id'] == cid
                      else loss_reason(det))
            reasons[reason] += 1
            bins[gt['size_bin']] += 1
            loss_rows.append({'file': gt['file_name'], 'gtId': gt['id'], 'class': name,
                'gtBoxXYWH': gt['bbox'], 'sizeBin': gt['size_bin'], 'observedFinalReason': reason,
                'finalDetection': det})
        partitions[name] = {'transitions': {key: len(value) for key, value in partition.items()},
                            'lostCorrectByFinalReason': dict(reasons), 'lostCorrectBySize': dict(bins)}
        raw_tp = metrics['rawDetections']['per_class'][name]['tp']
        final_tp = metrics['detections']['per_class'][name]['tp']
        if final_tp != raw_tp - len(partition['lost_correct']) + len(partition['gained_correct']):
            raise RuntimeError('Per-head transitions disagree with one-to-one metrics')
    if any(sha(Path(p)) != expected for p, expected in inputs.items()):
        raise ValueError('Evidence input changed during attribution')
    result = {'sourceHashes': inputs, 'manifestSha256': digest, 'imageCount': len(images),
        'confidence': .35, 'matchingIoU': .5, 'metrics': metrics, 'partitions': partitions,
        'losses': loss_rows, 'activationApproved': False,
        'scope': 'Offline replay of reused complete-Val HTTP. Reasons are observed final metadata, '
                 'not isolated causal stage ablations. Removed boxes have unknown rejection stage. '
                 'One-to-one matching for both metrics and localization; no inference or Test.'}
    atomic_json(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--journal', type=Path, required=True)
    parser.add_argument('--source-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = run(args.journal, args.source_report, args.output)
    print(json.dumps(report['partitions'], indent=2))
