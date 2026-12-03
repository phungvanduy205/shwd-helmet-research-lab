"""Evaluate both scale-matched candidates without touching active serving or Test."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path

from scripts.evaluate_p2_frozen_candidate import hard_gate, target_status
from scripts.evaluate_smallhead_hard_cases import run_http, summarize_rows
from scripts.evaluate_smallhead_pilot_val import fixed_predictions
from scripts.render_smallhead_expansion_review import sha
from scripts.score_frozen_predictions import score_cache

ROOT = Path(__file__).resolve().parents[1]


def combined_http_annotations(*paths: Path) -> dict:
    cases = {}
    for path in paths:
        incoming = json.loads(path.read_text(encoding='utf-8'))['cases']
        for name, case in incoming.items():
            if name in cases and cases[name] != case:
                raise ValueError('Conflicting reviewed scene identity: ' + name)
            cases[name] = case
    if not cases:
        raise ValueError('Reviewed scene cohort is empty')
    return {'cases': cases, 'independentTest': False,
            'scope': 'Combined reused partial-region development scenes; not global P/R.'}


def complete_http_gate(before: list[dict], after: list[dict], expected: set[str]) -> dict:
    result = hard_gate(before, after)
    if (not expected or not expected.issubset({r['case'] for r in before})
            or not expected.issubset({r['case'] for r in after})):
        result['passed'] = False
        result['reasons'] = sorted(set(result['reasons']) | {'missing_expected_scenes'})
    result['expectedReviewedScenes'] = len(expected)
    return result


def compare_raw(baseline: dict, candidate: dict) -> dict:
    regressions, unknown, deltas = [], False, {}
    for cls in ('hat', 'person'):
        deltas[cls] = {}
        for metric in ('precision', 'recall'):
            before = baseline.get('per_class', {}).get(cls, {}).get(metric)
            after = candidate.get('per_class', {}).get(cls, {}).get(metric)
            if any(isinstance(v, bool) or not isinstance(v, (float, int))
                   or not math.isfinite(v) or not 0 <= v <= 1 for v in (before, after)):
                unknown = True
                deltas[cls][metric] = None
            else:
                deltas[cls][metric] = (after - before)*100
                if after < before - 1e-12:
                    regressions.append(cls + '.' + metric)
    return {'deltaPercentagePoints': deltas, 'regressions': regressions,
            'noPerClassRegression': False if regressions else None if unknown else True,
            'target': target_status(candidate), 'activationApproved': False}


def completed_candidate(run: Path, model: str, source_sha: str, dataset_sha: str, crop_sha: str) -> Path:
    import yaml
    metadata = json.loads((run / 'shwd-run.json').read_text(encoding='utf-8'))
    weights = run / 'weights/best-balanced.pt'
    config = yaml.safe_load((run / 'data.yaml').read_text(encoding='utf-8'))
    if (metadata.get('completed') is not True or metadata.get('model') != model
            or metadata.get('sourceWeightsSha256') != source_sha
            or metadata.get('datasetManifestSha256') != dataset_sha
            or metadata.get('trainingAugmentation', {}).get('cropManifestSha256') != crop_sha
            or not weights.is_file() or sha(weights) != metadata.get('candidateWeightsSha256')
            or 'test' in config or 'val' not in config or 'train' not in config):
        raise ValueError('Candidate is not completed with the expected source/crop/checkpoint identity')
    return weights


def run(experiment: str, output: Path, device: str = '0') -> dict:
    from scripts.full_workflow import acquire_gpu_workflow, atomic_json
    lease = acquire_gpu_workflow()
    output = output.resolve()
    if output.exists() or not output.is_relative_to(ROOT):
        raise ValueError('Evaluation output must be a new in-project directory')
    workflow_path = ROOT / 'runs' / (experiment + '-workflow.json')
    workflow = json.loads(workflow_path.read_text(encoding='utf-8'))
    if workflow.get('state') != 'completed' or workflow.get('experiment') != experiment:
        raise ValueError('Both matched training runs must be completed first')
    active_path = ROOT / 'backend/models/active.json'
    active = json.loads(active_path.read_text(encoding='utf-8'))['models']
    dataset = ROOT / 'datasets/shwd_reviewed_v11'
    manifest = dataset / 'manifest.json'
    manifest_sha = sha(manifest)
    if manifest_sha != 'fa9bada692f2020edb6de63d2ac2a95b781eba5e063797ce1c2707b01e4c545c':
        raise ValueError('Original frozen catalogue changed')
    source_sha = workflow['datasetLineage']['candidateManifestSha256']
    crop_sha = workflow['trainingAugmentation']['cropManifestSha256']
    weights = {}
    protected = [active_path, manifest, workflow_path]
    for model in ('yolov8', 'yolo11'):
        baseline = ROOT / active[model]['weights']
        if sha(baseline) != active[model]['sha256']:
            raise ValueError('Active checkpoint hash mismatch')
        run_dir = ROOT / 'runs' / (model + 'n_' + experiment)
        candidate = completed_candidate(run_dir, model, active[model]['sha256'], source_sha, crop_sha)
        weights[model + '_baseline'], weights[model + '_candidate'] = baseline, candidate
        protected.extend([baseline, candidate, run_dir / 'shwd-run.json', run_dir / 'data.yaml'])
    annotations = ROOT / 'docs/model-quality/expanded-hard-construction-20261105/audited-regions-with-dimensions-20261105.json'
    extra = ROOT / 'docs/model-quality/p2-extra-scenes-20261110/reviewed-regions.json'
    fresh = ROOT / 'docs/model-quality/scale-matched-v3-fresh-scenes-20261110/approved-regions.json'
    fresh_data = json.loads(fresh.read_text(encoding='utf-8'))
    if (fresh_data.get('status') != 'COORDINATOR_PARTIAL_REVIEW'
            or fresh_data.get('keepOutsideTrainValTest') is not True or not fresh_data.get('cases')):
        raise ValueError('Fresh scene partial-region review is not recorded')
    protected.extend([annotations, extra, fresh])
    source_hashes = {str(path): sha(path) for path in protected}
    rows = json.loads(manifest.read_text(encoding='utf-8'))
    val_rows = [row for row in rows if row['split'] == 'val']
    expected = {Path(row['image']).name for row in val_rows}
    if len(val_rows) != 1500 or len(expected) != 1500:
        raise ValueError('Frozen Val coverage differs')
    for row in val_rows:
        if sha(dataset / row['image']) != row['sha256'] or sha(dataset / row['label']) != row['label_sha256']:
            raise ValueError('Frozen Val bytes changed')
    output.mkdir(parents=True)
    report = {'status': 'running', 'createdAt': datetime.now(timezone.utc).isoformat(),
        'confidence': .35, 'matchingIoU': .5, 'nmsIoU': .7, 'imgsz': 960, 'maxDet': 400,
        'testEvaluated': False, 'activationApproved': False, 'sourceHashes': source_hashes,
        'scope': 'Frozen Val raw metrics plus reused partial-region HTTP scenes. Not independent Test.',
        'models': {}, 'comparisons': {}, 'httpGates': {}}
    def save():
        atomic_json(output / 'report.json', report)
    save()
    try:
        combined_path = output / 'combined-reviewed-regions.json'
        combined = combined_http_annotations(annotations, extra, fresh)
        atomic_json(combined_path, combined)
        compact_path = output / 'compact-reviewed-regions.json'
        atomic_json(compact_path, combined_http_annotations(extra, fresh))
        import torch
        from ultralytics import YOLO
        torch.set_num_threads(4)
        for name, checkpoint in weights.items():
            model = YOLO(str(checkpoint))
            if model.names != {0: 'hat', 1: 'person'}:
                raise ValueError('Checkpoint ontology differs')
            seen, predictions = set(), []
            for result in model.predict(source=str(dataset / 'images/val'), stream=True,
                    imgsz=960, device=device, rect=False, conf=.35, iou=.7, max_det=400,
                    batch=1, save=False, verbose=False):
                filename = Path(result.path).name
                if filename not in expected or filename in seen:
                    raise ValueError('Unexpected/duplicate Val response')
                seen.add(filename)
                predictions.extend(fixed_predictions(result))
                if len(seen) % 250 == 0:
                    print(json.dumps({'model': name, 'valImages': len(seen), 'total': 1500}), flush=True)
            if seen != expected:
                raise ValueError('Incomplete frozen Val coverage')
            cache = output / (name + '-predictions.json')
            atomic_json(cache, predictions)
            report['models'][name] = {'weights': str(checkpoint), 'weightsSha256': sha(checkpoint),
                'completedValImages': len(seen),
                'scored': score_cache(dataset, 'val', cache, .35, manifest_sha)}
            save()
            del result, model
            gc.collect()
            torch.cuda.empty_cache()
        for model in ('yolov8', 'yolo11'):
            before = report['models'][model+'_baseline']['scored']['metrics']
            after = report['models'][model+'_candidate']['scored']['metrics']
            report['comparisons'][model] = compare_raw(before, after)
        save()
        # Always test the user's key difficult scenes. If raw metrics already
        # regress, the compact HTTP result is diagnostic, not an approval gate.
        for model in ('yolov8', 'yolo11'):
            comparison = report['comparisons'][model]
            raw_pass = (comparison['noPerClassRegression'] is True
                        and comparison['target']['allClassesMet'] is True)
            selected_annotations = combined_path if raw_pass else compact_path
            expected_cases = set(json.loads(selected_annotations.read_text(encoding='utf-8'))['cases'])
            http = run_http({model+'_baseline': weights[model+'_baseline'],
                             model+'_candidate': weights[model+'_candidate']},
                            selected_annotations, output / (model+'-http'), device,
                            {'SHWD_AMBIGUOUS_HAT_GUARD': 'on'}, model_key=model)
            gate = complete_http_gate(http['models'][model+'_baseline']['rows'],
                                      http['models'][model+'_candidate']['rows'], expected_cases)
            gate.update(rawValPassed=raw_pass, full45SceneGateExecuted=raw_pass,
                        extraScenesExecuted=True,
                        scope='HTTP diagnostic only' if not raw_pass else 'Reused HTTP regression gate',
                        acceptedForNextIndependentReview=raw_pass and gate['passed'])
            fresh_names = set(fresh_data['cases'])
            gate['freshScenes'] = {'scope': fresh_data['scope'], 'models': {}}
            for name, result in http['models'].items():
                selected_rows = [r for r in result['rows'] if r['case'] in fresh_names]
                if {r['case'] for r in selected_rows} != fresh_names:
                    raise ValueError('Fresh-scene HTTP coverage is incomplete')
                gate['freshScenes']['models'][name] = {'summary': summarize_rows(selected_rows),
                    'contractPassed': all(r['contractPassed'] for r in selected_rows)}
            report['httpGates'][model] = gate
            save()
        for path, digest in source_hashes.items():
            if sha(Path(path)) != digest:
                raise ValueError('Protected input changed: ' + path)
        report.update(status='completed', activeChanged=False,
            decision='REJECT_NO_ACTIVATION' if not any(
                gate['acceptedForNextIndependentReview'] for gate in report['httpGates'].values())
                else 'REQUIRES_FRESH_CROWDED_SCENES_NO_ACTIVATION')
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        report['updatedAt'] = datetime.now(timezone.utc).isoformat()
        save()
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='0')
    args = parser.parse_args()
    run(args.experiment, args.output, args.device)
