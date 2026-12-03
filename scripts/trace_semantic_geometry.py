"""Trace a cached validation loss without changing annotations or serving state."""
import copy
import json
import os
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack

ROOT = Path(__file__).resolve().parents[1]


def main():
    from scripts.full_workflow import acquire_gpu_workflow
    lease = acquire_gpu_workflow()
    os.environ['SHWD_INFERENCE_DEVICE'] = '0'
    import torch
    import backend.app as app
    import backend.head_presence as presence
    from scripts.trace_construction_pipeline import trace_case
    torch.set_num_threads(4)
    catalog = json.loads((ROOT / 'docs/reports/smallhead-active-guard-paired-val-http-r2-20261109/resolved-val-catalog/manifest.json').read_text(encoding='utf-8'))
    record = next(r for r in catalog if Path(r['image']).name == 'part2_001669.jpg')
    case = {'image': record['image'], 'objects': [
        {'id': '21916', 'classId': 0, 'box': [191., 8., 605., 465.]}], 'negativeRegions': []}
    associate = app.associate_with_baseline
    inputs = []
    early = {}

    def stage_wrapper(name, original):
        def wrapped(*args, **kwargs):
            result = original(*args, **kwargs)
            early[name] = copy.deepcopy(result)
            return result
        return wrapped

    def capture(**kwargs):
        inputs.append(copy.deepcopy(kwargs))
        return associate(**kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(app, 'associate_with_baseline', capture))
        for name in ('add_mirrored_proposals', 'refine_clipped_proposals', 'rescue_small_heads'):
            stack.enter_context(patch.object(app, name, stage_wrapper(name, getattr(app, name))))
        result = trace_case(app, presence, case, 'yolo11', .35, .5)
    result['associationInputs'] = inputs
    result['earlyStages'] = early
    variant = 'source-preserved' if os.getenv('SHWD_PRESERVE_PROPOSAL_SOURCE') == 'on' else 'early'
    output = ROOT / f'docs/reports/semantic-geometry-{variant}-trace-20261110.json'
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    for name, rows in early.items():
        print(name, len(rows), 'largest', sorted([(r['box'], r['confidence']) for r in rows], key=lambda r: -(r[0][2]-r[0][0])*(r[0][3]-r[0][1]))[:3], flush=True)
    for stage, rows in result['stages'].items():
        print(stage, len(rows), 'correct', result['scores'][stage]['correctlyClassifiedReviewedObjects'], flush=True)
        for row in rows:
            cls = row.get('classification', {})
            print(json.dumps({k: row.get(k) for k in ('box', 'classId', 'confidence', 'rawClassId')}),
                  'source', cls.get('sourceBox'), 'p', cls.get('pHardhat'), flush=True)


if __name__ == '__main__':
    main()
