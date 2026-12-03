"""Controlled hardhat/nonhardhat crop experiment; never reads Test pixels/labels."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.helmet_verifier import stream_sha256
from backend.supervised_head import load_clip_encoder
from scripts.ablate_context_presence import (
    TightLogistic, PairedLogistic, PairedMLP, encode_contextual_view_crops,
    split_train_fit_stopping, train_and_select_model,
)
from scripts.train_stratified_head import (
    evaluate_subgroups, select_balanced_threshold, select_crops, validate_manifest,
)
from scripts.train_supervised_head import atomic_json, gpu_lease, normalize_device


def load_stratified_cache(selection: Path, dataset: Path, expected_sha: str, cache_sha_file: Path):
    meta = json.loads((selection / 'experiment.json').read_text(encoding='utf-8'))
    digests = meta['digests']
    if (meta.get('experiment') != 'stratified_head_training'
            or digests['source_manifest_sha256'] != expected_sha
            or digests['expected_manifest_sha256'] != expected_sha):
        raise ValueError('Wrong source experiment or dataset identity')
    controls = meta['controls']
    if controls['crop_expansion'] != .12:
        raise ValueError('Expected canonical crop expansion 0.12')
    pinned = json.loads(cache_sha_file.read_text(encoding='utf-8'))
    source_files = ('selected-crops.jsonl', 'train-features.pt', 'val-features.pt', 'head.json', 'experiment.json')
    frozen = {}
    for filename in source_files:
        path = selection / filename
        if not path.is_file() or path.stat().st_size > 128 * 1024 * 1024:
            raise ValueError(f'Missing/oversized source: {filename}')
        frozen[filename] = stream_sha256(path)
        if frozen[filename] != pinned['hashes'][filename]:
            raise ValueError(f'Cache SHA mismatch: {filename}')
    rows = validate_manifest(dataset, expected_sha)
    expected = select_crops(rows, dataset, controls['train_per_class'],
                            controls['val_per_class'], meta['seed'])
    selected = [json.loads(line) for line in (selection / 'selected-crops.jsonl')
                .read_text(encoding='utf-8').splitlines() if line.strip()]
    ordered = expected['train'] + expected['val']
    # Recompute selection from validated labels: cache order alone cannot attest labels/geometry.
    if json.dumps(selected, sort_keys=True) != json.dumps(ordered, sort_keys=True):
        raise ValueError('Selected crops differ from deterministic source labels/order')
    caches = {}
    for split in ('train', 'val'):
        path = selection / f'{split}-features.pt'
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != frozen[path.name]:
            raise ValueError('Cache changed before tensor loading')
        import io
        cache = torch.load(io.BytesIO(content), map_location='cpu', weights_only=True)
        x, y = cache['features'], cache['labels']
        n = len(expected[split])
        labels = torch.tensor([c['class_id'] for c in expected[split]], dtype=torch.int64)
        if (x.shape != (n, 512) or y.shape != (n,)
                or x.dtype not in (torch.float32, torch.float64)
                or y.dtype not in (torch.int64, torch.int32)
                or not torch.isfinite(x).all() or not torch.equal(y, labels)
                or not torch.allclose(x.norm(dim=1), torch.ones(n, dtype=x.dtype), atol=1e-3)):
            raise ValueError(f'Invalid feature or label cache: {split}')
        caches[split] = (x.float(), y.long())
    return meta, expected, caches, frozen


def evaluate(model, features, labels, crops):
    model.eval()
    with torch.inference_mode():
        probabilities = torch.sigmoid(model(features)).cpu().tolist()
    rates = select_balanced_threshold(probabilities, labels.tolist())
    return {'rates': rates, 'sizeSubgroups': evaluate_subgroups(
        probabilities, labels.tolist(), crops, rates['threshold']),
        'predictions': [{'cropId': c['crop_id'], 'imageId': c['image_id'],
                         'trueClass': c['class_id'], 'pHardhat': p, 'sizeBin': c['size_bin']}
                        for c, p in zip(crops, probabilities)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection-run', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--expected-manifest-sha256', required=True)
    parser.add_argument('--cache-sha-file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--steps', type=int, default=1600)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.batch < 1 or args.steps < 1:
        parser.error('batch/steps must be positive')
    selection, dataset, out = (p.resolve() for p in (args.selection_run, args.dataset, args.output))
    selection.relative_to(ROOT / 'runs')
    dataset.relative_to(ROOT / 'datasets')
    out.relative_to(ROOT / 'runs')
    if out.exists() or out in selection.parents or selection in out.parents or out == selection:
        raise ValueError('Output must be a fresh separate run')
    torch.set_num_threads(4)
    started = time.perf_counter()
    sources = (Path(__file__), ROOT / 'scripts/ablate_context_presence.py',
               ROOT / 'scripts/train_stratified_head.py', ROOT / 'backend/models/active.json')
    before = {p.relative_to(ROOT).as_posix(): stream_sha256(p) for p in sources}
    meta, crops, caches, frozen = load_stratified_cache(selection, dataset, args.expected_manifest_sha256, args.cache_sha_file)
    print('Preflight passed: exact existing 8000/2000 crop selection and cache identities', flush=True)
    train_x, train_y = caches['train']
    val_x, val_y = caches['val']
    partition = split_train_fit_stopping(crops['train'], train_x, train_y, seed=args.seed)
    fit, stop = partition['fit_indices'], partition['stop_indices']
    device = normalize_device(args.device)
    with gpu_lease(device):
        encoder, preprocess, encoder_sha, _ = load_clip_encoder(ROOT, device=device)
        if encoder_sha != meta['digests']['clip_encoder_sha256']:
            raise ValueError('Wrong encoder identity')
        out.mkdir(parents=True, exist_ok=False)
        progress = out / 'progress.json'
        context = {}
        for split in ('train', 'val'):
            print(f'Encoding {split} context for {len(crops[split])} crops on {device}', flush=True)
            context[split] = encode_contextual_view_crops(crops[split], dataset, encoder, preprocess,
                device=device, batch_size=args.batch, crop_expansion=.50,
                progress_file=progress, split_name=split)
            torch.save({'context_features': context[split]}, out / f'{split}-context-features.pt')
        del encoder
        if device.startswith('cuda'):
            torch.cuda.empty_cache()
    paired_train = torch.cat([train_x, context['train']], dim=1)
    paired_val = torch.cat([val_x, context['val']], dim=1)
    configurations = [
        ('tight-logistic', TightLogistic(), train_x, val_x),
        ('paired-logistic', PairedLogistic(), paired_train, paired_val),
        ('tight-mlp', PairedMLP(in_features=512), train_x, val_x),
        ('paired-mlp', PairedMLP(), paired_train, paired_val),
    ]
    result = {'scope': 'Sampled hardhat/nonhardhat crop Val, not detector/AP/HTTP or final Test',
        'createdAt': datetime.now(timezone.utc).isoformat(), 'candidateInactive': True,
        'dataset': str(dataset), 'manifestSha256': args.expected_manifest_sha256,
        'encoderSha256': encoder_sha, 'sourceSha256': before, 'sourceCacheSha256': frozen,
        'sourceExperimentSha256': stream_sha256(selection / 'experiment.json'),
        'cachePinSha256': stream_sha256(args.cache_sha_file),
        'cachePinScope': 'Current pre-run snapshot; original experiment did not retain cache SHA fields',
        'contextFeatureSha256': {s: stream_sha256(out / f'{s}-context-features.pt') for s in ('train', 'val')},
        'controls': {'seed': args.seed, 'steps': args.steps, 'lr': .001, 'weightDecay': .01,
            'encoderDevice': device, 'trainingDevice': 'cpu', 'contextExpansionOnCanonicalCrop': .50,
            'tightExpansionOnHeadBox': .12, 'featureNormalization': 'unit norm per view; paired norm sqrt(2)',
            'weightSelection': 'minimum internal Train stopping BCE by image_id; Val calibration after training'},
        'partition': {k: v.tolist() if isinstance(v, torch.Tensor) else v for k, v in partition.items()},
        'previousClassifierVal': meta['metrics'], 'configurations': []}
    for name, model, x, xv in configurations:
        model, info = train_and_select_model(model, x[fit], train_y[fit], x[stop], train_y[stop],
            steps=args.steps, seed=args.seed, progress_file=progress, config_name=name)
        folder = out / name
        folder.mkdir()
        torch.save(model.state_dict(), folder / 'state.pt')
        measured = evaluate(model, xv, val_y, crops['val'])
        atomic_json(folder / 'history.json', info)
        atomic_json(folder / 'val.json', measured)
        result['configurations'].append({'name': name, 'selectedStep': info['best_step'],
            'stateSha256': stream_sha256(folder / 'state.pt'),
            'historySha256': stream_sha256(folder / 'history.json'),
            'valSha256': stream_sha256(folder / 'val.json'), **{k: v for k, v in measured.items() if k != 'predictions'}})
        atomic_json(out / 'experiment.json', result)
        print(name, json.dumps(measured['rates']), 'tiny', json.dumps(measured['sizeSubgroups'].get('[5,16)')), flush=True)
    result['sourceSha256After'] = {p.relative_to(ROOT).as_posix(): stream_sha256(p) for p in sources}
    if result['sourceSha256After'] != before:
        raise ValueError('Source/registry changed during experiment')
    if any(stream_sha256(selection / name) != digest for name, digest in frozen.items()):
        raise ValueError('Original crop cache changed')
    result.update(completedAt=datetime.now(timezone.utc).isoformat(), wallSeconds=time.perf_counter()-started)
    atomic_json(out / 'experiment.json', result)
    atomic_json(progress, {'phase': 'completed', 'candidateInactive': True})


if __name__ == '__main__':
    main()
