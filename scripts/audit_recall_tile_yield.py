"""Audit tile usability against original train labels without producing a dataset."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.recall_tile_geometry import tile_windows, transform_labels


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def audit(root):
    manifest_path = root / 'manifest.json'
    rows = json.loads(manifest_path.read_text(encoding='utf-8'))
    counts = Counter()
    issues = []
    groups = defaultdict(set)
    image_splits = defaultdict(set)
    per_source = defaultdict(Counter)
    for index, row in enumerate(rows):
        split = row['split']
        counts['images_' + split] += 1
        groups[row.get('source_group', '')].add(split)
        image_splits[row.get('sha256', '')].add(split)
        try:
            image_path = (root / row['image']).resolve()
            label_path = (root / row['label']).resolve()
            if not image_path.is_relative_to(root) or not label_path.is_relative_to(root):
                raise ValueError('Path outside dataset')
            if digest(image_path) != row['sha256'] or digest(label_path) != row['label_sha256']:
                raise ValueError('Image/label manifest hash mismatch')
            counts['hash_verified_' + split] += 1
            if split != 'train':
                continue
            labels = []
            for line in label_path.read_text(encoding='utf-8').splitlines():
                fields = line.split()
                if not fields:
                    continue
                if len(fields) != 5:
                    raise ValueError('Malformed label')
                labels.append((int(fields[0]), *map(float, fields[1:])))
            with Image.open(image_path) as image:
                width, height = image.size
            # Validate every parent box before tile selection, including boxes
            # outside the first candidate window.
            transform_labels(labels, width, height, (0, 0, width, height), context=0)
            source = str(row.get('provenance', {}).get('source', 'unknown'))
            source_counts = per_source[source]
            source_counts['parents'] += 1
            usable = 0
            for window in tile_windows(width, height):
                counts['candidate_tiles'] += 1
                source_counts['candidate_tiles'] += 1
                transformed = transform_labels(labels, width, height, window)
                if transformed is None:
                    counts['boundary_rejected_tiles'] += 1
                    source_counts['boundary_rejected_tiles'] += 1
                elif window == (0, 0, width, height):
                    counts['identical_parent_tiles_skipped'] += 1
                elif not transformed:
                    counts['empty_tiles_review_required'] += 1
                else:
                    usable += 1
                    counts['usable_positive_tiles'] += 1
                    source_counts['usable_positive_tiles'] += 1
                    counts['tile_box_occurrences'] += len(transformed)
            counts['parents_with_usable_tiles' if usable else 'parents_without_usable_tiles'] += 1
        except (OSError, ValueError, KeyError) as exc:
            issues.append({'id': row.get('id'), 'error': str(exc)})
        if (index + 1) % 1000 == 0:
            print(f'Audited {index + 1}/{len(rows)}', flush=True)
    return {
        'status': 'audit_only_not_training_ready',
        'dataset': str(root), 'manifest_sha256': digest(manifest_path),
        'tile_size': 640, 'overlap': .20, 'boundary_context_px': 4,
        'counts': dict(counts), 'issues': issues,
        'cross_split_source_groups': {k: sorted(v) for k, v in groups.items() if len(v) > 1},
        'missing_source_group_records': sum(not row.get('source_group') for row in rows),
        'cross_split_image_hashes': {k: sorted(v) for k, v in image_splits.items() if len(v) > 1},
        'per_source': {key: dict(value) for key, value in per_source.items()},
        'limitations': ['Source groups inherited, not independently authenticated.',
                         'No visual completeness review or license audit performed.',
                         'Hash match is against current manifest, not historical frozen baseline.',
                         'No tiles saved, no images admitted, no quality improvement measured.'],
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Refusing to replace existing evidence')
    result = audit(args.dataset.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result['counts'], indent=2))
    print(f"Issues: {len(result['issues'])}")
