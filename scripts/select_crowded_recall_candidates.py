"""Prioritize existing, unapproved source records for review, never for direct training."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


def select(rows, limit):
    ranked = []
    reasons = Counter()
    for row in rows:
        width, height = row['width'], row['height']
        boxes = row.get('mapped_boxes', [])
        small = sum(min(box['bbox'][2] * width, box['bbox'][3] * height) < 32 for box in boxes)
        tiny = sum(min(box['bbox'][2] * width, box['bbox'][3] * height) < 16 for box in boxes)
        if len(boxes) < 6 or small < 3:
            reasons['outside_crowded_small_head_priority'] += 1
            continue
        if not row.get('license') or not row.get('license_evidence'):
            reasons['missing_declared_license_evidence'] += 1
            continue
        stem = re.split(r'\.rf\.', row.get('source_filename') or row['id'])[0]
        ranked.append((tiny, small, len(boxes), row['id'], stem, row))
    ranked.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))
    seen = set()
    selected = []
    for tiny, small, count, _, stem, row in ranked:
        if stem in seen:
            reasons['same_preaugmentation_filename'] += 1
            continue
        seen.add(stem)
        if len(selected) >= limit:
            reasons['remaining_after_priority_limit'] += 1
            continue
        selected.append(dict(row, accepted=False, imported=False, project_split=None,
                             selection_priority={'tiny_native_min_side_lt16': tiny,
                                                 'small_native_min_side_lt32': small,
                                                 'box_count': count},
                             preaugmentation_filename_group=stem,
                             status='NOT_READY_FOR_TRAINING'))
    return selected, dict(reasons)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=1000)
    args = parser.parse_args()
    if args.limit < 1 or args.output.exists():
        parser.error('Positive limit and new output directory required')
    blob = args.catalog.read_bytes()
    rows = json.loads(blob)
    selected, reasons = select(rows, args.limit)
    args.output.mkdir(parents=True)
    (args.output / 'candidates.json').write_text(json.dumps(selected, indent=2), encoding='utf-8')
    summary = {'source_catalog_sha256': hashlib.sha256(blob).hexdigest(),
               'source_catalog': str(args.catalog.resolve()), 'scanned': len(rows),
               'selected_for_duplicate_and_visual_review': len(selected), 'reasons': reasons,
               'accepted': False, 'imported': False,
               'limits': 'Metadata priority only; boxes unverified. Filename groups do not prove scene independence.'}
    (args.output / 'selection.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
