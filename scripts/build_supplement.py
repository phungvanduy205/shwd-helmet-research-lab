"""Export explicitly reviewed labels, excluding overlap with any SHWD split."""
import collections
import concurrent.futures
import hashlib
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from prepare_supplement import ROOT, WORK, write_json

BASE = ROOT / 'datasets/shwd_yolo_v1'
OUT = ROOT / 'datasets/helmet_construction_supplement_v1'
EXTENSIONS = {'.jpg', '.jpeg', '.png'}


def signature(path):
    blob = path.read_bytes()
    with Image.open(path) as im:
        im.draft('RGB', (64, 64))
        im = ImageOps.exif_transpose(im).convert('L')
        small = np.array(im.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    dct = cv2.dct(small)[:8, :8].flatten()[1:]
    bits = dct > np.median(dct)
    phash = int.from_bytes(np.packbits(bits).tobytes(), 'big')
    return {'path': path.as_posix(), 'sha256': hashlib.sha256(blob).hexdigest(),
            'phash': phash, 'bytes': len(blob)}


def inventory():
    paths = sorted(p for p in (BASE / 'images').rglob('*') if p.suffix.lower() in EXTENSIONS)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        result = []
        for n, row in enumerate(ex.map(signature, paths), 1):
            result.append(row)
            if n % 1000 == 0:
                print('SHWD signatures', n, '/', len(paths), flush=True)
    labels = {p.relative_to(BASE).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted((BASE / 'labels').rglob('*.txt'))}
    write_json(WORK / 'shwd-fingerprints.json', {'images': result, 'labels': labels})


def label_text(labels, width, height):
    lines = []
    for a in labels:
        c, (x, y, w, h) = a['class'], a['bbox']
        if c not in (0, 1) or any(not math.isfinite(v) for v in (x, y, w, h)):
            raise ValueError('Invalid class or nonfinite bbox')
        # COCO export rounds a box to half pixels; clip only to the image edge.
        x1, y1, x2, y2 = max(0, x), max(0, y), min(width, x+w), min(height, y+h)
        if not (x1 < x2 and y1 < y2):
            raise ValueError('Empty or out-of-frame box')
        vals = [(x1+x2)/2/width, (y1+y2)/2/height, (x2-x1)/width, (y2-y1)/height]
        lines.append(str(c) + ' ' + ' '.join(f'{v:.8f}' for v in vals))
    if not lines:
        raise ValueError('Reviewed examples must contain head annotations')
    return '\n'.join(lines) + '\n'


def build():
    if OUT.exists():
        raise FileExistsError(f'Export already exists; choose a new version: {OUT}')
    candidates = json.loads((WORK / 'candidates.json').read_text())
    reviews = json.loads((WORK / 'review.json').read_text())
    baseline = json.loads((WORK / 'shwd-fingerprints.json').read_text())
    original = baseline['images']
    exact = {r['sha256'] for r in original}
    retained, excluded = [], []
    for item in candidates:
        review = reviews.get(item['id'], {})
        if review.get('status') != 'accepted':
            excluded.append({'id': item['id'], 'reason': review.get('note', 'not reviewed')})
            continue
        path = WORK / 'images' / (item['id']+'.jpg')
        sig = signature(path)
        near = next((r for r in original if (r['phash'] ^ sig['phash']).bit_count() <= 8), None)
        if sig['sha256'] in exact or near:
            excluded.append({'id': item['id'], 'reason': 'exact/perceptual overlap with SHWD',
                'match': near['path'] if near else 'sha256 match'})
            continue
        previous = next((r for r in retained if r['sha256'] == sig['sha256'] or
                         (r['phash'] ^ sig['phash']).bit_count() <= 8), None)
        if previous:
            excluded.append({'id': item['id'], 'reason': 'exact/near duplicate supplement image',
                             'match': previous['id']})
            continue
        with Image.open(path) as im:
            width, height = im.size
        labels = review.get('labels', item['labels'])
        text = label_text(labels, width, height)
        retained.append({**item, **sig, 'review': review, 'labels': labels,
            'width': width, 'height': height, 'split': review.get('split', 'train'),
            'label_text': text})
    assert all(r['split'] == 'train' for r in retained if r['source'] == 'SH17')
    groups = collections.defaultdict(set)
    for r in retained:
        groups[r['group']].add(r['split'])
    assert all(len(s) == 1 for s in groups.values()), 'Source group crossed splits'
    stats = {}
    for split in ['train', 'val', 'test']:
        images = OUT / 'images' / split
        labels = OUT / 'labels' / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        rows = [r for r in retained if r['split'] == split]
        for r in rows:
            shutil.copyfile(r['path'], images / (r['id']+'.jpg'))
            (labels / (r['id']+'.txt')).write_text(r.pop('label_text'), encoding='ascii')
        boxes = collections.Counter(str(a['class']) for r in rows for a in r['labels'])
        stats[split] = {'images': len(rows), 'hat_boxes': boxes['0'], 'nonhelmet_head_boxes': boxes['1'],
            'material_above_head_images': sum('material_above_head' in r['review'].get('tags', []) for r in rows)}
    write_json(OUT / 'manifest.json', retained)
    write_json(OUT / 'excluded.json', excluded)
    import yaml
    own = {'path': OUT.resolve().as_posix(), 'train': 'images/train',
           'val': (BASE / 'images/val').resolve().as_posix(),
           'test': (BASE / 'images/test').resolve().as_posix(), 'names': {0:'hat', 1:'person'}}
    (OUT / 'data.yaml').write_text(yaml.safe_dump(own, allow_unicode=True, sort_keys=False), encoding='utf-8')
    # Lists combine paths without copying or mutating original SHWD files.
    for split in ['train', 'val', 'test']:
        basepaths = sorted(p.resolve().as_posix() for p in (BASE / 'images' / split).iterdir()
                           if p.suffix.lower() in EXTENSIONS)
        extras = sorted(p.resolve().as_posix() for p in (OUT / 'images' / split).glob('*.jpg'))
        if split == 'test':
            extras = []  # Original test remains a separate benchmark.
        (OUT / f'combined-{split}.txt').write_text('\n'.join(basepaths+extras)+'\n', encoding='utf-8')
    combined = {**own, 'train': 'combined-train.txt', 'val': 'combined-val.txt', 'test': 'combined-test.txt'}
    (OUT / 'combined-shwd.yaml').write_text(yaml.safe_dump(combined, allow_unicode=True, sort_keys=False), encoding='utf-8')
    # Confirm byte-for-byte preservation of every original image and label.
    for row in original:
        assert hashlib.sha256(Path(row['path']).read_bytes()).hexdigest() == row['sha256']
    for rel, digest in baseline['labels'].items():
        assert hashlib.sha256((BASE / rel).read_bytes()).hexdigest() == digest
    report = {'candidates_downloaded': len(candidates), 'retained': len(retained),
        'excluded': len(excluded), 'splits': stats, 'original_images_checked': len(original),
        'original_labels_checked': len(baseline['labels']), 'original_byte_integrity': 'PASS',
        'source_groups_crossing_splits': 0, 'phash_hamming_exclusion_threshold': 8,
        'dedup_scope': 'all original SHWD splits plus supplement full-frame SHA256 and 63-bit DCT pHash',
        'dedup_limit': 'Does not guarantee detection of crops, mirrored versions or different poses from same shoot',
        'review': 'AI visual annotation/review; independent human review not performed',
        'supplement_is_train_only': True,
        'evaluation': 'Original SHWD val/test, no new independent construction evaluation set',
        'user_notebook_image_used_for_training': False, 'trained_or_model_fixed': False}
    write_json(OUT / 'quality-report.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['inventory', 'build'])
    args = p.parse_args()
    globals()[args.stage]()
