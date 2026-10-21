"""Download SH17 construction candidates for explicit visual review.

Source annotations are proposals until explicitly accepted in review.json.
The original SHWD data and all model artifacts are read-only inputs.
"""
import argparse
import collections
import concurrent.futures
import hashlib
import json
import random
import shutil
import time
from pathlib import Path

import requests
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets/supplement_sources/sh17"
WORK = ROOT / "datasets/supplement_sources/curation_construction_v1"
HF = "https://huggingface.co/datasets/fathansanum/SH-17-Dataset/resolve/main/SH17-dataset-1/"

# The mirror renumbered numeric names in lexical order: 0,1,10,...,9.
# Verified against original Kaggle label geometry, not COCO category names.
HELMET, HEAD = 3, 5

def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def related(h, m):
    x, y, w, z = h
    a, b, c, d = m
    overlap = max(0, min(x+w, a+c)-max(x, a))
    return (overlap / min(w, c) > .35 and b-.2*d <= y+z/2 <= b+d+1.3*z)


def proposals(image, annotations):
    heads = [a for a in annotations if a['category_id'] == HEAD]
    helmets = [a for a in annotations if a['category_id'] == HELMET]
    if not heads or len(heads) > 5:
        return None
    if any(min(a['bbox'][2:]) < 18 for a in heads + helmets):
        return None
    if any(not any(related(h['bbox'], m['bbox']) for h in heads) for m in helmets):
        return None  # Detached helmets and uncertain associations require a separate review.
    result = []
    for a in helmets:
        result.append({'class': 0, 'bbox': a['bbox'], 'source_annotation_id': a['id']})
    for a in heads:
        if not any(related(a['bbox'], m['bbox']) for m in helmets):
            result.append({'class': 1, 'bbox': a['bbox'], 'source_annotation_id': a['id']})
    return result


def construction():
    """Prioritize workwear/tools; visual review must still confirm a construction site."""
    data = json.loads((SOURCE / 'train/_annotations.coco.json').read_text())
    by_image = collections.defaultdict(list)
    for a in data['annotations']:
        by_image[a['image_id']].append(a)
    pools = {False: [], True: []}
    rng = random.Random(20261020)
    for i in data['images']:
        annotations = by_image[i['id']]
        cats = {a['category_id'] for a in annotations}
        labels = proposals(i, annotations)
        if not labels or 6 in cats:
            continue
        positive = any(a['class'] == 0 for a in labels)
        if not positive and not cats.intersection({8, 9, 15, 17}):
            continue
        score = 5*(9 in cats) + 2*(15 in cats) + (17 in cats) + (7 in cats) + (14 in cats)
        pools[positive].append((score, rng.random(), i, labels))
    candidates = []
    for positive, limit in [(False, 120), (True, 80)]:
        for _, _, i, labels in sorted(pools[positive], key=lambda x: (-x[0], x[1]))[:limit]:
            candidates.append({'id': 'sh17_'+str(i['id']), 'source': 'SH17',
                'group': 'sh17:'+i['extra']['name'], 'original_name': i['extra']['name'],
                'source_image_id': i['id'], 'url': HF+'train/'+i['file_name'], 'labels': labels,
                'license': 'CC BY-NC-SA 4.0; source Pexels conditions also apply',
                'source_page': 'https://github.com/ahmadmughees/SH17dataset'})
    write_json(WORK/'candidates.json', candidates)
    print('Construction candidates requiring visual confirmation:', len(candidates), flush=True)


def fetch_one(item):
    path = WORK / 'images' / (item['id'] + '.jpg')
    if path.exists():
        Image.open(path).verify()
        return
    old = ROOT / 'datasets/supplement_sources/curation_v1/images' / path.name
    if old.exists():
        shutil.copyfile(old, path)
        return
    cached = next((SOURCE / 'preview').glob(item['url'].split('/')[-1]), None) if item['source'] == 'SH17' else None
    if cached:
        shutil.copyfile(cached, path)
        return
    for attempt in range(4):
        try:
            r = requests.get(item['url'], timeout=60)
            r.raise_for_status()
            Image.open(__import__('io').BytesIO(r.content)).verify()
            path.write_bytes(r.content)
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def fetch():
    items = json.loads((WORK / 'candidates.json').read_text())
    (WORK / 'images').mkdir(parents=True, exist_ok=True)
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futures = {ex.submit(fetch_one, i): i for i in items}
        for n, f in enumerate(concurrent.futures.as_completed(futures), 1):
            try:
                f.result()
            except Exception as e:
                errors.append({'id': futures[f]['id'], 'error': str(e)})
            if n % 20 == 0:
                print('Downloaded', n, '/', len(items), flush=True)
    write_json(WORK / 'download-errors.json', errors)
    print('Failures:', len(errors), flush=True)


def sheets():
    items = json.loads((WORK / 'candidates.json').read_text())
    review_path = WORK / 'review.json'
    review = json.loads(review_path.read_text()) if review_path.exists() else {}
    out = WORK / 'sheets'
    out.mkdir(exist_ok=True)
    for start in range(0, len(items), 16):
        sheet = Image.new('RGB', (1600, 1760), 'white')
        draw = ImageDraw.Draw(sheet)
        for idx, item in enumerate(items[start:start+16]):
            path = WORK / 'images' / (item['id'] + '.jpg')
            if not path.exists():
                continue
            im = Image.open(path).convert('RGB')
            labels = review.get(item['id'], {}).get('labels', item['labels'])
            d = ImageDraw.Draw(im)
            for n, a in enumerate(labels):
                x, y, w, h = a['bbox']
                c = '#ff3030' if a['class'] == 0 else '#00ff30'
                d.rectangle((x, y, x+w, y+h), outline=c, width=max(2, im.width//250))
                d.text((x, y), str(n), fill=c, stroke_width=1, stroke_fill='black')
            im.thumbnail((398, 408))
            x, y = (idx % 4)*400, (idx//4)*440
            sheet.paste(im, (x, y+28))
            draw.text((x+2, y+2), f"{start+idx}: {item['id']} {review.get(item['id'], {}).get('status', 'PENDING')}", fill='black')
        sheet.save(out / f'page-{start//16:02}.jpg', quality=92)
    print('Review sheets:', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['construction', 'fetch', 'sheets'])
    args = parser.parse_args()
    globals()[args.stage]()
