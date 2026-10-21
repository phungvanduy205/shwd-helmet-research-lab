"""Check persisted export labels, source separation and evaluation lists."""
import collections
import hashlib
import json
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'datasets/helmet_construction_supplement_v1'


def verify():
    manifest = json.loads((OUT / 'manifest.json').read_text())
    expected = {r['id'] for r in manifest}
    assert {p.stem for p in (OUT / 'images/train').glob('*.jpg')} == expected
    assert {p.stem for p in (OUT / 'labels/train').glob('*.txt')} == expected
    counts = collections.Counter()
    for r in manifest:
        p = OUT / 'images/train' / (r['id'] + '.jpg')
        assert hashlib.sha256(p.read_bytes()).hexdigest() == r['sha256']
        assert r['source'] == 'SH17' and r['split'] == 'train'
        assert r['review']['status'] == 'accepted'
        assert 'construction_site' in r['review']['tags']
        with Image.open(p) as im:
            assert im.size == (r['width'], r['height'])
            im.verify()
        lines = (OUT / 'labels/train' / (r['id'] + '.txt')).read_text().splitlines()
        assert len(lines) == len(r['labels']) and lines
        for line, annotation in zip(lines, r['labels']):
            c, *box = line.split()
            x, y, w, h = map(float, box)
            assert int(c) == annotation['class'] and c in ('0', '1')
            assert w > 0 and h > 0
            assert -1e-7 <= x-w/2 < x+w/2 <= 1+1e-7
            assert -1e-7 <= y-h/2 < y+h/2 <= 1+1e-7
            counts[c] += 1
    combined = yaml.safe_load((OUT / 'combined-shwd.yaml').read_text(encoding='utf-8'))
    split_paths = {}
    for split, expected_count in [('train', 4823+len(manifest)), ('val', 1205), ('test', 1514)]:
        paths = (OUT / combined[split]).read_text(encoding='utf-8').splitlines()
        assert len(paths) == expected_count and len(set(paths)) == expected_count
        assert all(Path(p).is_file() for p in paths)
        assert all(Path(p.replace('/images/', '/labels/')).with_suffix('.txt').is_file() for p in paths)
        if split != 'train':
            original = {p.resolve().as_posix() for p in (ROOT / 'datasets/shwd_yolo_v1/images' / split).iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}}
            assert set(paths) == original
        split_paths[split] = set(paths)
    assert not split_paths['train'] & split_paths['val']
    assert not split_paths['train'] & split_paths['test']
    own = yaml.safe_load((OUT / 'data.yaml').read_text(encoding='utf-8'))
    assert Path(own['val']).is_dir() and Path(own['test']).is_dir()
    case = ROOT / 'docs/model-quality/notebook-20261020/camera-crop.png'
    case_hash = hashlib.sha256(case.read_bytes()).hexdigest()
    assert case_hash not in {r['sha256'] for r in manifest}
    result = {'status': 'PASS', 'images': len(manifest), 'class_boxes': dict(counts),
              'combined_images': {k: len(v) for k, v in split_paths.items()},
              'original_val_test_lists_unchanged': True,
              'heldout_case_sha256': case_hash, 'heldout_case_in_supplement': False}
    (OUT / 'validation.json').write_text(json.dumps(result, indent=2)+'\n')
    # A compact, representative construction-only preview, with persisted labels.
    preferred = ['sh17_4192', 'sh17_4097', 'sh17_3987', 'sh17_3831',
                 'sh17_2976', 'sh17_4204', 'sh17_4213', 'sh17_5265',
                 'sh17_2016', 'sh17_5424', 'sh17_4544', 'sh17_372']
    lookup = {r['id']: r for r in manifest}
    sheet = Image.new('RGB', (1280, 1020), 'white')
    for j, name in enumerate(preferred):
        r = lookup[name]
        im = Image.open(OUT / 'images/train' / (name+'.jpg')).convert('RGB')
        d = ImageDraw.Draw(im)
        for a in r['labels']:
            x, y, w, h = a['bbox']
            d.rectangle((x, y, x+w, y+h), outline='red' if a['class'] == 0 else 'lime', width=3)
        sheet.paste(im.resize((320, 320)), (j%4*320, j//4*340+20))
        ImageDraw.Draw(sheet).text((j%4*320+2, j//4*340+2), name, fill='black')
    sheet.save(OUT / 'construction-preview.jpg', quality=92)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    verify()
