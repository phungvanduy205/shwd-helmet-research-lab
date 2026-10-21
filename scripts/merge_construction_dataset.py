"""Copy immutable SHWD and curated construction examples into one YOLO dataset."""
import argparse
import collections
import hashlib
import json
import math
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'datasets/shwd_yolo_v1'
EXTRA = ROOT / 'datasets/helmet_construction_supplement_v1'
OUT = ROOT / 'datasets/shwd_construction_v2'
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png'}
EXPECTED = {'train': 4893, 'val': 1205, 'test': 1514}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=True)+'\n', encoding='utf-8')


def boxes(path):
    counts = collections.Counter()
    for n, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        try:
            c, x, y, w, h = map(float, line.split())
            assert c in (0, 1) and all(math.isfinite(v) for v in (x, y, w, h))
            assert w > 0 and h > 0
            assert -1e-6 <= x-w/2 < x+w/2 <= 1+1e-6
            assert -1e-6 <= y-h/2 < y+h/2 <= 1+1e-6
        except (ValueError, AssertionError) as exc:
            raise ValueError(f'Invalid YOLO row {path}:{n}: {line}') from exc
        counts[int(c)] += 1
    return counts


def verify(folder=OUT):
    manifest = json.loads((folder / 'source-manifest.json').read_text())
    counts, instances = collections.Counter(), collections.Counter()
    for r in manifest:
        counts[r['split']] += 1
        for kind in ('image', 'label'):
            target = folder / r[kind]
            source = ROOT / r['source_'+kind]
            if target.is_symlink() or target.stat().st_nlink != 1:
                raise ValueError(f'Expected independent physical copy: {target}')
            if digest(target) != r[kind+'_sha256'] or digest(source) != r[kind+'_sha256']:
                raise ValueError(f'Source or destination hash mismatch: {target}')
        instances.update(boxes(folder / r['label']))
    if dict(counts) != EXPECTED:
        raise ValueError(f'Unexpected split counts: {counts}')
    for split in EXPECTED:
        for kind, suffixes in [('image', IMAGE_EXTENSIONS), ('label', {'.txt'})]:
            directory = folder / ('images' if kind == 'image' else 'labels') / split
            actual = {p.relative_to(folder).as_posix() for p in directory.iterdir() if p.suffix.lower() in suffixes}
            expected = {r[kind] for r in manifest if r['split'] == split}
            if actual != expected:
                raise ValueError(f'Unexpected files in {directory}')
    result = {'status': 'PASS', 'images': sum(counts.values()), 'splits': dict(counts),
              'class_boxes': dict(instances), 'physical_copies': True,
              'all_source_and_destination_hashes_match': True,
              'original_validation_test_preserved': True,
              'additional_major_head_occlusion_cases_verified': 0,
              'head_occlusion_coverage': 'INSUFFICIENT', 'retrained': False}
    save(folder / 'validation.json', result)
    return result


def build():
    staging = OUT.with_name(OUT.name+'.building')
    if OUT.exists() or staging.exists():
        raise FileExistsError('Output/staging exists; refusing overwrite. Use --verify for an existing export.')
    manifest = []
    for split in EXPECTED:
        for part in ('images', 'labels'):
            (staging / part / split).mkdir(parents=True)
        seen = set()
        for source in ([BASE, EXTRA] if split == 'train' else [BASE]):
            image_dir = source / 'images' / split
            images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
            labels = {p.stem for p in (source / 'labels' / split).glob('*.txt')}
            if {p.stem for p in images} != labels:
                raise ValueError(f'Unpaired images/labels: {source} {split}')
            for image in images:
                if image.stem in seen:
                    raise ValueError(f'Filename collision: {image.stem}')
                seen.add(image.stem)
                label = source / 'labels' / split / (image.stem+'.txt')
                boxes(label)
                row = {'split': split, 'source': 'SHWD' if source == BASE else 'SH17 construction subset'}
                for kind, src in [('image', image), ('label', label)]:
                    rel = Path('images' if kind == 'image' else 'labels') / split / src.name
                    row[kind], row['source_'+kind] = rel.as_posix(), src.relative_to(ROOT).as_posix()
                    row[kind+'_sha256'] = digest(src)
                    shutil.copyfile(src, staging / rel)
                manifest.append(row)
        print(f'Copied {split}: {len(seen)} images and labels', flush=True)
    save(staging / 'source-manifest.json', manifest)
    shutil.copyfile(EXTRA / 'manifest.json', staging / 'supplement-provenance.json')
    shutil.copyfile(EXTRA / 'bao-cao-du-lieu-bo-sung.md', staging / 'supplement-report.md')
    shutil.copyfile(ROOT / 'docs/supplemental-data-research/head-occlusion-requirements.md', staging / 'head-occlusion-requirements.md')
    (staging / 'data.yaml').write_text('path: '+json.dumps(OUT.as_posix(), ensure_ascii=True)+
        '\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: hat\n  1: person\n', encoding='utf-8')
    result = verify(staging)
    save(staging / 'quality-report.json', {**result, 'base_images': 7542, 'supplement_images': 70,
         'class_semantics': {'0': 'worn safety helmet', '1': 'head without safety helmet; NOT full body'},
         'supplement_license': 'SH17 CC BY-NC-SA 4.0 plus source Pexels conditions',
         'source_integrity': 'SHA256 checked for every source image and label',
         'evaluation': 'Original SHWD val/test copied unchanged; no new independent occlusion benchmark',
         'annotation_review': 'Supplement AI visual review; no independent human review',
         'heldout_user_case_in_training': False})
    (staging / 'README.md').write_text(
        '# SHWD + construction supplement v2\n\n'
        'One physical dataset: train4893, val1205, test1514; total7612 images.\n'
        'Class0 hat=worn safety helmet; class1 person=head without safety helmet, NOT full body.\n'
        'Use data.yaml for NEW experiments; no retraining is performed by this export.\n'
        'Original val/test and all original image/label bytes are unchanged.\n'
        '70 supplemental construction examples are AI reviewed; independent human review pending.\n'
        'Object-covering-head coverage is INSUFFICIENT; no notebook-error fix is claimed.\n'
        'Read head-occlusion-requirements.md and supplement-report.md.\n'
        'Provenance: source-manifest.json, supplement-provenance.json.\n'
        'SHA and pair validation: validation.json.\n'
        'SH17 license CC BY-NC-SA4.0 plus Pexels image conditions; original SHWD source terms also apply.\n'
        'Verify: .venv/Scripts/python.exe -X utf8 scripts/merge_construction_dataset.py --verify\n', encoding='utf-8')
    staging.rename(OUT)
    return verify()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    print(json.dumps(verify() if args.verify else build(), indent=2))
