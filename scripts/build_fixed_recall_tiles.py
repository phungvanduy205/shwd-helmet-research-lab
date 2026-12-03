"""Build train-only 640px tiles while preserving the frozen Val/Test bytes."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.recall_tile_geometry import tile_windows, transform_labels


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_labels(path: Path):
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5:
            raise ValueError(f'Invalid label line: {path}: {line}')
        rows.append((int(fields[0]), *(float(v) for v in fields[1:])))
    return rows


def write_yolo(path: Path, rows):
    path.write_text(''.join(f'{c} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n' for c, x, y, w, h in rows), encoding='utf-8')


def copy_pair(src_root: Path, dst_root: Path, split: str, stem: str):
    matches = [p for p in (src_root / 'images' / split).glob(f'{stem}.*')
               if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}]
    if len(matches) != 1:
        raise FileNotFoundError(f'Expected one image for {split}/{stem}, found {len(matches)}')
    src_img = matches[0]
    src_lbl = src_root / 'labels' / split / f'{stem}.txt'
    dst_img = dst_root / 'images' / split / src_img.name
    dst_lbl = dst_root / 'labels' / split / src_lbl.name
    dst_img.parent.mkdir(parents=True, exist_ok=True)
    dst_lbl.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_img, dst_img)
    shutil.copyfile(src_lbl, dst_lbl)
    return dst_img, dst_lbl


def build(source: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    source = source.resolve()
    output.mkdir(parents=True)
    records = []
    split_counts = {}
    for split in ('val', 'test'):
        files = sorted(p for p in (source / 'images' / split).iterdir()
                       if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'})
        for image_path in files:
            stem = image_path.stem
            dst_img, dst_lbl = copy_pair(source, output, split, stem)
            records.append({'id': stem, 'split': split, 'synthetic': False,
                            'source_group': f'{split}:{stem}',
                            'image': str(dst_img.relative_to(output)).replace('\\', '/'),
                            'label': str(dst_lbl.relative_to(output)).replace('\\', '/'),
                            'sha256': sha256(dst_img), 'label_sha256': sha256(dst_lbl)})
        split_counts[split] = len(files)

    train_files = sorted(p for p in (source / 'images' / 'train').iterdir()
                         if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'})
    tile_count = 0
    for image_path in train_files:
        stem = image_path.stem
        src_label = source / 'labels' / 'train' / f'{stem}.txt'
        src_img, dst_label = copy_pair(source, output, 'train', stem)
        records.append({'id': stem, 'split': 'train', 'synthetic': False,
                        'source_group': f'train:{stem}',
                        'image': str(src_img.relative_to(output)).replace('\\', '/'),
                        'label': str(dst_label.relative_to(output)).replace('\\', '/'),
                        'sha256': sha256(src_img), 'label_sha256': sha256(dst_label)})
        with Image.open(image_path) as image:
            width, height = image.size
            labels = read_labels(src_label)
            for index, window in enumerate(tile_windows(width, height, 640, .20)):
                transformed = transform_labels(labels, width, height, window, context=4)
                if not transformed:
                    continue
                left, top, right, bottom = window
                tile_id = f'{stem}__tile_{index:03d}'
                tile_img = output / 'images' / 'train' / f'{tile_id}.jpg'
                tile_lbl = output / 'labels' / 'train' / f'{tile_id}.txt'
                image.crop((left, top, right, bottom)).convert('RGB').save(tile_img, quality=95)
                write_yolo(tile_lbl, transformed)
                records.append({'id': tile_id, 'split': 'train', 'synthetic': True,
                                'parent_id': stem, 'source_group': f'train:{stem}',
                                'window_xyxy': [left, top, right, bottom],
                                'image': str(tile_img.relative_to(output)).replace('\\', '/'),
                                'label': str(tile_lbl.relative_to(output)).replace('\\', '/'),
                                'sha256': sha256(tile_img), 'label_sha256': sha256(tile_lbl)})
                tile_count += 1
    split_counts['train_original'] = len(train_files)
    split_counts['train_tiles'] = tile_count
    manifest_bytes = (json.dumps(records, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    (output / 'manifest.json').write_bytes(manifest_bytes)
    (output / 'data.yaml').write_text(
        f'path: {output.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n'
        'nc: 2\nnames:\n  0: hat\n  1: person\n', encoding='utf-8')
    summary = {'status': 'train_tiles_ready_for_review', 'source_dataset': str(source),
               'tile_size': 640, 'overlap': .20, 'boundary_context_px': 4,
               'split_counts': split_counts, 'total_records': len(records),
               'manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
               'val_test_frozen': True, 'active_model_changed': False,
               'limitations': ['Tiles are derived, not new external images.',
                               'No visual annotation completeness review performed.',
                               'No training or quality claim made by this builder.']}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.output), indent=2))
