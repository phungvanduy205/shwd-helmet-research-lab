"""Generic immutable expansion dataset builder CLI and library.

Builds YOLO expansion datasets by combining a preserved base dataset with
validated candidate additions under strict deduplication (SHA256, RGB hash,
63-bit DCT pHash normal/mirror) and leak-free connected component group splitting.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
SAFE_ID_PATTERN = re.compile(r'^[A-Za-z0-9_\-]+$')


class DisjointSet:
    """Disjoint Set Union (DSU) with deterministic root selection."""

    def __init__(self) -> None:
        self.parent: Dict[str, str] = {}

    def find(self, item: str) -> str:
        if item not in self.parent:
            self.parent[item] = item
            return item
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, a: str, b: str) -> None:
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a != root_b:
            if root_a < root_b:
                self.parent[root_b] = root_a
            else:
                self.parent[root_a] = root_b


def parse_yolo_label(path: Path, allow_empty: bool = False) -> List[Dict[str, Any]]:
    """Parse and validate a YOLO text label file.

    Rejects missing files, malformed rows, non-finite coords,
    invalid/bool classes, and out-of-bounds boxes. Rejects empty labels
    unless allow_empty=True (allowed only for base background images).
    """
    if not path.is_file():
        raise ValueError(f'Label file not found: {path}')
    text = path.read_text(encoding='utf-8', errors='strict')
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        if allow_empty:
            return []
        raise ValueError(f'Empty label file: {path}')

    boxes: List[Dict[str, Any]] = []
    for line_idx, line in enumerate(lines, 1):
        tokens = line.split()
        if len(tokens) != 5:
            raise ValueError(f'Malformed label line {line_idx} (expected 5 tokens): {line}')
        c_token, *coord_tokens = tokens
        if c_token not in ('0', '1'):
            raise ValueError(f"Invalid class '{c_token}' on line {line_idx}; expected 0 or 1")
        c = int(c_token)
        try:
            x, y, w, h = (float(v) for v in coord_tokens)
        except ValueError as exc:
            raise ValueError(f'Non-numeric coordinate on line {line_idx}: {line}') from exc

        if not all(math.isfinite(v) for v in (x, y, w, h)):
            raise ValueError(f'Non-finite coordinate on line {line_idx}: {line}')
        if w <= 0.0 or h <= 0.0:
            raise ValueError(f'Non-positive dimension w={w}, h={h} on line {line_idx}')

        eps = 1e-6
        x1 = x - w / 2.0
        x2 = x + w / 2.0
        y1 = y - h / 2.0
        y2 = y + h / 2.0

        if not (-eps <= x1 < x2 <= 1.0 + eps and -eps <= y1 < y2 <= 1.0 + eps):
            raise ValueError(f'Bounding box out of bounds [{x1:.4f}, {y1:.4f}, {x2:.4f}, {y2:.4f}] on line {line_idx}')
        if not (-eps <= x <= 1.0 + eps and -eps <= y <= 1.0 + eps):
            raise ValueError(f'Center out of bounds ({x:.4f}, {y:.4f}) on line {line_idx}')

        boxes.append({'class': c, 'bbox': [x, y, w, h]})
    return boxes


def compute_fingerprint(path: Path) -> Dict[str, Any]:
    """Compute SHA256, full decoded RGB hash with dimensions, and 63-bit DCT pHash (normal + mirror)."""
    blob = path.read_bytes()
    sha256 = hashlib.sha256(blob).hexdigest()

    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            rgb_im = im.convert('RGB')
            w, h = rgb_im.size
            if w <= 0 or h <= 0:
                raise ValueError(f'Invalid image dimensions {w}x{h}: {path}')
            rgb_raw = rgb_im.tobytes()
            rgb_header = f'{w}x{h}:'.encode('ascii')
            rgb_hash = hashlib.sha256(rgb_header + rgb_raw).hexdigest()

            gray_im = im.convert('L')
            small = np.array(gray_im.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    except Exception as exc:
        raise ValueError(f'Failed to decode image {path}: {exc}') from exc

    # 63-bit DCT pHash normal
    dct = cv2.dct(small)[:8, :8].flatten()[1:]
    bits = dct > np.median(dct)
    phash = int.from_bytes(np.packbits(bits).tobytes(), 'big')

    # 63-bit DCT pHash horizontal mirror
    small_m = np.ascontiguousarray(np.fliplr(small))
    dct_m = cv2.dct(small_m)[:8, :8].flatten()[1:]
    bits_m = dct_m > np.median(dct_m)
    phash_mirror = int.from_bytes(np.packbits(bits_m).tobytes(), 'big')

    return {
        'path': path.resolve().as_posix(),
        'sha256': sha256,
        'rgb_hash': rgb_hash,
        'phash': phash,
        'phash_mirror': phash_mirror,
        'width': w,
        'height': h,
        'bytes': len(blob),
    }


def is_near_duplicate(fp1: Dict[str, Any], fp2: Dict[str, Any], threshold: int = 8) -> Tuple[bool, Optional[str]]:
    """Check duplicate via SHA256, RGB hash, and 63-bit DCT pHash (normal and horizontal mirror)."""
    if fp1['sha256'] == fp2['sha256']:
        return True, 'sha256'
    if fp1['rgb_hash'] == fp2['rgb_hash']:
        return True, 'rgb_hash'

    d_norm = (fp1['phash'] ^ fp2['phash']).bit_count()
    if d_norm <= threshold:
        return True, f'phash_normal_dist_{d_norm}'

    d_mirr1 = (fp1['phash_mirror'] ^ fp2['phash']).bit_count()
    if d_mirr1 <= threshold:
        return True, f'phash_mirror_dist_{d_mirr1}'

    d_mirr2 = (fp1['phash'] ^ fp2['phash_mirror']).bit_count()
    if d_mirr2 <= threshold:
        return True, f'phash_mirror_dist_{d_mirr2}'

    return False, None


def validate_candidate_metadata(rec: Any) -> Tuple[bool, Optional[str]]:
    """Validate JSON record schema and metadata types."""
    if not isinstance(rec, dict):
        return False, 'Candidate record is not a dictionary'

    required_keys = ['id', 'image', 'label', 'group', 'construction_site', 'review_status', 'provenance', 'review_method']
    missing = [k for k in required_keys if k not in rec]
    if missing:
        return False, f'Missing required metadata keys: {missing}'

    cid = rec.get('id')
    if not isinstance(cid, str) or not SAFE_ID_PATTERN.match(cid):
        return False, f'Invalid or unsafe candidate id: {cid}'

    if rec.get('construction_site') is not True:
        return False, 'Field construction_site must be boolean true'

    if rec.get('review_status') != 'accepted':
        return False, f"review_status must be 'accepted', got: {rec.get('review_status')}"

    valid_methods = ('upstream_annotations_visual_ai', 'manual_human')
    if rec.get('review_method') not in valid_methods:
        return False, f'review_method must be one of {valid_methods}, got: {rec.get("review_method")}'

    prov = rec.get('provenance')
    if not isinstance(prov, dict) or not prov.get('source_url') or not prov.get('license'):
        return False, 'provenance must be a dict containing non-empty source_url and license'

    grp = rec.get('group')
    if not isinstance(grp, str) or not grp.strip():
        return False, 'group must be a non-empty string'

    if 'subtypes' in rec and not isinstance(rec['subtypes'], list):
        return False, 'optional subtypes field must be a list'

    return True, None


def collect_heldout_fingerprints(heldout_paths: List[Path]) -> List[Dict[str, Any]]:
    """Collect fingerprints for all heldout files or directory trees."""
    fps: List[Dict[str, Any]] = []
    for hp in heldout_paths:
        if not hp.exists():
            raise FileNotFoundError(f'Heldout reference not found: {hp}')
        if hp.is_file():
            if hp.suffix.lower() in IMAGE_EXTENSIONS:
                fps.append(compute_fingerprint(hp))
        elif hp.is_dir():
            for p in sorted(hp.rglob('*')):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                    fps.append(compute_fingerprint(p))
    return fps


def assign_group_splits(
    components: List[Dict[str, Any]],
    target: int,
    seed: int,
) -> Tuple[Dict[str, List[Dict[str, Any]]], int, int]:
    """Deterministically partition connected components ~70/15/15 into train, val, test.

    Enforces all splits nonempty and class 0/1 represented, or raises ValueError.
    Returns (split_map, selected_count, shortfall).
    """
    comps = list(components)
    comps.sort(key=lambda c: str(c['id']))
    rng = random.Random(seed)
    rng.shuffle(comps)

    selected: List[Dict[str, Any]] = []
    total_selected = 0
    for comp in comps:
        if total_selected + comp['count'] <= target:
            selected.append(comp)
            total_selected += comp['count']

    shortfall = target - total_selected
    if len(selected) < 3:
        raise ValueError(f'Insufficient connected components ({len(selected)}) to form 3 non-empty splits')

    t_val = max(1, round(total_selected * 0.15))
    t_test = max(1, round(total_selected * 0.15))
    t_train = total_selected - t_val - t_test
    if t_train < 1:
        raise ValueError(f'Additions count {total_selected} insufficient to populate train, val, and test')

    target_counts = {'train': t_train, 'val': t_val, 'test': t_test}
    splits: Dict[str, List[Dict[str, Any]]] = {'train': [], 'val': [], 'test': []}
    split_counts = {'train': 0, 'val': 0, 'test': 0}
    split_c0 = {'train': 0, 'val': 0, 'test': 0}
    split_c1 = {'train': 0, 'val': 0, 'test': 0}

    pool = list(selected)
    # Phase 1: ensure class 0 and 1 representation for val, test, train
    for s in ('val', 'test', 'train'):
        if split_c0[s] == 0:
            idx = next((i for i, c in enumerate(pool) if c['class0'] > 0), None)
            if idx is not None:
                c = pool.pop(idx)
                splits[s].append(c)
                split_counts[s] += c['count']
                split_c0[s] += c['class0']
                split_c1[s] += c['class1']

        if split_c1[s] == 0:
            idx = next((i for i, c in enumerate(pool) if c['class1'] > 0), None)
            if idx is not None:
                c = pool.pop(idx)
                splits[s].append(c)
                split_counts[s] += c['count']
                split_c0[s] += c['class0']
                split_c1[s] += c['class1']

        if len(splits[s]) == 0 and pool:
            c = pool.pop(0)
            splits[s].append(c)
            split_counts[s] += c['count']
            split_c0[s] += c['class0']
            split_c1[s] += c['class1']

    # Phase 2: assign remaining components to split with highest deficit
    for c in pool:
        best_s = min(('train', 'val', 'test'), key=lambda s: (split_counts[s] / target_counts[s], split_counts[s]))
        splits[best_s].append(c)
        split_counts[best_s] += c['count']
        split_c0[best_s] += c['class0']
        split_c1[best_s] += c['class1']

    # Phase 3: validation
    for s in ('train', 'val', 'test'):
        if len(splits[s]) == 0:
            raise ValueError(f'Split {s} is empty')
        if split_c0[s] == 0:
            raise ValueError(f'Split {s} lacks class 0 (hat) representation')
        if split_c1[s] == 0:
            raise ValueError(f'Split {s} lacks class 1 (person/nonhelmet) representation')

    return splits, total_selected, shortfall


def build_expansion_dataset(
    base_path: Path,
    manifest_path: Path,
    output_path: Path,
    target: int = 1000,
    seed: int = 42,
    heldout_paths: Optional[List[Path]] = None,
) -> Dict[str, Any]:
    """Execute full dataset expansion build with staging, copying, and dedup verification."""
    heldout_paths = heldout_paths or []
    if isinstance(target, bool) or target < 3:
        raise ValueError('Target must be at least 3 images')
    staging_path = output_path.parent / f'{output_path.name}.staging'
    if output_path.exists() or staging_path.exists():
        raise FileExistsError(f'Output {output_path} or staging {staging_path} already exists; refusing overwrite')

    # Step 1: Ingest and verify base dataset
    base_records = []
    base_fingerprints = []
    for split in ('train', 'val', 'test'):
        img_dir = base_path / 'images' / split
        lbl_dir = base_path / 'labels' / split
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            raise FileNotFoundError(f'Missing base split directories: {split}')
        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        if not imgs:
            raise ValueError(f'Base split has no images: {split}')
        for img in imgs:
            lbl = lbl_dir / f'{img.stem}.txt'
            boxes = parse_yolo_label(lbl, allow_empty=True)
            fp = compute_fingerprint(img)
            c_counts = collections.Counter(b['class'] for b in boxes)
            rec = {
                'id': img.stem,
                'split': split,
                'is_new': False,
                'image_path': img,
                'label_path': lbl,
                'label_sha256': hashlib.sha256(lbl.read_bytes()).hexdigest(),
                'group': f'base_{split}_{img.stem}',
                'provenance': {'source': 'base_dataset'},
                'fp': fp,
                'class_counts': {0: c_counts[0], 1: c_counts[1]},
            }
            base_records.append(rec)
            base_fingerprints.append(fp)

    # Step 2: Ingest heldout references
    heldout_fingerprints = collect_heldout_fingerprints(heldout_paths)
    ref_fingerprints = base_fingerprints + heldout_fingerprints
    ref_sha_map = {r['sha256']: r for r in ref_fingerprints}
    ref_rgb_map = {r['rgb_hash']: r for r in ref_fingerprints}

    # Step 3: Validate candidate metadata & labels
    raw_candidates = json.loads(manifest_path.read_text(encoding='utf-8'))
    if not isinstance(raw_candidates, list):
        raise ValueError('Candidate manifest must be a JSON list')

    exclusions: List[Dict[str, Any]] = []
    valid_candidates: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()

    for rec in raw_candidates:
        cid = rec.get('id', 'unknown') if isinstance(rec, dict) else 'unknown'
        ok, reason = validate_candidate_metadata(rec)
        if not ok:
            exclusions.append({'id': cid, 'reason': f'metadata_invalid: {reason}'})
            continue

        if cid in seen_ids:
            exclusions.append({'id': cid, 'reason': 'duplicate_id_in_manifest'})
            continue
        seen_ids.add(cid)

        img_path = Path(rec['image'])
        lbl_path = Path(rec['label'])
        if not img_path.is_file():
            exclusions.append({'id': cid, 'reason': f'image_file_not_found: {img_path}'})
            continue

        try:
            boxes = parse_yolo_label(lbl_path, allow_empty=False)
            fp = compute_fingerprint(img_path)
        except Exception as exc:
            exclusions.append({'id': cid, 'reason': f'validation_error: {exc}'})
            continue

        c_counts = collections.Counter(b['class'] for b in boxes)
        valid_candidates.append({
            'id': cid,
            'image': img_path.resolve().as_posix(),
            'label': lbl_path.resolve().as_posix(),
            'label_sha256': hashlib.sha256(lbl_path.read_bytes()).hexdigest(),
            'group': rec['group'],
            'provenance': rec['provenance'],
            'review_method': rec['review_method'],
            'subtypes': rec.get('subtypes', []),
            'fp': fp,
            'boxes': boxes,
            'class_counts': {0: c_counts[0], 1: c_counts[1]},
        })

    # Step 4: Compare candidates against Base + Heldout
    tied_groups: Set[str] = set()
    base_heldout_overlap_ids: Set[str] = set()

    for cand in valid_candidates:
        fp = cand['fp']
        match_reason = None
        if fp['sha256'] in ref_sha_map:
            match_reason = f"sha256 overlap with reference: {ref_sha_map[fp['sha256']]['path']}"
        elif fp['rgb_hash'] in ref_rgb_map:
            match_reason = f"rgb_hash overlap with reference: {ref_rgb_map[fp['rgb_hash']]['path']}"
        else:
            for ref in ref_fingerprints:
                is_near, detail = is_near_duplicate(fp, ref, threshold=8)
                if is_near:
                    match_reason = f"near_duplicate ({detail}) with reference: {ref['path']}"
                    break

        if match_reason:
            exclusions.append({'id': cand['id'], 'reason': f'overlap_reference: {match_reason}'})
            tied_groups.add(cand['group'])
            base_heldout_overlap_ids.add(cand['id'])

    # Step 5: Candidate-vs-candidate connected components and near-duplicate pruning
    dsu = DisjointSet()
    for cand in valid_candidates:
        dsu.find(cand['group'])

    n_cands = len(valid_candidates)
    for i in range(n_cands):
        c1 = valid_candidates[i]
        for j in range(i + 1, n_cands):
            c2 = valid_candidates[j]
            is_near, _ = is_near_duplicate(c1['fp'], c2['fp'], threshold=8)
            if is_near:
                dsu.union(c1['group'], c2['group'])

    # Conservative rejection: any group connected to a tied group is rejected
    tied_roots = {dsu.find(g) for g in tied_groups}
    candidate_pool: List[Dict[str, Any]] = []
    for cand in valid_candidates:
        if cand['id'] in base_heldout_overlap_ids:
            continue
        if dsu.find(cand['group']) in tied_roots:
            exclusions.append({'id': cand['id'], 'reason': f"group '{cand['group']}' tied to base/heldout overlap"})
            continue
        candidate_pool.append(cand)

    # Remove near duplicates within candidate pool
    retained_for_split: List[Dict[str, Any]] = []
    for cand in candidate_pool:
        dup_match = None
        for ret in retained_for_split:
            is_near, detail = is_near_duplicate(cand['fp'], ret['fp'], threshold=8)
            if is_near:
                dup_match = (ret, detail)
                break
        if dup_match:
            exclusions.append({
                'id': cand['id'],
                'reason': f'candidate_near_duplicate ({dup_match[1]}) of {dup_match[0]["id"]}',
            })
        else:
            retained_for_split.append(cand)

    # Step 6: Form connected components for splitting
    comp_map: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for cand in retained_for_split:
        comp_map[dsu.find(cand['group'])].append(cand)

    components: List[Dict[str, Any]] = []
    for comp_root, items in comp_map.items():
        items.sort(key=lambda x: str(x['id']))
        components.append({
            'id': comp_root,
            'items': items,
            'count': len(items),
            'class0': sum(it['class_counts'][0] for it in items),
            'class1': sum(it['class_counts'][1] for it in items),
        })

    # Step 7: Split assignment
    split_assignments, selected_count, shortfall = assign_group_splits(components, target=target, seed=seed)

    # Step 8: Physical copy to staging sibling
    try:
        for split in ('train', 'val', 'test'):
            (staging_path / 'images' / split).mkdir(parents=True, exist_ok=True)
            (staging_path / 'labels' / split).mkdir(parents=True, exist_ok=True)

        manifest_entries: List[Dict[str, Any]] = []

        # Copy base dataset preserving original files exactly
        for rec in base_records:
            s = rec['split']
            dst_img = staging_path / 'images' / s / rec['image_path'].name
            dst_lbl = staging_path / 'labels' / s / rec['label_path'].name
            shutil.copyfile(rec['image_path'], dst_img)
            shutil.copyfile(rec['label_path'], dst_lbl)

            if dst_img.is_symlink() or dst_lbl.is_symlink():
                raise RuntimeError(f'Physical copy expected, got symlink: {dst_img}')
            if hashlib.sha256(dst_img.read_bytes()).hexdigest() != rec['fp']['sha256']:
                raise RuntimeError(f'Integrity verification failed for base image: {dst_img}')
            if hashlib.sha256(dst_lbl.read_bytes()).hexdigest() != rec['label_sha256']:
                raise RuntimeError(f'Integrity verification failed for base label: {dst_lbl}')

            manifest_entries.append({
                'id': rec['id'],
                'split': s,
                'origin': 'base',
                'is_new': False,
                'image': f'images/{s}/{dst_img.name}',
                'label': f'labels/{s}/{dst_lbl.name}',
                'source_image': rec['image_path'].resolve().as_posix(),
                'source_label': rec['label_path'].resolve().as_posix(),
                'group': rec['group'],
                'provenance': rec['provenance'],
                'sha256': rec['fp']['sha256'],
                'label_sha256': rec['label_sha256'],
                'rgb_hash': rec['fp']['rgb_hash'],
                'phash': hex(rec['fp']['phash']),
                'class_counts': rec['class_counts'],
            })

        # Copy expansion candidates prefixed v4_
        new_class_counts: Dict[str, collections.Counter] = {
            'train': collections.Counter(),
            'val': collections.Counter(),
            'test': collections.Counter(),
        }
        for split, comps in split_assignments.items():
            for comp in comps:
                for cand in comp['items']:
                    ext = Path(cand['image']).suffix
                    new_stem = f"v4_{cand['id']}"
                    dst_img = staging_path / 'images' / split / f'{new_stem}{ext}'
                    dst_lbl = staging_path / 'labels' / split / f'{new_stem}.txt'
                    if dst_img.exists() or dst_lbl.exists():
                        raise FileExistsError(f'Addition collides with an existing output: {new_stem}')
                    shutil.copyfile(cand['image'], dst_img)
                    shutil.copyfile(cand['label'], dst_lbl)

                    if dst_img.is_symlink() or dst_lbl.is_symlink():
                        raise RuntimeError(f'Physical copy expected, got symlink: {dst_img}')
                    if hashlib.sha256(dst_img.read_bytes()).hexdigest() != cand['fp']['sha256']:
                        raise RuntimeError(f'Integrity verification failed for expansion image: {dst_img}')
                    if hashlib.sha256(dst_lbl.read_bytes()).hexdigest() != cand['label_sha256']:
                        raise RuntimeError(f'Integrity verification failed for expansion label: {dst_lbl}')

                    new_class_counts[split][0] += cand['class_counts'][0]
                    new_class_counts[split][1] += cand['class_counts'][1]

                    manifest_entries.append({
                        'id': cand['id'],
                        'split': split,
                        'origin': 'expansion_v4',
                        'is_new': True,
                        'image': f'images/{split}/{dst_img.name}',
                        'label': f'labels/{split}/{dst_lbl.name}',
                        'source_image': cand['image'],
                        'source_label': cand['label'],
                        'group': cand['group'],
                        'provenance': cand['provenance'],
                        'review_method': cand['review_method'],
                        'subtypes': cand['subtypes'],
                        'sha256': cand['fp']['sha256'],
                        'label_sha256': cand['label_sha256'],
                        'rgb_hash': cand['fp']['rgb_hash'],
                        'phash': hex(cand['fp']['phash']),
                        'class_counts': cand['class_counts'],
                    })

        manifest_entries.sort(key=lambda x: (x['split'], x['id']))
        manifest_raw = json.dumps(manifest_entries, indent=2, ensure_ascii=True).encode('utf-8')
        (staging_path / 'manifest.json').write_bytes(manifest_raw)
        manifest_digest = hashlib.sha256(manifest_raw).hexdigest()

        (staging_path / 'exclusions.json').write_text(
            json.dumps(exclusions, indent=2, ensure_ascii=True) + '\n', encoding='utf-8'
        )

        yaml_content = (
            f'path: {output_path.resolve().as_posix()}\n'
            f'train: images/train\n'
            f'val: images/val\n'
            f'test: images/test\n'
            f'names:\n'
            f'  0: hat\n'
            f'  1: person\n'
        )
        (staging_path / 'data.yaml').write_text(yaml_content, encoding='utf-8')

        # Split statistics
        base_split_counts = collections.Counter(r['split'] for r in base_records)
        new_split_counts = {s: sum(len(c['items']) for c in comps) for s, comps in split_assignments.items()}
        combined_split_counts = {s: base_split_counts[s] + new_split_counts[s] for s in ('train', 'val', 'test')}

        base_boxes = collections.Counter()
        for r in base_records:
            base_boxes[0] += r['class_counts'][0]
            base_boxes[1] += r['class_counts'][1]

        new_boxes = collections.Counter()
        for split in ('train', 'val', 'test'):
            new_boxes[0] += new_class_counts[split][0]
            new_boxes[1] += new_class_counts[split][1]

        summary = {
            'splits': {
                'base': dict(base_split_counts),
                'new': new_split_counts,
                'combined': combined_split_counts,
            },
            'class_boxes': {
                'base': dict(base_boxes),
                'new': dict(new_boxes),
                'combined': {0: base_boxes[0] + new_boxes[0], 1: base_boxes[1] + new_boxes[1]},
            },
            'target': target,
            'retained_additions': selected_count,
            'shortfall': shortfall,
            'complete': (shortfall == 0),
            'manifest_digest': manifest_digest,
            'source_hashes': {
                'base_images_count': len(base_records),
                'heldout_images_count': len(heldout_fingerprints),
                'manifest_digest': manifest_digest,
            },
            'near_threshold': 8,
            'review_limits': {
                'phash_heuristic': 'pHash Hamming <= 8 detects near duplicates and horizontal mirror frames; offers no absolute crop guarantee.',
                'review_status': 'All additions verified accepted and tagged with review_method.',
                'historical_anchor': 'Base test set preserved byte-for-byte as historical anchor. No test-based tuning.',
            },
        }
        (staging_path / 'summary.json').write_text(
            json.dumps(summary, indent=2, ensure_ascii=True) + '\n', encoding='utf-8'
        )

        readme_text = (
            f'# Expansion Dataset v4\n\n'
            f'- Base dataset: {base_path.resolve().as_posix()}\n'
            f'- Base test is historical anchor (bytes preserved exactly).\n'
            f'- New additions count: {selected_count} (target {target}, shortfall {shortfall}, complete {shortfall == 0}).\n'
            f'- Splits (base + new): train={combined_split_counts["train"]}, val={combined_split_counts["val"]}, test={combined_split_counts["test"]}.\n'
            f'- Deduplication threshold: pHash <= 8 with horizontal mirror and decoded RGB hash.\n'
            f'- Manifest frozen digest: {manifest_digest}\n'
        )
        (staging_path / 'README.md').write_text(readme_text, encoding='utf-8')

        staging_path.rename(output_path)
        return summary
    except Exception:
        if staging_path.exists():
            shutil.rmtree(staging_path, ignore_errors=True)
        raise


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True, help='Path to base dataset directory')
    parser.add_argument('--manifest', type=Path, required=True, help='Path to candidate JSON manifest')
    parser.add_argument('--output', type=Path, required=True, help='Output dataset directory')
    parser.add_argument('--target', type=int, default=1000, help='Target additions count (default: 1000)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for deterministic split (default: 42)')
    parser.add_argument('--heldout', type=Path, action='append', default=[], help='Heldout path(s) to exclude')
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    summary = build_expansion_dataset(
        base_path=args.base,
        manifest_path=args.manifest,
        output_path=args.output,
        target=args.target,
        seed=args.seed,
        heldout_paths=args.heldout,
    )
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
