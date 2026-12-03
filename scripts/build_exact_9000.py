"""Exact 9000 YOLO Dataset Builder CLI and Library for SHWD.

Constructs an exact 9000 image dataset partitioned 70/15/15 into train (6300),
val (1350), and test (1350). Preserves inherited synthetic train images in train
with their parents, prevents scene leakage via transitive connected-component
clustering over scene groups and near pHash normal/mirror pairs (<=8), rejects exact
duplicates (file SHA256, decoded RGB hash), and performs physical independent copies
with strict pre- and post-copy integrity auditing.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

DEFAULT_TARGETS: Dict[str, int] = {
    'train': 6300,
    'val': 1350,
    'test': 1350,
}

EXPECTED_CLASSES: Dict[int, str] = {0: 'hat', 1: 'person'}
IMAGE_EXTENSIONS: Set[str] = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
SAFE_ID_REGEX = re.compile(r'^[A-Za-z0-9_\-]+$')

WINDOWS_RESERVED_NAMES = frozenset({
    'con', 'prn', 'aux', 'nul',
    *(f'com{i}' for i in range(1, 10)),
    *(f'lpt{i}' for i in range(1, 10)),
})

LEAKAGE_LIMITATION_NOTE = (
    "Existing locally trained checkpoints have observed new splits, not clean independent evaluation; "
    "retrain from generic pretraining (e.g. COCO) for defensible new scores. "
    "Related scene heuristics (pHash normal/mirror <= 8, scene groups, parent-synthetic links) "
    "mitigate data leakage, but do not guarantee all semantic same scenes are unified. "
    "Existing original source datasets remain untouched."
)


def is_safe_id(cid: Any) -> bool:
    """Validate safe ASCII identifier with Windows device and traversal protections."""
    if not isinstance(cid, str):
        return False
    if not cid or len(cid) > 128:
        return False
    if not SAFE_ID_REGEX.match(cid):
        return False
    base = cid.split('.')[0].lower()
    if base in WINDOWS_RESERVED_NAMES:
        return False
    if '..' in cid or '/' in cid or '\\' in cid:
        return False
    return True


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


def sha256_file(path: Path) -> str:
    """Calculate SHA256 checksum of a file in 64KB chunks."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, value: Any, attempts: int = 40) -> None:
    """Write JSON atomically with retry loop for Windows file system safety."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(f'.tmp.{os.getpid()}')
    temp_path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    for attempt in range(attempts):
        try:
            os.replace(temp_path, path)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.1)


def parse_yolo_label(path: Path, allow_empty: bool = False) -> List[Dict[str, Any]]:
    """Parse and validate a YOLO text label file under strict rules.

    Rejects missing files, malformed rows, non-finite coords,
    invalid classes (must be 0 or 1), negative dimensions, and out-of-bounds boxes.
    Rejects empty label files unless allow_empty=True.
    """
    if not path.is_file():
        raise ValueError(f'Label file not found: {path}')
    if path.is_symlink():
        raise ValueError(f'Label file must not be a symlink: {path}')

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
    """Compute SHA256, decoded RGB hash with dimensions, and 63-bit DCT pHash normal & mirror."""
    if not path.is_file():
        raise ValueError(f'Image file not found: {path}')
    if path.is_symlink():
        raise ValueError(f'Image file must not be a symlink: {path}')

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


def to_int_hash(val: Any) -> int:
    """Convert int or hex/decimal string to integer hash representation."""
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    if isinstance(val, str):
        v = val.strip()
        if v.startswith(('0x', '0X')):
            return int(v, 16)
        return int(v, 10)
    raise ValueError(f'Invalid integer hash value: {val!r}')


def is_near_phash(p1: int, p1_m: int, p2: int, p2_m: int, threshold: int = 8) -> bool:
    """Check if two images are near duplicates using normal and mirror 63-bit DCT pHash."""
    if (p1 ^ p2).bit_count() <= threshold:
        return True
    if (p1_m ^ p2).bit_count() <= threshold:
        return True
    if (p1 ^ p2_m).bit_count() <= threshold:
        return True
    if (p1_m ^ p2_m).bit_count() <= threshold:
        return True
    return False


def _extract_class_counts(rec: Dict[str, Any]) -> Tuple[int, int]:
    """Safely extract class 0 (hat) and class 1 (person) counts from record class_counts dict."""
    counts = rec.get('class_counts')
    if not isinstance(counts, dict):
        raise ValueError(f"Record '{rec.get('id')}' missing valid class_counts dict")
    c0 = counts.get(0, counts.get('0', 0))
    c1 = counts.get(1, counts.get('1', 0))
    if type(c0) is not int or c0 < 0 or type(c1) is not int or c1 < 0:
        raise ValueError(f"Invalid non-negative integer class counts in record '{rec.get('id')}': {counts}")
    return c0, c1


def assign_exact_splits(
    records: List[Dict[str, Any]],
    targets: Optional[Dict[str, int]] = None,
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """Pure deterministic assignment of records to exact split capacities without mutating caller.

    Unions records across scene groups, synthetic-parent links, and transitive pairwise
    near-pHash relations (normal/mirror <= 8). Forced synthetic components are locked to train.
    Non-singleton components are allocated deterministically largest-first using class-aware
    deficit scoring. Seeded singletons fill remaining capacities exactly.
    Fails clearly if impossible, never splitting groups, approximating counts, or duplicating images.
    """
    if targets is None:
        targets = dict(DEFAULT_TARGETS)

    # 1. Validate targets strictly
    if not isinstance(targets, dict):
        raise ValueError(f'Targets must be a dict, got {type(targets).__name__}')
    expected_splits = ('train', 'val', 'test')
    if set(targets.keys()) != set(expected_splits):
        raise ValueError(f'Targets keys must match exactly {expected_splits}, got {list(targets.keys())}')
    for s, t in targets.items():
        if type(t) is not int or t <= 0:
            raise ValueError(f"Target count for split '{s}' must be a strictly positive integer, got {t!r}")

    if not isinstance(records, list):
        raise ValueError(f'Records must be a list, got {type(records).__name__}')

    total_target = sum(targets.values())
    if len(records) != total_target:
        raise ValueError(f'Records count ({len(records)}) does not equal exact target sum ({total_target})')

    # 2. Input records schema and safe ID validation without mutation
    seen_ids: Set[str] = set()
    records_by_id: Dict[str, Dict[str, Any]] = {}

    for rec in records:
        if not isinstance(rec, dict):
            raise ValueError(f'Record item is not a dictionary: {rec!r}')
        cid = rec.get('id')
        if not is_safe_id(cid):
            raise ValueError(f'Record id is missing or unsafe: {cid!r}')
        if cid in seen_ids:
            raise ValueError(f'Duplicate record id in input: {cid}')
        seen_ids.add(cid)

        grp = rec.get('group')
        if not isinstance(grp, str) or not grp.strip():
            raise ValueError(f"Record '{cid}' missing valid group string")

        if type(rec.get('synthetic')) is not bool:
            raise ValueError(f"Record '{cid}' field 'synthetic' must be boolean")

        # Verify class counts and hashes format
        _extract_class_counts(rec)
        to_int_hash(rec.get('phash'))
        to_int_hash(rec.get('phash_mirror'))
        records_by_id[cid] = rec

    # Validate synthetic parent references
    for rec in records:
        if rec['synthetic']:
            pid = rec.get('parent_id')
            if not isinstance(pid, str) or not pid:
                raise ValueError(f"Synthetic record '{rec['id']}' missing valid non-empty parent_id")
            if pid not in records_by_id:
                raise ValueError(f"Synthetic record '{rec['id']}' references non-existent parent_id '{pid}'")
            if pid == rec['id']:
                raise ValueError(f"Synthetic record '{rec['id']}' cannot be its own parent")

    # 3. Build connected components via DSU: group equality + synthetic parents + near pHash
    dsu = DisjointSet()
    for cid in seen_ids:
        dsu.find(cid)

    # Union synthetic records with parent
    for rec in records:
        if rec['synthetic']:
            dsu.union(rec['id'], rec['parent_id'])

    # Union records by scene group equality
    group_map: Dict[str, List[str]] = collections.defaultdict(list)
    for rec in records:
        group_map[rec['group']].append(rec['id'])
    for grp_ids in group_map.values():
        first = grp_ids[0]
        for other in grp_ids[1:]:
            dsu.union(first, other)

    # Transitive near-pHash normal & mirror comparisons
    n = len(records)
    rec_ids = [r['id'] for r in records]
    p_norm = [to_int_hash(r['phash']) for r in records]
    p_mirr = [to_int_hash(r['phash_mirror']) for r in records]

    for i in range(n):
        p1 = p_norm[i]
        pm1 = p_mirr[i]
        id1 = rec_ids[i]
        for j in range(i + 1, n):
            p2 = p_norm[j]
            pm2 = p_mirr[j]
            if (p1 ^ p2).bit_count() <= 8 or (pm1 ^ p2).bit_count() <= 8 or (p1 ^ pm2).bit_count() <= 8 or (pm1 ^ pm2).bit_count() <= 8:
                dsu.union(id1, rec_ids[j])

    # 4. Aggregate components
    comp_groups: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for rec in records:
        root = dsu.find(rec['id'])
        comp_groups[root].append(rec)

    components: List[Dict[str, Any]] = []
    for root, comp_recs in comp_groups.items():
        comp_recs.sort(key=lambda r: str(r['id']))
        c0_sum = 0
        c1_sum = 0
        is_synth = False
        for r in comp_recs:
            c0, c1 = _extract_class_counts(r)
            c0_sum += c0
            c1_sum += c1
            if r['synthetic']:
                is_synth = True

        components.append({
            'root': root,
            'records': comp_recs,
            'count': len(comp_recs),
            'synthetic': is_synth,
            'class0': c0_sum,
            'class1': c1_sum,
        })

    # Validate overall class representation
    total_c0 = sum(c['class0'] for c in components)
    total_c1 = sum(c['class1'] for c in components)
    if total_c0 < 3:
        raise ValueError(f'Dataset lacks sufficient class 0 (hat) instances ({total_c0}) to populate train, val, test')
    if total_c1 < 3:
        raise ValueError(f'Dataset lacks sufficient class 1 (person) instances ({total_c1}) to populate train, val, test')

    # 5. Partition components
    rem_cap = {s: targets[s] for s in expected_splits}
    split_recs: Dict[str, List[Dict[str, Any]]] = {s: [] for s in expected_splits}
    split_c0 = {s: 0 for s in expected_splits}
    split_c1 = {s: 0 for s in expected_splits}

    # Step A: Synthetic components forced train
    synthetic_comps = [c for c in components if c['synthetic']]
    synth_total_count = sum(c['count'] for c in synthetic_comps)
    if synth_total_count > rem_cap['train']:
        raise ValueError(
            f"Forced synthetic components count ({synth_total_count}) exceeds train split capacity ({rem_cap['train']})"
        )

    # Sort synthetic components deterministically
    synthetic_comps.sort(key=lambda c: (-c['count'], -c['class0'], -c['class1'], c['root']))
    for c in synthetic_comps:
        rem_cap['train'] -= c['count']
        split_recs['train'].extend(c['records'])
        split_c0['train'] += c['class0']
        split_c1['train'] += c['class1']

    # Step B: Allocate non-synthetic non-singletons deterministically largest first into capacities
    non_synth_non_singletons = [c for c in components if not c['synthetic'] and c['count'] > 1]
    non_synth_non_singletons.sort(key=lambda c: (-c['count'], -c['class0'], -c['class1'], c['root']))

    for comp in non_synth_non_singletons:
        eligible_splits = [s for s in expected_splits if rem_cap[s] >= comp['count']]
        if not eligible_splits:
            raise ValueError(
                f"Cannot allocate non-singleton component '{comp['root']}' of size {comp['count']} "
                f'without splitting groups; remaining capacities: {rem_cap}'
            )

        # Class-aware deficit scoring: prioritize splits missing classes, then capacity deficit
        def comp_deficit_score(s: str) -> Tuple[int, float, float, int, str]:
            urgency = 0
            if split_c0[s] == 0 and comp['class0'] > 0:
                urgency += 10
            if split_c1[s] == 0 and comp['class1'] > 0:
                urgency += 10
            cap_slack = rem_cap[s] / targets[s]
            # Class target deficits
            exp_c0 = targets[s] * (total_c0 / total_target)
            exp_c1 = targets[s] * (total_c1 / total_target)
            c0_def = max(0.0, (exp_c0 - split_c0[s]) / max(1.0, exp_c0))
            c1_def = max(0.0, (exp_c1 - split_c1[s]) / max(1.0, exp_c1))
            class_def = c0_def + c1_def
            return (urgency, cap_slack, class_def, rem_cap[s], s)

        best_split = max(eligible_splits, key=comp_deficit_score)
        rem_cap[best_split] -= comp['count']
        split_recs[best_split].extend(comp['records'])
        split_c0[best_split] += comp['class0']
        split_c1[best_split] += comp['class1']

    # Step C: Non-synthetic singletons fill remaining capacities exactly
    singleton_comps = [c for c in components if not c['synthetic'] and c['count'] == 1]
    singletons: List[Dict[str, Any]] = [c['records'][0] for c in singleton_comps]
    singletons.sort(key=lambda r: str(r['id']))

    rng = random.Random(seed)
    rng.shuffle(singletons)

    if len(singletons) != sum(rem_cap.values()):
        raise ValueError(
            f'Remaining singletons count ({len(singletons)}) does not match remaining capacities sum ({sum(rem_cap.values())})'
        )

    # Phase C1: Ensure each split with capacity has at least one class 0 and one class 1
    for s in ('val', 'test', 'train'):
        if rem_cap[s] > 0 and split_c0[s] == 0:
            idx = next((i for i, r in enumerate(singletons) if _extract_class_counts(r)[0] > 0), None)
            if idx is None:
                raise ValueError(f"Cannot satisfy class 0 requirement for split '{s}'; no singletons left with class 0")
            chosen = singletons.pop(idx)
            c0, c1 = _extract_class_counts(chosen)
            split_recs[s].append(chosen)
            rem_cap[s] -= 1
            split_c0[s] += c0
            split_c1[s] += c1

        if rem_cap[s] > 0 and split_c1[s] == 0:
            idx = next((i for i, r in enumerate(singletons) if _extract_class_counts(r)[1] > 0), None)
            if idx is None:
                raise ValueError(f"Cannot satisfy class 1 requirement for split '{s}'; no singletons left with class 1")
            chosen = singletons.pop(idx)
            c0, c1 = _extract_class_counts(chosen)
            split_recs[s].append(chosen)
            rem_cap[s] -= 1
            split_c0[s] += c0
            split_c1[s] += c1

    # Phase C2: Fill remaining capacities using deficit scoring
    for rec in singletons:
        eligible = [s for s in expected_splits if rem_cap[s] > 0]
        if not eligible:
            raise ValueError('Capacity exhausted unexpectedly while allocating singletons')
        c0, c1 = _extract_class_counts(rec)

        def singleton_score(s: str) -> Tuple[float, float, int, str]:
            cap_slack = rem_cap[s] / targets[s]
            exp_c0 = targets[s] * (total_c0 / total_target)
            exp_c1 = targets[s] * (total_c1 / total_target)
            class_pull = 0.0
            if c0 > 0 and split_c0[s] < exp_c0:
                class_pull += (exp_c0 - split_c0[s]) / max(1.0, exp_c0)
            if c1 > 0 and split_c1[s] < exp_c1:
                class_pull += (exp_c1 - split_c1[s]) / max(1.0, exp_c1)
            return (cap_slack, class_pull, rem_cap[s], s)

        best_split = max(eligible, key=singleton_score)
        split_recs[best_split].append(rec)
        rem_cap[best_split] -= 1
        split_c0[best_split] += c0
        split_c1[best_split] += c1

    # 6. Post-assignment strict validation
    for s in expected_splits:
        if len(split_recs[s]) != targets[s]:
            raise ValueError(f"Split '{s}' has {len(split_recs[s])} records, expected exact target {targets[s]}")
        if split_c0[s] <= 0:
            raise ValueError(f"Split '{s}' lacks class 0 (hat) representation")
        if split_c1[s] <= 0:
            raise ValueError(f"Split '{s}' lacks class 1 (person) representation")

    # Verify no record duplicated or omitted
    all_assigned_ids = [r['id'] for s in expected_splits for r in split_recs[s]]
    if len(all_assigned_ids) != total_target or len(set(all_assigned_ids)) != total_target:
        raise ValueError('Assigned records count mismatch or duplicates found across splits')

    # Verify no connected component crossed splits
    id_to_split = {r['id']: s for s in expected_splits for r in split_recs[s]}
    for comp in components:
        splits_found = {id_to_split[r['id']] for r in comp['records']}
        if len(splits_found) > 1:
            raise ValueError(f"Component '{comp['root']}' crossed splits: {splits_found}")

    # Return pure copies of split lists preserving caller immutability
    return {
        s: [dict(r) for r in split_recs[s]]
        for s in expected_splits
    }


def preflight_input_records(
    input_records: List[Dict[str, Any]],
    targets: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    """Preflight validate all input records, fresh fingerprints, label checks, and duplicate rejection.

    Rejects missing files, symlinks, unsafe IDs, duplicate file SHA256 and RGB hashes.
    Validates expected cached hashes if provided in the input records.
    Prints progress every 500 images.
    """
    if targets is None:
        targets = dict(DEFAULT_TARGETS)

    if not isinstance(input_records, list):
        raise ValueError('Input records must be a list')

    total_target = sum(targets.values())
    if len(input_records) != total_target:
        raise ValueError(f'Input records count {len(input_records)} does not match target total {total_target}')

    seen_ids: Set[str] = set()
    seen_file_shas: Dict[str, str] = {}
    seen_rgb_hashes: Dict[str, str] = {}
    seen_img_paths: Set[str] = set()
    seen_lbl_paths: Set[str] = set()

    normalized: List[Dict[str, Any]] = []

    for idx, rec in enumerate(input_records):
        if not isinstance(rec, dict):
            raise ValueError(f'Record {idx} is not a dictionary')

        cid = rec.get('id')
        if not is_safe_id(cid):
            raise ValueError(f'Invalid or unsafe record id: {cid!r}')
        if cid in seen_ids:
            raise ValueError(f'Duplicate record id in input: {cid}')
        seen_ids.add(cid)

        # Path checks
        img_raw = rec.get('image')
        lbl_raw = rec.get('label')
        if not img_raw or not lbl_raw:
            raise ValueError(f"Record '{cid}' missing image or label path")

        img_path = Path(img_raw)
        lbl_path = Path(lbl_raw)
        if not img_path.is_file():
            raise ValueError(f"Source image file not found for '{cid}': {img_path}")
        if not lbl_path.is_file():
            raise ValueError(f"Source label file not found for '{cid}': {lbl_path}")
        if img_path.is_symlink():
            raise ValueError(f"Source image is a symlink (symlinks rejected): {img_path}")
        if lbl_path.is_symlink():
            raise ValueError(f"Source label is a symlink (symlinks rejected): {lbl_path}")

        img_resolved = img_path.resolve().as_posix()
        lbl_resolved = lbl_path.resolve().as_posix()
        if img_resolved in seen_img_paths:
            raise ValueError(f"Duplicate image path reference detected: {img_resolved}")
        if lbl_resolved in seen_lbl_paths:
            raise ValueError(f"Duplicate label path reference detected: {lbl_resolved}")
        seen_img_paths.add(img_resolved)
        seen_lbl_paths.add(lbl_resolved)

        suffix = img_path.suffix.lower()
        if suffix not in IMAGE_EXTENSIONS:
            raise ValueError(f"Image suffix '{suffix}' not supported for '{cid}'")

        # Provenance, group, synthetic
        grp = rec.get('group')
        if not isinstance(grp, str) or not grp.strip():
            raise ValueError(f"Record '{cid}' missing valid group string")

        synth = rec.get('synthetic')
        if type(synth) is not bool:
            raise ValueError(f"Record '{cid}' field 'synthetic' must be boolean")

        parent_id = rec.get('parent_id')
        if synth:
            if not isinstance(parent_id, str) or not parent_id.strip():
                raise ValueError(f"Synthetic record '{cid}' must specify non-empty parent_id")

        prov = rec.get('provenance')
        if not isinstance(prov, dict):
            raise ValueError(f"Record '{cid}' provenance must be a dictionary")

        orig_split = rec.get('original_split')
        if orig_split is not None and orig_split not in ('train', 'val', 'test'):
            raise ValueError(f"Record '{cid}' has invalid original_split: {orig_split!r}")

        # Fresh compute fingerprint
        fp = compute_fingerprint(img_path)

        # Cached image SHA256 check if provided
        expected_sha = rec.get('sha256')
        if expected_sha:
            if expected_sha.lower() != fp['sha256'].lower():
                raise ValueError(
                    f"Image SHA256 mismatch for '{cid}': expected {expected_sha}, got {fp['sha256']}"
                )

        # Duplicate file SHA256 check across records
        if fp['sha256'] in seen_file_shas:
            raise ValueError(
                f"Exact duplicate file SHA256 detected between '{cid}' and '{seen_file_shas[fp['sha256']]}'"
            )
        seen_file_shas[fp['sha256']] = cid

        # Duplicate RGB hash check across records
        if fp['rgb_hash'] in seen_rgb_hashes:
            raise ValueError(
                f"Exact duplicate decoded RGB hash detected between '{cid}' and '{seen_rgb_hashes[fp['rgb_hash']]}'"
            )
        seen_rgb_hashes[fp['rgb_hash']] = cid

        # Fresh YOLO label parse
        boxes = parse_yolo_label(lbl_path, allow_empty=False)
        lbl_sha256 = hashlib.sha256(lbl_path.read_bytes()).hexdigest()

        # Cached label SHA256 check if provided
        expected_lbl_sha = rec.get('label_sha256')
        if expected_lbl_sha:
            if expected_lbl_sha.lower() != lbl_sha256.lower():
                raise ValueError(
                    f"Label SHA256 mismatch for '{cid}': expected {expected_lbl_sha}, got {lbl_sha256}"
                )

        c0 = sum(1 for b in boxes if b['class'] == 0)
        c1 = sum(1 for b in boxes if b['class'] == 1)

        normalized.append({
            'id': cid,
            'image': img_resolved,
            'label': lbl_resolved,
            'source_suffix': suffix,
            'original_split': orig_split,
            'group': str(grp),
            'source_group': str(grp),
            'synthetic': synth,
            'parent_id': parent_id if synth else (str(parent_id) if parent_id else None),
            'provenance': prov,
            'sha256': fp['sha256'],
            'label_sha256': lbl_sha256,
            'rgb_hash': fp['rgb_hash'],
            'phash': fp['phash'],
            'phash_mirror': fp['phash_mirror'],
            'width': fp['width'],
            'height': fp['height'],
            'bytes': fp['bytes'],
            'class_counts': {'0': c0, '1': c1},
        })

        if (idx + 1) % 500 == 0 or (idx + 1) == total_target:
            print(f'Preflight verified {idx + 1}/{total_target} input images and labels...')

    # Verify synthetic parents exist in normalized records
    norm_ids = {r['id'] for r in normalized}
    for r in normalized:
        if r['synthetic']:
            if r['parent_id'] not in norm_ids:
                raise ValueError(f"Synthetic record '{r['id']}' references missing parent_id '{r['parent_id']}'")

    return normalized


def audit_dataset(
    dataset_dir: Path,
    manifest: List[Dict[str, Any]],
    targets: Dict[str, int],
) -> Dict[str, Any]:
    """Audit dataset directory verifying all physical copies, hashes, geometry, groups, and class counts."""
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f'Dataset directory not found: {dataset_dir}')

    expected_splits = ('train', 'val', 'test')
    for s in expected_splits:
        img_dir = dataset_dir / 'images' / s
        lbl_dir = dataset_dir / 'labels' / s
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            raise FileNotFoundError(f'Missing split directory for {s}: {img_dir}')
        img_files = [p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        lbl_files = [p for p in lbl_dir.iterdir() if p.is_file() and p.suffix.lower() == '.txt']
        if len(img_files) != targets[s]:
            raise ValueError(f"Audit failure: split '{s}' image count {len(img_files)} != target {targets[s]}")
        if len(lbl_files) != targets[s]:
            raise ValueError(f"Audit failure: split '{s}' label count {len(lbl_files)} != target {targets[s]}")

    group_split_map: Dict[str, str] = {}
    split_class0: Dict[str, int] = {s: 0 for s in expected_splits}
    split_class1: Dict[str, int] = {s: 0 for s in expected_splits}
    manifest_by_id: Dict[str, Dict[str, Any]] = {e['id']: e for e in manifest}

    for entry in manifest:
        cid = entry['id']
        s = entry['split']
        if s not in expected_splits:
            raise ValueError(f"Audit failure: invalid split '{s}' in manifest for {cid}")

        img_file = dataset_dir / entry['image']
        lbl_file = dataset_dir / entry['label']

        if not img_file.is_file() or img_file.is_symlink():
            raise RuntimeError(f"Audit failure: image file missing or symlink for {cid}: {img_file}")
        if not lbl_file.is_file() or lbl_file.is_symlink():
            raise RuntimeError(f"Audit failure: label file missing or symlink for {cid}: {lbl_file}")

        # Hash verification
        img_sha = sha256_file(img_file)
        if img_sha != entry['sha256']:
            raise RuntimeError(f"Audit failure: SHA256 mismatch for image {cid}: expected {entry['sha256']}, got {img_sha}")
        lbl_sha = sha256_file(lbl_file)
        if lbl_sha != entry['label_sha256']:
            raise RuntimeError(f"Audit failure: SHA256 mismatch for label {cid}: expected {entry['label_sha256']}, got {lbl_sha}")

        # Geometry verification
        with Image.open(img_file) as im:
            im = ImageOps.exif_transpose(im)
            w, h = im.size
            if w != entry['width'] or h != entry['height']:
                raise RuntimeError(
                    f"Audit failure: geometry mismatch for {cid}: expected {entry['width']}x{entry['height']}, got {w}x{h}"
                )

        # Group containment verification
        grp = entry['group']
        if grp in group_split_map and group_split_map[grp] != s:
            raise RuntimeError(
                f"Audit failure: merged group '{grp}' crosses splits: '{group_split_map[grp]}' vs '{s}'"
            )
        group_split_map[grp] = s

        # Synthetic verification
        if entry['synthetic']:
            if s != 'train':
                raise RuntimeError(f"Audit failure: synthetic record '{cid}' assigned to '{s}', must be 'train'")
            pid = entry['parent_id']
            if not pid or pid not in manifest_by_id:
                raise RuntimeError(f"Audit failure: synthetic record '{cid}' missing parent '{pid}' in manifest")
            if manifest_by_id[pid]['split'] != 'train':
                raise RuntimeError(f"Audit failure: parent '{pid}' of synthetic '{cid}' is not in 'train'")

        # Verify counts from the copied labels, rather than trusting metadata.
        boxes = parse_yolo_label(lbl_file, allow_empty=False)
        actual_counts = {'0': sum(b['class'] == 0 for b in boxes),
                         '1': sum(b['class'] == 1 for b in boxes)}
        if actual_counts != entry['class_counts']:
            raise RuntimeError(f'Audit failure: class counts differ for {cid}')
        c0 = entry['class_counts']['0']
        c1 = entry['class_counts']['1']
        split_class0[s] += c0
        split_class1[s] += c1

    for s in expected_splits:
        if split_class0[s] <= 0:
            raise RuntimeError(f"Audit failure: split '{s}' lacks class 0 objects")
        if split_class1[s] <= 0:
            raise RuntimeError(f"Audit failure: split '{s}' lacks class 1 objects")

    return {
        'state': 'passed',
        'audited_at': datetime.now(timezone.utc).isoformat(),
        'totalImages': len(manifest),
        'target_counts': dict(targets),
        'physical_copies_verified': True,
        'hashes_verified': True,
        'geometry_verified': True,
        'groups_verified': True,
        'class_counts_verified': True,
        'no_symlinks_verified': True,
        'synthetic_constraints_verified': True,
        'limitations': {
            'leakage_and_old_weights': LEAKAGE_LIMITATION_NOTE,
            'synthetic_images': (
                'Existing 9000 includes inherited synthetic train images, not new real evidence. '
                'Kept strictly in train split alongside their parents.'
            ),
        },
    }


def build_exact_dataset(
    input_path: Path,
    output_path: Path,
    targets: Optional[Dict[str, int]] = None,
    seed: int = 42,
    check_only: bool = False,
) -> Dict[str, Any]:
    """Execute full dataset build under strict staging, copying, auditing, and atomic rename.

    If check_only=True, runs preflight and split assignment without writing or modifying disk.
    If errors occur during build or audit, the staging directory is retained for evidence,
    and no passed final output directory is created.
    """
    if targets is None:
        targets = dict(DEFAULT_TARGETS)

    staging_path = output_path.parent / f'{output_path.name}.staging'

    # Strict no-overwrite checks
    if not check_only:
        if output_path.exists():
            raise FileExistsError(f"Output dataset path '{output_path}' already exists; refusing overwrite")
        if staging_path.exists():
            raise FileExistsError(f"Staging path '{staging_path}' already exists; refusing overwrite")

    # Read and parse input JSON
    if not input_path.is_file():
        raise FileNotFoundError(f'Input manifest JSON not found: {input_path}')
    try:
        raw_input = json.loads(input_path.read_text(encoding='utf-8'))
    except Exception as exc:
        raise ValueError(f'Failed to decode input JSON: {exc}') from exc

    if not isinstance(raw_input, list):
        raise ValueError('Input JSON must be a list of records')

    # Preflight records
    print('Starting preflight fingerprints and label verification...')
    normalized_records = preflight_input_records(raw_input, targets=targets)
    print(f'Preflight verified {len(normalized_records)} records successfully.')

    # Deterministic split assignment
    print('Assigning exact splits with transitive group and near-pHash clustering...')
    split_assignments = assign_exact_splits(normalized_records, targets=targets, seed=seed)
    print('Exact splits assigned successfully.')

    # Preflight disk space
    total_bytes_needed = sum(r['bytes'] for r in normalized_records) + len(normalized_records) * 4096
    margin_bytes = int(total_bytes_needed * 0.15) + 50 * 1024 * 1024
    staging_parent = staging_path.parent
    staging_parent.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(staging_parent).free
    if free_bytes < (total_bytes_needed + margin_bytes):
        raise RuntimeError(
            f'Insufficient disk space on {staging_parent}: need {total_bytes_needed + margin_bytes} bytes, '
            f'available {free_bytes} bytes'
        )

    # Compile manifest records with merged connected component root IDs
    comp_dsu = DisjointSet()
    for r in normalized_records:
        comp_dsu.find(r['id'])
    for r in normalized_records:
        if r['synthetic']:
            comp_dsu.union(r['id'], r['parent_id'])
    grp_to_ids: Dict[str, List[str]] = collections.defaultdict(list)
    for r in normalized_records:
        grp_to_ids[r['group']].append(r['id'])
    for g_ids in grp_to_ids.values():
        first_id = g_ids[0]
        for other in g_ids[1:]:
            comp_dsu.union(first_id, other)

    n_recs = len(normalized_records)
    r_ids = [r['id'] for r in normalized_records]
    p_n = [r['phash'] for r in normalized_records]
    p_m = [r['phash_mirror'] for r in normalized_records]
    for i in range(n_recs):
        p1 = p_n[i]
        pm1 = p_m[i]
        id1 = r_ids[i]
        for j in range(i + 1, n_recs):
            p2 = p_n[j]
            pm2 = p_m[j]
            if (p1 ^ p2).bit_count() <= 8 or (pm1 ^ p2).bit_count() <= 8 or (p1 ^ pm2).bit_count() <= 8 or (pm1 ^ pm2).bit_count() <= 8:
                comp_dsu.union(id1, r_ids[j])

    merged_roots = {r['id']: comp_dsu.find(r['id']) for r in normalized_records}

    manifest_entries: List[Dict[str, Any]] = []
    for split_name, recs in split_assignments.items():
        for r in recs:
            cid = r['id']
            ext = r['source_suffix']
            manifest_entries.append({
                'id': cid,
                'split': split_name,
                'original_split': r['original_split'],
                'synthetic': r['synthetic'],
                'parent_id': r['parent_id'],
                'group': merged_roots[cid],
                'source_group': r['source_group'],
                'provenance': r['provenance'],
                'image': f'images/{split_name}/{cid}{ext}',
                'label': f'labels/{split_name}/{cid}.txt',
                'source_image': r['image'],
                'source_label': r['label'],
                'sha256': r['sha256'],
                'label_sha256': r['label_sha256'],
                'rgb_hash': r['rgb_hash'],
                'phash': hex(r['phash']),
                'phash_mirror': hex(r['phash_mirror']),
                'width': r['width'],
                'height': r['height'],
                'class_counts': {'0': r['class_counts']['0'], '1': r['class_counts']['1']},
                'is_new': (r['original_split'] not in ('train', 'val', 'test')),
            })

    manifest_entries.sort(key=lambda x: (x['split'], x['id']))
    manifest_bytes = json.dumps(manifest_entries, indent=2, ensure_ascii=False).encode('utf-8')
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()

    # Split statistics
    stats_list: List[Dict[str, Any]] = []
    base_split_counts: Dict[str, int] = collections.defaultdict(int)
    new_split_counts: Dict[str, int] = collections.defaultdict(int)
    combined_split_counts: Dict[str, int] = collections.defaultdict(int)

    base_class_counts: Dict[str, int] = {'0': 0, '1': 0}
    new_class_counts: Dict[str, int] = {'0': 0, '1': 0}
    combined_class_counts: Dict[str, int] = {'0': 0, '1': 0}

    for s in ('train', 'val', 'test'):
        s_recs = [e for e in manifest_entries if e['split'] == s]
        c0 = sum(e['class_counts']['0'] for e in s_recs)
        c1 = sum(e['class_counts']['1'] for e in s_recs)
        with_hat = sum(1 for e in s_recs if e['class_counts']['0'] > 0)
        with_person = sum(1 for e in s_recs if e['class_counts']['1'] > 0)
        empty = sum(1 for e in s_recs if e['class_counts']['0'] == 0 and e['class_counts']['1'] == 0)

        stats_list.append({
            'split': s,
            'images': len(s_recs),
            'hat_objects': c0,
            'person_objects': c1,
            'total_objects': c0 + c1,
            'images_with_hat': with_hat,
            'images_with_person': with_person,
            'empty_images': empty,
        })

        for e in s_recs:
            scope = 'new' if e['is_new'] else 'base'
            if scope == 'new':
                new_split_counts[s] += 1
                new_class_counts['0'] += e['class_counts']['0']
                new_class_counts['1'] += e['class_counts']['1']
            else:
                base_split_counts[s] += 1
                base_class_counts['0'] += e['class_counts']['0']
                base_class_counts['1'] += e['class_counts']['1']
            combined_split_counts[s] += 1
            combined_class_counts['0'] += e['class_counts']['0']
            combined_class_counts['1'] += e['class_counts']['1']

    # Combined split statistics item
    stats_list.append({
        'split': 'combined',
        'images': len(manifest_entries),
        'hat_objects': combined_class_counts['0'],
        'person_objects': combined_class_counts['1'],
        'total_objects': combined_class_counts['0'] + combined_class_counts['1'],
        'images_with_hat': sum(1 for e in manifest_entries if e['class_counts']['0'] > 0),
        'images_with_person': sum(1 for e in manifest_entries if e['class_counts']['1'] > 0),
        'empty_images': sum(1 for e in manifest_entries if e['class_counts']['0'] == 0 and e['class_counts']['1'] == 0),
    })

    # Transition counts
    transition_counts: Dict[str, int] = collections.defaultdict(int)
    for e in manifest_entries:
        orig = e['original_split']
        orig_str = orig if orig in ('train', 'val', 'test') else 'null'
        transition_counts[f'{orig_str}->{e["split"]}'] += 1
    transition_counts_sorted = dict(sorted(transition_counts.items()))

    synthetic_count = sum(1 for e in manifest_entries if e['synthetic'])
    new_to_v4_count = sum(1 for e in manifest_entries if e['original_split'] not in ('train', 'val', 'test'))
    total_imgs = len(manifest_entries)

    summary = {
        'complete': True,
        'totalImages': total_imgs,
        'counts': dict(targets),
        'manifestSha': manifest_sha,
        'exact_target_counts': dict(targets),
        'target': total_imgs,
        'shortfall': 0,
        'ratios': {s: round(targets[s] / total_imgs, 6) for s in ('train', 'val', 'test')},
        'syntheticImages': synthetic_count,
        'newToV4': new_to_v4_count,
        'transition_counts': transition_counts_sorted,
        'manifest_digest': manifest_sha,
        'splits': {
            'base': {s: base_split_counts[s] for s in ('train', 'val', 'test')},
            'new': {s: new_split_counts[s] for s in ('train', 'val', 'test')},
            'combined': {s: combined_split_counts[s] for s in ('train', 'val', 'test')},
        },
        'class_boxes': {
            'base': base_class_counts,
            'new': new_class_counts,
            'combined': combined_class_counts,
        },
        'duplicatesExcluded': 0,
        'limitations': {
            'accuracy_claims': 'No future accuracy claims. Evaluated accuracy depends on architecture and training schedule.',
            'leakage_and_old_weights': LEAKAGE_LIMITATION_NOTE,
            'synthetic_data': (
                'Existing 9000 includes inherited synthetic train images, not new real evidence. '
                'Kept strictly in train split alongside their parents.'
            ),
        },
    }

    if check_only:
        print('=== CHECK-ONLY PREFLIGHT SUMMARY ===')
        print(json.dumps(summary, indent=2))
        return summary

    # Physical build into staging
    try:
        for s in ('train', 'val', 'test'):
            (staging_path / 'images' / s).mkdir(parents=True, exist_ok=True)
            (staging_path / 'labels' / s).mkdir(parents=True, exist_ok=True)
        (staging_path / 'reports').mkdir(parents=True, exist_ok=True)

        copied_count = 0
        for entry in manifest_entries:
            src_img = Path(entry['source_image'])
            src_lbl = Path(entry['source_label'])
            dst_img = staging_path / entry['image']
            dst_lbl = staging_path / entry['label']

            # Pre-copy source integrity verification
            if sha256_file(src_img) != entry['sha256']:
                raise RuntimeError(f"Source image integrity check failed before copy for {entry['id']}")
            if sha256_file(src_lbl) != entry['label_sha256']:
                raise RuntimeError(f"Source label integrity check failed before copy for {entry['id']}")

            # Physical independent copy (never symlink or hardlink)
            shutil.copyfile(src_img, dst_img)
            shutil.copyfile(src_lbl, dst_lbl)

            if dst_img.is_symlink() or dst_lbl.is_symlink():
                raise RuntimeError(f"Physical copy expected, symlink created for {entry['id']}")

            # Post-copy integrity verification
            if sha256_file(dst_img) != entry['sha256']:
                raise RuntimeError(f"Post-copy integrity verification failed for {dst_img}")
            if sha256_file(dst_lbl) != entry['label_sha256']:
                raise RuntimeError(f"Post-copy integrity verification failed for {dst_lbl}")

            # Source integrity check after copy
            if sha256_file(src_img) != entry['sha256']:
                raise RuntimeError(f"Source image mutated during copy for {entry['id']}")
            if sha256_file(src_lbl) != entry['label_sha256']:
                raise RuntimeError(f"Source label mutated during copy for {entry['id']}")

            copied_count += 1
            if copied_count % 500 == 0 or copied_count == total_imgs:
                print(f'Copied and verified {copied_count}/{total_imgs} images and labels...')

        # Write manifest.json
        (staging_path / 'manifest.json').write_bytes(manifest_bytes)

        # Write data.yaml with absolute FINAL output path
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

        # Write statistics.json
        (staging_path / 'statistics.json').write_text(
            json.dumps(stats_list, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
        )

        # Write reports/split_manifest.csv
        split_manifest_lines = ['id,split,output_image,output_label']
        for e in manifest_entries:
            split_manifest_lines.append(f"{e['id']},{e['split']},{e['image']},{e['label']}")
        (staging_path / 'reports' / 'split_manifest.csv').write_text(
            '\n'.join(split_manifest_lines) + '\n', encoding='utf-8'
        )

        # Write reports/image_inventory.csv
        inventory_lines = ['id,width,height,hat_objects,person_objects']
        for e in sorted(manifest_entries, key=lambda x: str(x['id'])):
            inventory_lines.append(f"{e['id']},{e['width']},{e['height']},{e['class_counts']['0']},{e['class_counts']['1']}")
        (staging_path / 'reports' / 'image_inventory.csv').write_text(
            '\n'.join(inventory_lines) + '\n', encoding='utf-8'
        )

        # Write summary.json
        (staging_path / 'summary.json').write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
        )

        # Write metadata.json matching frontend schema (not published automatically)
        metadata = {
            'source': output_path.name,
            'statistics': stats_list,
            'mapping': {0: 'hat', 1: 'person'},
            'seed': seed,
            'splitMode': 'exact_connected_components',
            'version': 'v6',
            'manifestSha': manifest_sha,
            'counts': {
                'combined': {s: combined_split_counts[s] for s in ('train', 'val', 'test')},
            },
            'notes': (
                f'Exact {total_imgs} dataset with 6300 train, 1350 val, 1350 test. '
                f'{LEAKAGE_LIMITATION_NOTE}'
            ),
            'duplicatesExcluded': 0,
        }
        (staging_path / 'metadata.json').write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
        )

        # Write README.md with logical read-only immutability contract
        readme_text = (
            f'# Exact {total_imgs} YOLO Dataset (v6)\n\n'
            f'- Output path: `{output_path.resolve().as_posix()}`\n'
            f'- Splits: train={targets["train"]}, val={targets["val"]}, test={targets["test"]} (Total: {total_imgs})\n'
            f'- Inherited synthetic train images: {synthetic_count} (confined to train split alongside parents)\n'
            f'- Manifest SHA256: `{manifest_sha}`\n'
            f'- Logical Immutability: This dataset is logically read-only. Do not edit, overwrite, or mutate files in place.\n\n'
            f'## Methodological Limitations\n'
            f'- {LEAKAGE_LIMITATION_NOTE}\n'
        )
        (staging_path / 'README.md').write_text(readme_text, encoding='utf-8')

        # Full audit verification
        print('Running full dataset audit on staging...')
        audit_result = audit_dataset(staging_path, manifest_entries, targets)
        audit_result['manifestSha'] = manifest_sha
        (staging_path / 'audit.json').write_text(
            json.dumps(audit_result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
        )
        print('Dataset audit passed successfully.')

        # Atomic rename fully checked staging -> final
        staging_path.rename(output_path)
        print(f'Successfully built and verified exact dataset at: {output_path}')
        return summary
    except Exception:
        # Retain staging as evidence on failure, never emit partially built final output
        print(f'Build failed. Retaining staging directory for inspection at: {staging_path}', file=sys.stderr)
        raise


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Path to candidate records JSON')
    parser.add_argument('--output', type=Path, default=Path('datasets/shwd_9000_v6'), help='Output dataset path')
    parser.add_argument('--check-only', action='store_true', help='Preflight check only, producing stdout summary')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for deterministic split assignment')
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Main CLI entrypoint."""
    args = parse_args(argv)
    try:
        build_exact_dataset(
            input_path=args.input,
            output_path=args.output,
            targets=DEFAULT_TARGETS,
            seed=args.seed,
            check_only=args.check_only,
        )
        return 0
    except Exception as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
