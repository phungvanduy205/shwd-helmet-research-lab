"""Unit tests for expansion dataset builder v4.

Tests edge cases, label parsers, dedup layers (SHA256, RGB hash, DCT pHash mirror),
immutable preservation, refusal of overwrite, and split safety guarantees.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from scripts.build_expansion_v4 import (
    build_expansion_dataset,
    compute_fingerprint,
    is_near_duplicate,
    parse_yolo_label,
    validate_candidate_metadata,
)


def create_synthetic_image(path: Path, pattern: str = 'uniform', color: int = 128) -> None:
    """Create deterministic synthetic test images for unit tests."""
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    if pattern == 'uniform':
        arr[:, :] = [color, color, color]
    elif pattern == 'gradient':
        rng = np.random.default_rng(color)
        coarse = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
        arr = np.asarray(Image.fromarray(coarse).resize((64, 64), Image.Resampling.BILINEAR))
    elif pattern == 'asymmetric':
        # Deliberately asymmetric to test horizontal mirror
        arr[:32, :20] = [255, 0, 0]
        arr[32:, 40:] = [0, 255, 0]
        arr[10:50, 25:35] = [0, 0, 255]
    im = Image.fromarray(arr)
    im.save(path)


def write_label(path: Path, text: str) -> None:
    path.write_text(text, encoding='utf-8')


class TestLabelParsingAndValidation(unittest.TestCase):
    """Test YOLO label parsing and rejection of malformed or invalid annotations."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_reject_nan_and_inf(self) -> None:
        lbl = self.root / 'label.txt'
        write_label(lbl, '0 nan 0.5 0.2 0.2\n')
        with self.assertRaises(ValueError):
            parse_yolo_label(lbl)

        write_label(lbl, '0 0.5 inf 0.2 0.2\n')
        with self.assertRaises(ValueError):
            parse_yolo_label(lbl)

    def test_reject_out_of_bounds(self) -> None:
        lbl = self.root / 'label.txt'
        # Center out of [0, 1]
        write_label(lbl, '0 1.5 0.5 0.2 0.2\n')
        with self.assertRaises(ValueError):
            parse_yolo_label(lbl)

        # Box edges exceed image bounds
        write_label(lbl, '0 0.95 0.5 0.3 0.2\n')
        with self.assertRaises(ValueError):
            parse_yolo_label(lbl)

        # Non-positive dimensions
        write_label(lbl, '0 0.5 0.5 -0.1 0.2\n')
        with self.assertRaises(ValueError):
            parse_yolo_label(lbl)

    def test_reject_invalid_and_bool_classes(self) -> None:
        lbl = self.root / 'label.txt'
        # Class 2 is outside allowed classes 0 and 1
        write_label(lbl, '2 0.5 0.5 0.2 0.2\n')
        with self.assertRaises(ValueError):
            parse_yolo_label(lbl)

        # Bool class token
        write_label(lbl, 'True 0.5 0.5 0.2 0.2\n')
        with self.assertRaises(ValueError):
            parse_yolo_label(lbl)

        # Float class token
        write_label(lbl, '0.0 0.5 0.5 0.2 0.2\n')
        with self.assertRaises(ValueError):
            parse_yolo_label(lbl)

    def test_reject_empty_label(self) -> None:
        lbl = self.root / 'empty.txt'
        write_label(lbl, '   \n  \n')
        with self.assertRaises(ValueError):
            parse_yolo_label(lbl, allow_empty=False)
        self.assertEqual(parse_yolo_label(lbl, allow_empty=True), [])

    def test_valid_label_parsing(self) -> None:
        lbl = self.root / 'valid.txt'
        write_label(lbl, '0 0.5 0.5 0.2 0.2\n1 0.3 0.4 0.1 0.1\n')
        boxes = parse_yolo_label(lbl)
        self.assertEqual(len(boxes), 2)
        self.assertEqual(boxes[0]['class'], 0)
        self.assertEqual(boxes[1]['class'], 1)


class TestCandidateMetadataValidation(unittest.TestCase):
    """Test candidate JSON record validation schema and checks."""

    def test_metadata_rules(self) -> None:
        base_record = {
            'id': 'cand_01',
            'image': '/fake/img.jpg',
            'label': '/fake/lbl.txt',
            'group': 'scene_A',
            'construction_site': True,
            'review_status': 'accepted',
            'provenance': {'source_url': 'https://example.com', 'license': 'CC-BY-4.0'},
            'review_method': 'upstream_annotations_visual_ai',
            'subtypes': ['hard_hat'],
        }
        ok, _ = validate_candidate_metadata(base_record)
        self.assertTrue(ok)

        # Reject non-bool construction_site
        rec = dict(base_record, construction_site='true')
        ok, msg = validate_candidate_metadata(rec)
        self.assertFalse(ok)

        # Reject review_status other than accepted
        rec = dict(base_record, review_status='pending')
        ok, msg = validate_candidate_metadata(rec)
        self.assertFalse(ok)

        # Reject unsafe id
        rec = dict(base_record, id='bad/name')
        ok, msg = validate_candidate_metadata(rec)
        self.assertFalse(ok)

        # Reject missing provenance
        rec = dict(base_record, provenance={'source_url': ''})
        ok, msg = validate_candidate_metadata(rec)
        self.assertFalse(ok)

        # Reject invalid review_method
        rec = dict(base_record, review_method='unsupervised_guess')
        ok, msg = validate_candidate_metadata(rec)
        self.assertFalse(ok)


class TestDeduplicationLayers(unittest.TestCase):
    """Test exact SHA256, RGB pixel hash, and 63-bit DCT pHash horizontal mirror."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_exact_duplicate(self) -> None:
        img1 = self.root / 'img1.png'
        img2 = self.root / 'img2.png'
        create_synthetic_image(img1, pattern='gradient')
        shutil.copyfile(img1, img2)

        fp1 = compute_fingerprint(img1)
        fp2 = compute_fingerprint(img2)
        is_dup, reason = is_near_duplicate(fp1, fp2)
        self.assertTrue(is_dup)
        self.assertEqual(reason, 'sha256')

    def test_reencoded_duplicate(self) -> None:
        # Same decoded RGB pixels, different file compression/format bytes
        img_png = self.root / 'img.png'
        create_synthetic_image(img_png, pattern='gradient')
        with Image.open(img_png) as im:
            img_png2 = self.root / 'img_reencoded.png'
            im.save(img_png2, compress_level=1)

        fp1 = compute_fingerprint(img_png)
        fp2 = compute_fingerprint(img_png2)
        self.assertEqual(fp1['rgb_hash'], fp2['rgb_hash'])
        is_dup, reason = is_near_duplicate(fp1, fp2)
        self.assertTrue(is_dup)

    def test_horizontal_mirror_duplicate(self) -> None:
        img_orig = self.root / 'orig.png'
        img_mirr = self.root / 'mirr.png'
        create_synthetic_image(img_orig, pattern='asymmetric')
        with Image.open(img_orig) as im:
            ImageOps.mirror(im).save(img_mirr)

        fp1 = compute_fingerprint(img_orig)
        fp2 = compute_fingerprint(img_mirr)
        self.assertNotEqual(fp1['sha256'], fp2['sha256'])
        is_dup, reason = is_near_duplicate(fp1, fp2, threshold=8)
        self.assertTrue(is_dup)
        self.assertTrue('phash_mirror' in reason or 'phash_normal' in reason)


class TestExpansionDatasetPipeline(unittest.TestCase):
    """End-to-end integration tests for build_expansion_dataset."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.base_dir = self.root / 'base_dataset'
        self.work_dir = self.root / 'candidates_work'
        self.heldout_dir = self.root / 'heldout'
        self.out_dir = self.root / 'expanded_dataset'

        self.base_dir.mkdir()
        self.work_dir.mkdir()
        self.heldout_dir.mkdir()

        # Build minimal valid base dataset with train, val, test
        for s in ('train', 'val', 'test'):
            (self.base_dir / 'images' / s).mkdir(parents=True)
            (self.base_dir / 'labels' / s).mkdir(parents=True)
            b_img = self.base_dir / 'images' / s / f'base_{s}.png'
            b_lbl = self.base_dir / 'labels' / s / f'base_{s}.txt'
            create_synthetic_image(b_img, pattern='gradient')
            write_label(b_lbl, '0 0.5 0.5 0.2 0.2\n1 0.4 0.4 0.1 0.1\n')

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _create_candidate(self, cid: str, group: str, c0: int = 1, c1: int = 1, pattern: str = 'gradient', color: int = 100) -> Dict[str, Any]:
        img = self.work_dir / f'{cid}.png'
        lbl = self.work_dir / f'{cid}.txt'
        create_synthetic_image(img, pattern=pattern, color=color)
        lines = []
        for _ in range(c0):
            lines.append('0 0.5 0.5 0.2 0.2')
        for _ in range(c1):
            lines.append('1 0.3 0.3 0.1 0.1')
        write_label(lbl, '\n'.join(lines) + '\n')
        return {
            'id': cid,
            'image': img.resolve().as_posix(),
            'label': lbl.resolve().as_posix(),
            'group': group,
            'construction_site': True,
            'review_status': 'accepted',
            'provenance': {'source_url': 'https://example.com', 'license': 'CC-BY-4.0'},
            'review_method': 'manual_human',
            'subtypes': ['hardhat'],
        }

    def test_refuse_existing_output_or_staging(self) -> None:
        self.out_dir.mkdir()
        manifest_file = self.root / 'manifest.json'
        manifest_file.write_text('[]', encoding='utf-8')
        with self.assertRaises(FileExistsError):
            build_expansion_dataset(self.base_dir, manifest_file, self.out_dir)

    def test_missing_base_split_fails(self) -> None:
        shutil.rmtree(self.base_dir / 'images' / 'test')
        manifest_file = self.root / 'manifest.json'
        manifest_file.write_text('[]', encoding='utf-8')
        with self.assertRaises(FileNotFoundError):
            build_expansion_dataset(self.base_dir, manifest_file, self.out_dir)

    def test_missing_heldout_fails(self) -> None:
        manifest_file = self.root / 'manifest.json'
        manifest_file.write_text('[]', encoding='utf-8')
        with self.assertRaises(FileNotFoundError):
            build_expansion_dataset(self.base_dir, manifest_file, self.out_dir,
                                    heldout_paths=[self.root / 'missing.jpg'])

    def test_group_never_crosses_splits_and_bytes_preserved(self) -> None:
        # Create candidates in 4 distinct groups, each having c0 and c1
        cands = [
            self._create_candidate('c1', 'group_1', color=10),
            self._create_candidate('c2', 'group_1', color=15),
            self._create_candidate('c3', 'group_2', color=40),
            self._create_candidate('c4', 'group_2', color=45),
            self._create_candidate('c5', 'group_3', color=80),
            self._create_candidate('c6', 'group_4', color=120),
        ]
        manifest_file = self.root / 'manifest.json'
        manifest_file.write_text(json.dumps(cands), encoding='utf-8')

        summary = build_expansion_dataset(
            base_path=self.base_dir,
            manifest_path=manifest_file,
            output_path=self.out_dir,
            target=1000,
            seed=42,
        )

        manifest = json.loads((self.out_dir / 'manifest.json').read_text(encoding='utf-8'))
        group_to_splits = collections.defaultdict(set)
        for entry in manifest:
            group_to_splits[entry['group']].add(entry['split'])

        for grp, splits in group_to_splits.items():
            self.assertEqual(len(splits), 1, f'Group {grp} crossed splits: {splits}')

        # Verify source byte preservation for both base and new additions
        for entry in manifest:
            src_bytes = Path(entry['source_image']).read_bytes()
            dst_bytes = (self.out_dir / entry['image']).read_bytes()
            self.assertEqual(hashlib.sha256(dst_bytes).hexdigest(), hashlib.sha256(src_bytes).hexdigest())

            src_lbl_bytes = Path(entry['source_label']).read_bytes()
            dst_lbl_bytes = (self.out_dir / entry['label']).read_bytes()
            self.assertEqual(hashlib.sha256(dst_lbl_bytes).hexdigest(), hashlib.sha256(src_lbl_bytes).hexdigest())

        self.assertTrue((self.out_dir / 'data.yaml').is_file())
        self.assertTrue((self.out_dir / 'summary.json').is_file())
        self.assertTrue((self.out_dir / 'README.md').is_file())

    def test_group_tied_to_base_or_heldout_completely_rejected(self) -> None:
        # Candidate 1 is exact duplicate of base_train
        base_train_img = self.base_dir / 'images' / 'train' / 'base_train.png'
        c1 = self._create_candidate('c1', 'group_tied')
        shutil.copyfile(base_train_img, c1['image'])  # Exact duplicate of base

        # Candidate 2 is in the same group but different image
        c2 = self._create_candidate('c2', 'group_tied', color=200)

        # Candidate 3, 4, 5 in independent clean groups
        c3 = self._create_candidate('c3', 'group_clean_1', color=30)
        c4 = self._create_candidate('c4', 'group_clean_2', color=60)
        c5 = self._create_candidate('c5', 'group_clean_3', color=90)

        manifest_file = self.root / 'manifest.json'
        manifest_file.write_text(json.dumps([c1, c2, c3, c4, c5]), encoding='utf-8')

        summary = build_expansion_dataset(
            base_path=self.base_dir,
            manifest_path=manifest_file,
            output_path=self.out_dir,
            target=1000,
            seed=42,
        )

        manifest = json.loads((self.out_dir / 'manifest.json').read_text(encoding='utf-8'))
        included_ids = {r['id'] for r in manifest if r['origin'] == 'expansion_v4'}
        self.assertNotIn('c1', included_ids)
        self.assertNotIn('c2', included_ids)
        self.assertIn('c3', included_ids)

        exclusions = json.loads((self.out_dir / 'exclusions.json').read_text(encoding='utf-8'))
        reasons = {e['id']: e['reason'] for e in exclusions}
        self.assertIn('c1', reasons)
        self.assertIn('c2', reasons)
        self.assertTrue('tied to base/heldout' in reasons['c2'])

    def test_insufficient_or_class_absent_fails(self) -> None:
        # Only 2 components -> cannot form 3 non-empty splits -> must FAIL
        cands_insufficient = [
            self._create_candidate('c1', 'g1', color=20),
            self._create_candidate('c2', 'g2', color=50),
        ]
        manifest_file = self.root / 'manifest.json'
        manifest_file.write_text(json.dumps(cands_insufficient), encoding='utf-8')
        with self.assertRaises(ValueError):
            build_expansion_dataset(self.base_dir, manifest_file, self.out_dir)

        # 3 components, but NO class 1 anywhere -> must FAIL
        cands_no_class1 = [
            self._create_candidate('c1', 'g1', c0=1, c1=0, color=20),
            self._create_candidate('c2', 'g2', c0=1, c1=0, color=50),
            self._create_candidate('c3', 'g3', c0=1, c1=0, color=80),
        ]
        manifest_file.write_text(json.dumps(cands_no_class1), encoding='utf-8')
        with self.assertRaises(ValueError):
            build_expansion_dataset(self.base_dir, manifest_file, self.out_dir)


if __name__ == '__main__':
    unittest.main()
