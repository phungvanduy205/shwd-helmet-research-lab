"""Tests for reviewed dataset validation and publishing."""
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.reviewed_dataset import validate_reviewed_catalog
from scripts.publish_reviewed_dataset import publish


def _compute_stats(recs):
    stats = {
        sp: {
            "split": sp,
            "images": 0,
            "hat_objects": 0,
            "person_objects": 0,
            "total_objects": 0,
            "images_with_hat": 0,
            "images_with_person": 0,
            "empty_images": 0,
        }
        for sp in ("train", "val", "test", "combined")
    }
    for r in recs:
        sp = r["split"]
        cc = r.get("class_counts", {})
        c0 = cc.get("0") if "0" in cc else cc.get(0, 0)
        c1 = cc.get("1") if "1" in cc else cc.get(1, 0)
        tot = c0 + c1
        has_hat = 1 if c0 > 0 else 0
        has_person = 1 if c1 > 0 else 0
        is_empty = 1 if (c0 == 0 and c1 == 0) else 0

        for target in (sp, "combined"):
            stats[target]["images"] += 1
            stats[target]["hat_objects"] += c0
            stats[target]["person_objects"] += c1
            stats[target]["total_objects"] += tot
            stats[target]["images_with_hat"] += has_hat
            stats[target]["images_with_person"] += has_person
            stats[target]["empty_images"] += is_empty
    return [stats["train"], stats["val"], stats["test"], stats["combined"]]


def _make_catalog_data(total=9020):
    tr, va, te = total * 14 // 20, total * 3 // 20, total * 3 // 20
    recs = []
    splits = ["train"] * tr + ["val"] * va + ["test"] * te
    for i, sp in enumerate(splits):
        rid = f"img_{i:05d}"
        is_synth = (i < 227 and sp == "train")
        r = {
            "id": rid,
            "split": sp,
            "image": f"images/{sp}/{rid}.jpg",
            "label": f"labels/{sp}/{rid}.txt",
            "width": 640,
            "height": 480,
            "class_counts": {"0": 1, "1": 2},
            "group": f"{sp}_grp_{i // 10}",
            "synthetic": is_synth,
            "source": "mendeley" if i >= 9000 else "base",
        }
        if i >= 9000:
            r.update({
                "visual_review_passed": True,
                "accepted": True,
                "annotation_review_passed": True,
                "duplicate_review_passed": True,
                "construction_scene": True,
                "reviewer": "coordinator_visual_review",
                "source_url": "https://data.mendeley.com/datasets/9rcv8mm682/4",
                "license": "CC BY 4.0",
                "review_notes": "Visually reviewed",
            })
        recs.append(r)
    m_raw = json.dumps(recs, indent=2).encode("utf-8")
    m_sha = hashlib.sha256(m_raw).hexdigest()
    hex64 = "a" * 64
    summary = {
        "complete": True,
        "totalImages": total,
        "counts": {"train": tr, "val": va, "test": te},
        "manifestSha": m_sha,
        "baseManifestSha": hex64,
        "reviewedSha": hex64,
        "baseImages": 9000,
        "addedImages": total - 9000,
        "syntheticImages": 227,
    }
    audit = {
        "state": "passed",
        "independent_copy_audit": True,
        "manifestSha": m_sha,
        "baseManifestSha": hex64,
        "reviewedSha": hex64,
    }
    meta = {
        "source": "shwd_reviewed_v7",
        "version": "v7",
        "seed": 42,
        "splitMode": "append_preserve_base_70_15_15",
        "manifestSha": m_sha,
        "mapping": {"0": "hat", "1": "person"},
        "statistics": _compute_stats(recs),
        "notes": [],
    }
    split_csv = "id,split,image,label\n" + "\n".join(f"{r['id']},{r['split']},{r['image']},{r['label']}" for r in recs)
    inv_csv = "id,width,height,class_counts0,class_counts1\n" + "\n".join(f"{r['id']},640,480,1,2" for r in recs)
    return recs, m_raw, summary, audit, meta, split_csv, inv_csv


def _make_multibatch_catalog_data(
    total=9040, base_count=9020, old_reviewed_count=20, new_reviewed_count=20
):
    tr, va, te = total * 14 // 20, total * 3 // 20, total * 3 // 20
    recs = []
    splits = ["train"] * tr + ["val"] * va + ["test"] * te
    old_rev_start = base_count - old_reviewed_count
    for i, sp in enumerate(splits):
        rid = f"img_{i:05d}"
        is_synth = (i < 227 and sp == "train")
        is_old_reviewed = (old_rev_start <= i < base_count)
        is_new_reviewed = (i >= base_count)
        r = {
            "id": rid,
            "split": sp,
            "image": f"images/{sp}/{rid}.jpg",
            "label": f"labels/{sp}/{rid}.txt",
            "width": 640,
            "height": 480,
            "class_counts": {"0": 1, "1": 2},
            "group": f"{sp}_grp_{i // 10}",
            "synthetic": is_synth,
            "source": "batch2" if is_new_reviewed else ("mendeley" if is_old_reviewed else "base"),
        }
        if is_old_reviewed:
            r.update({
                "visual_review_passed": True,
                "accepted": True,
                "annotation_review_passed": True,
                "duplicate_review_passed": True,
                "construction_scene": True,
                "reviewer": "coordinator_visual_review",
                "source_url": "https://data.mendeley.com/datasets/9rcv8mm682/4",
                "license": "CC BY 4.0",
                "review_notes": "Visually reviewed in batch 1",
                "historical_marker": "audit_v7",
                "is_new": False,
            })
        elif is_new_reviewed:
            r.update({
                "visual_review_passed": True,
                "accepted": True,
                "annotation_review_passed": True,
                "duplicate_review_passed": True,
                "construction_scene": True,
                "reviewer": "coordinator_visual_review",
                "source_url": "https://data.mendeley.com/datasets/9rcv8mm682/5",
                "license": "CC BY 4.0",
                "review_notes": "Visually reviewed in batch 2",
                "is_new": True,
            })
        recs.append(r)

    m_raw = json.dumps(recs, indent=2).encode("utf-8")
    m_sha = hashlib.sha256(m_raw).hexdigest()
    hex64 = "a" * 64
    cumulative_reviewed = old_reviewed_count + new_reviewed_count
    current_additions = total - base_count
    summary = {
        "complete": True,
        "totalImages": total,
        "counts": {"train": tr, "val": va, "test": te},
        "manifestSha": m_sha,
        "baseManifestSha": hex64,
        "reviewedSha": hex64,
        "baseImages": base_count,
        "addedImages": current_additions,
        "reviewedImages": cumulative_reviewed,
        "syntheticImages": 227 if total >= 9000 else 0,
    }
    audit = {
        "state": "passed",
        "independent_copy_audit": True,
        "manifestSha": m_sha,
        "baseManifestSha": hex64,
        "reviewedSha": hex64,
        "reviewedImages": cumulative_reviewed,
    }
    meta = {
        "source": "shwd_reviewed_v8",
        "version": "v8",
        "seed": 42,
        "splitMode": "append_preserve_base_70_15_15",
        "manifestSha": m_sha,
        "mapping": {"0": "hat", "1": "person"},
        "statistics": _compute_stats(recs),
        "notes": [],
    }
    split_csv = "id,split,image,label\n" + "\n".join(f"{r['id']},{r['split']},{r['image']},{r['label']}" for r in recs)
    inv_csv = "id,width,height,class_counts0,class_counts1\n" + "\n".join(f"{r['id']},640,480,1,2" for r in recs)
    return recs, m_raw, summary, audit, meta, split_csv, inv_csv


def _write_catalog(root: Path, data, create_files=False):
    root.mkdir(parents=True, exist_ok=True)
    recs, m_raw, summary, audit, meta, split_csv, inv_csv = data
    (root / "manifest.json").write_bytes(m_raw)
    (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (root / "audit.json").write_text(json.dumps(audit), encoding="utf-8")
    (root / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    rep = root / "reports"
    rep.mkdir(exist_ok=True)
    (rep / "split_manifest.csv").write_text(split_csv, encoding="utf-8")
    (rep / "image_inventory.csv").write_text(inv_csv, encoding="utf-8")
    if create_files:
        for r in recs:
            ip, lp = root / r["image"], root / r["label"]
            ip.parent.mkdir(parents=True, exist_ok=True)
            lp.parent.mkdir(parents=True, exist_ok=True)
            ip.touch()
            lp.touch()


class TestReviewedDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.mkdtemp()
        cls.root = Path(cls.tmp_dir) / "catalog"
        cls.data = _make_catalog_data(9020)
        _write_catalog(cls.root, cls.data, create_files=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def test_valid_fixture(self):
        self.assertTrue(validate_reviewed_catalog(self.root))

    def test_malformed_values(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            d = _make_catalog_data(9020)
            d[2]["totalImages"] = "9020"
            _write_catalog(p, d)
            self.assertFalse(validate_reviewed_catalog(p))

    def test_bad_digest(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            d = _make_catalog_data(9020)
            d[2]["manifestSha"] = "b" * 64
            _write_catalog(p, d)
            self.assertFalse(validate_reviewed_catalog(p))

    def test_pending_audit(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            d = _make_catalog_data(9020)
            d[3]["state"] = "pending"
            _write_catalog(p, d)
            self.assertFalse(validate_reviewed_catalog(p))

    def test_strict_ratio(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            d = _make_catalog_data(9020)
            d[2]["counts"]["train"] += 1
            _write_catalog(p, d)
            self.assertFalse(validate_reviewed_catalog(p))

    def test_group_leakage(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            d = _make_catalog_data(9020)
            recs = d[0]
            recs[0]["group"] = "leak_group"
            recs[6314]["group"] = "leak_group"
            m_raw = json.dumps(recs).encode("utf-8")
            m_sha = hashlib.sha256(m_raw).hexdigest()
            d[2]["manifestSha"] = d[3]["manifestSha"] = d[4]["manifestSha"] = m_sha
            d_mod = (recs, m_raw, d[2], d[3], d[4], d[5], d[6])
            _write_catalog(p, d_mod)
            with patch.object(Path, "is_file", return_value=True):
                self.assertFalse(validate_reviewed_catalog(p))

    def test_mismatch_csv(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            d = _make_catalog_data(9020)
            bad_inv = d[6].replace("640,480", "800,600", 1)
            d_mod = (d[0], d[1], d[2], d[3], d[4], d[5], bad_inv)
            _write_catalog(p, d_mod)
            with patch.object(Path, "is_file", return_value=True):
                self.assertFalse(validate_reviewed_catalog(p))

    def test_incorrect_class_totals(self):
        for field in ("hat_objects", "person_objects", "total_objects"):
            with tempfile.TemporaryDirectory() as td:
                p = Path(td)
                d = _make_catalog_data(9020)
                stats = [dict(r) for r in d[4]["statistics"]]
                for r in stats:
                    if r["split"] == "train":
                        r[field] += 1
                d[4]["statistics"] = stats
                _write_catalog(p, d)
                with patch.object(Path, "is_file", return_value=True):
                    self.assertFalse(validate_reviewed_catalog(p), f"Should reject incorrect {field}")

    def test_incorrect_image_counts(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            d = _make_catalog_data(9020)
            stats = [dict(r) for r in d[4]["statistics"]]
            for r in stats:
                if r["split"] == "val":
                    r["images"] -= 1
            d[4]["statistics"] = stats
            _write_catalog(p, d)
            with patch.object(Path, "is_file", return_value=True):
                self.assertFalse(validate_reviewed_catalog(p))

    def test_duplicate_stats_split(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            d = _make_catalog_data(9020)
            train_rec = dict(next(r for r in d[4]["statistics"] if r["split"] == "train"))
            d[4]["statistics"] = [train_rec, train_rec, d[4]["statistics"][1], d[4]["statistics"][2]]
            _write_catalog(p, d)
            with patch.object(Path, "is_file", return_value=True):
                self.assertFalse(validate_reviewed_catalog(p))

    def test_missing_stats_split(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            d = _make_catalog_data(9020)
            d[4]["statistics"] = [r for r in d[4]["statistics"] if r["split"] != "combined"]
            _write_catalog(p, d)
            with patch.object(Path, "is_file", return_value=True):
                self.assertFalse(validate_reviewed_catalog(p))

    def test_strict_manifest_class_counts(self):
        for bad_val in ("1", True, -1, 1.5):
            with tempfile.TemporaryDirectory() as td:
                p = Path(td)
                d = _make_catalog_data(9020)
                recs = d[0]
                recs[0]["class_counts"]["0"] = bad_val
                m_raw = json.dumps(recs).encode("utf-8")
                m_sha = hashlib.sha256(m_raw).hexdigest()
                d[2]["manifestSha"] = d[3]["manifestSha"] = d[4]["manifestSha"] = m_sha
                d_mod = (recs, m_raw, d[2], d[3], d[4], d[5], d[6])
                _write_catalog(p, d_mod)
                with patch.object(Path, "is_file", return_value=True):
                    self.assertFalse(validate_reviewed_catalog(p), f"Should reject class count {bad_val}")

    def test_strict_manifest_dimensions(self):
        for bad_dim in (0, -10, True, "640"):
            with tempfile.TemporaryDirectory() as td:
                p = Path(td)
                d = _make_catalog_data(9020)
                recs = d[0]
                recs[0]["width"] = bad_dim
                m_raw = json.dumps(recs).encode("utf-8")
                m_sha = hashlib.sha256(m_raw).hexdigest()
                d[2]["manifestSha"] = d[3]["manifestSha"] = d[4]["manifestSha"] = m_sha
                d_mod = (recs, m_raw, d[2], d[3], d[4], d[5], d[6])
                _write_catalog(p, d_mod)
                with patch.object(Path, "is_file", return_value=True):
                    self.assertFalse(validate_reviewed_catalog(p), f"Should reject dimension {bad_dim}")

    def test_summary_split_counts_strict(self):
        # Extra key
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            d = _make_catalog_data(9020)
            d[2]["counts"]["extra"] = 0
            _write_catalog(p, d)
            with patch.object(Path, "is_file", return_value=True):
                self.assertFalse(validate_reviewed_catalog(p))
        # Bool value
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            d = _make_catalog_data(9020)
            d[2]["counts"]["train"] = True
            _write_catalog(p, d)
            with patch.object(Path, "is_file", return_value=True):
                self.assertFalse(validate_reviewed_catalog(p))

    def test_coordinator_visual_review(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            d = _make_catalog_data(9020)
            recs = d[0]
            recs[9005]["reviewer"] = "invalid_reviewer"
            m_raw = json.dumps(recs).encode("utf-8")
            m_sha = hashlib.sha256(m_raw).hexdigest()
            d[2]["manifestSha"] = d[3]["manifestSha"] = d[4]["manifestSha"] = m_sha
            d_mod = (recs, m_raw, d[2], d[3], d[4], d[5], d[6])
            _write_catalog(p, d_mod)
            with patch.object(Path, "is_file", return_value=True):
                self.assertFalse(validate_reviewed_catalog(p))

    def test_publish_flow(self):
        with tempfile.TemporaryDirectory() as td:
            pub_dir = Path(td) / "frontend_public"
            pub_data = pub_dir / "data"
            pub_data.mkdir(parents=True)
            samples_file = pub_data / "samples.json"
            samples_file.write_text(json.dumps([{"id": "existing"}]), encoding="utf-8")

            res = publish(self.root, pub_dir)

            # Check publisher list type
            self.assertIsInstance(res["statistics"], list)
            self.assertEqual(len(res["statistics"]), 3)
            splits_present = [r["split"] for r in res["statistics"]]
            self.assertEqual(splits_present, ["train", "val", "test"])

            # Preservation of hat/person object counts
            train_stat = next(r for r in res["statistics"] if r["split"] == "train")
            val_stat = next(r for r in res["statistics"] if r["split"] == "val")
            test_stat = next(r for r in res["statistics"] if r["split"] == "test")
            self.assertEqual(train_stat["images"], 6314)
            self.assertEqual(train_stat["hat_objects"], 6314)
            self.assertEqual(train_stat["person_objects"], 12628)
            self.assertEqual(train_stat["total_objects"], 18942)
            self.assertEqual(train_stat["images_with_hat"], 6314)
            self.assertEqual(train_stat["images_with_person"], 6314)
            self.assertEqual(train_stat["empty_images"], 0)

            self.assertEqual(val_stat["images"], 1353)
            self.assertEqual(val_stat["hat_objects"], 1353)
            self.assertEqual(val_stat["person_objects"], 2706)
            self.assertEqual(test_stat["images"], 1353)
            self.assertEqual(test_stat["hat_objects"], 1353)
            self.assertEqual(test_stat["person_objects"], 2706)

            # seed and splitMode present
            self.assertEqual(res.get("seed"), 42)
            self.assertEqual(res.get("splitMode"), "append_preserve_base_70_15_15")

            # Notes checks
            self.assertTrue(any("227" in n for n in res["notes"]))
            self.assertTrue(any("previous training" in n.lower() or "đợt huấn luyện trước" in n.lower() for n in res["notes"]))

            # Samples untouched and dataset.json exists
            self.assertTrue((pub_data / "dataset.json").is_file())
            self.assertEqual(json.loads(samples_file.read_text(encoding="utf-8")), [{"id": "existing"}])

            with self.assertRaises(ValueError):
                publish(self.root, self.root / "sub")

    def test_publish_notes_omits_missing_synthetic(self):
        with tempfile.TemporaryDirectory() as td:
            cat_dir = Path(td) / "catalog"
            d = _make_catalog_data(9020)
            del d[2]["syntheticImages"]
            _write_catalog(cat_dir, d, create_files=True)

            pub_dir = Path(td) / "frontend_public"
            res = publish(cat_dir, pub_dir)
            self.assertFalse(any("synthetic" in n.lower() for n in res["notes"]))
            self.assertTrue(any("previous training" in n.lower() or "đợt huấn luyện trước" in n.lower() for n in res["notes"]))

    def test_multibatch_valid_catalog(self):
        """Multi-batch catalog with old reviewed rows 20 and new additions 20 (cumulative 40) is valid."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            d = _make_multibatch_catalog_data(total=9040, base_count=9020, old_reviewed_count=20, new_reviewed_count=20)
            _write_catalog(p, d)
            with patch.object(Path, "is_file", return_value=True):
                self.assertTrue(validate_reviewed_catalog(p))

    def test_multibatch_forged_cumulative_count(self):
        """Reject forged summary.reviewedImages (wrong count, non-int, < addedImages, > totalImages)."""
        bad_values = [
            41,       # Count mismatch (actual is 40)
            39,       # Count mismatch
            20,       # Only current additions count, missing inherited 20
            "40",     # String type disallowed
            True,     # Bool type disallowed
            15,       # Less than addedImages (20)
            9041,     # Greater than totalImages (9040)
        ]
        for bad_rev in bad_values:
            with self.subTest(bad_rev=bad_rev):
                with tempfile.TemporaryDirectory() as td:
                    p = Path(td)
                    d = _make_multibatch_catalog_data(total=9040, base_count=9020, old_reviewed_count=20, new_reviewed_count=20)
                    d[2]["reviewedImages"] = bad_rev
                    _write_catalog(p, d)
                    with patch.object(Path, "is_file", return_value=True):
                        self.assertFalse(
                            validate_reviewed_catalog(p),
                            f"Should reject forged reviewedImages: {bad_rev!r}",
                        )

    def test_multibatch_marker_does_not_skip_review_validation(self):
        """A historical marker (e.g. audit_v7, is_new=False) does NOT allow skipping review validation."""
        cases = [
            ("annotation_review_passed", lambda r: r.update({"annotation_review_passed": False})),
            ("accepted", lambda r: r.update({"accepted": False})),
            ("duplicate_review_passed", lambda r: r.update({"duplicate_review_passed": False})),
            ("construction_scene", lambda r: r.update({"construction_scene": False})),
            ("reviewer", lambda r: r.update({"reviewer": "unauthorized_tool"})),
            ("review_notes", lambda r: r.update({"review_notes": "   "})),
            ("license", lambda r: r.update({"license": ""})),
            ("source_url", lambda r: r.update({"source_url": ""})),
        ]
        for field_name, mutator in cases:
            with self.subTest(field_name=field_name):
                with tempfile.TemporaryDirectory() as td:
                    p = Path(td)
                    d = _make_multibatch_catalog_data(total=9040, base_count=9020, old_reviewed_count=20, new_reviewed_count=20)
                    recs = d[0]
                    # Target an inherited old row with historical marker
                    old_row = recs[9005]
                    self.assertEqual(old_row.get("historical_marker"), "audit_v7")
                    mutator(old_row)
                    m_raw = json.dumps(recs).encode("utf-8")
                    m_sha = hashlib.sha256(m_raw).hexdigest()
                    d[2]["manifestSha"] = d[3]["manifestSha"] = d[4]["manifestSha"] = m_sha
                    d_mod = (recs, m_raw, d[2], d[3], d[4], d[5], d[6])
                    _write_catalog(p, d_mod)
                    with patch.object(Path, "is_file", return_value=True):
                        self.assertFalse(
                            validate_reviewed_catalog(p),
                            f"Validation must not skip when row with marker has invalid {field_name}",
                        )

    def test_multibatch_fixture_current_addition_20_cumulative_40(self):
        """Fixture where old rows already reviewed and new rows reviewed, current addition 20, cumulative 40."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            d = _make_multibatch_catalog_data(total=40, base_count=20, old_reviewed_count=20, new_reviewed_count=20)
            self.assertEqual(d[2]["baseImages"], 20)
            self.assertEqual(d[2]["addedImages"], 20)
            self.assertEqual(d[2]["reviewedImages"], 40)
            self.assertEqual(d[2]["totalImages"], 40)
            _write_catalog(p, d)
            with patch.object(Path, "is_file", return_value=True):
                self.assertTrue(validate_reviewed_catalog(p))

            # Rejects forged cumulative count on this 40-image fixture
            d[2]["reviewedImages"] = 41
            _write_catalog(p, d)
            with patch.object(Path, "is_file", return_value=True):
                self.assertFalse(validate_reviewed_catalog(p))


if __name__ == "__main__":
    unittest.main()
