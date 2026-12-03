"""Unit tests for exact dataset selection and catalog integrity verification."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import backend.dataset as dataset_module
from backend.dataset import (
    clear_caches,
    get_dataset_root,
    validate_v6_catalog,
)


def generate_manifest_items(
    train_count: int = 6300,
    val_count: int = 1350,
    test_count: int = 1350,
    duplicate_first: bool = False,
) -> list[dict]:
    items = []
    total = train_count + val_count + test_count
    for i in range(total):
        if i < train_count:
            split = "train"
        elif i < train_count + val_count:
            split = "val"
        else:
            split = "test"
        item_id = "img_000000" if (duplicate_first and i == 1) else f"img_{i:06d}"
        items.append({"id": item_id, "split": split})
    return items


def setup_v6_catalog(
    root: Path,
    manifest_items: list[dict] | None = None,
    summary_override: dict | None = None,
    audit_override: dict | None = None,
    manifest_raw_text: str | None = None,
    summary_raw_text: str | None = None,
    audit_raw_text: str | None = None,
) -> tuple[Path, str]:
    root.mkdir(parents=True, exist_ok=True)
    manifest_file = root / "manifest.json"
    summary_file = root / "summary.json"
    audit_file = root / "audit.json"

    if manifest_raw_text is not None:
        manifest_file.write_text(manifest_raw_text, encoding="utf-8")
        manifest_sha = hashlib.sha256(manifest_raw_text.encode("utf-8")).hexdigest()
    else:
        if manifest_items is None:
            manifest_items = generate_manifest_items(6300, 1350, 1350)
        manifest_text = json.dumps(manifest_items)
        manifest_file.write_text(manifest_text, encoding="utf-8")
        manifest_sha = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()

    if summary_raw_text is not None:
        summary_file.write_text(summary_raw_text, encoding="utf-8")
    else:
        summary_data = {
            "complete": True,
            "totalImages": 9000,
            "counts": {"train": 6300, "val": 1350, "test": 1350},
            "manifestSha": manifest_sha,
        }
        if summary_override:
            summary_data.update(summary_override)
        summary_file.write_text(json.dumps(summary_data), encoding="utf-8")

    if audit_raw_text is not None:
        audit_file.write_text(audit_raw_text, encoding="utf-8")
    else:
        audit_data = {
            "state": "passed",
            "manifestSha": manifest_sha,
        }
        if audit_override:
            audit_data.update(audit_override)
        audit_file.write_text(json.dumps(audit_data), encoding="utf-8")

    return root, manifest_sha


class ExactDatasetSelectionTests(unittest.TestCase):
    def setUp(self):
        clear_caches()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base_path = Path(self.temp_dir.name)
        self.datasets_dir = self.base_path / "datasets"
        self.datasets_dir.mkdir(parents=True, exist_ok=True)

        self.default_root = self.datasets_dir / "shwd_yolo_v1"
        self.default_root.mkdir(parents=True, exist_ok=True)
        self.v8_root = self.datasets_dir / "shwd_reviewed_v8"
        self.v7_root = self.datasets_dir / "shwd_reviewed_v7"
        self.v6_root = self.datasets_dir / "shwd_9000_v6"
        self.v4_root = self.datasets_dir / "shwd_construction_v4"

        self.patch_default = patch.object(dataset_module, "DEFAULT_DATASET_ROOT", self.default_root)
        self.patch_current = patch.object(dataset_module, "DATASET_ROOT", self.default_root)
        self.patch_default.start()
        self.patch_current.start()

    def tearDown(self):
        self.patch_current.stop()
        self.patch_default.stop()
        clear_caches()
        self.temp_dir.cleanup()

    def test_valid_exact_manifest_selection(self):
        """Valid v6 catalog with exact 9000 images, splits and digests is selected."""
        setup_v6_catalog(self.v6_root)
        self.assertTrue(validate_v6_catalog(self.v6_root))
        selected_root = get_dataset_root()
        self.assertEqual(selected_root, self.v6_root)

    def test_validation_caching_and_invalidation(self):
        """Validation is cached keyed on stat metadata and invalidates upon file modification."""
        setup_v6_catalog(self.v6_root)
        self.assertTrue(validate_v6_catalog(self.v6_root))
        self.assertEqual(get_dataset_root(), self.v6_root)

        # Mutate summary.json to incomplete (size or mtime will change)
        summary_file = self.v6_root / "summary.json"
        summary_data = json.loads(summary_file.read_text(encoding="utf-8"))
        summary_data["complete"] = False
        summary_file.write_text(json.dumps(summary_data), encoding="utf-8")

        # Cache key has changed due to mtime/size update, so it invalidates
        self.assertFalse(validate_v6_catalog(self.v6_root))
        self.assertEqual(get_dataset_root(), self.default_root)

        # Restore valid summary
        summary_data["complete"] = True
        summary_file.write_text(json.dumps(summary_data), encoding="utf-8")
        self.assertTrue(validate_v6_catalog(self.v6_root))
        self.assertEqual(get_dataset_root(), self.v6_root)

    def test_wrong_split_in_manifest(self):
        """Manifest split counts not matching 6300/1350/1350 must be rejected."""
        wrong_items = generate_manifest_items(train_count=6301, val_count=1349, test_count=1350)
        setup_v6_catalog(self.v6_root, manifest_items=wrong_items)
        self.assertFalse(validate_v6_catalog(self.v6_root))
        self.assertEqual(get_dataset_root(), self.default_root)

    def test_wrong_split_in_summary(self):
        """Summary counts not matching expected split must be rejected."""
        setup_v6_catalog(
            self.v6_root,
            summary_override={"counts": {"train": 6200, "val": 1400, "test": 1400}},
        )
        self.assertFalse(validate_v6_catalog(self.v6_root))
        self.assertEqual(get_dataset_root(), self.default_root)

    def test_duplicate_ids_in_manifest(self):
        """Manifest containing duplicate image IDs must be rejected."""
        dup_items = generate_manifest_items(duplicate_first=True)
        setup_v6_catalog(self.v6_root, manifest_items=dup_items)
        self.assertFalse(validate_v6_catalog(self.v6_root))
        self.assertEqual(get_dataset_root(), self.default_root)

    def test_mismatched_hash_manifest_vs_summary(self):
        """Digest mismatch between manifest.json and summary.manifestSha must be rejected."""
        setup_v6_catalog(
            self.v6_root,
            summary_override={"manifestSha": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},
        )
        self.assertFalse(validate_v6_catalog(self.v6_root))
        self.assertEqual(get_dataset_root(), self.default_root)

    def test_mismatched_hash_audit_vs_summary(self):
        """Digest mismatch between summary.manifestSha and audit.manifestSha must be rejected."""
        setup_v6_catalog(
            self.v6_root,
            audit_override={"manifestSha": "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"},
        )
        self.assertFalse(validate_v6_catalog(self.v6_root))
        self.assertEqual(get_dataset_root(), self.default_root)

    def test_malformed_json_files(self):
        """Malformed JSON files must not leak exceptions and must cause graceful fallback."""
        # 1. Corrupt manifest
        setup_v6_catalog(self.v6_root, manifest_raw_text="{malformed json...")
        self.assertFalse(validate_v6_catalog(self.v6_root))
        self.assertEqual(get_dataset_root(), self.default_root)

        # 2. Corrupt summary
        clear_caches()
        setup_v6_catalog(self.v6_root, summary_raw_text="{summary: not json")
        self.assertFalse(validate_v6_catalog(self.v6_root))
        self.assertEqual(get_dataset_root(), self.default_root)

        # 3. Corrupt audit
        clear_caches()
        setup_v6_catalog(self.v6_root, audit_raw_text="{audit: not json")
        self.assertFalse(validate_v6_catalog(self.v6_root))
        self.assertEqual(get_dataset_root(), self.default_root)

    def test_audit_state_not_passed(self):
        """Audit state other than 'passed' must be rejected."""
        for invalid_state in ["failed", "pending", "in_progress", "unknown"]:
            clear_caches()
            setup_v6_catalog(self.v6_root, audit_override={"state": invalid_state})
            self.assertFalse(validate_v6_catalog(self.v6_root))
            self.assertEqual(get_dataset_root(), self.default_root)

    def test_summary_not_complete_or_wrong_total(self):
        """Summary with complete=False or totalImages!=9000 must be rejected."""
        # complete=False
        setup_v6_catalog(self.v6_root, summary_override={"complete": False})
        self.assertFalse(validate_v6_catalog(self.v6_root))
        self.assertEqual(get_dataset_root(), self.default_root)

        # totalImages != 9000
        clear_caches()
        setup_v6_catalog(self.v6_root, summary_override={"totalImages": 8999})
        self.assertFalse(validate_v6_catalog(self.v6_root))
        self.assertEqual(get_dataset_root(), self.default_root)

    def test_manifest_not_list_or_wrong_length(self):
        """Manifest not a list or length != 9000 must be rejected."""
        # Dict instead of list
        setup_v6_catalog(self.v6_root, manifest_raw_text=json.dumps({"images": []}))
        self.assertFalse(validate_v6_catalog(self.v6_root))
        self.assertEqual(get_dataset_root(), self.default_root)

        # List length 8999
        clear_caches()
        short_items = generate_manifest_items(train_count=6299, val_count=1350, test_count=1350)
        setup_v6_catalog(self.v6_root, manifest_items=short_items)
        self.assertFalse(validate_v6_catalog(self.v6_root))
        self.assertEqual(get_dataset_root(), self.default_root)

    def test_missing_required_files(self):
        """Missing any required file (manifest, summary, audit) must safely return False."""
        setup_v6_catalog(self.v6_root)
        manifest_file = self.v6_root / "manifest.json"
        manifest_file.unlink()
        clear_caches()
        self.assertFalse(validate_v6_catalog(self.v6_root))
        self.assertEqual(get_dataset_root(), self.default_root)

    def test_overridden_root_preserved_without_checking_v6(self):
        """Explicit DATASET_ROOT overrides must be preserved without checking automatic v6."""
        setup_v6_catalog(self.v6_root)
        custom_root = self.datasets_dir / "custom_override_root"
        custom_root.mkdir(parents=True, exist_ok=True)

        with patch.object(dataset_module, "DATASET_ROOT", custom_root):
            selected = get_dataset_root()
            self.assertEqual(selected, custom_root)

    def test_fallback_to_v4_when_v6_missing_or_invalid(self):
        """When v6 is absent/invalid, fall back to v4 if v4 audit state is 'passed'."""
        self.v4_root.mkdir(parents=True, exist_ok=True)
        v4_audit = self.v4_root / "audit.json"
        v4_audit.write_text(json.dumps({"state": "passed"}), encoding="utf-8")

        # 1. v6 absent -> fallback to v4
        self.assertEqual(get_dataset_root(), self.v4_root)

        # 2. v6 invalid -> fallback to v4
        setup_v6_catalog(self.v6_root, audit_override={"state": "failed"})
        self.assertEqual(get_dataset_root(), self.v4_root)

        # 3. v4 audit failed -> fallback to DEFAULT_DATASET_ROOT
        v4_audit.write_text(json.dumps({"state": "failed"}), encoding="utf-8")
        self.assertEqual(get_dataset_root(), self.default_root)

    def test_prefer_valid_v8_over_v7_v6_v4(self):
        """When v8 is valid according to _reviewed_catalog_ready, it must be preferred over v7, v6, v4."""
        def fake_reviewed_ready(path: Path) -> bool:
            return path.resolve() == self.v8_root.resolve()

        with patch("backend.dataset._reviewed_catalog_ready", side_effect=fake_reviewed_ready):
            selected = get_dataset_root()
            self.assertEqual(selected, self.v8_root)

    def test_invalid_v8_falls_back_to_v7(self):
        """When v8 is invalid/incomplete but v7 is ready, selection falls back to v7."""
        def fake_reviewed_ready(path: Path) -> bool:
            return path.resolve() == self.v7_root.resolve()

        with patch("backend.dataset._reviewed_catalog_ready", side_effect=fake_reviewed_ready):
            selected = get_dataset_root()
            self.assertEqual(selected, self.v7_root)

    def test_invalid_v8_and_v7_falls_back_to_v6(self):
        """When both v8 and v7 are invalid, selection falls back to valid v6."""
        setup_v6_catalog(self.v6_root)
        with patch("backend.dataset._reviewed_catalog_ready", return_value=False):
            selected = get_dataset_root()
            self.assertEqual(selected, self.v6_root)

    def test_explicit_override_ignores_v8(self):
        """Explicit DATASET_ROOT overrides are preserved even when v8 is ready."""
        custom_root = self.datasets_dir / "custom_root"
        custom_root.mkdir(parents=True, exist_ok=True)

        with patch("backend.dataset._reviewed_catalog_ready", return_value=True):
            with patch.object(dataset_module, "DATASET_ROOT", custom_root):
                selected = get_dataset_root()
                self.assertEqual(selected, custom_root)


if __name__ == "__main__":
    unittest.main()
