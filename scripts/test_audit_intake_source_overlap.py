"""Synthetic checks for overlap identity and immutable audit output."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
from scripts.audit_intake_source_overlap import audit_overlap, canonical_source_name, read_rows, run
from scripts.prepare_roboflow_hard_hats import compute_hashes


class SourceOverlapTests(unittest.TestCase):
    def test_canonical_names(self):
        for value in (r"C:\pool\000123_jpg.rf.abcd.jpg", "/pool/000123.jpeg", "000123"):
            self.assertEqual(canonical_source_name(value), "000123")
        self.assertEqual(canonical_source_name("head123_extra.png"), "head123_extra")
        self.assertEqual(canonical_source_name("other000123.png"), "other000123")
        self.assertIsNone(canonical_source_name(None))
        self.assertIsNone(canonical_source_name(" "))

    def test_name_collision_is_advisory_and_does_not_reject(self):
        result = audit_overlap([{"id": "000123", "image": "val/000123.jpg", "split": "val"}],
                               [{"id": "new", "source_filename": "000123_jpg.rf.x.jpg", "triage_reason": "pending-full-visual-semantic-scene-review"}])[0]
        audit = result["source_overlap_audit"]
        self.assertTrue(audit["filenameCollisionAdvisory"])
        self.assertFalse(audit["contentDuplicate"])
        self.assertEqual(audit["decision"], "pending-semantic-scene-review")
        self.assertEqual(audit["matches"][0]["split"], "val")

    def test_content_and_prior_exclusions(self):
        base = [{"id": "base", "sha256": "a" * 64, "pixel_sha256": "b" * 64, "split": "test"}]
        rows = [{"id": "byte", "file_sha256": "a" * 64},
                {"id": "rgb", "pixel_sha256": "b" * 64},
                {"id": "near", "triage_reason": "phash-near-existing-review-excluded"}]
        results = audit_overlap(base, rows)
        self.assertEqual([r["source_overlap_audit"]["decision"] for r in results],
                         ["exact-byte-existing", "exact-rgb-existing", "retain-prior-triage-exclusion"])
        self.assertTrue(all(r["accepted"] is False and r["imported"] is False and r["project_split"] is None for r in results))

    def test_wrong_rgb_convention_and_invalid_hashes_not_compared(self):
        base = [{"id": "base", "rgb_hash": "b" * 64, "sha256": "?" * 64}]
        rows = [{"id": "bad", "pixel_sha256": "b" * 64, "file_sha256": "?" * 64}, {"id": "empty"}]
        self.assertFalse(any(r["source_overlap_audit"]["contentDuplicate"] for r in audit_overlap(base, rows)))

    def test_deterministic_without_mutating_inputs(self):
        base = [{"id": "x", "image": "x.png"}, {"id": "y", "image": "x.png"}]
        rows = [{"id": "new", "source_filename": "x_jpg.rf.z.jpg", "nested": {"value": [1]}}]
        before = deepcopy((base, rows))
        first = audit_overlap(base, rows)
        self.assertEqual(first, audit_overlap(base, rows))
        first[0]["nested"]["value"].append(2)
        self.assertEqual((base, rows), before)

    def test_reject_duplicate_input_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text('[{"id":"x"},{"id":"x"}]')
            with self.assertRaises(ValueError):
                read_rows(path)

    def test_real_file_verification_hashes_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            intake = root / "intake"
            base.mkdir()
            intake.mkdir()
            Image.new("RGB", (8, 8), "red").save(base / "source.png")
            Image.new("RGB", (8, 8), "red").save(intake / "copy.bmp")
            (intake / "label.txt").write_bytes(b"0 0.5 0.5 0.5 0.5\n")
            def record(folder, image, identity):
                file_sha, rgb, width, height = compute_hashes((folder / image).read_bytes())
                return {"id": identity, "image": image, "sha256": file_sha, "file_sha256": file_sha,
                        "pixel_sha256": rgb, "width": width, "height": height}
            b = record(base, "source.png", "base")
            b.pop("pixel_sha256")
            r = dict(record(intake, "copy.bmp", "new"), label="label.txt",
                     label_sha256=hashlib.sha256((intake / "label.txt").read_bytes()).hexdigest())
            bp, ip = base / "manifest.json", intake / "records.json"
            bp.write_text(json.dumps([b]))
            ip.write_text(json.dumps([r]))
            original_bytes = bp.read_bytes(), ip.read_bytes()
            summary = run(bp, ip, root / "audit")
            self.assertEqual(summary["decisionCounts"], {"exact-rgb-existing": 1})
            self.assertEqual(summary["baseManifestSha256"], hashlib.sha256(original_bytes[0]).hexdigest())
            self.assertEqual((bp.read_bytes(), ip.read_bytes()), original_bytes)
            with self.assertRaises(FileExistsError):
                run(bp, ip, root / "audit")
            with self.assertRaises(ValueError):
                run(bp, ip, intake / "nested-audit")
            (intake / "label.txt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Label hash mismatch"):
                run(bp, ip, root / "bad-audit")
            self.assertFalse((root / "bad-audit").exists())


if __name__ == "__main__":
    unittest.main()
