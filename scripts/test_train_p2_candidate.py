import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.train_p2_candidate import EXPECTED_MANIFEST, build_metadata, parse_args, validate_dataset


class P2RunnerTests(unittest.TestCase):
    def test_args_and_dry_metadata(self):
        args = parse_args(["--name", "p2_probe", "--epochs", "3", "--imgsz", "960", "--dry-run"])
        self.assertEqual(args.imgsz, 960)
        self.assertEqual(build_metadata(args, {"manifestSha256": EXPECTED_MANIFEST}, Path("runs/p2_probe"))["training"]["maxDet"], 400)

    def test_rejects_invalid_name_and_imgsz(self):
        with self.assertRaises(SystemExit):
            parse_args(["--name", "bad name"])
        with self.assertRaises(SystemExit):
            parse_args(["--name", "ok", "--imgsz", "641"])

    def test_manifest_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "manifest.json").write_text("wrong", encoding="utf-8")
            (root / "data.yaml").write_text("names: [hat, person]", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_dataset(root)

    def test_split_separation_and_pairing(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "manifest.json").write_bytes(b"x")
            (root / "data.yaml").write_text("x", encoding="utf-8")
            for split in ("train", "val", "test"):
                (root / "images" / split).mkdir(parents=True)
                (root / "labels" / split).mkdir(parents=True)
                (root / "images" / split / "a.jpg").write_bytes(b"x")
                (root / "labels" / split / "a.txt").write_text("", encoding="utf-8")
            with patch("scripts.train_p2_candidate.sha256_file", return_value=EXPECTED_MANIFEST):
                info = validate_dataset(root)
            self.assertEqual(set(info["splitCounts"]), {"train", "val", "test"})

    def test_metadata_serializes_without_training(self):
        args = parse_args(["--name", "p2_probe", "--dry-run"])
        payload = build_metadata(args, {"manifestSha256": EXPECTED_MANIFEST}, Path("runs/p2_probe"))
        json.dumps(payload)
        self.assertFalse(payload["servingChanged"])


if __name__ == "__main__":
    unittest.main()
