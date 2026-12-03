"""test_prepare_roboflow_hard_hats.py - Test suite for Roboflow Hard Hats intake tool.

Exercises intake validation against synthetic zip archives, Pillow images, COCO JSON
structures, and isolated filesystem fixtures. Verifies:
- Reordered COCO category ID name mapping (hardhat -> 0, no-hardhat -> 1)
- Coordinate normalization and box counts
- Byte SHA-256 and canonical RGB pixel deduplication
- Bad coordinate failure (rejects image)
- Missing image file rejection
- Archive traversal and duplicate member protection
- Undeclared category schema rejection
- Provenance archive hash mismatch abort
- Output directory collision refusal
- Frozen dataset manifest and images untouched invariants
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from PIL import Image

SCRIPT_PATH = Path(__file__).with_name("prepare_roboflow_hard_hats.py").resolve()
sys.path.insert(0, str(SCRIPT_PATH.parent))
try:
    from prepare_roboflow_hard_hats import compute_hashes
except ImportError:
    from scripts.prepare_roboflow_hard_hats import compute_hashes



def make_test_image(
    color: Any = "red",
    size: tuple[int, int] = (100, 100),
    fmt: str = "JPEG",
    **kwargs: Any,
) -> bytes:
    """Generate an in-memory test image with deterministic Pillow bytes."""
    bio = io.BytesIO()
    img = Image.new("RGB", size, color)
    img.save(bio, format=fmt, **kwargs)
    return bio.getvalue()


def write_coco_zip(
    dest_path: Path,
    images: list[tuple[int, str, bytes, int, int]],
    annotations: list[dict[str, Any]],
    categories: list[dict[str, Any]],
) -> None:
    """Pack synthetic images and _annotations.coco.json into a zip archive."""
    coco_data = {
        "images": [
            {"id": img_id, "file_name": fname, "width": w, "height": h}
            for (img_id, fname, _, w, h) in images
        ],
        "annotations": annotations,
        "categories": categories,
    }
    with ZipFile(dest_path, "w", compression=ZIP_DEFLATED) as zf:
        zf.writestr("_annotations.coco.json", json.dumps(coco_data, indent=2))
        for _, fname, raw_bytes, _, _ in images:
            zf.writestr(fname, raw_bytes)


class RoboflowHardHatsIntakeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)

        self.source_root = self.root / "source"
        self.source_root.mkdir()

        self.existing_root = self.root / "existing"
        self.existing_root.mkdir()
        self.existing_manifest = self.root / "existing_manifest.json"

        self.output_dir = self.root / "output"

        # Create baseline existing dataset fixture
        self.base_image_bytes = make_test_image(color="blue", size=(120, 80))
        (self.existing_root / "base_existing.jpg").write_bytes(self.base_image_bytes)
        self.base_sha = hashlib.sha256(self.base_image_bytes).hexdigest()

        self.existing_manifest.write_text(
            json.dumps([{"image": "base_existing.jpg", "file_sha256": self.base_sha}], indent=2),
            encoding="utf-8",
        )

        # Create pinned README files
        (self.source_root / "pinned-README.md").write_text(
            "# Roboflow Hard Hats v2 Mirror\nDeclared License: CC BY 4.0\n",
            encoding="utf-8",
        )
        (self.source_root / "pinned-README.roboflow.txt").write_text(
            "Hard Hat Detection Roboflow Universe dataset v2\n",
            encoding="utf-8",
        )

    def write_provenance_for_archives(
        self,
        train_zip: Path,
        valid_zip: Path,
        test_zip: Path,
        revision: str = "rev_synthetic_123",
        overrides: dict[str, Any] | None = None,
    ) -> None:
        """Write download-provenance.json with SHA-256 hashes matching created archives."""
        prov: dict[str, Any] = {
            "source_page": "https://universe.roboflow.com/roboflow-universe-projects/hard-hats-fhbh5/dataset/2",
            "mirror_url": "https://huggingface.co/datasets/keremberke/hard-hat-detection",
            "mirror_revision": revision,
            "archives": [
                {"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                for p in (train_zip, valid_zip, test_zip)
            ],
        }
        if overrides:
            prov.update(overrides)
        (self.source_root / "download-provenance.json").write_text(
            json.dumps(prov, indent=2), encoding="utf-8"
        )

    def run_tool(
        self,
        source_root: Path | None = None,
        existing_manifest: Path | None = None,
        existing_root: Path | None = None,
        output_dir: Path | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Invoke prepare_roboflow_hard_hats.py CLI via subprocess."""
        cmd = [
            sys.executable,
            str(SCRIPT_PATH),
            "--source-root",
            str(source_root or self.source_root),
            "--existing-manifest",
            str(existing_manifest or self.existing_manifest),
            "--existing-root",
            str(existing_root or self.existing_root),
            "--output",
            str(output_dir or self.output_dir),
        ]
        return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")

    def read_json_artifact(self, filename: str) -> Any:
        return json.loads((self.output_dir / filename).read_text(encoding="utf-8"))

    def test_correct_coco_name_mapping_reordered_category_ids(self) -> None:
        """Verify COCO category names map strictly by name regardless of category ID ordering."""
        # Intentionally reorder category IDs: hardhat=10, no-hardhat=5
        categories = [
            {"id": 10, "name": "hardhat"},
            {"id": 5, "name": "no-hardhat"},
        ]
        img_bytes = make_test_image(color="green", size=(200, 200))
        images = [(0, "sample_0.jpg", img_bytes, 200, 200)]
        annotations = [
            {"id": 100, "image_id": 0, "category_id": 10, "bbox": [10, 10, 50, 50]},
            {"id": 101, "image_id": 0, "category_id": 5, "bbox": [70, 70, 40, 40]},
        ]

        train_z = self.source_root / "train.zip"
        valid_z = self.source_root / "valid.zip"
        test_z = self.source_root / "test.zip"

        write_coco_zip(train_z, images, annotations, categories)
        write_coco_zip(valid_z, [], [], categories)
        write_coco_zip(test_z, [], [], categories)
        self.write_provenance_for_archives(train_z, valid_z, test_z)

        proc = self.run_tool()
        self.assertEqual(proc.returncode, 0, f"Tool failed: {proc.stderr}")

        candidates = self.read_json_artifact("candidates.json")
        self.assertEqual(len(candidates), 1)
        record = candidates[0]

        # Verify class counts and mapped boxes: hardhat -> 0 (hat), no-hardhat -> 1 (person)
        self.assertEqual(record["hat_count"], 1)
        self.assertEqual(record["person_count"], 1)
        self.assertEqual(record["class_counts"], {"0": 1, "1": 1})
        self.assertEqual(record["mapped_boxes"][0]["class_id"], 0)
        self.assertEqual(record["mapped_boxes"][0]["name"], "hat")
        self.assertEqual(record["mapped_boxes"][1]["class_id"], 1)
        self.assertEqual(record["mapped_boxes"][1]["name"], "person")

        # Verify generated YOLO label text
        lbl_file = self.output_dir / "labels" / f"{record['id']}.txt"
        self.assertTrue(lbl_file.is_file())
        lines = [line.strip() for line in lbl_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith("0 "))
        self.assertTrue(lines[1].startswith("1 "))

        # Verify gating invariants
        self.assertEqual(record["status"], "NOT_READY_FOR_TRAINING")
        self.assertFalse(record["accepted"])
        self.assertFalse(record["imported"])
        self.assertIsNone(record["project_split"])

        summary = self.read_json_artifact("summary.json")
        self.assertEqual(summary["status"], "NOT_READY_FOR_TRAINING")
        self.assertEqual(summary["counts"]["staged_candidates"], 1)

    def test_normalization_counts(self) -> None:
        """Verify COCO [x, y, w, h] pixel bbox converts to normalized cxcywh correctly."""
        categories = [{"id": 0, "name": "hardhat"}, {"id": 1, "name": "no-hardhat"}]
        # 200 wide x 100 high
        # bbox: [50, 20, 40, 30] -> cx=(50+20)/200=0.35, cy=(20+15)/100=0.35, w=40/200=0.20, h=30/100=0.30
        img_bytes = make_test_image(color="purple", size=(200, 100))
        images = [(0, "norm_test.jpg", img_bytes, 200, 100)]
        annotations = [
            {"id": 1, "image_id": 0, "category_id": 0, "bbox": [50, 20, 40, 30]}
        ]

        train_z = self.source_root / "train.zip"
        valid_z = self.source_root / "valid.zip"
        test_z = self.source_root / "test.zip"

        write_coco_zip(train_z, images, annotations, categories)
        write_coco_zip(valid_z, [], [], categories)
        write_coco_zip(test_z, [], [], categories)
        self.write_provenance_for_archives(train_z, valid_z, test_z)

        proc = self.run_tool()
        self.assertEqual(proc.returncode, 0, proc.stderr)

        candidates = self.read_json_artifact("candidates.json")
        self.assertEqual(len(candidates), 1)
        box = candidates[0]["mapped_boxes"][0]["bbox"]
        self.assertAlmostEqual(box[0], 0.35, places=5)
        self.assertAlmostEqual(box[1], 0.35, places=5)
        self.assertAlmostEqual(box[2], 0.20, places=5)
        self.assertAlmostEqual(box[3], 0.30, places=5)

    def test_sha_and_rgb_dedup(self) -> None:
        """Verify deduplication against frozen dataset byte SHA, RGB pixel hash, and candidate duplicates."""
        categories = [{"id": 0, "name": "hardhat"}, {"id": 1, "name": "no-hardhat"}]

        # 1. Exact byte duplicate of frozen existing image
        byte_dup = self.base_image_bytes

        # Lossless encoding changes file bytes while preserving decoded RGB pixels.
        with Image.open(io.BytesIO(self.base_image_bytes)) as pil_img:
            bio = io.BytesIO()
            pil_img.convert("RGB").save(bio, format="PNG")
            pixel_dup = bio.getvalue()
        self.assertNotEqual(compute_hashes(byte_dup)[0], compute_hashes(pixel_dup)[0])
        self.assertEqual(compute_hashes(byte_dup)[1], compute_hashes(pixel_dup)[1])

        # 3. Completely unique candidate
        unique_bytes = make_test_image(color="orange", size=(120, 80))

        # 4. Duplicate of unique candidate 3
        candidate_dup = unique_bytes

        train_images = [
            (0, "byte_dup.jpg", byte_dup, 120, 80),
            (1, "pixel_dup.png", pixel_dup, 120, 80),
            (2, "unique.jpg", unique_bytes, 120, 80),
            (3, "candidate_dup.jpg", candidate_dup, 120, 80),
        ]
        train_annos = [
            {"id": 1, "image_id": 0, "category_id": 0, "bbox": [10, 10, 20, 20]},
            {"id": 2, "image_id": 1, "category_id": 0, "bbox": [10, 10, 20, 20]},
            {"id": 3, "image_id": 2, "category_id": 0, "bbox": [10, 10, 20, 20]},
            {"id": 4, "image_id": 3, "category_id": 0, "bbox": [10, 10, 20, 20]},
        ]

        train_z = self.source_root / "train.zip"
        valid_z = self.source_root / "valid.zip"
        test_z = self.source_root / "test.zip"

        write_coco_zip(train_z, train_images, train_annos, categories)
        write_coco_zip(valid_z, [], [], categories)
        write_coco_zip(test_z, [], [], categories)
        self.write_provenance_for_archives(train_z, valid_z, test_z)

        proc = self.run_tool()
        self.assertEqual(proc.returncode, 0, proc.stderr)

        candidates = self.read_json_artifact("candidates.json")
        rejections = self.read_json_artifact("rejections.json")

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["source_image_id"], 2)

        rej_reasons = {r["source_image_id"]: r["reasons"] for r in rejections}
        self.assertTrue(any("duplicate_file_sha256_existing" in r for r in rej_reasons[0]))
        self.assertTrue(any("duplicate_pixel_sha256_existing" in r for r in rej_reasons[1]))
        self.assertTrue(any("duplicate_file_sha256_candidate" in r for r in rej_reasons[3]))

    def test_bad_coords_rejects_image(self) -> None:
        """Verify that an image with any invalid box is rejected entirely, not partially kept."""
        categories = [{"id": 0, "name": "hardhat"}, {"id": 1, "name": "no-hardhat"}]
        img0_bytes = make_test_image(color="yellow", size=(100, 100))
        img1_bytes = make_test_image(color="cyan", size=(100, 100))

        images = [
            (0, "clean.jpg", img0_bytes, 100, 100),
            (1, "bad_box.jpg", img1_bytes, 100, 100),
        ]
        # Image 1 has 1 valid box and 1 box with negative x coordinate
        annotations = [
            {"id": 1, "image_id": 0, "category_id": 0, "bbox": [10, 10, 30, 30]},
            {"id": 2, "image_id": 1, "category_id": 0, "bbox": [10, 10, 30, 30]},
            {"id": 3, "image_id": 1, "category_id": 0, "bbox": [-50, 10, 30, 30]},
        ]

        train_z = self.source_root / "train.zip"
        valid_z = self.source_root / "valid.zip"
        test_z = self.source_root / "test.zip"

        write_coco_zip(train_z, images, annotations, categories)
        write_coco_zip(valid_z, [], [], categories)
        write_coco_zip(test_z, [], [], categories)
        self.write_provenance_for_archives(train_z, valid_z, test_z)

        proc = self.run_tool()
        self.assertEqual(proc.returncode, 0, proc.stderr)

        candidates = self.read_json_artifact("candidates.json")
        rejections = self.read_json_artifact("rejections.json")

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["source_image_id"], 0)

        self.assertEqual(len(rejections), 1)
        self.assertEqual(rejections[0]["source_image_id"], 1)
        self.assertTrue(any("bad_annotation" in r for r in rejections[0]["reasons"]))

    def test_missing_image(self) -> None:
        """Verify that missing image referenced in COCO annotations is rejected cleanly."""
        categories = [{"id": 0, "name": "hardhat"}, {"id": 1, "name": "no-hardhat"}]
        present_bytes = make_test_image(color="gray", size=(100, 100))

        # Image 1 is in COCO JSON but its file is omitted from zip
        coco_data = {
            "images": [
                {"id": 0, "file_name": "present.jpg", "width": 100, "height": 100},
                {"id": 1, "file_name": "ghost.jpg", "width": 100, "height": 100},
            ],
            "annotations": [
                {"id": 1, "image_id": 0, "category_id": 0, "bbox": [10, 10, 20, 20]},
                {"id": 2, "image_id": 1, "category_id": 0, "bbox": [10, 10, 20, 20]},
            ],
            "categories": categories,
        }

        train_z = self.source_root / "train.zip"
        with ZipFile(train_z, "w", compression=ZIP_DEFLATED) as zf:
            zf.writestr("_annotations.coco.json", json.dumps(coco_data, indent=2))
            zf.writestr("present.jpg", present_bytes)

        valid_z = self.source_root / "valid.zip"
        test_z = self.source_root / "test.zip"
        write_coco_zip(valid_z, [], [], categories)
        write_coco_zip(test_z, [], [], categories)
        self.write_provenance_for_archives(train_z, valid_z, test_z)

        proc = self.run_tool()
        self.assertEqual(proc.returncode, 0, proc.stderr)

        candidates = self.read_json_artifact("candidates.json")
        rejections = self.read_json_artifact("rejections.json")

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["source_filename"], "present.jpg")

        self.assertEqual(len(rejections), 1)
        self.assertEqual(rejections[0]["source_filename"], "ghost.jpg")
        self.assertIn("image_not_found_in_archive", rejections[0]["reasons"])

    def test_archive_traversal_and_duplicate_member(self) -> None:
        """Verify directory traversal and duplicate members in archive cause fail-closed rejection."""
        categories = [{"id": 0, "name": "hardhat"}, {"id": 1, "name": "no-hardhat"}]

        # Subtest 1: Directory traversal member
        train_z = self.source_root / "train.zip"
        with ZipFile(train_z, "w") as zf:
            zf.writestr("_annotations.coco.json", json.dumps({"images": [], "annotations": [], "categories": categories}))
            zinfo = ZipInfo(filename="../evil.jpg")
            zf.writestr(zinfo, b"evil")

        valid_z = self.source_root / "valid.zip"
        test_z = self.source_root / "test.zip"
        write_coco_zip(valid_z, [], [], categories)
        write_coco_zip(test_z, [], [], categories)
        self.write_provenance_for_archives(train_z, valid_z, test_z)

        proc = self.run_tool()
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse(self.output_dir.exists())

        # Subtest 2: Duplicate member names in zip
        with ZipFile(train_z, "w") as zf:
            zf.writestr("_annotations.coco.json", json.dumps({"images": [], "annotations": [], "categories": categories}))
            zf.writestr("img.jpg", b"1")
            zf.writestr("img.jpg", b"2")

        self.write_provenance_for_archives(train_z, valid_z, test_z)
        proc2 = self.run_tool()
        self.assertNotEqual(proc2.returncode, 0)
        self.assertFalse(self.output_dir.exists())

    def test_undeclared_category(self) -> None:
        """Verify undeclared category in COCO categories schema causes fail-closed abort."""
        undeclared_categories = [
            {"id": 0, "name": "hardhat"},
            {"id": 1, "name": "no-hardhat"},
            {"id": 2, "name": "vest"},  # Undeclared category
        ]
        train_z = self.source_root / "train.zip"
        valid_z = self.source_root / "valid.zip"
        test_z = self.source_root / "test.zip"

        write_coco_zip(train_z, [], [], undeclared_categories)
        write_coco_zip(valid_z, [], [], undeclared_categories)
        write_coco_zip(test_z, [], [], undeclared_categories)
        self.write_provenance_for_archives(train_z, valid_z, test_z)

        proc = self.run_tool()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Undeclared category", proc.stderr)
        self.assertFalse(self.output_dir.exists())

    def test_hash_mismatch(self) -> None:
        """Verify archive SHA-256 mismatch against download-provenance.json causes fail-closed abort."""
        categories = [{"id": 0, "name": "hardhat"}, {"id": 1, "name": "no-hardhat"}]
        train_z = self.source_root / "train.zip"
        valid_z = self.source_root / "valid.zip"
        test_z = self.source_root / "test.zip"

        write_coco_zip(train_z, [], [], categories)
        write_coco_zip(valid_z, [], [], categories)
        write_coco_zip(test_z, [], [], categories)

        # Write incorrect expected hash in provenance
        self.write_provenance_for_archives(
            train_z, valid_z, test_z,
            overrides={"archives": {
                "train.zip": "0000000000000000000000000000000000000000000000000000000000000000",
                "valid.zip": hashlib.sha256(valid_z.read_bytes()).hexdigest(),
                "test.zip": hashlib.sha256(test_z.read_bytes()).hexdigest(),
            }}
        )

        proc = self.run_tool()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("hash mismatch", proc.stderr.lower())
        self.assertFalse(self.output_dir.exists())

    def test_output_collision(self) -> None:
        """Verify pre-existing output directory is refused without modifying existing contents."""
        self.output_dir.mkdir()
        sentinel = self.output_dir / "keep.txt"
        sentinel.write_text("sentinel_content", encoding="utf-8")

        categories = [{"id": 0, "name": "hardhat"}, {"id": 1, "name": "no-hardhat"}]
        train_z = self.source_root / "train.zip"
        valid_z = self.source_root / "valid.zip"
        test_z = self.source_root / "test.zip"
        write_coco_zip(train_z, [], [], categories)
        write_coco_zip(valid_z, [], [], categories)
        write_coco_zip(test_z, [], [], categories)
        self.write_provenance_for_archives(train_z, valid_z, test_z)

        proc = self.run_tool()
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "sentinel_content")
        self.assertFalse((self.output_dir / "candidates.json").exists())

    def test_frozen_inputs_untouched(self) -> None:
        """Verify frozen manifest and existing image bytes remain strictly unmodified."""
        manifest_sha_before = hashlib.sha256(self.existing_manifest.read_bytes()).hexdigest()
        image_sha_before = hashlib.sha256((self.existing_root / "base_existing.jpg").read_bytes()).hexdigest()

        categories = [{"id": 0, "name": "hardhat"}, {"id": 1, "name": "no-hardhat"}]
        img_bytes = make_test_image(color="teal", size=(100, 100))
        images = [(0, "teal.jpg", img_bytes, 100, 100)]
        annotations = [{"id": 1, "image_id": 0, "category_id": 0, "bbox": [10, 10, 20, 20]}]

        train_z = self.source_root / "train.zip"
        valid_z = self.source_root / "valid.zip"
        test_z = self.source_root / "test.zip"
        write_coco_zip(train_z, images, annotations, categories)
        write_coco_zip(valid_z, [], [], categories)
        write_coco_zip(test_z, [], [], categories)
        self.write_provenance_for_archives(train_z, valid_z, test_z)

        proc = self.run_tool()
        self.assertEqual(proc.returncode, 0, proc.stderr)

        manifest_sha_after = hashlib.sha256(self.existing_manifest.read_bytes()).hexdigest()
        image_sha_after = hashlib.sha256((self.existing_root / "base_existing.jpg").read_bytes()).hexdigest()

        self.assertEqual(manifest_sha_before, manifest_sha_after)
        self.assertEqual(image_sha_before, image_sha_after)

        for record in self.read_json_artifact("candidates.json"):
            staged = Path(record["label"]).read_bytes()
            self.assertEqual(hashlib.sha256(staged).hexdigest(), record["label_sha256"])
            self.assertNotIn(b"\r", staged)

        summary = self.read_json_artifact("summary.json")
        self.assertTrue(summary["frozen_manifest_hash"]["verified_unchanged"])
        self.assertEqual(summary["frozen_manifest_hash"]["sha256_before"], manifest_sha_before)
        self.assertEqual(summary["frozen_manifest_hash"]["sha256_after"], manifest_sha_after)

    def test_empty_labels_as_background_candidate(self) -> None:
        """Verify images with zero annotations are staged as background candidates with warning."""
        categories = [{"id": 0, "name": "hardhat"}, {"id": 1, "name": "no-hardhat"}]
        img_bytes = make_test_image(color="brown", size=(100, 100))
        images = [(0, "bg.jpg", img_bytes, 100, 100)]
        annotations: list[dict[str, Any]] = []  # No annotations

        train_z = self.source_root / "train.zip"
        valid_z = self.source_root / "valid.zip"
        test_z = self.source_root / "test.zip"
        write_coco_zip(train_z, images, annotations, categories)
        write_coco_zip(valid_z, [], [], categories)
        write_coco_zip(test_z, [], [], categories)
        self.write_provenance_for_archives(train_z, valid_z, test_z)

        proc = self.run_tool()
        self.assertEqual(proc.returncode, 0, proc.stderr)

        candidates = self.read_json_artifact("candidates.json")
        self.assertEqual(len(candidates), 1)
        record = candidates[0]
        self.assertTrue(record["is_background"])
        self.assertIn("empty_label_background_candidate_not_validated_negative", record["warnings"])
        self.assertEqual(record["hat_count"], 0)
        self.assertEqual(record["person_count"], 0)

        # Verify empty label file
        lbl_file = self.output_dir / "labels" / f"{record['id']}.txt"
        self.assertTrue(lbl_file.is_file())
        self.assertEqual(lbl_file.read_text(encoding="utf-8"), "")


if __name__ == "__main__":
    unittest.main(verbosity=2)

