"""Unit tests for SHWD dataset service."""
import csv
import io
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

import backend.dataset as dataset_module
from backend.app import app
from backend.dataset import clear_caches, get_dataset_index, get_thumbnail_bytes


def create_synthetic_dataset(root_dir: Path, count: int = 30) -> None:
    """Create a synthetic SHWD dataset inside root_dir."""
    reports_dir = root_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = [
        ["id", "split", "output_image", "output_label", "image_sha256", "label_sha256", "pixel_sha256"]
    ]
    inventory_rows = [
        ["id", "image", "xml", "width", "height", "hat_objects", "person_objects", "difficult_objects", "image_sha256", "xml_sha256", "pixel_sha256"]
    ]

    for i in range(1, count + 1):
        img_id = f"{i:06d}"
        if i <= 15:
            split = "train"
        elif i <= 23:
            split = "val"
        else:
            split = "test"

        if i % 3 == 0:
            width, height = 800, 600
        elif i % 3 == 1:
            width, height = 600, 900
        else:
            width, height = 500, 500

        # Class distribution:
        # 1..10: hat only
        # 11..20: person only
        # 21..27: both hat and person
        # 28..count: neither
        if i <= 10:
            hat_count, person_count = 2, 0
            label_text = "0 0.5 0.5 0.2 0.2\n0 0.3 0.3 0.1 0.1\n"
        elif i <= 20:
            hat_count, person_count = 0, 1
            label_text = "1 0.6 0.6 0.25 0.25\n"
        elif i <= 27:
            hat_count, person_count = 1, 2
            label_text = "0 0.4 0.4 0.15 0.15\n1 0.7 0.7 0.2 0.2\n1 0.2 0.2 0.1 0.1\n"
        else:
            hat_count, person_count = 0, 0
            label_text = ""

        img_rel = f"images/{split}/{img_id}.jpg"
        lbl_rel = f"labels/{split}/{img_id}.txt"

        img_file = root_dir / img_rel
        lbl_file = root_dir / lbl_rel
        img_file.parent.mkdir(parents=True, exist_ok=True)
        lbl_file.parent.mkdir(parents=True, exist_ok=True)

        # Generate real JPEG image
        img = Image.new("RGB", (width, height), color=(i * 7 % 256, i * 13 % 256, i * 17 % 256))
        img.save(img_file, format="JPEG", quality=80)

        # Write label file
        lbl_file.write_text(label_text, encoding="utf-8")

        manifest_rows.append([img_id, split, img_rel, lbl_rel, "dummy_hash", "dummy_hash", "dummy_hash"])
        inventory_rows.append([
            img_id,
            f"E:\\source\\{img_id}.jpg",
            f"E:\\source\\{img_id}.xml",
            str(width),
            str(height),
            str(hat_count),
            str(person_count),
            "0",
            "dummy_hash",
            "dummy_hash",
            "dummy_hash",
        ])

    with open(reports_dir / "split_manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(manifest_rows)

    with open(reports_dir / "image_inventory.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(inventory_rows)


class DatasetApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.synthetic_root = Path(cls.temp_dir.name)
        create_synthetic_dataset(cls.synthetic_root, count=30)

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def setUp(self):
        clear_caches()
        self.patcher = patch.object(dataset_module, "DATASET_ROOT", self.synthetic_root)
        self.patcher.start()
        self.client = TestClient(app)

    def tearDown(self):
        self.patcher.stop()
        clear_caches()

    def test_pagination_count_and_sample_structure(self):
        """Verify default pagination count, metadata fields and normalized boxes."""
        response = self.client.get("/api/dataset?page=1&pageSize=10")
        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertEqual(data["totalDataset"], 30)
        self.assertEqual(data["total"], 30)
        self.assertEqual(data["page"], 1)
        self.assertEqual(data["pageSize"], 10)
        self.assertEqual(data["totalPages"], 3)
        self.assertEqual(len(data["items"]), 10)

        first = data["items"][0]
        self.assertEqual(first["id"], "000001")
        self.assertEqual(first["split"], "train")
        self.assertEqual(first["width"], 600)
        self.assertEqual(first["height"], 900)
        self.assertEqual(first["src"], "/api/dataset/images/train/000001.jpg")
        self.assertIsInstance(first["boxes"], list)
        self.assertEqual(len(first["boxes"]), 2)
        # Box format [classId, xc, yc, w, h]
        box = first["boxes"][0]
        self.assertEqual(len(box), 5)
        self.assertIsInstance(box[0], int)
        self.assertIsInstance(box[1], float)

    def test_acrosspages_integrity_and_sorting(self):
        """Verify pagination across all pages is complete, unique, and strictly sorted by ID."""
        all_ids = []
        for p in range(1, 4):
            response = self.client.get(f"/api/dataset?page={p}&pageSize=10")
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data["page"], p)
            self.assertEqual(len(data["items"]), 10)
            page_ids = [item["id"] for item in data["items"]]
            all_ids.extend(page_ids)

        self.assertEqual(len(all_ids), 30)
        self.assertEqual(len(set(all_ids)), 30)
        self.assertEqual(all_ids, sorted(all_ids))

    def test_clamp_excessive_page(self):
        """Excessive page numbers must clamp to the last page."""
        response = self.client.get("/api/dataset?page=99&pageSize=10")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["page"], 3)
        self.assertEqual(data["totalPages"], 3)
        self.assertEqual(len(data["items"]), 10)
        self.assertEqual(data["items"][-1]["id"], "000030")

    def test_empty_search_clamping(self):
        """Zero matches must clamp to page 1 with totalPages 0."""
        response = self.client.get("/api/dataset?search=nonexistent_query_xyz")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["total"], 0)
        self.assertEqual(data["totalDataset"], 30)
        self.assertEqual(data["totalPages"], 0)
        self.assertEqual(data["page"], 1)
        self.assertEqual(data["items"], [])

    def test_split_filtering(self):
        """Verify split filtering for train, val, test, and all."""
        for split, expected_count in [("train", 15), ("val", 8), ("test", 7), ("all", 30)]:
            response = self.client.get(f"/api/dataset?split={split}&pageSize=60")
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data["total"], expected_count)
            if split != "all":
                for item in data["items"]:
                    self.assertEqual(item["split"], split)

    def test_class_filtering(self):
        """Verify class filtering by object count columns."""
        # hat: items 1..10 (hat only) + 21..27 (both) = 17 items
        res_hat = self.client.get("/api/dataset?classFilter=hat&pageSize=60")
        self.assertEqual(res_hat.status_code, 200)
        data_hat = res_hat.json()
        self.assertEqual(data_hat["total"], 17)
        for item in data_hat["items"]:
            has_hat = any(b[0] == 0 for b in item["boxes"])
            self.assertTrue(has_hat)

        # person: items 11..20 (person only) + 21..27 (both) = 17 items
        res_person = self.client.get("/api/dataset?classFilter=person&pageSize=60")
        self.assertEqual(res_person.status_code, 200)
        data_person = res_person.json()
        self.assertEqual(data_person["total"], 17)
        for item in data_person["items"]:
            has_person = any(b[0] == 1 for b in item["boxes"])
            self.assertTrue(has_person)

        # both: items 21..27 = 7 items
        res_both = self.client.get("/api/dataset?classFilter=both&pageSize=60")
        self.assertEqual(res_both.status_code, 200)
        data_both = res_both.json()
        self.assertEqual(data_both["total"], 7)
        for item in data_both["items"]:
            has_hat = any(b[0] == 0 for b in item["boxes"])
            has_person = any(b[0] == 1 for b in item["boxes"])
            self.assertTrue(has_hat and has_person)

    def test_search_filtering(self):
        """Search matches ID or split substring case-insensitively and trimmed."""
        # Exact ID substring
        res = self.client.get("/api/dataset?search=000005")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["total"], 1)
        self.assertEqual(data["items"][0]["id"], "000005")

        # Split substring with whitespace and upper case
        res_split = self.client.get("/api/dataset?search=%20%20VAL%20%20&pageSize=60")
        self.assertEqual(res_split.status_code, 200)
        data_split = res_split.json()
        self.assertEqual(data_split["total"], 8)
        for item in data_split["items"]:
            self.assertEqual(item["split"], "val")

    def test_invalid_query_parameters_return_422(self):
        """Query validation rejects out-of-bounds or malformed parameters."""
        cases = [
            "/api/dataset?page=0",
            "/api/dataset?pageSize=0",
            "/api/dataset?pageSize=61",
            "/api/dataset?split=invalid_split",
            "/api/dataset?classFilter=invalid_class",
            f"/api/dataset?search={'a' * 81}",
        ]
        for url in cases:
            response = self.client.get(url)
            self.assertEqual(response.status_code, 422, f"Expected 422 for {url}")

    def test_lazy_label_loading(self):
        """Verify label files are only loaded for the requested page items."""
        calls = []
        original_read_text = Path.read_text

        def tracking_read_text(path_obj, *args, **kwargs):
            if "labels" in str(path_obj):
                calls.append(str(path_obj))
            return original_read_text(path_obj, *args, **kwargs)

        with patch.object(Path, "read_text", autospec=True, side_effect=tracking_read_text):
            response = self.client.get("/api/dataset?page=1&pageSize=5")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(len(calls), 5)
            data = response.json()
            self.assertEqual(len(data["items"]), 5)
            self.assertTrue(all(len(item["boxes"]) > 0 for item in data["items"]))
            for item in data["items"]:
                self.assertGreater(len(item["boxes"]), 0)

    def test_label_parsing_strictness_corrupt_missing_empty(self):
        """Verify corrupt annotations and missing label files raise 503, and empty labels remain empty lists."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            create_synthetic_dataset(temp_root, count=5)
            with patch.object(dataset_module, "DATASET_ROOT", temp_root):
                clear_caches()

                # 1. Empty valid label remains [] (negative image)
                lbl_1 = temp_root / "labels" / "train" / "000001.txt"
                lbl_1.write_text("", encoding="utf-8")
                res = self.client.get("/api/dataset?page=1&pageSize=1")
                self.assertEqual(res.status_code, 200)
                self.assertEqual(res.json()["items"][0]["boxes"], [])

                # 2. Corrupt annotations return 503 with 'Invalid dataset annotation: {item.id}'
                corrupt_cases = [
                    "0 0.5 0.5 0.2",              # 4 fields
                    "0 0.5 0.5 0.2 0.2 0.1",      # 6 fields
                    "2 0.5 0.5 0.2 0.2",          # class not in (0, 1)
                    "hat 0.5 0.5 0.2 0.2",        # non-integer class
                    "0 nan 0.5 0.2 0.2",          # non-finite coordinate
                    "0 1.5 0.5 0.2 0.2",          # center x > 1
                    "0 -0.1 0.5 0.2 0.2",         # center x < 0
                    "0 0.5 0.5 0.0 0.2",          # width <= 0
                    "0 0.5 0.5 1.2 0.2",          # width > 1
                ]
                for corrupt_content in corrupt_cases:
                    lbl_1.write_text(corrupt_content, encoding="utf-8")
                    res_corrupt = self.client.get("/api/dataset?page=1&pageSize=1")
                    self.assertEqual(res_corrupt.status_code, 503)
                    self.assertIn("Invalid dataset annotation: 000001", res_corrupt.json()["detail"])

                # 3. Missing label file returns 503 with 'Missing dataset annotation: {item.id}'
                lbl_1.unlink()
                res_missing = self.client.get("/api/dataset?page=1&pageSize=1")
                self.assertEqual(res_missing.status_code, 503)
                self.assertIn("Missing dataset annotation: 000001", res_missing.json()["detail"])

    def test_original_image_serving(self):
        """Original image serving returns FileResponse with unaltered dimensions."""
        response = self.client.get("/api/dataset/images/train/000001.jpg")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "image/jpeg")

        with Image.open(io.BytesIO(response.content)) as img:
            self.assertEqual((img.width, img.height), (600, 900))

    def test_thumbnail_serving_and_dimensions(self):
        """Thumbnail serving returns JPEG <= 480x320 with preserved aspect ratio and cache headers."""
        response = self.client.get("/api/dataset/images/train/000001.jpg?thumbnail=true")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "image/jpeg")
        self.assertIn("public,max-age=3600", response.headers.get("cache-control", "").replace(" ", ""))

        with Image.open(io.BytesIO(response.content)) as thumb:
            self.assertLessEqual(thumb.width, 480)
            self.assertLessEqual(thumb.height, 320)
            # Original was 600x900 (ratio 2/3)
            # Thumbnail max height 320 => width = 320 * (600/900) = 213
            orig_ratio = 600 / 900
            thumb_ratio = thumb.width / thumb.height
            self.assertAlmostEqual(orig_ratio, thumb_ratio, delta=0.03)

        # Second request hits LRU cache
        cached_response = self.client.get("/api/dataset/images/train/000001.jpg?thumbnail=true")
        self.assertEqual(cached_response.status_code, 200)
        self.assertEqual(response.content, cached_response.content)

    def test_path_traversal_and_invalid_asset_requests(self):
        """Ensure path traversal, disallowed extensions, and missing assets return 404."""
        cases = [
            "/api/dataset/images/train/..%2F..%2Freports%2Fsplit_manifest.csv",
            "/api/dataset/images/train/000001.txt",
            "/api/dataset/images/train/000001.exe",
            "/api/dataset/images/train/nonexistent_image.jpg",
            "/api/dataset/images/unknown_split/000001.jpg",
        ]
        for url in cases:
            res = self.client.get(url)
            self.assertEqual(res.status_code, 404, f"Expected 404 for {url}")

    def test_missing_dataset_returns_actionable_503(self):
        """Missing dataset directory or manifest files must return 503 with actionable detail."""
        with tempfile.TemporaryDirectory() as empty_dir:
            with patch.object(dataset_module, "DATASET_ROOT", Path(empty_dir)):
                clear_caches()
                res_list = self.client.get("/api/dataset")
                self.assertEqual(res_list.status_code, 503)
                data = res_list.json()
                self.assertIn("detail", data)
                self.assertIn("SHWD dataset not found", data["detail"])

                res_img = self.client.get("/api/dataset/images/train/000001.jpg")
                self.assertEqual(res_img.status_code, 503)


class RealDatasetSmokeTest(unittest.TestCase):
    """Smoke test against the actual fixed dataset if present on disk."""

    def test_real_dataset_presence_if_available(self):
        if dataset_module.DATASET_ROOT.is_dir():
            manifest = dataset_module.DATASET_ROOT / "reports" / "split_manifest.csv"
            inventory = dataset_module.DATASET_ROOT / "reports" / "image_inventory.csv"
            if manifest.is_file() and inventory.is_file():
                clear_caches()
                client = TestClient(app)
                res = client.get("/api/dataset?page=1&pageSize=5")
                self.assertEqual(res.status_code, 200)
                data = res.json()
                self.assertGreater(data["totalDataset"], 0)
                self.assertEqual(len(data["items"]), 5)


if __name__ == "__main__":
    unittest.main()
