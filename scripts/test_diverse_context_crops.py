import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
from scripts.build_diverse_context_crops import build, crop_labels, enclosing_crop, labels_to_pixels, select_diverse


class DiverseCropsTests(unittest.TestCase):
    def test_expansion_avoids_cutting_neighbor(self):
        boxes = [(0, 45, 45, 55, 55), (1, 64, 44, 78, 58)]
        rectangle = enclosing_crop(boxes, 0, 100, 100)
        self.assertGreaterEqual(rectangle[2], 78)
        rows = crop_labels(boxes, rectangle)
        self.assertEqual(len(rows), 2)
        self.assertEqual([row[0] for row in rows], [0, 1])
        for row, original in zip(rows, boxes):
            _, x, y, w, h = row
            left, top, right, bottom = rectangle
            self.assertAlmostEqual((x-w/2)*(right-left)+left, original[1])
            self.assertAlmostEqual((y+h/2)*(bottom-top)+top, original[4])

    def test_clipped_head_cannot_be_silently_dropped(self):
        with self.assertRaisesRegex(ValueError, "partially clipped"):
            crop_labels([(0, 2, 2, 12, 12)], (5, 5, 20, 20))

    def test_boundary_touch_is_not_intersection(self):
        self.assertEqual(crop_labels([(0, 0, 0, 10, 10)], (10, 10, 20, 20)), [])

    def test_large_expansion_rejected(self):
        boxes = [(0, 45, 45, 55, 55), (1, 0, 0, 100, 100)]
        self.assertIsNone(enclosing_crop(boxes, 0, 100, 100))

    def test_invalid_labels(self):
        for text in ("2 .5 .5 .1 .1", "0 nan .5 .1 .1", "0 0 0 .4 .4", "0 .5 .5 0 .1"):
            with self.assertRaises(ValueError):
                labels_to_pixels(text, 100, 200)

    def test_selection_diversity_group_caps_and_reproducibility(self):
        proposals = [{"parent_id": str(p), "source_group": str(p//2), "target_class": c,
                      "target_index": i*2+c, "rectangle": [i, c, 20+i, 20+c]}
                     for p in range(8) for c in (0, 1) for i in range(3)]
        selected = select_diverse(proposals, 8, per_parent=3, per_group=2)
        self.assertEqual(len(selected), 8)
        self.assertEqual(len({p["parent_id"] for p in selected}), 8)
        self.assertEqual(sum(p["target_class"] == 0 for p in selected), 4)
        self.assertEqual(selected, select_diverse(list(reversed(proposals)), 8, per_parent=3, per_group=2))

    def test_no_majority_backfill_when_minority_is_exhausted(self):
        proposals = [{"parent_id": str(p), "source_group": str(p), "target_class": int(p != 0),
                      "target_index": 0, "rectangle": [0, 0, 20, 20]} for p in range(12)]
        selected = select_diverse(proposals, 10)
        self.assertEqual(len(selected), 2)
        self.assertEqual([p["target_class"] for p in selected], [0, 1])

    def test_generated_pixels_labels_and_frozen_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset, output = root/"original", root/"candidate"
            records = []
            frozen = {}
            for split in ("train", "val", "test"):
                (dataset/"images"/split).mkdir(parents=True)
                (dataset/"labels"/split).mkdir(parents=True)
                image, label = dataset/"images"/split/(split+".png"), dataset/"labels"/split/(split+".txt")
                Image.new("RGB", (200, 100), "white").save(image)
                label.write_bytes(b"0 0.5 0.5 0.03 0.04\n1 0.56 0.5 0.03 0.04\n")
                digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
                records.append({"id": split, "split": split, "source_group": "source_"+split,
                                "width": 200, "height": 100, "image": image.relative_to(dataset).as_posix(),
                                "label": label.relative_to(dataset).as_posix(), "sha256": digest(image), "label_sha256": digest(label)})
                frozen[image], frozen[label] = image.read_bytes(), label.read_bytes()
            synthetic_image, synthetic_label = dataset/"images"/"train"/"synthetic.png", dataset/"labels"/"train"/"synthetic.txt"
            synthetic_image.write_bytes((dataset/"images"/"train"/"train.png").read_bytes())
            synthetic_label.write_bytes((dataset/"labels"/"train"/"train.txt").read_bytes())
            records.append({**records[0], "id": "synthetic", "synthetic": True,
                            "image": "images/train/synthetic.png", "label": "labels/train/synthetic.txt"})
            frozen[synthetic_image], frozen[synthetic_label] = synthetic_image.read_bytes(), synthetic_label.read_bytes()
            manifest = dataset/"manifest.json"
            manifest.write_text(json.dumps(records))
            frozen[manifest] = manifest.read_bytes()
            result = build(dataset, output, max_crops=8)
            generated = json.loads((output/"manifest.json").read_text())
            self.assertEqual(result["uniqueParents"], 1)
            self.assertEqual(result["sourceTrainImages"], 2)
            self.assertEqual(result["sourceTrainExistingSyntheticImages"], 1)
            self.assertEqual(result["newIndependentImages"], 0)
            self.assertLessEqual(result["derivedCrops"], 3)
            self.assertTrue(all(r["parent_id"] == "train" for r in generated["records"]))
            for row in generated["records"]:
                with Image.open(output/row["image"]) as im:
                    self.assertEqual(im.size, (row["rectangle"][2]-row["rectangle"][0], row["rectangle"][3]-row["rectangle"][1]))
                self.assertTrue(labels_to_pixels((output/row["label"]).read_text(), *im.size))
                self.assertNotIn(b"\r", (output/row["label"]).read_bytes())
            self.assertEqual({p:p.read_bytes() for p in frozen}, frozen)
            self.assertTrue(str(dataset/"images"/"val").replace("\\", "/") in (output/"data.yaml").read_text())
            with self.assertRaises(FileExistsError):
                build(dataset, output)
            with self.assertRaises(ValueError):
                build(dataset, dataset/"nested-output")


if __name__ == "__main__":
    unittest.main()
