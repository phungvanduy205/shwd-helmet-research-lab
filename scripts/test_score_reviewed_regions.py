import hashlib
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import scripts.score_reviewed_regions as scorer
from scripts.score_reviewed_regions import match_objects, score_case, score_report


def create_fixture(base_dir, case_key="case1", image_rel="images/img1.jpg", img_bytes=b"TEST_IMAGE_BYTES_123"):
    img_path = base_dir / image_rel
    img_path.parent.mkdir(parents=True, exist_ok=True)
    img_path.write_bytes(img_bytes)
    img_sha = hashlib.sha256(img_bytes).hexdigest()

    annotations = {
        "scope": "reviewed-development-cohort",
        "annotationPolicy": "strict-reviewed",
        "cases": {
            case_key: {
                "image": image_rel,
                "inputSha256": img_sha,
                "exhaustive": False,
                "objects": [{"id": "obj1", "classId": 0, "box": [0, 0, 10, 10]}],
                "negativeRegions": [{"id": "neg1", "box": [50, 50, 60, 60]}],
            }
        },
    }
    ann_path = base_dir / "annotations.json"
    ann_path.write_text(json.dumps(annotations), encoding="utf-8")

    report = {
        "rows": [
            {
                "case": case_key,
                "model": "yolov8n",
                "status": 200,
                "inputSha256": img_sha,
                "response": {
                    "counts": {"hat": 1, "person": 0},
                    "detections": [{"classId": 0, "box": [0, 0, 10, 10]}],
                },
            }
        ]
    }
    in_path = base_dir / "report.json"
    in_path.write_text(json.dumps(report), encoding="utf-8")

    return {
        "img_path": img_path,
        "img_sha": img_sha,
        "ann_path": ann_path,
        "in_path": in_path,
        "annotations": annotations,
        "report": report,
    }


class ReviewedRegionTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_score_reviewed_"))
        self._orig_root = scorer.ROOT
        scorer.ROOT = self.temp_dir

    def tearDown(self):
        scorer.ROOT = self._orig_root
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_matching_does_not_count_one_prediction_for_two_heads(self):
        objects = [{"id": "a", "classId": 0, "box": [0, 0, 10, 10]},
                   {"id": "b", "classId": 0, "box": [5, 0, 15, 10]}]
        self.assertEqual(len(match_objects(objects, [{"box": [2, 0, 12, 10], "classId": 0}])), 1)

    def test_augmenting_match_preserves_neighbor_when_first_choice_conflicts(self):
        objects = [{"id": "a", "classId": 0, "box": [0, 0, 10, 10]},
                   {"id": "b", "classId": 0, "box": [6, 0, 16, 10]}]
        predictions = [{"box": [2, 0, 12, 10], "classId": 0},
                       {"box": [-3, 0, 7, 10], "classId": 0}]
        self.assertEqual(len(match_objects(objects, predictions)), 2)

    def test_wrong_class_is_localized_but_not_correctly_classified(self):
        case = {"objects": [{"id": "a", "classId": 0, "box": [0, 0, 10, 10]}],
                "negativeRegions": [{"id": "vest", "box": [20, 20, 30, 30]}], "exhaustive": False}
        result = score_case(case, [{"box": [0, 0, 10, 10], "classId": 1},
                                   {"box": [20, 20, 30, 30], "classId": 0}])
        self.assertEqual(result["locatedReviewedObjects"], 1)
        self.assertEqual(result["correctlyClassifiedReviewedObjects"], 0)
        self.assertEqual(len(result["negativeRegionHits"]), 1)
        self.assertFalse(result["exhaustiveAnnotations"])

    def test_iou_threshold_30_vs_50_behavior(self):
        """IoU=0.40 box matches with threshold .30 but fails with threshold .50."""
        # Box A: [0, 0, 10, 10] (area 100)
        # Box B: [0, 0, 10, 25] (area 250, intersection 100, union 250 -> IoU 0.40)
        case = {
            "objects": [{"id": "obj1", "classId": 0, "box": [0, 0, 10, 10]}],
            "negativeRegions": [],
            "exhaustive": True,
        }
        dets = [{"classId": 0, "box": [0, 0, 10, 25]}]

        res_30 = score_case(case, dets, iou_threshold=0.30)
        self.assertEqual(res_30["locatedReviewedObjects"], 1)
        self.assertEqual(res_30["correctlyClassifiedReviewedObjects"], 1)
        self.assertEqual(res_30["missedReviewedIds"], [])
        self.assertAlmostEqual(res_30["matchingIoU"], 0.30)
        self.assertIn("IoU >= 0.30", res_30["matching"])

        res_50 = score_case(case, dets, iou_threshold=0.50)
        self.assertEqual(res_50["locatedReviewedObjects"], 0)
        self.assertEqual(res_50["correctlyClassifiedReviewedObjects"], 0)
        self.assertEqual(res_50["missedReviewedIds"], ["obj1"])
        self.assertAlmostEqual(res_50["matchingIoU"], 0.50)
        self.assertIn("IoU >= 0.50", res_50["matching"])

    def test_custom_annotation_path_and_no_annotation_policy(self):
        """score_report with custom annotation path, preserved scope, and missing annotationPolicy as null."""
        f = create_fixture(self.temp_dir)
        # Remove annotationPolicy
        ann_data = json.loads(f["ann_path"].read_text(encoding="utf-8"))
        del ann_data["annotationPolicy"]
        ann_data["scope"] = "custom-web-cohort-202611"
        custom_ann_path = self.temp_dir / "custom_reviewed.json"
        custom_ann_path.write_text(json.dumps(ann_data), encoding="utf-8")

        out_path = self.temp_dir / "scored_custom.json"
        report = score_report(
            input_path=f["in_path"],
            annotations_path=custom_ann_path,
            output_path=out_path,
            iou_threshold=0.50,
        )

        self.assertTrue(out_path.is_file())
        self.assertEqual(report["scope"], "custom-web-cohort-202611")
        self.assertIsNone(report["annotationPolicy"])
        self.assertAlmostEqual(report["matchingIoU"], 0.50)
        self.assertIn("IoU >= 0.50", report["matching"])
        self.assertEqual(report["annotationPath"], str(custom_ann_path.resolve()))
        self.assertEqual(report["annotationSha256"], hashlib.sha256(custom_ann_path.read_bytes()).hexdigest())
        self.assertEqual(report["inputReportPath"], str(f["in_path"].resolve()))
        self.assertEqual(report["inputReportSha256"], hashlib.sha256(f["in_path"].read_bytes()).hexdigest())

    def test_hash_mismatch_rejections(self):
        """Mismatched row inputSha256 or annotation inputSha256 must be rejected."""
        f = create_fixture(self.temp_dir)

        # 1. Row hash mismatch
        bad_report = json.loads(f["in_path"].read_text(encoding="utf-8"))
        bad_report["rows"][0]["inputSha256"] = "f" * 64
        bad_rep_path = self.temp_dir / "bad_report_hash.json"
        bad_rep_path.write_text(json.dumps(bad_report), encoding="utf-8")
        out1 = self.temp_dir / "out1.json"
        with self.assertRaises(ValueError) as ctx:
            score_report(bad_rep_path, f["ann_path"], out1)
        self.assertIn("does not match reviewed image SHA", str(ctx.exception))
        self.assertFalse(out1.exists())

        # 2. Annotation hash mismatch
        bad_ann = json.loads(f["ann_path"].read_text(encoding="utf-8"))
        bad_ann["cases"]["case1"]["inputSha256"] = "0" * 64
        bad_ann_path = self.temp_dir / "bad_ann_hash.json"
        bad_ann_path.write_text(json.dumps(bad_ann), encoding="utf-8")
        out2 = self.temp_dir / "out2.json"
        with self.assertRaises(ValueError) as ctx:
            score_report(f["in_path"], bad_ann_path, out2)
        self.assertIn("Annotation inputSha256", str(ctx.exception))
        self.assertFalse(out2.exists())

    def test_unknown_case_rejection(self):
        """Report referencing unknown case key must fail before output creation."""
        f = create_fixture(self.temp_dir)
        bad_rep = json.loads(f["in_path"].read_text(encoding="utf-8"))
        bad_rep["rows"][0]["case"] = "unknown_case_key"
        bad_rep_path = self.temp_dir / "bad_case_rep.json"
        bad_rep_path.write_text(json.dumps(bad_rep), encoding="utf-8")
        out = self.temp_dir / "out_unknown_case.json"
        with self.assertRaises(ValueError) as ctx:
            score_report(bad_rep_path, f["ann_path"], out)
        self.assertIn("unknown case key", str(ctx.exception))
        self.assertFalse(out.exists())

    def test_malformed_and_nan_boxes_rejection(self):
        """NaN coordinates or non-positive box geometry must be rejected."""
        f = create_fixture(self.temp_dir)

        bad_boxes = [
            [0, 0, float("nan"), 10],
            [10, 0, 5, 10],   # x2 <= x1
            [0, 10, 10, 5],   # y2 <= y1
            [0, 0, 10, 0],    # height == 0
            [0, 0, 0, 10],    # width == 0
            [0, 0, 10],       # not 4 elements
        ]
        for idx, bb in enumerate(bad_boxes):
            bad_rep = json.loads(f["in_path"].read_text(encoding="utf-8"))
            bad_rep["rows"][0]["response"]["detections"] = [{"classId": 0, "box": bb}]
            p = self.temp_dir / f"bad_box_rep_{idx}.json"
            p.write_text(json.dumps(bad_rep), encoding="utf-8")
            out = self.temp_dir / f"out_bad_box_{idx}.json"
            with self.assertRaises(ValueError):
                score_report(p, f["ann_path"], out)
            self.assertFalse(out.exists())

    def test_invalid_class_rejection(self):
        """Strict class ID 0 or 1 required; 2, -1, '0', or bool must fail."""
        f = create_fixture(self.temp_dir)
        invalid_classes = [2, -1, "0", True, None]
        for idx, bad_cls in enumerate(invalid_classes):
            bad_rep = json.loads(f["in_path"].read_text(encoding="utf-8"))
            bad_rep["rows"][0]["response"]["detections"] = [{"classId": bad_cls, "box": [0, 0, 10, 10]}]
            p = self.temp_dir / f"bad_cls_rep_{idx}.json"
            p.write_text(json.dumps(bad_rep), encoding="utf-8")
            out = self.temp_dir / f"out_bad_cls_{idx}.json"
            with self.assertRaises(ValueError):
                score_report(p, f["ann_path"], out)
            self.assertFalse(out.exists())

    def test_duplicate_ids_and_rows_rejection(self):
        """Duplicate object IDs within a case and duplicate (case, model) rows must be rejected."""
        f = create_fixture(self.temp_dir)

        # 1. Duplicate object ID in case
        bad_ann = json.loads(f["ann_path"].read_text(encoding="utf-8"))
        bad_ann["cases"]["case1"]["objects"] = [
            {"id": "head1", "classId": 0, "box": [0, 0, 10, 10]},
            {"id": "head1", "classId": 0, "box": [20, 20, 30, 30]},
        ]
        p_ann = self.temp_dir / "dup_obj_ann.json"
        p_ann.write_text(json.dumps(bad_ann), encoding="utf-8")
        out1 = self.temp_dir / "out_dup_obj.json"
        with self.assertRaises(ValueError) as ctx:
            score_report(f["in_path"], p_ann, out1)
        self.assertIn("Duplicate object id", str(ctx.exception))
        self.assertFalse(out1.exists())

        # 2. Duplicate case/model row in report
        bad_rep = json.loads(f["in_path"].read_text(encoding="utf-8"))
        bad_rep["rows"].append(dict(bad_rep["rows"][0]))
        p_rep = self.temp_dir / "dup_row_rep.json"
        p_rep.write_text(json.dumps(bad_rep), encoding="utf-8")
        out2 = self.temp_dir / "out_dup_row.json"
        with self.assertRaises(ValueError) as ctx:
            score_report(p_rep, f["ann_path"], out2)
        self.assertIn("Duplicate case and model row", str(ctx.exception))
        self.assertFalse(out2.exists())

    def test_failed_rows_explicitly_recorded(self):
        """Failed HTTP rows are not silently dropped; recorded with error and status."""
        f = create_fixture(self.temp_dir)
        rep_data = json.loads(f["in_path"].read_text(encoding="utf-8"))
        rep_data["rows"].append({
            "case": "case1",
            "model": "yolo11n",
            "status": 500,
            "error": "CUDA out of memory",
        })
        rep_path = self.temp_dir / "report_with_failure.json"
        rep_path.write_text(json.dumps(rep_data), encoding="utf-8")

        out = self.temp_dir / "out_with_failure.json"
        res = score_report(rep_path, f["ann_path"], out)

        self.assertEqual(len(res["rows"]), 2)
        self.assertEqual(len(res.get("failedRows", [])), 1)
        failed = res["failedRows"][0]
        self.assertEqual(failed["case"], "case1")
        self.assertEqual(failed["model"], "yolo11n")
        self.assertEqual(failed["status"], 500)
        self.assertIn("CUDA out of memory", failed["error"])
        self.assertFalse(failed["scored"])

    def test_empty_rows_and_no_successful_rows_rejection(self):
        """Empty rows list, empty row dict, or reports without successful rows must fail."""
        f = create_fixture(self.temp_dir)

        # Empty rows list
        p1 = self.temp_dir / "empty_rows.json"
        p1.write_text(json.dumps({"rows": []}), encoding="utf-8")
        with self.assertRaises(ValueError):
            score_report(p1, f["ann_path"], self.temp_dir / "out_e1.json")

        # Only failed rows (0 successful rows)
        p2 = self.temp_dir / "all_failed.json"
        p2.write_text(json.dumps({"rows": [{"case": "case1", "model": "yolov8n", "status": 500}]}), encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            score_report(p2, f["ann_path"], self.temp_dir / "out_e2.json")
        self.assertIn("no successful rows", str(ctx.exception))

        # Empty row dict
        p3 = self.temp_dir / "empty_dict_row.json"
        p3.write_text(json.dumps({"rows": [{}]}), encoding="utf-8")
        with self.assertRaises(ValueError):
            score_report(p3, f["ann_path"], self.temp_dir / "out_e3.json")

    def test_existing_output_preservation_and_overwrite_rejection(self):
        """Existing output files must not be overwritten; output cannot overwrite inputs."""
        f = create_fixture(self.temp_dir)

        existing_out = self.temp_dir / "already_exists.json"
        existing_out.write_text("PRESERVED_CONTENT_XYZ", encoding="utf-8")

        with self.assertRaises(FileExistsError):
            score_report(f["in_path"], f["ann_path"], existing_out)
        self.assertEqual(existing_out.read_text(encoding="utf-8"), "PRESERVED_CONTENT_XYZ")

        with self.assertRaises(ValueError):
            score_report(f["in_path"], f["ann_path"], f["in_path"])

        with self.assertRaises(ValueError):
            score_report(f["in_path"], f["ann_path"], f["ann_path"])

    def test_iou_threshold_range_validation(self):
        """iou_threshold must be strictly finite and in (0, 1]."""
        f = create_fixture(self.temp_dir)
        invalid_thresholds = [0.0, -0.1, 1.05, float("nan"), float("inf"), True, False]
        for idx, bad_t in enumerate(invalid_thresholds):
            out = self.temp_dir / f"out_thresh_{idx}.json"
            with self.assertRaises(ValueError):
                score_report(f["in_path"], f["ann_path"], out, iou_threshold=bad_t)
            self.assertFalse(out.exists())

    def test_non_workspace_local_image_path_rejected(self):
        """Image path escaping ROOT via traversal must be rejected."""
        f = create_fixture(self.temp_dir)
        bad_ann = json.loads(f["ann_path"].read_text(encoding="utf-8"))
        bad_ann["cases"]["case1"]["image"] = "../../outside.jpg"
        bad_ann_path = self.temp_dir / "bad_traversal_ann.json"
        bad_ann_path.write_text(json.dumps(bad_ann), encoding="utf-8")
        out = self.temp_dir / "out_traversal.json"
        with self.assertRaises(ValueError) as ctx:
            score_report(f["in_path"], bad_ann_path, out)
        self.assertIn("workspace-local", str(ctx.exception))
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()

