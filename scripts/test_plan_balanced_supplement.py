#!/usr/bin/env python3
"""Comprehensive unittest suite for plan_balanced_supplement.py.

Verifies:
  1. Pending pool yields zero eligible candidates and merge_ready=false.
  2. Eligible candidate filtered by each license and review gate.
  3. Exact count arithmetic on frozen SHWD manifests and candidate scenarios.
  4. Immutability of source files and atomic refusal on output collision.
  5. Clear validation errors on malformed records and files.
  6. Identical extraction across both manifest shapes (array and {records: [...]}).
  7. Strata classification rules including small head and reviewed hard negative headwear.
  8. CLI exit codes and behavior.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from scripts.plan_balanced_supplement import (
    PLAN_STATUS,
    SMALL_HEAD_PIXEL_AREA,
    check_candidate_eligibility,
    classify_candidate_strata,
    compute_scenarios,
    extract_box_counts,
    extract_existing_manifest,
    evaluate_candidate_pool,
    main,
    plan_balanced_supplement,
    save_output_refusing_overwrite,
)


def compute_file_sha256(path: Path) -> str:
    """Compute SHA256 of file bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class TestPlanBalancedSupplement(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.test_dir = Path(self.temp_dir.name)

        # Canonical project root
        self.project_root = Path(__file__).resolve().parents[1]
        self.real_pending_pool_path = (
            self.project_root
            / "docs"
            / "reports"
            / "supplement-intake-20261030"
            / "construction-ppe-checked"
            / "candidates.json"
        )

        # Create standard frozen SHWD manifest fixture matching exact historical counts:
        # train: 9590 hats, 77342 persons
        # val:   1282 hats, 17967 persons
        # test:  1876 hats, 22538 persons
        self.frozen_manifest_dict = {
            "records": [
                {
                    "split": "train",
                    "images": 4823,
                    "objects": {"hat": 9590, "person": 77342},
                    "provenance": "frozen_exact9000",
                },
                {
                    "split": "val",
                    "images": 1205,
                    "objects": {"hat": 1282, "person": 17967},
                    "provenance": "frozen_exact9000",
                },
                {
                    "split": "test",
                    "images": 1514,
                    "objects": {"hat": 1876, "person": 22538},
                    "provenance": "frozen_exact9000",
                },
            ]
        }
        self.manifest_file = self.test_dir / "frozen_manifest.json"
        self.manifest_file.write_text(json.dumps(self.frozen_manifest_dict, indent=2), encoding="utf-8")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_pending_pool_yields_zero_eligible(self) -> None:
        """Verify that the real pending candidate pool yields zero eligible candidates and merge_ready=false."""
        if not self.real_pending_pool_path.is_file():
            self.skipTest(f"Pending pool file not found at {self.real_pending_pool_path}")

        output_path = self.test_dir / "plan_output_pending.json"
        report = plan_balanced_supplement(
            existing_manifest_path=self.manifest_file,
            candidates_path=self.real_pending_pool_path,
            output_path=output_path,
            target_hat_ratio=0.25,
            max_candidates=500,
        )

        self.assertEqual(report["status"], PLAN_STATUS)
        self.assertTrue(report["frozen_dataset_unchanged"])
        self.assertFalse(report["merge_ready"], "Pending pool must produce merge_ready=False")

        pool_stats = report["candidate_pool"]
        self.assertEqual(pool_stats["eligible_candidates_count"], 0)
        self.assertGreater(pool_stats["total_candidates"], 0)
        self.assertEqual(pool_stats["ineligible_candidates_count"], pool_stats["total_candidates"])

        # Eligible box counts must be zero
        self.assertEqual(
            pool_stats["eligible_box_counts"],
            {"hat_count": 0, "person_count": 0, "total_boxes": 0},
        )
        self.assertEqual(
            pool_stats["eligible_strata_counts"],
            {
                "hat_only": 0,
                "person_only": 0,
                "both": 0,
                "small_head": 0,
                "construction_context": 0,
                "hard_negative": 0,
            },
        )

        # Reasons for ineligibility must explicitly detail pending gates
        reasons = pool_stats["ineligibility_reasons"]
        self.assertIn("accepted_is_not_true", reasons)
        self.assertIn("rights_review_pending", reasons)
        self.assertIn("visual_review_pending", reasons)

        # Merge-ready scenarios must contain only the baseline
        merge_scenarios = report["scenarios"]["merge_ready_scenarios"]
        self.assertEqual(len(merge_scenarios), 1)
        self.assertEqual(merge_scenarios[0]["scenario_id"], "frozen_train_baseline")
        self.assertEqual(merge_scenarios[0]["candidates_selected"], 0)

        # Output file must exist and be deterministic valid JSON
        self.assertTrue(output_path.is_file())
        reloaded = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(reloaded["status"], PLAN_STATUS)
        self.assertFalse(reloaded["merge_ready"])

    def test_eligible_candidate_passes_when_all_gates_satisfied(self) -> None:
        """Verify that a candidate passes eligibility if and only if all gates are satisfied."""
        candidate = {
            "id": "cand_perfect",
            "source_url": "https://example.com/dataset",
            "label_path": "labels/train/img01.txt",
            "image_path": "images/train/img01.jpg",
            "hat_count": 4,
            "person_count": 1,
            "accepted": True,
            "imported": False,
            "project_split": None,
            "status": "reviewed",
            "license": "CC-BY-4.0",
            "license_evidence": "CC-BY-4.0 verified upstream license",
            "annotation_review_status": "PASS",
            "semantic_review_status": "PASS",
            "scene_review_status": "PASS",
            "construction_review_status": "PASS",
            "rights_review_pending": False,
            "pending_visual_review": False,
        }
        is_eligible, reasons = check_candidate_eligibility(candidate)
        self.assertTrue(is_eligible, f"Expected eligible, got reasons: {reasons}")
        self.assertEqual(reasons, [])

    def test_eligible_record_filtered_by_each_gate(self) -> None:
        """Verify that failure of any individual eligibility gate rejects the candidate."""
        base_cand = {
            "id": "cand_test",
            "source_url": "https://example.com/dataset",
            "label_path": "labels/train/img01.txt",
            "image_path": "images/train/img01.jpg",
            "hat_count": 2,
            "person_count": 0,
            "accepted": True,
            "imported": False,
            "project_split": None,
            "status": "reviewed",
            "license": "MIT",
            "license_evidence": "MIT confirmed by license check",
            "annotation_review_status": "PASS",
            "semantic_review_status": "PASS",
            "scene_review_status": "PASS",
            "construction_review_status": "PASS",
            "rights_review_pending": False,
            "pending_visual_review": False,
        }

        # Gate 1: accepted
        for invalid_accepted in [False, None, "true", 1, "yes"]:
            cand = dict(base_cand, accepted=invalid_accepted)
            is_ok, reasons = check_candidate_eligibility(cand)
            self.assertFalse(is_ok)
            self.assertIn("accepted_is_not_true", reasons)

        cand_no_accepted = dict(base_cand)
        cand_no_accepted.pop("accepted")
        is_ok, reasons = check_candidate_eligibility(cand_no_accepted)
        self.assertFalse(is_ok)
        self.assertIn("accepted_is_not_true", reasons)

        # Gate 2: imported (must be explicit False or absent; reject other values)
        cand_imported = dict(base_cand, imported=True)
        is_ok, reasons = check_candidate_eligibility(cand_imported)
        self.assertFalse(is_ok)
        self.assertIn("already_imported", reasons)

        for invalid_imported in ["false", "true", 1, 0, []]:
            cand_imp_str = dict(base_cand, imported=invalid_imported)
            is_ok, reasons = check_candidate_eligibility(cand_imp_str)
            self.assertFalse(is_ok)
            self.assertIn("imported_is_not_false_or_absent", reasons)

        cand_imported_absent = dict(base_cand)
        cand_imported_absent.pop("imported")
        is_ok, reasons = check_candidate_eligibility(cand_imported_absent)
        self.assertTrue(is_ok, f"Expected absent imported to pass, got: {reasons}")

        # Gate 3: project_split
        for assigned_split in ["train", "val", "test", ""]:
            cand_split = dict(base_cand, project_split=assigned_split)
            is_ok, reasons = check_candidate_eligibility(cand_split)
            self.assertFalse(is_ok)
            self.assertTrue(any("project_split_already_assigned" in r for r in reasons))

        # Gate 4: status
        for invalid_status in ["pending_visual_review", "draft", "rejected", None, "unreviewed"]:
            cand_status = dict(base_cand, status=invalid_status)
            is_ok, reasons = check_candidate_eligibility(cand_status)
            self.assertFalse(is_ok)
            self.assertTrue(any("status_not_reviewed_or_accepted" in r for r in reasons))

        # Gate 5: missing source/label/image
        cand_no_src = dict(base_cand)
        cand_no_src.pop("source_url")
        is_ok, reasons = check_candidate_eligibility(cand_no_src)
        self.assertFalse(is_ok)
        self.assertIn("missing_source_field", reasons)

        # source_split cannot count as valid source URL
        cand_src_split = dict(base_cand)
        cand_src_split.pop("source_url")
        cand_src_split["source_split"] = "train"
        is_ok, reasons = check_candidate_eligibility(cand_src_split)
        self.assertFalse(is_ok)
        self.assertIn("missing_source_field", reasons)

        # non-http URL rejected
        cand_bad_url = dict(base_cand, source_url="ftp://server/dataset.zip")
        is_ok, reasons = check_candidate_eligibility(cand_bad_url)
        self.assertFalse(is_ok)
        self.assertIn("missing_source_field", reasons)

        cand_no_lbl = dict(base_cand)
        cand_no_lbl.pop("label_path")
        is_ok, reasons = check_candidate_eligibility(cand_no_lbl)
        self.assertFalse(is_ok)
        self.assertIn("missing_label_field", reasons)

        # mapped_boxes cannot substitute for actual label_path string
        cand_lbl_boxes = dict(base_cand)
        cand_lbl_boxes.pop("label_path")
        cand_lbl_boxes["mapped_boxes"] = [{"class_id": 0}]
        is_ok, reasons = check_candidate_eligibility(cand_lbl_boxes)
        self.assertFalse(is_ok)
        self.assertIn("missing_label_field", reasons)

        cand_no_img = dict(base_cand)
        cand_no_img.pop("image_path")
        is_ok, reasons = check_candidate_eligibility(cand_no_img)
        self.assertFalse(is_ok)
        self.assertIn("missing_image_field", reasons)

        # ID cannot substitute for actual image_path string
        cand_id_as_img = dict(base_cand)
        cand_id_as_img.pop("image_path")
        cand_id_as_img["id"] = "some_image.jpg"
        is_ok, reasons = check_candidate_eligibility(cand_id_as_img)
        self.assertFalse(is_ok)
        self.assertIn("missing_image_field", reasons)

        # Gate 6: license string, evidence, and pending checks
        cand_no_lic_str = dict(base_cand)
        cand_no_lic_str.pop("license")
        is_ok, reasons = check_candidate_eligibility(cand_no_lic_str)
        self.assertFalse(is_ok)
        self.assertIn("missing_license_string", reasons)

        cand_pend_lic_str = dict(base_cand, license="pending upstream clearance")
        is_ok, reasons = check_candidate_eligibility(cand_pend_lic_str)
        self.assertFalse(is_ok)
        self.assertIn("license_string_is_pending_or_unknown", reasons)

        for invalid_lic in [None, "", "Pending review", "Ultralytics AGPL-3.0; copyright pending", "unknown license"]:
            cand_lic = dict(base_cand, license_evidence=invalid_lic)
            is_ok, reasons = check_candidate_eligibility(cand_lic)
            self.assertFalse(is_ok)
            self.assertTrue(
                "missing_license_evidence" in reasons or "license_evidence_marked_pending" in reasons
            )

        cand_rights_pending = dict(base_cand, rights_review_pending=True)
        is_ok, reasons = check_candidate_eligibility(cand_rights_pending)
        self.assertFalse(is_ok)
        self.assertIn("rights_review_pending", reasons)

        cand_lic_pending = dict(base_cand, license_review_pending=True)
        is_ok, reasons = check_candidate_eligibility(cand_lic_pending)
        self.assertFalse(is_ok)
        self.assertIn("license_review_pending", reasons)

        cand_lic_status = dict(base_cand, license_status="pending")
        is_ok, reasons = check_candidate_eligibility(cand_lic_status)
        self.assertFalse(is_ok)
        self.assertIn("license_status_is_pending", reasons)

        # Gate 7: review pending flags
        pending_flags = [
            ("pending_visual_review", "visual_review_pending"),
            ("visual_review_pending", "visual_review_pending"),
            ("pending_scene_review", "scene_review_pending"),
            ("scene_review_pending", "scene_review_pending"),
            ("pending_semantic_review", "semantic_review_pending"),
            ("semantic_review_pending", "semantic_review_pending"),
            ("pending_annotation_review", "annotation_review_pending"),
            ("annotation_review_pending", "annotation_review_pending"),
            ("pending_construction_review", "construction_review_pending"),
            ("construction_review_pending", "construction_review_pending"),
            ("custom_gate_pending", "custom_gate_pending_is_true"),
        ]
        for flag_name, expected_reason in pending_flags:
            cand_flag = dict(base_cand, **{flag_name: True})
            is_ok, reasons = check_candidate_eligibility(cand_flag)
            self.assertFalse(is_ok)
            self.assertIn(expected_reason, reasons)

        for status_key in ("visual_review_status", "scene_review_status", "semantic_review_status", "annotation_review_status", "construction_review_status"):
            cand_rev_st = dict(base_cand, **{status_key: "pending"})
            is_ok, reasons = check_candidate_eligibility(cand_rev_st)
            self.assertFalse(is_ok)
            self.assertIn(f"{status_key}_is_pending", reasons)

        # Gate 8: explicit annotation/semantic/scene/construction reviews (missing or rejected cannot pass)
        # Annotation review
        cand_no_annot = dict(base_cand)
        cand_no_annot.pop("annotation_review_status")
        is_ok, reasons = check_candidate_eligibility(cand_no_annot)
        self.assertFalse(is_ok)
        self.assertIn("annotation_review_missing", reasons)

        cand_rej_annot = dict(base_cand, annotation_review_status="rejected")
        is_ok, reasons = check_candidate_eligibility(cand_rej_annot)
        self.assertFalse(is_ok)
        self.assertIn("annotation_review_rejected_or_pending", reasons)

        cand_false_annot = dict(base_cand, annotation_review_status=False)
        is_ok, reasons = check_candidate_eligibility(cand_false_annot)
        self.assertFalse(is_ok)
        self.assertIn("annotation_review_rejected", reasons)

        # Semantic review
        cand_no_sem = dict(base_cand)
        cand_no_sem.pop("semantic_review_status")
        is_ok, reasons = check_candidate_eligibility(cand_no_sem)
        self.assertFalse(is_ok)
        self.assertIn("semantic_review_missing", reasons)

        cand_rej_sem = dict(base_cand, semantic_review_status="fail")
        is_ok, reasons = check_candidate_eligibility(cand_rej_sem)
        self.assertFalse(is_ok)
        self.assertIn("semantic_review_rejected_or_pending", reasons)

        # Scene review
        cand_no_scene = dict(base_cand)
        cand_no_scene.pop("scene_review_status")
        is_ok, reasons = check_candidate_eligibility(cand_no_scene)
        self.assertFalse(is_ok)
        self.assertIn("scene_review_missing", reasons)

        # Construction review
        cand_no_const = dict(base_cand)
        cand_no_const.pop("construction_review_status")
        is_ok, reasons = check_candidate_eligibility(cand_no_const)
        self.assertFalse(is_ok)
        self.assertIn("construction_review_missing", reasons)

        cand_rej_const = dict(base_cand, construction_review_status="rejected")
        is_ok, reasons = check_candidate_eligibility(cand_rej_const)
        self.assertFalse(is_ok)
        self.assertIn("construction_review_rejected_or_pending", reasons)

        # Gate 9: scene_group / source_group pending or unknown
        cand_pend_sg = dict(base_cand, scene_group="pending")
        is_ok, reasons = check_candidate_eligibility(cand_pend_sg)
        self.assertFalse(is_ok)
        self.assertIn("scene_group_is_pending_or_unknown", reasons)

        cand_unk_srg = dict(base_cand, source_group="unknown")
        is_ok, reasons = check_candidate_eligibility(cand_unk_srg)
        self.assertFalse(is_ok)
        self.assertIn("source_group_is_pending_or_unknown", reasons)

    def test_exact_count_arithmetic(self) -> None:
        """Verify exact box count arithmetic on frozen SHWD counts and candidate additions."""
        extracted = extract_existing_manifest(self.manifest_file)

        # Global counts
        # train: 9590, 77342 (tot 86932)
        # val:   1282, 17967 (tot 19249)
        # test:  1876, 22538 (tot 24414)
        # sum:   12748, 117847 (tot 130595)
        g_counts = extracted["global_counts"]
        self.assertEqual(g_counts["hat_count"], 12748)
        self.assertEqual(g_counts["person_count"], 117847)
        self.assertEqual(g_counts["total_boxes"], 130595)
        expected_g_ratio = round(12748 / 130595, 6)
        self.assertEqual(g_counts["hat_ratio"], expected_g_ratio)

        # Split counts
        splits = extracted["split_counts"]
        train_s = splits["train"]
        self.assertEqual(train_s["hat_count"], 9590)
        self.assertEqual(train_s["person_count"], 77342)
        self.assertEqual(train_s["total_boxes"], 86932)
        expected_train_ratio = round(9590 / 86932, 6)
        self.assertEqual(train_s["hat_ratio"], expected_train_ratio)

        # Scenario arithmetic with eligible candidates
        eligible_cand = [
            {"id": "e1", "hat_count": 50, "person_count": 10, "accepted": True, "status": "reviewed"},
            {"id": "e2", "hat_count": 30, "person_count": 5, "accepted": True, "status": "reviewed"},
        ]
        evaluated_mock = [
            {"id": "e1", "hat_count": 50, "person_count": 10},
            {"id": "e2", "hat_count": 30, "person_count": 5},
        ]

        scenarios = compute_scenarios(
            train_hat=9590,
            train_person=77342,
            eligible_candidates=eligible_cand,
            evaluated_candidates=evaluated_mock,
            target_hat_ratio=0.25,
            max_candidates=2,
        )

        merge_scenarios = scenarios["merge_ready_scenarios"]
        # Baseline + top 2
        self.assertEqual(len(merge_scenarios), 2)
        top2 = merge_scenarios[1]
        self.assertEqual(top2["candidates_selected"], 2)
        self.assertEqual(top2["added_hat_boxes"], 80)
        self.assertEqual(top2["added_person_boxes"], 15)
        self.assertEqual(top2["resulting_train_hat_boxes"], 9670)
        self.assertEqual(top2["resulting_train_person_boxes"], 77357)
        self.assertEqual(top2["resulting_train_total_boxes"], 9670 + 77357)
        expected_ratio = round(9670 / (9670 + 77357), 6)
        self.assertEqual(top2["resulting_train_hat_ratio"], expected_ratio)

        # Target ratio deficit arithmetic
        # Target: 0.25
        # needed = ceil((0.25 * 86932 - 9590) / (1 - 0.25)) = ceil((21733 - 9590) / 0.75) = ceil(12143 / 0.75) = 16191
        target_info = scenarios["target_ratio_analysis"]
        self.assertEqual(target_info["additional_pure_hat_boxes_needed"], 16191)

    def test_division_by_zero_safety(self) -> None:
        """Verify that zero boxes splits safely return hat_ratio = null and delta = null without ZeroDivisionError."""
        empty_manifest = self.test_dir / "zero_manifest.json"
        empty_manifest.write_text(
            json.dumps([{"split": "empty", "hat_count": 0, "person_count": 0}], indent=2),
            encoding="utf-8",
        )
        extracted = extract_existing_manifest(empty_manifest)
        self.assertEqual(extracted["global_counts"]["total_boxes"], 0)
        self.assertIsNone(extracted["global_counts"]["hat_ratio"])
        self.assertIsNone(extracted["split_counts"]["empty"]["hat_ratio"])

        # Also verify scenarios when train split has 0 baseline boxes
        scenarios = compute_scenarios(
            train_hat=0,
            train_person=0,
            eligible_candidates=[],
            evaluated_candidates=[],
            target_hat_ratio=0.25,
            max_candidates=None,
        )
        baseline = scenarios["merge_ready_scenarios"][0]
        self.assertIsNone(baseline["resulting_train_hat_ratio"])
        self.assertIsNone(baseline["ratio_delta"])
        self.assertIsNone(scenarios["target_ratio_analysis"]["current_train_hat_ratio"])

    def test_both_manifest_shapes(self) -> None:
        """Verify identical extraction from JSON array and object containing 'records'."""
        records = [
            {"id": "img1", "split": "train", "hat_count": 10, "person_count": 50},
            {"id": "img2", "split": "val", "hat_count": 2, "person_count": 8},
        ]

        path_array = self.test_dir / "manifest_array.json"
        path_array.write_text(json.dumps(records), encoding="utf-8")

        path_dict = self.test_dir / "manifest_dict.json"
        path_dict.write_text(json.dumps({"records": records}), encoding="utf-8")

        res_array = extract_existing_manifest(path_array)
        res_dict = extract_existing_manifest(path_dict)

        self.assertEqual(res_array["global_counts"], res_dict["global_counts"])
        self.assertEqual(res_array["split_counts"], res_dict["split_counts"])
        self.assertEqual(res_array["total_records"], res_dict["total_records"])

    def test_no_source_mutation_and_output_collision(self) -> None:
        """Verify that source files are never mutated and output file collision is refused."""
        dummy_candidates = self.test_dir / "dummy_candidates.json"
        dummy_candidates.write_text(
            json.dumps([
                {
                    "id": "c1",
                    "source_url": "https://example.com",
                    "label_path": "labels/c1.txt",
                    "image_path": "images/c1.jpg",
                    "hat_count": 3,
                    "person_count": 0,
                    "license_evidence": "MIT",
                    "status": "pending_visual_review",
                    "pending_visual_review": True,
                }
            ], indent=2),
            encoding="utf-8",
        )

        manifest_sha_before = compute_file_sha256(self.manifest_file)
        cand_sha_before = compute_file_sha256(dummy_candidates)

        output_path = self.test_dir / "first_plan.json"
        plan_balanced_supplement(
            existing_manifest_path=self.manifest_file,
            candidates_path=dummy_candidates,
            output_path=output_path,
        )

        # Check hashes of source files after planning
        self.assertEqual(compute_file_sha256(self.manifest_file), manifest_sha_before)
        self.assertEqual(compute_file_sha256(dummy_candidates), cand_sha_before)

        # Output collision refusal test
        self.assertTrue(output_path.is_file())
        output_sha_before = compute_file_sha256(output_path)

        with self.assertRaises(FileExistsError) as ctx:
            plan_balanced_supplement(
                existing_manifest_path=self.manifest_file,
                candidates_path=dummy_candidates,
                output_path=output_path,
            )
        self.assertIn("Atomic refusal", str(ctx.exception))
        # Ensure existing file was not modified
        self.assertEqual(compute_file_sha256(output_path), output_sha_before)

    def test_malformed_records_and_files(self) -> None:
        """Verify clear validation errors for corrupt, invalid, or malformed inputs."""
        non_existent = self.test_dir / "does_not_exist.json"

        # Non-existent files
        with self.assertRaises(FileNotFoundError):
            extract_existing_manifest(non_existent)
        with self.assertRaises(FileNotFoundError):
            evaluate_candidate_pool(non_existent)

        # Corrupt JSON
        corrupt_file = self.test_dir / "corrupt.json"
        corrupt_file.write_text("{ not json", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            extract_existing_manifest(corrupt_file)
        self.assertIn("not valid JSON", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            evaluate_candidate_pool(corrupt_file)
        self.assertIn("not valid JSON", str(ctx.exception))

        # Manifest invalid shape (object without 'records')
        bad_manifest = self.test_dir / "bad_manifest.json"
        bad_manifest.write_text(json.dumps({"some_key": [1, 2, 3]}), encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            extract_existing_manifest(bad_manifest)
        self.assertIn("must be a JSON array or an object containing a 'records' list", str(ctx.exception))

        # Candidates invalid shape (object instead of array)
        bad_candidates = self.test_dir / "bad_candidates.json"
        bad_candidates.write_text(json.dumps({"candidates": []}), encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            evaluate_candidate_pool(bad_candidates)
        self.assertIn("must be a JSON array", str(ctx.exception))

        # Array of non-dict
        non_dict_manifest = self.test_dir / "non_dict_manifest.json"
        non_dict_manifest.write_text(json.dumps(["string_record"]), encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            extract_existing_manifest(non_dict_manifest)
        self.assertIn("not a JSON object", str(ctx.exception))

        non_dict_cand = self.test_dir / "non_dict_cand.json"
        non_dict_cand.write_text(json.dumps(["string_candidate"]), encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            evaluate_candidate_pool(non_dict_cand)
        self.assertIn("not a JSON object", str(ctx.exception))

    def test_strata_classification_and_hard_negative_rules(self) -> None:
        """Verify accurate classification of candidate strata and the reviewed hard negative rule."""
        # 1. Hat only
        s1 = classify_candidate_strata({"hat_count": 3, "person_count": 0})
        self.assertTrue(s1["hat_only"])
        self.assertFalse(s1["person_only"])
        self.assertFalse(s1["both"])

        # 2. Person only
        s2 = classify_candidate_strata({"hat_count": 0, "person_count": 2})
        self.assertFalse(s2["hat_only"])
        self.assertTrue(s2["person_only"])
        self.assertFalse(s2["both"])

        # 3. Both
        s3 = classify_candidate_strata({"hat_count": 2, "person_count": 2})
        self.assertFalse(s3["hat_only"])
        self.assertFalse(s3["person_only"])
        self.assertTrue(s3["both"])

        # 4. Small head (pixel area <= 1024)
        # 640x640 image, box w=0.04, h=0.04 -> w_px = 25.6, h_px = 25.6, area = 655.36 <= 1024
        cand_small = {
            "hat_count": 1,
            "person_count": 0,
            "width": 640,
            "height": 640,
            "mapped_boxes": [{"class_id": 0, "bbox": [0.5, 0.5, 0.04, 0.04]}],
        }
        s_small = classify_candidate_strata(cand_small)
        self.assertTrue(s_small["small_head"])

        # Box w=0.1, h=0.1 -> w_px = 64, h_px = 64, area = 4096 > 1024
        cand_large = {
            "hat_count": 1,
            "person_count": 0,
            "width": 640,
            "height": 640,
            "mapped_boxes": [{"class_id": 0, "bbox": [0.5, 0.5, 0.1, 0.1]}],
        }
        s_large = classify_candidate_strata(cand_large)
        self.assertFalse(s_large["small_head"])

        # Small head regressions: never assume 640 when dimensions are unknown/missing/invalid
        cand_no_dim = {
            "hat_count": 1,
            "person_count": 0,
            "mapped_boxes": [{"class_id": 0, "bbox": [0.5, 0.5, 0.04, 0.04]}],
        }
        self.assertFalse(classify_candidate_strata(cand_no_dim)["small_head"])

        cand_nan_dim = {
            "hat_count": 1,
            "person_count": 0,
            "width": float("nan"),
            "height": 640,
            "mapped_boxes": [{"class_id": 0, "bbox": [0.5, 0.5, 0.04, 0.04]}],
        }
        self.assertFalse(classify_candidate_strata(cand_nan_dim)["small_head"])

        # String "false" does not count as boolean True
        cand_str_false = {"hat_count": 1, "person_count": 0, "small_head": "false"}
        self.assertFalse(classify_candidate_strata(cand_str_false)["small_head"])

        # Explicit boolean True passes
        cand_explicit_small = {"hat_count": 1, "person_count": 0, "small_head": True}
        self.assertTrue(classify_candidate_strata(cand_explicit_small)["small_head"])

        # 5. Construction context (explicit boolean True or explicit reviewed PASS/confirmed status)
        cand_const_explicit = {"hat_count": 1, "person_count": 0, "construction_context": True}
        self.assertTrue(classify_candidate_strata(cand_const_explicit)["construction_context"])

        cand_const_status = {"hat_count": 1, "person_count": 0, "construction_status": "PASS"}
        self.assertTrue(classify_candidate_strata(cand_const_status)["construction_context"])

        cand_const_review = {"hat_count": 1, "person_count": 0, "construction_context_review": "confirmed"}
        self.assertTrue(classify_candidate_strata(cand_const_review)["construction_context"])

        # No URL/ID/dataset inference allowed
        cand_const_url = {"hat_count": 1, "person_count": 0, "source_url": "https://assets.com/construction-ppe.zip"}
        self.assertFalse(classify_candidate_strata(cand_const_url)["construction_context"])

        cand_const_id = {"hat_count": 1, "person_count": 0, "id": "construction_001"}
        self.assertFalse(classify_candidate_strata(cand_const_id)["construction_context"])

        cand_const_dataset = {"hat_count": 1, "person_count": 0, "dataset": "construction_ppe"}
        self.assertFalse(classify_candidate_strata(cand_const_dataset)["construction_context"])

        # String "false" does not count as boolean True
        cand_const_str_false = {"hat_count": 1, "person_count": 0, "construction_context": "false"}
        self.assertFalse(classify_candidate_strata(cand_const_str_false)["construction_context"])

        cand_non_const = {"hat_count": 1, "person_count": 0, "scene": "indoor_kitchen"}
        self.assertFalse(classify_candidate_strata(cand_non_const)["construction_context"])

        # 6. Hard negative: ordinary hat / motorcycle helmet OR hard_negative=True
        # STILL requires explicit semantic review PASS/approved/accepted/reviewed and no pending semantic flags
        # Case A: hard_negative=True without semantic review -> NOT hard negative
        cand_hn_no_review = {
            "hat_count": 0,
            "person_count": 1,
            "hard_negative": True,
        }
        self.assertFalse(classify_candidate_strata(cand_hn_no_review)["hard_negative"])

        # Case B: hard_negative=True with semantic review PASS -> IS hard negative
        cand_hn_reviewed = {
            "hat_count": 0,
            "person_count": 1,
            "hard_negative": True,
            "semantic_review_status": "PASS",
        }
        self.assertTrue(classify_candidate_strata(cand_hn_reviewed)["hard_negative"])

        # Case C: hard_negative=True with semantic review PASS but pending semantic flag -> NOT hard negative
        cand_hn_pending = {
            "hat_count": 0,
            "person_count": 1,
            "hard_negative": True,
            "semantic_review_status": "PASS",
            "pending_semantic_review": True,
        }
        self.assertFalse(classify_candidate_strata(cand_hn_pending)["hard_negative"])

        # Case D: ordinary hat, semantics NOT reviewed -> NOT hard negative
        cand_unrev_cap = {
            "hat_count": 0,
            "person_count": 1,
            "headwear_type": "cap",
            "semantics_reviewed": False,
        }
        self.assertFalse(classify_candidate_strata(cand_unrev_cap)["hard_negative"])

        # Case E: ordinary hat, semantics reviewed and not pending -> IS hard negative
        cand_rev_cap = {
            "hat_count": 0,
            "person_count": 1,
            "headwear_type": "cap",
            "semantics_reviewed": True,
            "pending_semantic_review": False,
        }
        self.assertTrue(classify_candidate_strata(cand_rev_cap)["hard_negative"])

        # Case F: motorcycle helmet, semantics reviewed -> IS hard negative
        cand_moto = {
            "hat_count": 0,
            "person_count": 1,
            "headwear_type": "motorcycle_helmet",
            "semantic_review_status": "reviewed",
        }
        self.assertTrue(classify_candidate_strata(cand_moto)["hard_negative"])

        # Case G: motorcycle helmet with pending semantic review -> NOT hard negative
        cand_moto_pending = {
            "hat_count": 0,
            "person_count": 1,
            "headwear_type": "motorcycle_helmet",
            "semantic_review_status": "reviewed",
            "pending_semantic_review": True,
        }
        self.assertFalse(classify_candidate_strata(cand_moto_pending)["hard_negative"])

    def test_cli_execution(self) -> None:
        """Verify CLI entrypoint behavior with valid and invalid options."""
        output_file = self.test_dir / "cli_output.json"

        # Valid execution
        exit_code = main([
            "--existing-manifest", str(self.manifest_file),
            "--candidates", str(self.real_pending_pool_path),
            "--output", str(output_file),
            "--target-hat-ratio", "0.20",
            "--max-candidates", "200",
        ])
        self.assertEqual(exit_code, 0)
        self.assertTrue(output_file.is_file())

        # Second run on same output must fail due to refusal
        exit_code_refusal = main([
            "--existing-manifest", str(self.manifest_file),
            "--candidates", str(self.real_pending_pool_path),
            "--output", str(output_file),
        ])
        self.assertEqual(exit_code_refusal, 1)

        # Missing manifest must fail with code 1
        exit_code_missing = main([
            "--existing-manifest", str(self.test_dir / "missing.json"),
            "--candidates", str(self.real_pending_pool_path),
            "--output", str(self.test_dir / "out2.json"),
        ])
        self.assertEqual(exit_code_missing, 1)

        # argparse terminates invalid CLI input with SystemExit(2).
        for ratio in ("NaN", "inf"):
            with self.subTest(ratio=ratio), self.assertRaises(SystemExit) as raised:
                main([
                    "--existing-manifest", str(self.manifest_file),
                    "--candidates", str(self.real_pending_pool_path),
                    "--output", str(self.test_dir / "out_invalid.json"),
                    "--target-hat-ratio", ratio,
                ])
            self.assertEqual(raised.exception.code, 2)
            self.assertFalse((self.test_dir / "out_invalid.json").exists())

    def test_extract_box_counts_strict_validation(self) -> None:
        """Verify strict nonnegative integer counts and complete presence requirements."""
        # 1. Reject booleans
        with self.assertRaises(ValueError):
            extract_box_counts({"hat_count": True, "person_count": 0})
        with self.assertRaises(ValueError):
            extract_box_counts({"hat_count": 0, "person_count": False})

        # 2. Reject noninteger floats, NaN, inf, negatives
        with self.assertRaises(ValueError):
            extract_box_counts({"hat_count": 1.5, "person_count": 0})
        with self.assertRaises(ValueError):
            extract_box_counts({"hat_count": float("nan"), "person_count": 0})
        with self.assertRaises(ValueError):
            extract_box_counts({"hat_count": 0, "person_count": float("inf")})
        with self.assertRaises(ValueError):
            extract_box_counts({"hat_count": -1, "person_count": 0})
        with self.assertRaises(ValueError):
            extract_box_counts({"hat_count": 0, "person_count": -5})
        with self.assertRaises(ValueError):
            extract_box_counts({"hat_count": "10", "person_count": "20"})

        # 3. Reject missing or partial counts
        with self.assertRaises(ValueError):
            extract_box_counts({"hat_count": 5})
        with self.assertRaises(ValueError):
            extract_box_counts({"person_count": 5})
        with self.assertRaises(ValueError):
            extract_box_counts({})
        with self.assertRaises(ValueError):
            extract_box_counts({"mapped_class_counts": {"0": 5}})
        with self.assertRaises(ValueError):
            extract_box_counts({"class_counts": {"1": 5}})
        with self.assertRaises(ValueError):
            extract_box_counts({"objects": {"hat": 5}})

        # 4. Reject raw annotations / boxes / labels without mapped_boxes or class_id
        with self.assertRaises(ValueError):
            extract_box_counts({"annotations": [{"name": "helmet"}]})
        with self.assertRaises(ValueError):
            extract_box_counts({"boxes": [{"name": "hat"}]})
        with self.assertRaises(ValueError):
            extract_box_counts({"labels": [{"name": "person"}]})

        # 5. mapped_boxes counting strictly by exact internal class_id 0/1
        # Valid
        h, p = extract_box_counts({"mapped_boxes": [{"class_id": 0}, {"class_id": 1}]})
        self.assertEqual((h, p), (1, 1))

        # Empty list is complete count of zero
        h, p = extract_box_counts({"mapped_boxes": []})
        self.assertEqual((h, p), (0, 0))

        # Integer float 2.0 is allowed as integer
        h, p = extract_box_counts({"hat_count": 2.0, "person_count": 0.0})
        self.assertEqual((h, p), (2, 0))

        # Reject boolean class_id
        with self.assertRaises(ValueError):
            extract_box_counts({"mapped_boxes": [{"class_id": True}]})

        # Reject unknown class_id
        with self.assertRaises(ValueError):
            extract_box_counts({"mapped_boxes": [{"class_id": 2}]})

        # Reject missing class_id
        with self.assertRaises(ValueError):
            extract_box_counts({"mapped_boxes": [{"name": "hat"}]})

        # Reject contradictory names
        with self.assertRaises(ValueError):
            extract_box_counts({"mapped_boxes": [{"class_id": 0, "name": "person"}]})
        with self.assertRaises(ValueError):
            extract_box_counts({"mapped_boxes": [{"class_id": 1, "name": "helmet"}]})

        # Consistent names pass
        h, p = extract_box_counts({"mapped_boxes": [{"class_id": 0, "name": "hardhat"}]})
        self.assertEqual((h, p), (1, 0))
        h, p = extract_box_counts({"mapped_boxes": [{"class_id": 1, "name": "no-helmet"}]})
        self.assertEqual((h, p), (0, 1))

    def test_target_hat_ratio_and_options_validation(self) -> None:
        """Verify strict validation of target_hat_ratio and options across library functions."""
        out_path = self.test_dir / "val_output.json"

        # NaN float
        with self.assertRaises(ValueError):
            plan_balanced_supplement(
                existing_manifest_path=self.manifest_file,
                candidates_path=self.manifest_file,
                output_path=out_path,
                target_hat_ratio=float("nan"),
            )

        # Inf float
        with self.assertRaises(ValueError):
            plan_balanced_supplement(
                existing_manifest_path=self.manifest_file,
                candidates_path=self.manifest_file,
                output_path=out_path,
                target_hat_ratio=float("inf"),
            )

        # Out of bounds (< 0.0 or >= 1.0)
        with self.assertRaises(ValueError):
            plan_balanced_supplement(
                existing_manifest_path=self.manifest_file,
                candidates_path=self.manifest_file,
                output_path=out_path,
                target_hat_ratio=0.0,
            )
        with self.assertRaises(ValueError):
            plan_balanced_supplement(
                existing_manifest_path=self.manifest_file,
                candidates_path=self.manifest_file,
                output_path=out_path,
                target_hat_ratio=1.0,
            )

        # max_candidates invalid
        with self.assertRaises(ValueError):
            plan_balanced_supplement(
                existing_manifest_path=self.manifest_file,
                candidates_path=self.manifest_file,
                output_path=out_path,
                max_candidates=0,
            )

        # compute_scenarios validation
        with self.assertRaises(ValueError):
            compute_scenarios(
                train_hat=10,
                train_person=20,
                eligible_candidates=[],
                evaluated_candidates=[],
                target_hat_ratio=-0.1,
                max_candidates=None,
            )

    def test_deterministic_report_identical_outputs(self) -> None:
        """Verify deterministic report JSON across multiple runs without dynamic timestamps."""
        dummy_candidates = self.test_dir / "deterministic_candidates.json"
        dummy_candidates.write_text(
            json.dumps([
                {
                    "id": "c_det1",
                    "source_url": "https://example.com/data",
                    "label_path": "labels/c1.txt",
                    "image_path": "images/c1.jpg",
                    "hat_count": 3,
                    "person_count": 1,
                    "license": "MIT",
                    "license_evidence": "MIT confirmed",
                    "status": "reviewed",
                    "accepted": True,
                    "annotation_review_status": "PASS",
                    "semantic_review_status": "PASS",
                    "scene_review_status": "PASS",
                    "construction_review_status": "PASS",
                }
            ], indent=2),
            encoding="utf-8",
        )

        out1 = self.test_dir / "det_run_1.json"
        out2 = self.test_dir / "det_run_2.json"

        report1 = plan_balanced_supplement(
            existing_manifest_path=self.manifest_file,
            candidates_path=dummy_candidates,
            output_path=out1,
            target_hat_ratio=0.25,
        )

        report2 = plan_balanced_supplement(
            existing_manifest_path=self.manifest_file,
            candidates_path=dummy_candidates,
            output_path=out2,
            target_hat_ratio=0.25,
        )

        self.assertEqual(report1["status"], PLAN_STATUS)
        self.assertEqual(report2["status"], PLAN_STATUS)

        # Compare outputs ignoring output file path in configuration
        rep1_clean = dict(report1)
        rep2_clean = dict(report2)
        rep1_clean["configuration"] = dict(rep1_clean["configuration"], output="")
        rep2_clean["configuration"] = dict(rep2_clean["configuration"], output="")

        self.assertEqual(rep1_clean, rep2_clean)

        raw1 = json.loads(out1.read_text(encoding="utf-8"))
        raw2 = json.loads(out2.read_text(encoding="utf-8"))
        raw1["configuration"]["output"] = ""
        raw2["configuration"]["output"] = ""
        self.assertEqual(raw1, raw2)


if __name__ == "__main__":
    unittest.main()
