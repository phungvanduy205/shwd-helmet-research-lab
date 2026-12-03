#!/usr/bin/env python3
"""test_select_curation_batch.py - Unit tests for deterministic curation batch selector.

Synthetic JSON tests covering:
- duplicate exclusion (prior decision ID exclusion & duplicate queue ID rejection)
- rank order (multi-key deterministic sorting: pending, small heads, mapped boxes, ID)
- source filter (inclusion of matching source, exclusion of non-matching)
- min-small-head filter
- conflicting prior decisions (single file and cross-file)
- malformed records (bad hashes, missing fields, bad types, bad JSONL, unsafe limits)
- existing output refusal (FileExistsError)
- no source mutation (queue file and prior files remain byte-identical)
- governance invariants (no auto-acceptance, project_split null, status pending)
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

from scripts.select_curation_batch import (
    compute_sha256,
    get_small_head_boxes_count,
    is_hex_sha256,
    is_safe_id,
    main,
    record_matches_source,
    select_curation_batch,
)

DUMMY_SHA_A = "a" * 64
DUMMY_SHA_B = "b" * 64
DUMMY_SHA_C = "c" * 64


def make_valid_queue_record(
    rec_id: str,
    status: str = "NOT_READY_FOR_TRAINING",
    accepted: bool = False,
    project_split: Optional[str] = None,
    construction_status: str = "pending",
    small_head_boxes_count: int = 2,
    total_mapped_boxes: int = 5,
    source: Optional[str] = "SHWD",
    file_sha256: str = DUMMY_SHA_A,
    label_sha256: str = DUMMY_SHA_B,
    mapped_boxes_sha256: str = DUMMY_SHA_C,
    source_page: Optional[str] = None,
    source_group: Optional[str] = None,
) -> Dict[str, Any]:
    """Helper to generate a valid synthetic queue record."""
    rec: Dict[str, Any] = {
        "id": rec_id,
        "status": status,
        "accepted": accepted,
        "project_split": project_split,
        "file_sha256": file_sha256,
        "label_sha256": label_sha256,
        "mapped_boxes_sha256": mapped_boxes_sha256,
        "image_path": f"data/images/{rec_id}.jpg",
        "label_path": f"data/labels/{rec_id}.txt",
        "construction_status": construction_status,
        "small_head_boxes_count": small_head_boxes_count,
        "total_mapped_boxes": total_mapped_boxes,
        "mapped_boxes": [
            {
                "class_id": 0,
                "name": "hat",
                "bbox": [0.5, 0.5, 0.1, 0.1],
            }
        ],
    }
    if source is not None:
        rec["source"] = source
    if source_page is not None:
        rec["source_page"] = source_page
    if source_group is not None:
        rec["source_group"] = source_group
    return rec


class TestSelectCurationBatch(unittest.TestCase):
    """Unit test suite for select_curation_batch."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.test_dir = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _write_queue(self, records: List[Dict[str, Any]]) -> Path:
        p = self.test_dir / "queue.json"
        with open(p, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        return p

    def _write_prior_decisions(
        self,
        rows: List[Dict[str, Any]],
        filename: str = "prior_decisions.jsonl",
    ) -> Path:
        p = self.test_dir / filename
        with open(p, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        return p

    def test_duplicate_exclusion_prior_decisions(self) -> None:
        """Records present in any prior decisions must be excluded from selection."""
        records = [
            make_valid_queue_record("rec_001"),
            make_valid_queue_record("rec_002"),
            make_valid_queue_record("rec_003"),
        ]
        queue_path = self._write_queue(records)
        prior_path = self._write_prior_decisions([
            {"id": "rec_002", "decision": "hold"},
        ])
        output_path = self.test_dir / "selected.json"

        result = select_curation_batch(
            queue_path=queue_path,
            prior_decisions=[prior_path],
            output_path=output_path,
            limit=10,
        )

        selected_ids = [r["id"] for r in result["records"]]
        self.assertNotIn("rec_002", selected_ids)
        self.assertIn("rec_001", selected_ids)
        self.assertIn("rec_003", selected_ids)
        self.assertEqual(len(selected_ids), 2)

    def test_duplicate_exclusion_queue_duplicate_id_rejected(self) -> None:
        """Queue containing duplicate IDs must be rejected fail-closed."""
        records = [
            make_valid_queue_record("rec_001"),
            make_valid_queue_record("rec_001"),  # Duplicate!
        ]
        queue_path = self._write_queue(records)
        output_path = self.test_dir / "selected.json"

        with self.assertRaises(ValueError) as ctx:
            select_curation_batch(
                queue_path=queue_path,
                output_path=output_path,
            )
        self.assertIn("Duplicate record ID", str(ctx.exception))
        self.assertFalse(output_path.exists())

    def test_rank_order(self) -> None:
        """Candidates must be ranked strictly by:

        1. construction_status pending first
        2. descending small_head_boxes_count
        3. descending total_mapped_boxes
        4. id ascending
        """
        records = [
            # D: non-pending, even with high counts, must rank after pending
            make_valid_queue_record(
                "rec_non_pending",
                construction_status="approved",
                small_head_boxes_count=50,
                total_mapped_boxes=100,
            ),
            # C: pending, small_head_boxes = 5, total_mapped = 8
            make_valid_queue_record(
                "rec_c",
                construction_status="pending",
                small_head_boxes_count=5,
                total_mapped_boxes=8,
            ),
            # A: pending, small_head_boxes = 10, total_mapped = 20
            make_valid_queue_record(
                "rec_a",
                construction_status="pending",
                small_head_boxes_count=10,
                total_mapped_boxes=20,
            ),
            # B2: pending, small_head_boxes = 5, total_mapped = 12, id 'rec_b2'
            make_valid_queue_record(
                "rec_b2",
                construction_status="pending",
                small_head_boxes_count=5,
                total_mapped_boxes=12,
            ),
            # B1: pending, small_head_boxes = 5, total_mapped = 12, id 'rec_b1' (tie break: b1 < b2)
            make_valid_queue_record(
                "rec_b1",
                construction_status="pending",
                small_head_boxes_count=5,
                total_mapped_boxes=12,
            ),
        ]
        queue_path = self._write_queue(records)
        output_path = self.test_dir / "selected.json"

        result = select_curation_batch(
            queue_path=queue_path,
            output_path=output_path,
            limit=10,
        )

        selected_ids = [r["id"] for r in result["records"]]
        expected_order = [
            "rec_a",            # pending, sh=10
            "rec_b1",           # pending, sh=5, mb=12, id rec_b1
            "rec_b2",           # pending, sh=5, mb=12, id rec_b2
            "rec_c",            # pending, sh=5, mb=8
            "rec_non_pending",  # non-pending
        ]
        self.assertEqual(selected_ids, expected_order)

        # Check selection_rank assignment
        ranks = [r["selection_rank"] for r in result["records"]]
        self.assertEqual(ranks, [1, 2, 3, 4, 5])

    def test_source_filter(self) -> None:
        """Records not matching the source filter must be excluded."""
        records = [
            make_valid_queue_record("rec_shwd_1", source="SHWD"),
            make_valid_queue_record("rec_pictor_1", source="pictor"),
            make_valid_queue_record("rec_shwd_2", source="SHWD"),
        ]
        queue_path = self._write_queue(records)
        output_path = self.test_dir / "selected.json"

        result = select_curation_batch(
            queue_path=queue_path,
            output_path=output_path,
            source_filter="SHWD",
            limit=10,
        )

        selected_ids = [r["id"] for r in result["records"]]
        self.assertEqual(selected_ids, ["rec_shwd_1", "rec_shwd_2"])
        self.assertNotIn("rec_pictor_1", selected_ids)

    def test_min_small_head_filter(self) -> None:
        """Records with small_head_boxes_count below minimum must be excluded."""
        records = [
            make_valid_queue_record("rec_01", small_head_boxes_count=1),
            make_valid_queue_record("rec_02", small_head_boxes_count=4),
            make_valid_queue_record("rec_03", small_head_boxes_count=5),
            make_valid_queue_record("rec_04", small_head_boxes_count=8),
        ]
        queue_path = self._write_queue(records)
        output_path = self.test_dir / "selected.json"

        result = select_curation_batch(
            queue_path=queue_path,
            output_path=output_path,
            min_small_head_boxes=5,
            limit=10,
        )

        selected_ids = [r["id"] for r in result["records"]]
        self.assertEqual(len(selected_ids), 2)
        self.assertIn("rec_03", selected_ids)
        self.assertIn("rec_04", selected_ids)
        self.assertNotIn("rec_01", selected_ids)
        self.assertNotIn("rec_02", selected_ids)

    def test_conflicting_prior_decisions_single_file(self) -> None:
        """Conflicting duplicate decisions within the same JSONL file must raise ValueError."""
        queue_path = self._write_queue([make_valid_queue_record("rec_001")])
        prior_path = self._write_prior_decisions([
            {"id": "rec_conflict", "decision": "hold"},
            {"id": "rec_conflict", "decision": "reject"},  # Conflict!
        ])
        output_path = self.test_dir / "selected.json"

        with self.assertRaises(ValueError) as ctx:
            select_curation_batch(
                queue_path=queue_path,
                prior_decisions=[prior_path],
                output_path=output_path,
            )
        self.assertIn("Conflicting duplicate prior decisions", str(ctx.exception))
        self.assertFalse(output_path.exists())

    def test_conflicting_prior_decisions_across_files(self) -> None:
        """Conflicting decisions across multiple JSONL files must raise ValueError."""
        queue_path = self._write_queue([make_valid_queue_record("rec_001")])
        prior1 = self._write_prior_decisions(
            [{"id": "rec_conflict", "decision": "accept_for_training"}],
            filename="prior1.jsonl",
        )
        prior2 = self._write_prior_decisions(
            [{"id": "rec_conflict", "decision": "hold"}],  # Conflict!
            filename="prior2.jsonl",
        )
        output_path = self.test_dir / "selected.json"

        with self.assertRaises(ValueError) as ctx:
            select_curation_batch(
                queue_path=queue_path,
                prior_decisions=[prior1, prior2],
                output_path=output_path,
            )
        self.assertIn("Conflicting duplicate prior decisions", str(ctx.exception))
        self.assertFalse(output_path.exists())

    def test_identical_duplicate_prior_decisions_permitted(self) -> None:
        """Identical prior decisions for the same ID across files must be permitted."""
        queue_path = self._write_queue([
            make_valid_queue_record("rec_001"),
            make_valid_queue_record("rec_002"),
        ])
        prior1 = self._write_prior_decisions(
            [{"id": "rec_001", "decision": "hold"}],
            filename="prior1.jsonl",
        )
        prior2 = self._write_prior_decisions(
            [{"id": "rec_001", "decision": "hold"}],  # Identical, not conflicting
            filename="prior2.jsonl",
        )
        output_path = self.test_dir / "selected.json"

        result = select_curation_batch(
            queue_path=queue_path,
            prior_decisions=[prior1, prior2],
            output_path=output_path,
        )

        selected_ids = [r["id"] for r in result["records"]]
        self.assertNotIn("rec_001", selected_ids)
        self.assertIn("rec_002", selected_ids)

    def test_malformed_records(self) -> None:
        """Queue records with invalid hashes or missing required fields must be rejected."""
        # 1. Invalid file_sha256 (too short, not 64 hex)
        bad_rec_hash = make_valid_queue_record("rec_bad_hash")
        bad_rec_hash["file_sha256"] = "not_a_valid_64_character_hex_string"
        q_hash = self._write_queue([bad_rec_hash])
        out_hash = self.test_dir / "out_hash.json"
        with self.assertRaises(ValueError) as ctx:
            select_curation_batch(queue_path=q_hash, output_path=out_hash)
        self.assertIn("must be 64-character hex string", str(ctx.exception))

        # 2. Missing required field 'status'
        bad_rec_status = make_valid_queue_record("rec_bad_status")
        del bad_rec_status["status"]
        q_status = self._write_queue([bad_rec_status])
        out_status = self.test_dir / "out_status.json"
        with self.assertRaises(ValueError) as ctx:
            select_curation_batch(queue_path=q_status, output_path=out_status)
        self.assertIn("missing required field", str(ctx.exception))

        # 3. Missing required field 'accepted'
        bad_rec_acc = make_valid_queue_record("rec_bad_acc")
        del bad_rec_acc["accepted"]
        q_acc = self._write_queue([bad_rec_acc])
        out_acc = self.test_dir / "out_acc.json"
        with self.assertRaises(ValueError) as ctx:
            select_curation_batch(queue_path=q_acc, output_path=out_acc)
        self.assertIn("missing required field", str(ctx.exception))

        # 4. Queue root is not a list
        q_not_list = self.test_dir / "queue_not_list.json"
        with open(q_not_list, "w", encoding="utf-8") as f:
            json.dump({"not": "a list"}, f)
        out_root = self.test_dir / "out_root.json"
        with self.assertRaises(TypeError):
            select_curation_batch(queue_path=q_not_list, output_path=out_root)

        # 5. Bad prior JSONL (corrupted JSON syntax)
        q_valid = self._write_queue([make_valid_queue_record("rec_001")])
        bad_prior = self.test_dir / "bad_prior.jsonl"
        with open(bad_prior, "w", encoding="utf-8") as f:
            f.write("this is not json at all\n")
        out_prior = self.test_dir / "out_prior.json"
        with self.assertRaises(ValueError) as ctx:
            select_curation_batch(
                queue_path=q_valid,
                prior_decisions=[bad_prior],
                output_path=out_prior,
            )
        self.assertIn("malformed JSON", str(ctx.exception))

        # 6. Unsafe limit (0 or > 100 or bool)
        out_lim = self.test_dir / "out_lim.json"
        with self.assertRaises(ValueError) as ctx:
            select_curation_batch(queue_path=q_valid, output_path=out_lim, limit=0)
        self.assertIn("Limit", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            select_curation_batch(queue_path=q_valid, output_path=out_lim, limit=101)
        self.assertIn("Limit", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            select_curation_batch(queue_path=q_valid, output_path=out_lim, limit=True)  # type: ignore[arg-type]
        self.assertIn("Limit", str(ctx.exception))

        # 7. Unsafe / path-traversal ID
        bad_rec_id = make_valid_queue_record("../traversal_id")
        q_bad_id = self._write_queue([bad_rec_id])
        out_bad_id = self.test_dir / "out_bad_id.json"
        with self.assertRaises(ValueError) as ctx:
            select_curation_batch(queue_path=q_bad_id, output_path=out_bad_id)
        self.assertIn("invalid or unsafe 'id'", str(ctx.exception))

    def test_existing_output_refusal(self) -> None:
        """Selector must refuse to overwrite existing output destination fail-closed."""
        queue_path = self._write_queue([make_valid_queue_record("rec_001")])
        output_path = self.test_dir / "existing_output.json"
        original_content = "DO_NOT_OVERWRITE\n"
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(original_content)

        with self.assertRaises(FileExistsError) as ctx:
            select_curation_batch(
                queue_path=queue_path,
                output_path=output_path,
            )
        self.assertIn("refusing overwrite", str(ctx.exception))

        # Verify existing file content remains untouched
        with open(output_path, "r", encoding="utf-8") as f:
            self.assertEqual(f.read(), original_content)

    def test_no_source_mutation(self) -> None:
        """Selector must not modify queue file or prior decision files on disk."""
        records = [
            make_valid_queue_record("rec_001"),
            make_valid_queue_record("rec_002"),
        ]
        queue_path = self._write_queue(records)
        prior_path = self._write_prior_decisions([
            {"id": "rec_001", "decision": "hold"},
        ])
        output_path = self.test_dir / "selected.json"

        # Record pre-execution checksums
        pre_queue_sha = compute_sha256(queue_path)
        pre_prior_sha = compute_sha256(prior_path)

        select_curation_batch(
            queue_path=queue_path,
            prior_decisions=[prior_path],
            output_path=output_path,
        )

        # Assert post-execution checksums match exactly
        post_queue_sha = compute_sha256(queue_path)
        post_prior_sha = compute_sha256(prior_path)

        self.assertEqual(pre_queue_sha, post_queue_sha, "Queue file was mutated on disk!")
        self.assertEqual(pre_prior_sha, post_prior_sha, "Prior decisions file was mutated on disk!")

    def test_ineligible_records_excluded(self) -> None:
        """Records with accepted=True, status!=NOT_READY_FOR_TRAINING, or project_split!=None are excluded."""
        records = [
            make_valid_queue_record("rec_valid"),
            make_valid_queue_record("rec_already_accepted", accepted=True),
            make_valid_queue_record("rec_wrong_status", status="REVIEWED_ACCEPTED"),
            make_valid_queue_record("rec_has_split", project_split="train"),
        ]
        queue_path = self._write_queue(records)
        output_path = self.test_dir / "selected.json"

        result = select_curation_batch(
            queue_path=queue_path,
            output_path=output_path,
        )

        selected_ids = [r["id"] for r in result["records"]]
        self.assertEqual(selected_ids, ["rec_valid"])

    def test_evidence_preservation_and_governance(self) -> None:
        """Full record evidence must be preserved and output metadata strictly adhere to governance."""
        orig_rec = make_valid_queue_record(
            "rec_full_evidence",
            source="SHWD",
            file_sha256=DUMMY_SHA_A,
            label_sha256=DUMMY_SHA_B,
            mapped_boxes_sha256=DUMMY_SHA_C,
        )
        orig_rec["custom_source_field"] = "metadata_value"
        queue_path = self._write_queue([orig_rec])
        output_path = self.test_dir / "selected.json"

        result = select_curation_batch(
            queue_path=queue_path,
            output_path=output_path,
            limit=10,
        )

        self.assertEqual(result["status"], "BATCH_SELECTION_PENDING")
        self.assertEqual(result["accepted"], 0)
        self.assertEqual(result["splits_assigned"], 0)
        self.assertIn("criteria", result)
        self.assertIn("source_hashes", result)
        self.assertEqual(result["source_hashes"]["queue_path"], str(queue_path.resolve()))
        self.assertEqual(result["source_hashes"]["queue_sha256"], compute_sha256(queue_path))

        records = result["records"]
        self.assertEqual(len(records), 1)
        r = records[0]
        self.assertEqual(r["id"], "rec_full_evidence")
        self.assertEqual(r["file_sha256"], DUMMY_SHA_A)
        self.assertEqual(r["label_sha256"], DUMMY_SHA_B)
        self.assertEqual(r["mapped_boxes_sha256"], DUMMY_SHA_C)
        self.assertEqual(r["image_path"], "data/images/rec_full_evidence.jpg")
        self.assertEqual(r["label_path"], "data/labels/rec_full_evidence.txt")
        self.assertEqual(r["custom_source_field"], "metadata_value")
        self.assertEqual(r["selection_rank"], 1)
        self.assertFalse(r["accepted"])
        self.assertIsNone(r["project_split"])

        # Validate that disk output JSON is identical to returned object
        with open(output_path, "r", encoding="utf-8") as f:
            disk_data = json.load(f)
        self.assertEqual(disk_data["status"], "BATCH_SELECTION_PENDING")
        self.assertEqual(disk_data["records"][0]["id"], "rec_full_evidence")

    def test_cli_invocation(self) -> None:
        """CLI main() entrypoint must execute successfully."""
        records = [
            make_valid_queue_record("rec_cli_1"),
            make_valid_queue_record("rec_cli_2"),
        ]
        queue_path = self._write_queue(records)
        prior_path = self._write_prior_decisions([
            {"id": "rec_cli_2", "decision": "hold"},
        ])
        output_path = self.test_dir / "cli_selected.json"

        cli_args = [
            "--queue", str(queue_path),
            "--prior-decisions", str(prior_path),
            "--output", str(output_path),
            "--limit", "10",
        ]
        exit_code = main(cli_args)
        self.assertEqual(exit_code, 0)
        self.assertTrue(output_path.exists())

        with open(output_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["selected_count"], 1)
        self.assertEqual(data["records"][0]["id"], "rec_cli_1")

    def test_real_schema_gdut_and_construction_ppe_selection(self) -> None:
        """Real non-private schema examples (GDUT and Construction-PPE) must match canonical aliases."""
        # GDUT real schema: id gdut_00356, source_page https://github.com/wujixiu/helmet-detection, source_group gdut_source_00356
        # No source, source_dataset, or dataset field.
        rec_gdut = make_valid_queue_record(
            "gdut_00356",
            source=None,
            source_page="https://github.com/wujixiu/helmet-detection",
            source_group="gdut_source_00356",
            small_head_boxes_count=0,
            total_mapped_boxes=3,
        )
        self.assertNotIn("source", rec_gdut)
        self.assertNotIn("source_dataset", rec_gdut)
        self.assertNotIn("dataset", rec_gdut)

        # Construction-PPE real schema: id construction_ppe_train_image100, source_page https://docs.ultralytics.com/datasets/detect/construction-ppe/
        # No source, source_dataset, or dataset field.
        rec_ppe = make_valid_queue_record(
            "construction_ppe_train_image100",
            source=None,
            source_page="https://docs.ultralytics.com/datasets/detect/construction-ppe/",
            small_head_boxes_count=0,
            total_mapped_boxes=4,
        )
        self.assertNotIn("source", rec_ppe)
        self.assertNotIn("source_dataset", rec_ppe)
        self.assertNotIn("dataset", rec_ppe)

        # Test direct record_matches_source logic
        self.assertTrue(record_matches_source(rec_gdut, "gdut"))
        self.assertFalse(record_matches_source(rec_gdut, "construction_ppe"))
        self.assertFalse(record_matches_source(rec_gdut, "construction-ppe"))

        self.assertTrue(record_matches_source(rec_ppe, "construction_ppe"))
        self.assertTrue(record_matches_source(rec_ppe, "construction-ppe"))
        self.assertFalse(record_matches_source(rec_ppe, "gdut"))

        # Test end-to-end selection from queue
        q_path = self._write_queue([rec_gdut, rec_ppe])

        out_gdut = self.test_dir / "selected_gdut.json"
        res_gdut = select_curation_batch(
            queue_path=q_path,
            output_path=out_gdut,
            source_filter="gdut",
        )
        self.assertEqual(res_gdut["selected_count"], 1)
        self.assertEqual(res_gdut["records"][0]["id"], "gdut_00356")
        self.assertEqual(res_gdut["records"][0]["source_page"], "https://github.com/wujixiu/helmet-detection")
        self.assertEqual(res_gdut["records"][0]["source_group"], "gdut_source_00356")

        out_ppe = self.test_dir / "selected_ppe.json"
        res_ppe = select_curation_batch(
            queue_path=q_path,
            output_path=out_ppe,
            source_filter="construction_ppe",
        )
        self.assertEqual(res_ppe["selected_count"], 1)
        self.assertEqual(res_ppe["records"][0]["id"], "construction_ppe_train_image100")

        # Also verify construction-ppe hyphen alias
        out_ppe_hyphen = self.test_dir / "selected_ppe_hyphen.json"
        res_ppe_hyphen = select_curation_batch(
            queue_path=q_path,
            output_path=out_ppe_hyphen,
            source_filter="construction-ppe",
        )
        self.assertEqual(res_ppe_hyphen["selected_count"], 1)
        self.assertEqual(res_ppe_hyphen["records"][0]["id"], "construction_ppe_train_image100")

    def test_source_matching_wrong_origin_host(self) -> None:
        """Records with legitimate path/prefix but wrong origin host must be rejected."""
        rec_bad_host_gdut = make_valid_queue_record(
            "gdut_00356",
            source=None,
            source_page="https://evilgithub.com/wujixiu/helmet-detection",
            small_head_boxes_count=0,
        )
        self.assertFalse(record_matches_source(rec_bad_host_gdut, "gdut"))

        rec_bad_host_ppe = make_valid_queue_record(
            "construction_ppe_train_image100",
            source=None,
            source_page="https://docs.attacker.com/datasets/detect/construction-ppe/",
            small_head_boxes_count=0,
        )
        self.assertFalse(record_matches_source(rec_bad_host_ppe, "construction_ppe"))
        self.assertFalse(record_matches_source(rec_bad_host_ppe, "construction-ppe"))

        q_path = self._write_queue([rec_bad_host_gdut, rec_bad_host_ppe])
        out_gdut = self.test_dir / "out_bad_host_gdut.json"
        res_gdut = select_curation_batch(
            queue_path=q_path,
            output_path=out_gdut,
            source_filter="gdut",
        )
        self.assertEqual(res_gdut["selected_count"], 0)

        out_ppe = self.test_dir / "out_bad_host_ppe.json"
        res_ppe = select_curation_batch(
            queue_path=q_path,
            output_path=out_ppe,
            source_filter="construction_ppe",
        )
        self.assertEqual(res_ppe["selected_count"], 0)

    def test_source_matching_source_page_mismatch(self) -> None:
        """Records with correct host but mismatched repository/path must be rejected."""
        rec_wrong_path_gdut = make_valid_queue_record(
            "gdut_00356",
            source=None,
            source_page="https://github.com/wujixiu/other-project",
            small_head_boxes_count=0,
        )
        self.assertFalse(record_matches_source(rec_wrong_path_gdut, "gdut"))

        rec_wrong_user_gdut = make_valid_queue_record(
            "gdut_00357",
            source=None,
            source_page="https://github.com/attacker/helmet-detection",
            small_head_boxes_count=0,
        )
        self.assertFalse(record_matches_source(rec_wrong_user_gdut, "gdut"))

        rec_wrong_path_ppe = make_valid_queue_record(
            "construction_ppe_train_image100",
            source=None,
            source_page="https://docs.ultralytics.com/datasets/detect/coco/",
            small_head_boxes_count=0,
        )
        self.assertFalse(record_matches_source(rec_wrong_path_ppe, "construction_ppe"))
        self.assertFalse(record_matches_source(rec_wrong_path_ppe, "construction-ppe"))

        q_path = self._write_queue([rec_wrong_path_gdut, rec_wrong_user_gdut, rec_wrong_path_ppe])
        out_gdut = self.test_dir / "out_path_mismatch_gdut.json"
        res_gdut = select_curation_batch(
            queue_path=q_path,
            output_path=out_gdut,
            source_filter="gdut",
        )
        self.assertEqual(res_gdut["selected_count"], 0)

    def test_source_matching_prefix_only_spoofing(self) -> None:
        """Prefix-only spoofing or URL-only spoofing must be rejected without arbitrary substring matching."""
        # 1. Matching ID prefix but wrong source page
        rec_spoofed_page = make_valid_queue_record(
            "gdut_00356",
            source=None,
            source_page="https://evil.org/helmet-detection",
            small_head_boxes_count=0,
        )
        self.assertFalse(record_matches_source(rec_spoofed_page, "gdut"))

        # 2. Matching ID prefix but missing/null source page
        rec_no_page = make_valid_queue_record(
            "gdut_00357",
            source=None,
            source_page=None,
            small_head_boxes_count=0,
        )
        self.assertFalse(record_matches_source(rec_no_page, "gdut"))

        # 3. Matching Construction-PPE prefix with attacker URL
        rec_ppe_spoof = make_valid_queue_record(
            "construction_ppe_train_image100",
            source=None,
            source_page="https://attacker.org/datasets/detect/construction-ppe/",
            small_head_boxes_count=0,
        )
        self.assertFalse(record_matches_source(rec_ppe_spoof, "construction_ppe"))

        # 4. Valid GDUT source_page but non-matching ID prefix
        rec_wrong_prefix = make_valid_queue_record(
            "shwd_00356",
            source=None,
            source_page="https://github.com/wujixiu/helmet-detection",
            small_head_boxes_count=0,
        )
        self.assertFalse(record_matches_source(rec_wrong_prefix, "gdut"))

        # 5. ID contains prefix as substring in the middle, not prefix (avoid arbitrary substring matching)
        rec_mid_substring = make_valid_queue_record(
            "attacker_gdut_image_01",
            source=None,
            source_page="https://github.com/wujixiu/helmet-detection",
            small_head_boxes_count=0,
        )
        self.assertFalse(record_matches_source(rec_mid_substring, "gdut"))

        q_path = self._write_queue([
            rec_spoofed_page,
            rec_no_page,
            rec_ppe_spoof,
            rec_wrong_prefix,
            rec_mid_substring,
        ])
        out_path = self.test_dir / "out_spoofed.json"
        res = select_curation_batch(
            queue_path=q_path,
            output_path=out_path,
            source_filter="gdut",
        )
        self.assertEqual(res["selected_count"], 0)

    def test_unknown_source_filter_returns_false(self) -> None:
        """Unknown source filters must return False and select zero candidates."""
        rec_gdut = make_valid_queue_record(
            "gdut_00356",
            source=None,
            source_page="https://github.com/wujixiu/helmet-detection",
            small_head_boxes_count=0,
        )
        rec_ppe = make_valid_queue_record(
            "construction_ppe_train_image100",
            source=None,
            source_page="https://docs.ultralytics.com/datasets/detect/construction-ppe/",
            small_head_boxes_count=0,
        )

        self.assertFalse(record_matches_source(rec_gdut, "unknown_dataset"))
        self.assertFalse(record_matches_source(rec_ppe, "unknown_dataset"))
        self.assertFalse(record_matches_source(rec_gdut, "voc"))

        q_path = self._write_queue([rec_gdut, rec_ppe])
        out_path = self.test_dir / "out_unknown_source.json"
        res = select_curation_batch(
            queue_path=q_path,
            output_path=out_path,
            source_filter="unknown_dataset",
        )
        self.assertEqual(res["selected_count"], 0)

    def test_missing_small_head_boxes_count_rejected(self) -> None:
        """Records lacking small_head_boxes_count must fail with clear missing-count error."""
        # 1. Missing entirely from record
        rec_no_count = make_valid_queue_record("rec_no_count")
        del rec_no_count["small_head_boxes_count"]
        self.assertNotIn("small_head_boxes_count", rec_no_count)
        self.assertNotIn("counts", rec_no_count)

        with self.assertRaises(ValueError) as ctx:
            get_small_head_boxes_count(rec_no_count)
        self.assertIn("missing", str(ctx.exception).lower())
        self.assertIn("small_head_boxes_count", str(ctx.exception))

        q_missing = self._write_queue([rec_no_count])
        out_missing = self.test_dir / "out_missing.json"
        with self.assertRaises(ValueError) as ctx:
            select_curation_batch(queue_path=q_missing, output_path=out_missing)
        self.assertIn("missing", str(ctx.exception).lower())
        self.assertIn("small_head_boxes_count", str(ctx.exception))
        self.assertFalse(out_missing.exists())

        # 2. Empty nested counts form lacking small_head_boxes_count
        rec_empty_counts = make_valid_queue_record("rec_empty_counts")
        del rec_empty_counts["small_head_boxes_count"]
        rec_empty_counts["counts"] = {"total_mapped_boxes": 3}
        with self.assertRaises(ValueError) as ctx:
            get_small_head_boxes_count(rec_empty_counts)
        self.assertIn("missing", str(ctx.exception).lower())
        self.assertIn("small_head_boxes_count", str(ctx.exception))

        # 3. Valid nested counts form (nested counts form remains allowed)
        rec_nested_ok = make_valid_queue_record("rec_nested_ok")
        del rec_nested_ok["small_head_boxes_count"]
        rec_nested_ok["counts"] = {"small_head_boxes_count": 0, "total_mapped_boxes": 3}
        self.assertEqual(get_small_head_boxes_count(rec_nested_ok), 0)

        q_nested = self._write_queue([rec_nested_ok])
        out_nested = self.test_dir / "out_nested_ok.json"
        res_nested = select_curation_batch(queue_path=q_nested, output_path=out_nested)
        self.assertEqual(res_nested["selected_count"], 1)
        self.assertEqual(res_nested["records"][0]["small_head_boxes_count"], 0)

        # 4. Explicit synthetic zero at top level
        rec_top_zero = make_valid_queue_record("rec_top_zero", small_head_boxes_count=0)
        self.assertEqual(get_small_head_boxes_count(rec_top_zero), 0)


if __name__ == "__main__":
    unittest.main()
