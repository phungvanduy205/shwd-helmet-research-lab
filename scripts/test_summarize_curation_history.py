#!/usr/bin/env python3
"""test_summarize_curation_history.py - Unit tests for summarize_curation_history.py.

Tests cover:
- Disjoint batches aggregation
- Deterministic record ordering by global ID
- Identical duplicate collapsing and key order normalization
- Conflict detection (decision, hash, timestamp, gate values) with path and line reporting
- Invalid schema handling (SHA format, decision enum, boolean/negative queue_index)
- Malformed JSONL and non-object rows
- Timezone awareness enforcement on timestamps
- Empty input files (0-byte and whitespace-only)
- Output collision fail-closed behavior
- Atomicity: no output file or staging artifact on failure
- Source digest immutability
- CLI execution entrypoint
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

try:
    from scripts.summarize_curation_history import (
        main,
        parse_decisions_file,
        summarize_curation_history,
    )
except ImportError:
    from summarize_curation_history import (
        main,
        parse_decisions_file,
        summarize_curation_history,
    )

SAMPLE_HEX_SHA = "a" * 64
SAMPLE_HEX_SHA_B = "b" * 64
SAMPLE_HEX_SHA_C = "c" * 64


def make_valid_row(
    rec_id: str,
    queue_index: int = 0,
    decision: str = "hold",
    reviewer: str = "test_reviewer",
    reviewed_at: str = "2026-10-30T10:00:00Z",
    notes: str = "Valid test note",
    **kwargs: Any,
) -> Dict[str, Any]:
    """Helper to construct a valid decision row."""
    base: Dict[str, Any] = {
        "id": rec_id,
        "queue_index": queue_index,
        "decision": decision,
        "file_sha256": SAMPLE_HEX_SHA,
        "label_sha256": SAMPLE_HEX_SHA_B,
        "mapped_boxes_sha256": SAMPLE_HEX_SHA_C,
        "reviewer_name": reviewer,
        "reviewed_at": reviewed_at,
        "notes": notes,
        "construction_context": "PASS",
        "annotation_accuracy": "PASS",
        "hard_negative": "PASS",
        "scene_group": "test_group",
    }
    base.update(kwargs)
    return base


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    """Write list of dict rows to JSONL file."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def compute_file_sha256(path: Path) -> str:
    """Compute sha256 digest of file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class TestSummarizeCurationHistory(unittest.TestCase):
    """Test suite for summarize_curation_history module."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_disjoint_batches(self) -> None:
        """Disjoint batches should combine uniquely with correct decision counts and metadata."""
        f1 = self.tmp / "batch1.jsonl"
        f2 = self.tmp / "batch2.jsonl"
        out = self.tmp / "summary.json"

        rows1 = [
            make_valid_row("img_001", queue_index=0, decision="accept_for_training"),
            make_valid_row("img_002", queue_index=1, decision="hold"),
        ]
        rows2 = [
            make_valid_row("img_003", queue_index=0, decision="reject"),
            make_valid_row("img_004", queue_index=1, decision="accept_for_training"),
        ]
        write_jsonl(f1, rows1)
        write_jsonl(f2, rows2)

        res = summarize_curation_history(decisions=[f1, f2], output=out)

        self.assertTrue(out.is_file())
        self.assertEqual(res["status"], "CURATION_HISTORY_ONLY")
        self.assertEqual(res["accepted_imported"], 0)
        self.assertEqual(res["splits_assigned"], 0)
        self.assertEqual(res["unique_images_reviewed"], 4)
        self.assertEqual(res["raw_rows"], 4)
        self.assertEqual(res["duplicate_identical_rows"], 0)
        self.assertEqual(
            res["decision_counts"],
            {
                "accept_for_training": 2,
                "hold": 1,
                "reject": 1,
            },
        )
        self.assertEqual(len(res["provenance"]), 2)
        self.assertEqual(res["per_input"][str(f1.resolve())], 2)
        self.assertEqual(res["per_input"][str(f2.resolve())], 2)
        self.assertEqual(len(res["records"]), 4)

    def test_deterministic_ordering(self) -> None:
        """Records must be output in deterministic global ID order regardless of input order."""
        f1 = self.tmp / "batch1.jsonl"
        f2 = self.tmp / "batch2.jsonl"
        out = self.tmp / "summary.json"

        # Out-of-order IDs across batches
        rows1 = [
            make_valid_row("zebra", queue_index=0, decision="hold"),
            make_valid_row("apple", queue_index=1, decision="hold"),
        ]
        rows2 = [
            make_valid_row("mango", queue_index=0, decision="hold"),
            make_valid_row("banana", queue_index=1, decision="hold"),
        ]
        write_jsonl(f1, rows1)
        write_jsonl(f2, rows2)

        res = summarize_curation_history(decisions=[f1, f2], output=out)
        record_ids = [r["id"] for r in res["records"]]
        self.assertEqual(record_ids, ["apple", "banana", "mango", "zebra"])

    def test_identical_duplicate(self) -> None:
        """Exact semantic duplicates (even with differing key order) should collapse cleanly."""
        f1 = self.tmp / "batch1.jsonl"
        f2 = self.tmp / "batch2.jsonl"
        out = self.tmp / "summary.json"

        row_a = make_valid_row("img_dup", queue_index=0, decision="hold")
        # Same row content with keys inserted in different order
        row_b = {
            "notes": "Valid test note",
            "reviewed_at": "2026-10-30T10:00:00Z",
            "reviewer_name": "test_reviewer",
            "mapped_boxes_sha256": SAMPLE_HEX_SHA_C,
            "label_sha256": SAMPLE_HEX_SHA_B,
            "file_sha256": SAMPLE_HEX_SHA,
            "decision": "hold",
            "queue_index": 0,
            "id": "img_dup",
            "scene_group": "test_group",
            "hard_negative": "PASS",
            "annotation_accuracy": "PASS",
            "construction_context": "PASS",
        }

        write_jsonl(f1, [row_a])
        write_jsonl(f2, [row_b])

        res = summarize_curation_history(decisions=[f1, f2], output=out)

        self.assertEqual(res["unique_images_reviewed"], 1)
        self.assertEqual(res["raw_rows"], 2)
        self.assertEqual(res["duplicate_identical_rows"], 1)
        self.assertEqual(res["decision_counts"]["hold"], 1)
        self.assertEqual(res["decision_counts"]["accept_for_training"], 0)
        self.assertEqual(res["decision_counts"]["reject"], 0)

    def test_conflict_decision(self) -> None:
        """Conflicting decision values for the same ID must raise ValueError with paths and lines."""
        f1 = self.tmp / "batch1.jsonl"
        f2 = self.tmp / "batch2.jsonl"
        out = self.tmp / "summary.json"

        write_jsonl(f1, [make_valid_row("img_conf", decision="hold")])
        write_jsonl(f2, [make_valid_row("img_conf", decision="reject")])

        with self.assertRaises(ValueError) as ctx:
            summarize_curation_history(decisions=[f1, f2], output=out)

        msg = str(ctx.exception)
        self.assertIn("Conflicting decision", msg)
        self.assertIn("img_conf", msg)
        self.assertIn(str(f1.resolve()), msg)
        self.assertIn(str(f2.resolve()), msg)
        self.assertFalse(out.exists())

    def test_conflict_hash(self) -> None:
        """Conflicting sha256 checksums for the same ID must raise ValueError with paths and lines."""
        f1 = self.tmp / "batch1.jsonl"
        f2 = self.tmp / "batch2.jsonl"
        out = self.tmp / "summary.json"

        write_jsonl(f1, [make_valid_row("img_conf", file_sha256=SAMPLE_HEX_SHA)])
        write_jsonl(f2, [make_valid_row("img_conf", file_sha256=SAMPLE_HEX_SHA_B)])

        with self.assertRaises(ValueError) as ctx:
            summarize_curation_history(decisions=[f1, f2], output=out)

        msg = str(ctx.exception)
        self.assertIn("Conflicting file_sha256", msg)
        self.assertIn("img_conf", msg)
        self.assertIn(str(f1.resolve()), msg)
        self.assertIn(str(f2.resolve()), msg)
        self.assertFalse(out.exists())

    def test_conflict_timestamp(self) -> None:
        """Conflicting reviewed_at timestamps for the same ID must raise ValueError."""
        f1 = self.tmp / "batch1.jsonl"
        f2 = self.tmp / "batch2.jsonl"
        out = self.tmp / "summary.json"

        write_jsonl(f1, [make_valid_row("img_conf", reviewed_at="2026-10-30T10:00:00Z")])
        write_jsonl(f2, [make_valid_row("img_conf", reviewed_at="2026-10-30T11:00:00Z")])

        with self.assertRaises(ValueError) as ctx:
            summarize_curation_history(decisions=[f1, f2], output=out)

        msg = str(ctx.exception)
        self.assertIn("Conflicting reviewed_at", msg)
        self.assertIn("img_conf", msg)
        self.assertIn(str(f1.resolve()), msg)
        self.assertIn(str(f2.resolve()), msg)
        self.assertFalse(out.exists())

    def test_conflict_gate_value(self) -> None:
        """Conflicting gate values (e.g., construction_context) must raise ValueError."""
        f1 = self.tmp / "batch1.jsonl"
        f2 = self.tmp / "batch2.jsonl"
        out = self.tmp / "summary.json"

        write_jsonl(f1, [make_valid_row("img_conf", construction_context="PASS")])
        write_jsonl(f2, [make_valid_row("img_conf", construction_context="HOLD")])

        with self.assertRaises(ValueError) as ctx:
            summarize_curation_history(decisions=[f1, f2], output=out)

        msg = str(ctx.exception)
        self.assertIn("Conflicting gate value 'construction_context'", msg)
        self.assertIn("img_conf", msg)
        self.assertIn(str(f1.resolve()), msg)
        self.assertIn(str(f2.resolve()), msg)
        self.assertFalse(out.exists())

    def test_invalid_sha(self) -> None:
        """Non-64-hex SHA strings must be rejected fail-closed."""
        f1 = self.tmp / "batch1.jsonl"
        out = self.tmp / "summary.json"

        # 63 characters (too short)
        short_sha = "a" * 63
        write_jsonl(f1, [make_valid_row("img_1", file_sha256=short_sha)])

        with self.assertRaises(ValueError) as ctx:
            summarize_curation_history(decisions=[f1], output=out)
        self.assertIn("64-character hex string", str(ctx.exception))
        self.assertFalse(out.exists())

        # Non-hex characters
        bad_hex = "g" * 64
        write_jsonl(f1, [make_valid_row("img_1", file_sha256=bad_hex)])

        with self.assertRaises(ValueError) as ctx:
            summarize_curation_history(decisions=[f1], output=out)
        self.assertIn("64-character hex string", str(ctx.exception))
        self.assertFalse(out.exists())

    def test_invalid_enum_decision(self) -> None:
        """Unrecognized decision values must be rejected."""
        f1 = self.tmp / "batch1.jsonl"
        out = self.tmp / "summary.json"

        write_jsonl(f1, [make_valid_row("img_1", decision="approved")])

        with self.assertRaises(ValueError) as ctx:
            summarize_curation_history(decisions=[f1], output=out)
        self.assertIn("invalid decision 'approved'", str(ctx.exception))
        self.assertFalse(out.exists())

    def test_invalid_boolean_queue_index(self) -> None:
        """Boolean queue_index must be rejected with TypeError (reject bool where int expected)."""
        f1 = self.tmp / "batch1.jsonl"
        out = self.tmp / "summary.json"

        row = make_valid_row("img_1")
        row["queue_index"] = True

        write_jsonl(f1, [row])

        with self.assertRaises(TypeError) as ctx:
            summarize_curation_history(decisions=[f1], output=out)
        self.assertIn("cannot be boolean", str(ctx.exception))
        self.assertFalse(out.exists())

    def test_invalid_negative_or_non_integer_queue_index(self) -> None:
        """Negative or non-integer queue_index must be rejected."""
        f1 = self.tmp / "batch1.jsonl"
        out = self.tmp / "summary.json"

        # Negative
        write_jsonl(f1, [make_valid_row("img_1", queue_index=-1)])
        with self.assertRaises(ValueError) as ctx:
            summarize_curation_history(decisions=[f1], output=out)
        self.assertIn("must be non-negative", str(ctx.exception))

        # String
        row_str = make_valid_row("img_1")
        row_str["queue_index"] = "0"
        write_jsonl(f1, [row_str])
        with self.assertRaises(TypeError) as ctx:
            summarize_curation_history(decisions=[f1], output=out)
        self.assertIn("must be integer", str(ctx.exception))

    def test_malformed_jsonl(self) -> None:
        """Malformed JSON syntax and non-object rows must raise errors with line numbers."""
        f1 = self.tmp / "batch1.jsonl"
        out = self.tmp / "summary.json"

        # Malformed syntax on line 2 following an incomplete object
        f1.write_text('{"id": "img_1"}\n{bad json}\n', encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            summarize_curation_history(decisions=[f1], output=out)
        self.assertIn("Malformed JSON", str(ctx.exception))
        self.assertIn("line 2", str(ctx.exception))
        self.assertIn(str(f1.resolve()), str(ctx.exception))
        self.assertFalse(out.exists())

        # Malformed syntax on line 1 directly
        f_bad1 = self.tmp / "bad_syntax_line1.jsonl"
        f_bad1.write_text("{bad syntax}\n", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx_line1:
            summarize_curation_history(decisions=[f_bad1], output=out)
        self.assertIn("Malformed JSON", str(ctx_line1.exception))
        self.assertIn("line 1", str(ctx_line1.exception))
        self.assertIn(str(f_bad1.resolve()), str(ctx_line1.exception))
        self.assertFalse(out.exists())

        # Non-object row (e.g. array)
        f1.write_text('["not", "a", "dict"]\n', encoding="utf-8")
        with self.assertRaises(TypeError) as ctx:
            summarize_curation_history(decisions=[f1], output=out)
        self.assertIn("must be a JSON object", str(ctx.exception))
        self.assertIn("line 1", str(ctx.exception))
        self.assertIn(str(f1.resolve()), str(ctx.exception))
        self.assertFalse(out.exists())

        # Non-object scalar row (e.g. string)
        f1.write_text('"scalar string"\n', encoding="utf-8")
        with self.assertRaises(TypeError) as ctx_scalar:
            parse_decisions_file(f1)
        self.assertIn("must be a JSON object", str(ctx_scalar.exception))
        self.assertIn("line 1", str(ctx_scalar.exception))
        self.assertIn(str(f1.resolve()), str(ctx_scalar.exception))

    def test_missing_timezone(self) -> None:
        """Timestamps without timezone awareness must be rejected fail-closed."""
        f1 = self.tmp / "batch1.jsonl"
        out = self.tmp / "summary.json"

        # Naive datetime
        write_jsonl(f1, [make_valid_row("img_1", reviewed_at="2026-10-30T10:00:00")])
        with self.assertRaises(ValueError) as ctx:
            summarize_curation_history(decisions=[f1], output=out)
        self.assertIn("not timezone-aware", str(ctx.exception))
        self.assertFalse(out.exists())

        # Numeric timestamp
        row_num = make_valid_row("img_1")
        row_num["reviewed_at"] = 1730282400
        write_jsonl(f1, [row_num])
        with self.assertRaises(ValueError) as ctx:
            summarize_curation_history(decisions=[f1], output=out)
        self.assertIn("must be a non-empty string", str(ctx.exception))
        self.assertFalse(out.exists())

    def test_empty_file(self) -> None:
        """Empty files (0 bytes or empty lines only) must raise ValueError."""
        f_empty = self.tmp / "empty.jsonl"
        out = self.tmp / "summary.json"

        # 0 bytes
        f_empty.write_text("", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            summarize_curation_history(decisions=[f_empty], output=out)
        self.assertIn("empty (0 bytes)", str(ctx.exception))
        self.assertFalse(out.exists())

        # Whitespace / empty lines only
        f_empty.write_text("   \n\n   \n", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            summarize_curation_history(decisions=[f_empty], output=out)
        self.assertIn("contains no decision rows", str(ctx.exception))
        self.assertFalse(out.exists())

    def test_output_collision(self) -> None:
        """Output file collision must raise FileExistsError without overwriting existing file."""
        f1 = self.tmp / "batch1.jsonl"
        out = self.tmp / "existing_output.json"
        write_jsonl(f1, [make_valid_row("img_1")])

        # Pre-create output
        out.write_text('{"existing": true}', encoding="utf-8")
        original_content = out.read_text(encoding="utf-8")

        with self.assertRaises(FileExistsError) as ctx:
            summarize_curation_history(decisions=[f1], output=out)
        self.assertIn("already exists", str(ctx.exception))
        # Ensure existing file was not overwritten
        self.assertEqual(out.read_text(encoding="utf-8"), original_content)

    def test_no_output_on_failure(self) -> None:
        """When processing fails, neither the destination nor any staging file should persist."""
        f1 = self.tmp / "batch1.jsonl"
        out = self.tmp / "summary.json"

        # Invalid row triggering error during processing
        write_jsonl(f1, [make_valid_row("img_1", decision="bad_decision")])

        with self.assertRaises(ValueError):
            summarize_curation_history(decisions=[f1], output=out)

        self.assertFalse(out.exists())
        # Check no staging files left behind
        staging_files = list(self.tmp.glob("*.staging.*"))
        self.assertEqual(staging_files, [])

    def test_source_digest_unchanged(self) -> None:
        """Source files must remain immutable and their digests must not change."""
        f1 = self.tmp / "batch1.jsonl"
        f2 = self.tmp / "batch2.jsonl"
        out = self.tmp / "summary.json"

        write_jsonl(f1, [make_valid_row("img_1", decision="hold")])
        write_jsonl(f2, [make_valid_row("img_2", decision="accept_for_training")])

        digest1_before = compute_file_sha256(f1)
        digest2_before = compute_file_sha256(f2)

        summarize_curation_history(decisions=[f1, f2], output=out)

        digest1_after = compute_file_sha256(f1)
        digest2_after = compute_file_sha256(f2)

        self.assertEqual(digest1_before, digest1_after)
        self.assertEqual(digest2_before, digest2_after)

    def test_cli_execution(self) -> None:
        """CLI entrypoint must support --decisions and --output with exit code 0 on success."""
        f1 = self.tmp / "batch1.jsonl"
        f2 = self.tmp / "batch2.jsonl"
        out = self.tmp / "cli_summary.json"

        write_jsonl(f1, [make_valid_row("img_cli_1", decision="hold")])
        write_jsonl(f2, [make_valid_row("img_cli_2", decision="reject")])

        exit_code = main(["--decisions", str(f1), str(f2), "--output", str(out)])
        self.assertEqual(exit_code, 0)
        self.assertTrue(out.is_file())

        with open(out, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["unique_images_reviewed"], 2)
        self.assertEqual(data["decision_counts"]["hold"], 1)
        self.assertEqual(data["decision_counts"]["reject"], 1)
        self.assertEqual(data["decision_counts"]["accept_for_training"], 0)

    def test_cli_failure_exit_code(self) -> None:
        """CLI entrypoint must return exit code 1 on failure."""
        f_bad = self.tmp / "empty.jsonl"
        f_bad.write_text("", encoding="utf-8")
        out = self.tmp / "bad_cli_out.json"

        exit_code = main(["--decisions", str(f_bad), "--output", str(out)])
        self.assertEqual(exit_code, 1)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
