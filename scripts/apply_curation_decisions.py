#!/usr/bin/env python3
"""apply_curation_decisions.py - Apply reviewer decisions to review queue.

Governance artifact generation CLI: maps manual visual review decisions JSONL
onto a review queue JSON to produce a derived reviewed manifest without
mutating source queue or auto-assigning training splits.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

ALLOWED_DECISIONS: Set[str] = {
    "accept_for_training",
    "hold",
    "reject",
}


def compute_sha256(path: Path) -> str:
    """Calculate SHA-256 checksum of a file in 64KB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def is_hex_sha256(val: Any) -> bool:
    """Check if value is a 64-character hexadecimal SHA-256 string."""
    if not isinstance(val, str) or len(val) != 64:
        return False
    return all(c in "0123456789abcdefABCDEF" for c in val)


def compute_mapped_boxes_sha256(mapped_boxes: Any) -> str:
    """Compute deterministic SHA-256 hex digest for mapped_boxes."""
    serialized = json.dumps(
        mapped_boxes,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def validate_iso_datetime(dt_val: Any, require_timezone: bool = True) -> datetime:
    """Validate and parse ISO datetime string, optionally requiring timezone awareness."""
    if not isinstance(dt_val, str) or not dt_val.strip():
        raise ValueError(f"Timestamp must be a non-empty string, got {dt_val!r}.")
    clean_str = dt_val.strip()
    try:
        if clean_str.endswith("Z") or clean_str.endswith("z"):
            dt = datetime.fromisoformat(clean_str[:-1] + "+00:00")
        else:
            dt = datetime.fromisoformat(clean_str)
    except Exception as exc:
        raise ValueError(f"Invalid ISO datetime string {dt_val!r}: {exc}") from exc

    if require_timezone:
        if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
            raise ValueError(f"Timestamp {dt_val!r} is not timezone-aware.")
    return dt


def validate_timestamp(ts_val: Any, require_timezone: bool = False) -> None:
    """Validate timestamp fail-closed."""
    if ts_val is None:
        raise ValueError("Timestamp is missing (null).")
    if isinstance(ts_val, (int, float)) and not isinstance(ts_val, bool):
        if require_timezone:
            raise ValueError(
                f"Numeric timestamp {ts_val!r} is not a timezone-aware ISO datetime."
            )
        if ts_val <= 0:
            raise ValueError(f"Numeric timestamp must be positive, got {ts_val!r}.")
        return
    validate_iso_datetime(ts_val, require_timezone=require_timezone)


def cleanup_staging(staging_dir: Path) -> None:
    """Safely remove staging directory and any written files using pathlib only."""
    if not staging_dir.exists():
        return
    for item in staging_dir.iterdir():
        if item.is_file():
            try:
                item.unlink(missing_ok=True)
            except OSError:
                pass
        elif item.is_dir():
            cleanup_staging(item)
    try:
        staging_dir.rmdir()
    except OSError:
        pass


def validate_queue_records(queue_data: Any) -> List[Dict[str, Any]]:
    """Validate queue records fail-closed against governance rules."""
    if not isinstance(queue_data, list):
        raise TypeError(
            f"Queue root must be a JSON array, got {type(queue_data).__name__}."
        )

    seen_queue_ids: Set[str] = set()

    for idx, rec in enumerate(queue_data):
        if not isinstance(rec, dict):
            raise TypeError(
                f"Queue record at index {idx} must be a JSON object, got {type(rec).__name__}."
            )

        # Validate required fields
        for field in (
            "id",
            "file_sha256",
            "label_sha256",
            "mapped_boxes",
            "mapped_boxes_sha256",
            "status",
            "accepted",
            "project_split",
        ):
            if field not in rec:
                raise ValueError(
                    f"Queue record {idx} missing required field '{field}'."
                )

        qid = rec["id"]
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(
                f"Queue record {idx} has invalid 'id': {qid!r}."
            )
        if qid in seen_queue_ids:
            raise ValueError(
                f"Queue record {idx} has duplicate 'id': {qid!r}."
            )
        seen_queue_ids.add(qid)

        file_sha = rec["file_sha256"]
        if not is_hex_sha256(file_sha):
            raise ValueError(
                f"Queue record {idx} 'file_sha256' must be a 64-character hex string, got {file_sha!r}."
            )

        label_sha = rec["label_sha256"]
        if label_sha is None or not is_hex_sha256(label_sha):
            raise ValueError(
                f"Queue record {idx} 'label_sha256' must be a non-null 64-character hex string, got {label_sha!r}."
            )

        if not isinstance(rec["mapped_boxes"], list):
            raise TypeError(
                f"Queue record {idx} 'mapped_boxes' must be a list, got {type(rec['mapped_boxes']).__name__}."
            )

        q_mb_sha = rec["mapped_boxes_sha256"]
        if not is_hex_sha256(q_mb_sha):
            raise ValueError(
                f"Queue record {idx} 'mapped_boxes_sha256' must be a 64-character hex string, got {q_mb_sha!r}."
            )

        expected_mb_sha = compute_mapped_boxes_sha256(rec["mapped_boxes"])
        if q_mb_sha != expected_mb_sha:
            raise ValueError(
                f"Queue record {idx} 'mapped_boxes_sha256' mismatch: expected {expected_mb_sha}, got {q_mb_sha}."
            )

        if rec["status"] != "NOT_READY_FOR_TRAINING":
            raise ValueError(
                f"Queue record {idx} invalid status: expected 'NOT_READY_FOR_TRAINING', "
                f"got {rec['status']!r}."
            )

        if rec["accepted"] is not False:
            raise ValueError(
                f"Queue record {idx} invalid accepted flag: expected False, "
                f"got {rec['accepted']!r}."
            )

        if rec["project_split"] is not None:
            raise ValueError(
                f"Queue record {idx} invalid project_split: expected None, "
                f"got {rec['project_split']!r}."
            )

    return queue_data


def generate_readme(
    total_queue: int,
    applied_count: int,
    unreviewed_count: int,
    accepted_count: int,
    hold_count: int,
    reject_count: int,
    queue_path: str,
    queue_sha256: str,
    decisions_path: str,
    decisions_sha256: str,
) -> str:
    """Generate README documentation for the derived review artifact."""
    return f"""# Derived Curation Review Artifact

## GOVERNANCE NOTICE
1. **Derived review artifact only, NOT a training split**: This directory contains reviewer-declared candidate records resulting from visual curation decisions, not independently certified. It does NOT constitute a training dataset or split.
2. **All records maintain `project_split: null`**: No partition (train, val, test) has been assigned. An independent, deterministic split step is mandatory before any data can be ingested into a model pipeline.
3. **No automatic inclusion**: Records with status `REVIEWED_ACCEPTED` are reviewer-declared candidates (flags alone do not verify labels; records are not independently certified) and remain excluded from training until the separate split assignment.
4. **Held and rejected records excluded**: Records marked `REVIEWED_HOLD` or `REVIEWED_REJECTED` are strictly not approved for training (`accepted: false`).
5. **Source integrity preserved**: Source queue and catalog assets remain immutable and unmutated.

## Decision Counts
- Queue Total Records: {total_queue}
- Decisions Applied: {applied_count}
- Unreviewed Queue Records: {unreviewed_count}
- Accepted (`REVIEWED_ACCEPTED`): {accepted_count}
- Hold (`REVIEWED_HOLD`): {hold_count}
- Rejected (`REVIEWED_REJECTED`): {reject_count}

## Source Provenance & Hashes
- **Queue File**: `{queue_path}`
  - SHA-256: `{queue_sha256}`
- **Decisions File**: `{decisions_path}`
  - SHA-256: `{decisions_sha256}`
"""


def apply_curation_decisions(
    queue_path: Path,
    decisions_path: Path,
    output_path: Path,
    reviewer: Optional[str] = None,
    allow_accept: bool = False,
) -> Dict[str, Any]:
    """Apply decisions JSONL to review queue JSON and write derived reviewed manifest."""
    resolved_queue = queue_path.resolve()
    if not resolved_queue.is_file():
        raise FileNotFoundError(f"Queue file not found: {resolved_queue}")

    resolved_decisions = decisions_path.resolve()
    if not resolved_decisions.is_file():
        raise FileNotFoundError(f"Decisions file not found: {resolved_decisions}")

    resolved_output = output_path.resolve()
    if resolved_output.exists():
        raise FileExistsError(
            f"Output directory already exists (refusing overwrite): {resolved_output}"
        )

    staging_dir = resolved_output.parent / f"{resolved_output.name}.staging.{os.getpid()}"
    if staging_dir.exists():
        raise FileExistsError(
            f"Staging directory already exists (refusing overwrite): {staging_dir}"
        )

    # Compute source SHA-256 checksums
    queue_sha256 = compute_sha256(resolved_queue)
    decisions_sha256 = compute_sha256(resolved_decisions)

    # Load and validate queue fail-closed
    with open(resolved_queue, "r", encoding="utf-8") as f:
        queue_raw = json.load(f)
    queue_records = validate_queue_records(queue_raw)

    # Read decision rows fail-closed
    with open(resolved_decisions, "r", encoding="utf-8") as f:
        raw_lines = f.readlines()

    seen_indices: Set[int] = set()
    seen_ids: Set[str] = set()
    derived_records: List[Dict[str, Any]] = []

    for line_idx, raw_line in enumerate(raw_lines, 1):
        line = raw_line.strip()
        if not line:
            continue

        try:
            row = json.loads(line)
        except Exception as exc:
            raise ValueError(
                f"Malformed JSON at line {line_idx}: {exc}"
            ) from exc

        if not isinstance(row, dict):
            raise TypeError(
                f"Decision row at line {line_idx} must be a JSON object, got {type(row).__name__}."
            )

        # Required fields in decision row
        for req_field in (
            "queue_index",
            "id",
            "file_sha256",
            "label_sha256",
            "mapped_boxes_sha256",
            "decision",
        ):
            if req_field not in row:
                raise ValueError(
                    f"Decision row at line {line_idx} missing required field '{req_field}'."
                )

        q_idx = row["queue_index"]
        if not isinstance(q_idx, int) or isinstance(q_idx, bool):
            raise TypeError(
                f"Decision row at line {line_idx} 'queue_index' must be integer, got {type(q_idx).__name__}."
            )

        if q_idx < 0 or q_idx >= len(queue_records):
            raise IndexError(
                f"Decision row at line {line_idx} queue_index {q_idx} out of range "
                f"[0, {len(queue_records) - 1}]."
            )

        if q_idx in seen_indices:
            raise ValueError(
                f"Duplicate queue_index {q_idx} at line {line_idx}."
            )
        seen_indices.add(q_idx)

        rec_id = row["id"]
        if not isinstance(rec_id, str) or not rec_id.strip():
            raise ValueError(
                f"Decision row at line {line_idx} has invalid 'id': {rec_id!r}."
            )

        if rec_id in seen_ids:
            raise ValueError(
                f"Duplicate id '{rec_id}' at line {line_idx}."
            )
        seen_ids.add(rec_id)

        # Exact equality checks with queue record
        queue_rec = queue_records[q_idx]

        if rec_id != queue_rec["id"]:
            raise ValueError(
                f"Decision row at line {line_idx} id mismatch for queue_index {q_idx}: "
                f"decision has {rec_id!r}, queue has {queue_rec['id']!r}."
            )

        row_file_sha = row["file_sha256"]
        if not is_hex_sha256(row_file_sha):
            raise ValueError(
                f"Decision row at line {line_idx} 'file_sha256' must be a 64-character hex string, got {row_file_sha!r}."
            )
        if row_file_sha != queue_rec["file_sha256"]:
            raise ValueError(
                f"Decision row at line {line_idx} file_sha256 mismatch for id '{rec_id}': "
                f"decision has {row_file_sha!r}, queue has {queue_rec['file_sha256']!r}."
            )

        row_label_sha = row["label_sha256"]
        if row_label_sha is None or not is_hex_sha256(row_label_sha):
            raise ValueError(
                f"Decision row at line {line_idx} 'label_sha256' must be a non-null 64-character hex string, got {row_label_sha!r}."
            )
        if row_label_sha != queue_rec["label_sha256"]:
            raise ValueError(
                f"Decision row at line {line_idx} label_sha256 mismatch for id '{rec_id}': "
                f"decision has {row_label_sha!r}, queue has {queue_rec['label_sha256']!r}."
            )

        row_mb_sha = row["mapped_boxes_sha256"]
        if not is_hex_sha256(row_mb_sha):
            raise ValueError(
                f"Decision row at line {line_idx} 'mapped_boxes_sha256' must be a 64-character hex string, got {row_mb_sha!r}."
            )
        if row_mb_sha != queue_rec["mapped_boxes_sha256"]:
            raise ValueError(
                f"Decision row at line {line_idx} mapped_boxes_sha256 mismatch for id '{rec_id}': "
                f"decision has {row_mb_sha!r}, queue has {queue_rec['mapped_boxes_sha256']!r}."
            )

        # Validate decision
        decision = row["decision"]
        if decision not in ALLOWED_DECISIONS:
            raise ValueError(
                f"Decision row at line {line_idx} has unknown decision {decision!r} for record '{rec_id}'. "
                f"Allowed decisions: {sorted(ALLOWED_DECISIONS)}."
            )

        if decision == "accept_for_training" and not allow_accept:
            raise ValueError(
                f"Decision row at line {line_idx} has 'accept_for_training' for record '{rec_id}', "
                f"but --allow-accept flag was not provided (refusing accept)."
            )

        # Reviewer resolution - required on all decisions
        effective_reviewer = reviewer or row.get("reviewer_name") or row.get("reviewer")
        row_reviewer = row.get("reviewer_name") or row.get("reviewer")
        if reviewer and row_reviewer and reviewer != row_reviewer:
            raise ValueError(
                f"Decision row at line {line_idx} reviewer '{row_reviewer}' does not match "
                f"CLI --reviewer '{reviewer}'."
            )

        if not isinstance(effective_reviewer, str) or not effective_reviewer.strip():
            raise ValueError(
                f"Decision row at line {line_idx} for record '{rec_id}' missing identified reviewer "
                f"(must be provided via --reviewer CLI option or reviewer_name/reviewer in decision row)."
            )

        reviewed_at = row.get("reviewed_at")

        # Checks for accepted records
        if decision == "accept_for_training":
            validate_timestamp(reviewed_at, require_timezone=True)

            cc = row.get("construction_context")
            if cc != "PASS":
                raise ValueError(
                    f"Accepted record '{rec_id}' at line {line_idx} requires construction_context 'PASS', "
                    f"got {cc!r}."
                )

            aa = row.get("annotation_accuracy")
            if aa != "PASS":
                raise ValueError(
                    f"Accepted record '{rec_id}' at line {line_idx} requires annotation_accuracy 'PASS', "
                    f"got {aa!r}."
                )

            hn = row.get("hard_negative")
            if hn != "PASS":
                raise ValueError(
                    f"Accepted record '{rec_id}' at line {line_idx} requires hard_negative 'PASS', "
                    f"got {hn!r}."
                )

            sg = row.get("scene_group")
            if not sg or sg == "PENDING" or not isinstance(sg, str) or not sg.strip():
                raise ValueError(
                    f"Accepted record '{rec_id}' at line {line_idx} requires scene_group to be specified "
                    f"and not 'PENDING', got {sg!r}."
                )

        # Checks for hold and reject records
        elif decision in ("hold", "reject"):
            validate_timestamp(reviewed_at, require_timezone=True)

            notes = row.get("notes")
            if not isinstance(notes, str) or not notes.strip():
                raise ValueError(
                    f"Decision row at line {line_idx} with decision {decision!r} for record '{rec_id}' "
                    f"requires a non-empty 'notes' string."
                )

        # Build derived record (deep copy prevents mutation of input queue)
        derived_rec = copy.deepcopy(queue_rec)

        review_obj: Dict[str, Any] = {
            "reviewer": effective_reviewer,
            "decision": decision,
            "construction_context": row.get("construction_context"),
            "annotation_accuracy": row.get("annotation_accuracy"),
            "hard_negative": row.get("hard_negative"),
            "scene_group": row.get("scene_group"),
            "notes": row.get("notes"),
            "reviewed_at": reviewed_at,
            "queue_index": q_idx,
            "mapped_boxes_sha256": row_mb_sha,
        }
        if "review_id" in row:
            review_obj["review_id"] = row["review_id"]
        if "warning" in row:
            review_obj["warning"] = row["warning"]
        elif "has_warning" in row:
            review_obj["warning"] = row["has_warning"]

        derived_rec["review"] = review_obj

        # This review ledger cannot establish an independent scene audit.
        has_explicit_audit = False

        if decision == "accept_for_training":
            derived_rec["accepted"] = True
            derived_rec["status"] = "REVIEWED_ACCEPTED"
            derived_rec["project_split"] = None
            derived_rec["pending_visual_review"] = False
            derived_rec["annotation_review_complete"] = True
            derived_rec["acceptance_prohibited"] = False
            derived_rec["construction_context_review"] = "PASS"
            derived_rec["annotation_review"] = "PASS"
            derived_rec["hard_negative_review"] = "PASS"
            derived_rec["scene_review"] = "PASS"
            derived_rec["scene_independence_asserted"] = has_explicit_audit
        elif decision == "hold":
            derived_rec["accepted"] = False
            derived_rec["status"] = "REVIEWED_HOLD"
            derived_rec["project_split"] = None
            derived_rec["acceptance_prohibited"] = True
            derived_rec["construction_context_review"] = row.get("construction_context", "HOLD")
            derived_rec["annotation_review"] = row.get("annotation_accuracy", "HOLD")
            derived_rec["hard_negative_review"] = row.get("hard_negative", "HOLD")
            derived_rec["scene_review"] = row.get("scene_group", "HOLD")
            if "scene_independence_asserted" in derived_rec or has_explicit_audit:
                derived_rec["scene_independence_asserted"] = has_explicit_audit
        elif decision == "reject":
            derived_rec["accepted"] = False
            derived_rec["status"] = "REVIEWED_REJECTED"
            derived_rec["project_split"] = None
            derived_rec["acceptance_prohibited"] = True
            derived_rec["construction_context_review"] = row.get("construction_context", "REJECT")
            derived_rec["annotation_review"] = row.get("annotation_accuracy", "REJECT")
            derived_rec["hard_negative_review"] = row.get("hard_negative", "REJECT")
            derived_rec["scene_review"] = row.get("scene_group", "REJECT")
            if "scene_independence_asserted" in derived_rec or has_explicit_audit:
                derived_rec["scene_independence_asserted"] = has_explicit_audit

        derived_records.append(derived_rec)

    # Compute metrics
    accepted_count = sum(1 for r in derived_records if r["review"]["decision"] == "accept_for_training")
    hold_count = sum(1 for r in derived_records if r["review"]["decision"] == "hold")
    reject_count = sum(1 for r in derived_records if r["review"]["decision"] == "reject")
    unreviewed_count = len(queue_records) - len(derived_records)

    summary_data: Dict[str, Any] = {
        "status": "REVIEW_APPLIED",
        "allow_accept": allow_accept,
        "reviewer": reviewer,
        "source_hashes": {
            "queue_path": str(resolved_queue),
            "queue_sha256": queue_sha256,
            "decisions_path": str(resolved_decisions),
            "decisions_sha256": decisions_sha256,
        },
        "counts": {
            "queue_total": len(queue_records),
            "decisions_applied": len(derived_records),
            "unreviewed_queue_records": unreviewed_count,
            "accepted": accepted_count,
            "hold": hold_count,
            "reject": reject_count,
        },
        "decisions": {
            "accept_for_training": accepted_count,
            "hold": hold_count,
            "reject": reject_count,
        },
        "caveats": [
            "This is a derived review artifact and NOT a training split.",
            "All records retain project_split=null; an independent deterministic split step is required before training.",
            "Accepted records (REVIEWED_ACCEPTED) are reviewer-declared candidates, not independently certified; flags alone do not verify labels, and records are not yet partitioned into train/val/test.",
            "Hold (REVIEWED_HOLD) and reject (REVIEWED_REJECTED) records remain strictly excluded from training.",
            "Source queue and catalog inputs were treated as immutable and not modified in place.",
        ],
    }

    readme_content = generate_readme(
        total_queue=len(queue_records),
        applied_count=len(derived_records),
        unreviewed_count=unreviewed_count,
        accepted_count=accepted_count,
        hold_count=hold_count,
        reject_count=reject_count,
        queue_path=str(resolved_queue),
        queue_sha256=queue_sha256,
        decisions_path=str(resolved_decisions),
        decisions_sha256=decisions_sha256,
    )

    # Physical build into staging directory and atomic rename
    try:
        staging_dir.mkdir(parents=True, exist_ok=False)

        # 1. Write manifest.jsonl
        manifest_path = staging_dir / "manifest.jsonl"
        with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
            for rec in derived_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # 2. Write summary.json
        summary_path = staging_dir / "summary.json"
        summary_path.write_text(
            json.dumps(summary_data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # 3. Write README.md
        readme_path = staging_dir / "README.md"
        readme_path.write_text(readme_content, encoding="utf-8")

        # Final check before atomic rename
        if resolved_output.exists():
            raise FileExistsError(
                f"Output directory appeared during build (refusing overwrite): {resolved_output}"
            )

        staging_dir.rename(resolved_output)
        return summary_data
    except Exception:
        cleanup_staging(staging_dir)
        raise


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for applying curation review decisions."""
    parser = argparse.ArgumentParser(
        description="Apply curation review decisions to review queue and produce derived reviewed manifest."
    )
    parser.add_argument(
        "--queue",
        required=True,
        type=Path,
        help="Path to review queue JSON file.",
    )
    parser.add_argument(
        "--decisions",
        required=True,
        type=Path,
        help="Path to reviewer decisions JSONL file.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output directory path (must not exist).",
    )
    parser.add_argument(
        "--reviewer",
        type=str,
        default=None,
        help="Optional reviewer identifier.",
    )
    parser.add_argument(
        "--allow-accept",
        action="store_true",
        default=False,
        help="Explicitly permit 'accept_for_training' decisions (default: False).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Main CLI entrypoint."""
    args = parse_args(argv)

    try:
        summary_result = apply_curation_decisions(
            queue_path=args.queue,
            decisions_path=args.decisions,
            output_path=args.output,
            reviewer=args.reviewer,
            allow_accept=args.allow_accept,
        )
        sys.stdout.write(
            f"Successfully applied curation decisions to: {args.output}\n"
            f"Queue total: {summary_result['counts']['queue_total']}, "
            f"Applied: {summary_result['counts']['decisions_applied']}, "
            f"Unreviewed: {summary_result['counts']['unreviewed_queue_records']}, "
            f"Accepted: {summary_result['counts']['accepted']}, "
            f"Hold: {summary_result['counts']['hold']}, "
            f"Reject: {summary_result['counts']['reject']}\n"
        )
        return 0
    except Exception as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
