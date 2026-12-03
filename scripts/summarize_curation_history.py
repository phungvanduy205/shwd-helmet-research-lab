#!/usr/bin/env python3
"""summarize_curation_history.py - Auditable cumulative history from curation batches.

Derives a unified, deduplicated review ledger across multiple batches of reviewer
decision JSONL files. Validates source integrity, fails closed on conflicting records,
and enforces zero training split assignment or image importation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

ALLOWED_DECISIONS: Set[str] = {
    "accept_for_training",
    "hold",
    "reject",
}

GATE_FIELDS: Tuple[str, ...] = (
    "construction_context",
    "annotation_accuracy",
    "hard_negative",
    "scene_group",
)

HASH_FIELDS: Tuple[str, ...] = (
    "file_sha256",
    "label_sha256",
    "mapped_boxes_sha256",
)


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


def is_safe_id(val: Any) -> bool:
    """Check if record ID is safe against path traversal and special characters."""
    if not isinstance(val, str) or not val.strip():
        return False
    clean = val.strip()
    if clean != val:
        return False
    if clean in {".", ".."} or ".." in clean or clean.startswith(".") or clean.endswith("."):
        return False
    forbidden = ("/", "\\", ":", "*", "?", '"', "<", ">", "|", "\0", "\n", "\r", "\t")
    if any(c in clean for c in forbidden):
        return False
    p = Path(clean)
    if p.name != clean or p.is_absolute():
        return False
    return True


def validate_input_file(path: Path, description: str = "Input file") -> Path:
    """Validate that path exists, is a regular file, is non-empty, and is not a symlink."""
    raw_str = str(path)
    if os.path.islink(raw_str) or path.is_symlink():
        raise ValueError(f"{description} is a symlink (refusing symlink input): {path}")
    if not path.exists():
        raise FileNotFoundError(f"{description} does not exist: {path}")
    if path.is_dir():
        raise ValueError(f"{description} is a directory (must be regular file): {path}")
    if not path.is_file():
        raise ValueError(f"{description} is not a regular file: {path}")

    resolved = path.resolve()
    if os.path.islink(str(resolved)) or resolved.is_symlink():
        raise ValueError(f"{description} resolved path is a symlink (refusing symlink): {resolved}")
    if not resolved.is_file():
        raise ValueError(f"{description} resolved path must be a regular file: {resolved}")
    if resolved.stat().st_size == 0:
        raise ValueError(f"{description} is empty (0 bytes): {resolved}")
    return resolved


def validate_iso_datetime(dt_val: Any, require_timezone: bool = True) -> datetime:
    """Validate and parse ISO datetime string, optionally requiring timezone awareness."""
    if isinstance(dt_val, bool) or not isinstance(dt_val, str) or not dt_val.strip():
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


def validate_decision_row(
    row: Dict[str, Any],
    file_path: Path,
    line_idx: int,
) -> Dict[str, Any]:
    """Validate a single decision JSONL row fail-closed against schema requirements."""
    # Check id
    if "id" not in row:
        raise ValueError(
            f"Decision row in {file_path} at line {line_idx} missing required field 'id'."
        )
    rec_id = row["id"]
    if not isinstance(rec_id, str) or not rec_id.strip():
        raise ValueError(
            f"Decision row in {file_path} at line {line_idx} has empty or non-string 'id': {rec_id!r}."
        )
    if not is_safe_id(rec_id):
        raise ValueError(
            f"Decision row in {file_path} at line {line_idx} has invalid or unsafe 'id': {rec_id!r}."
        )

    # Check queue_index
    if "queue_index" not in row:
        raise ValueError(
            f"Decision row in {file_path} at line {line_idx} missing required field 'queue_index'."
        )
    q_idx = row["queue_index"]
    if isinstance(q_idx, bool):
        raise TypeError(
            f"Decision row in {file_path} at line {line_idx} 'queue_index' cannot be boolean."
        )
    if not isinstance(q_idx, int):
        raise TypeError(
            f"Decision row in {file_path} at line {line_idx} 'queue_index' must be integer, got {type(q_idx).__name__}."
        )
    if q_idx < 0:
        raise ValueError(
            f"Decision row in {file_path} at line {line_idx} 'queue_index' must be non-negative, got {q_idx}."
        )

    # Check decision
    if "decision" not in row:
        raise ValueError(
            f"Decision row in {file_path} at line {line_idx} missing required field 'decision'."
        )
    decision = row["decision"]
    if not isinstance(decision, str) or decision not in ALLOWED_DECISIONS:
        raise ValueError(
            f"Decision row in {file_path} at line {line_idx} has invalid decision {decision!r} "
            f"for record '{rec_id}'. Allowed: {sorted(ALLOWED_DECISIONS)}."
        )

    # Check 64-hex hashes
    for hf in HASH_FIELDS:
        if hf not in row:
            raise ValueError(
                f"Decision row in {file_path} at line {line_idx} missing required field '{hf}'."
            )
        h_val = row[hf]
        if not is_hex_sha256(h_val):
            raise ValueError(
                f"Decision row in {file_path} at line {line_idx} record '{rec_id}' "
                f"'{hf}' must be a 64-character hex string, got {h_val!r}."
            )

    # Check reviewer_name
    rev = row.get("reviewer_name")
    if rev is None:
        rev = row.get("reviewer")
    if rev is None or not isinstance(rev, str) or not rev.strip():
        raise ValueError(
            f"Decision row in {file_path} at line {line_idx} for record '{rec_id}' "
            f"missing non-empty 'reviewer_name'."
        )

    # Check reviewed_at
    if "reviewed_at" not in row:
        raise ValueError(
            f"Decision row in {file_path} at line {line_idx} missing required field 'reviewed_at'."
        )
    ts_val = row["reviewed_at"]
    try:
        validate_iso_datetime(ts_val, require_timezone=True)
    except Exception as exc:
        raise ValueError(
            f"Decision row in {file_path} at line {line_idx} record '{rec_id}' "
            f"'reviewed_at' invalid: {exc}"
        ) from exc

    clean_row = dict(row)
    clean_row["reviewer_name"] = rev.strip()
    return clean_row


def check_record_conflicts(
    rec_id: str,
    prev_row: Dict[str, Any],
    prev_path: Path,
    prev_line: int,
    curr_row: Dict[str, Any],
    curr_path: Path,
    curr_line: int,
) -> None:
    """Check for conflicts between two decision rows for the same record id.

    Fails fail-closed if decisions, gate values, hashes, timestamps, reviewers,
    or other semantic metadata differ.
    """
    # 1. Decision conflict
    if prev_row.get("decision") != curr_row.get("decision"):
        raise ValueError(
            f"Conflicting decision for record id '{rec_id}': "
            f"saw {prev_row.get('decision')!r} at {prev_path}:{prev_line} vs "
            f"{curr_row.get('decision')!r} at {curr_path}:{curr_line}"
        )

    # 2. Hash conflicts
    for hf in HASH_FIELDS:
        if prev_row.get(hf) != curr_row.get(hf):
            raise ValueError(
                f"Conflicting {hf} for record id '{rec_id}': "
                f"saw {prev_row.get(hf)!r} at {prev_path}:{prev_line} vs "
                f"{curr_row.get(hf)!r} at {curr_path}:{curr_line}"
            )

    # 3. Timestamp conflict
    if prev_row.get("reviewed_at") != curr_row.get("reviewed_at"):
        raise ValueError(
            f"Conflicting reviewed_at for record id '{rec_id}': "
            f"saw {prev_row.get('reviewed_at')!r} at {prev_path}:{prev_line} vs "
            f"{curr_row.get('reviewed_at')!r} at {curr_path}:{curr_line}"
        )

    # 4. Gate values conflicts
    for gf in GATE_FIELDS:
        if prev_row.get(gf) != curr_row.get(gf):
            raise ValueError(
                f"Conflicting gate value '{gf}' for record id '{rec_id}': "
                f"saw {prev_row.get(gf)!r} at {prev_path}:{prev_line} vs "
                f"{curr_row.get(gf)!r} at {curr_path}:{curr_line}"
            )

    # 5. Reviewer conflict
    prev_rev = prev_row.get("reviewer_name") or prev_row.get("reviewer")
    curr_rev = curr_row.get("reviewer_name") or curr_row.get("reviewer")
    if prev_rev != curr_rev:
        raise ValueError(
            f"Conflicting reviewer for record id '{rec_id}': "
            f"saw {prev_rev!r} at {prev_path}:{prev_line} vs "
            f"{curr_rev!r} at {curr_path}:{curr_line}"
        )

    # 6. Notes conflict
    if prev_row.get("notes") != curr_row.get("notes"):
        raise ValueError(
            f"Conflicting notes for record id '{rec_id}': "
            f"saw {prev_row.get('notes')!r} at {prev_path}:{prev_line} vs "
            f"{curr_row.get('notes')!r} at {curr_path}:{curr_line}"
        )

    # 7. Any other fields except queue_index (which varies across batches)
    all_keys = set(prev_row.keys()).union(set(curr_row.keys()))
    ignored = {"queue_index", "reviewer"}
    for k in sorted(all_keys - ignored):
        if prev_row.get(k) != curr_row.get(k):
            raise ValueError(
                f"Conflicting field '{k}' for record id '{rec_id}': "
                f"saw {prev_row.get(k)!r} at {prev_path}:{prev_line} vs "
                f"{curr_row.get(k)!r} at {curr_path}:{curr_line}"
            )


def normalize_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize dictionary keys recursively in deterministic sorted order."""
    normalized: Dict[str, Any] = {}
    for k in sorted(rec.keys()):
        val = rec[k]
        if isinstance(val, dict):
            normalized[k] = normalize_record(val)
        elif isinstance(val, list):
            normalized[k] = [
                normalize_record(x) if isinstance(x, dict) else x
                for x in val
            ]
        else:
            normalized[k] = val
    return normalized


def parse_decisions_file(file_path: Union[str, Path]) -> List[Tuple[int, Dict[str, Any]]]:
    """Parse a decisions JSONL file, checking JSON syntax and object types fail-closed.

    Ensures syntactically invalid JSON lines immediately raise ValueError containing
    'Malformed JSON', the input path, and line number. Non-object rows raise TypeError.
    """
    path_obj = Path(file_path)
    try:
        with open(path_obj, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception as exc:
        raise ValueError(f"Failed to read decisions file {path_obj}: {exc}") from exc

    parsed_rows: List[Tuple[int, Dict[str, Any]]] = []
    for line_idx, raw_line in enumerate(lines, 1):
        line = raw_line.strip()
        if not line:
            continue

        try:
            row = json.loads(line)
        except Exception as exc:
            raise ValueError(
                f"Malformed JSON in {path_obj} at line {line_idx}: {exc}"
            ) from exc

        if not isinstance(row, dict):
            raise TypeError(
                f"Decision row in {path_obj} at line {line_idx} must be a JSON object, got {type(row).__name__}."
            )

        parsed_rows.append((line_idx, row))

    if not parsed_rows:
        raise ValueError(f"Input file contains no decision rows: {path_obj}")

    return parsed_rows


def summarize_curation_history(
    decisions: Optional[Sequence[Union[str, Path]]] = None,
    output: Optional[Union[str, Path]] = None,
    *,
    decisions_paths: Optional[Sequence[Union[str, Path]]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Derive auditable cumulative curation history across multiple decision batches.

    Collapses exact duplicate rows, detects conflicting decisions/gates/hashes/timestamps,
    orders records deterministically by global ID, and writes JSON output atomically.
    """
    raw_decisions = decisions if decisions is not None else decisions_paths
    raw_output = output if output is not None else output_path

    if raw_decisions is None or len(raw_decisions) == 0:
        raise ValueError("At least one decisions file must be provided via --decisions.")
    if raw_output is None:
        raise ValueError("Output path must be specified via --output.")

    resolved_output = Path(raw_output).resolve()
    if resolved_output.exists():
        raise FileExistsError(
            f"Output destination already exists (refusing overwrite): {resolved_output}"
        )
    if resolved_output.is_dir():
        raise FileExistsError(
            f"Output destination is an existing directory: {resolved_output}"
        )

    # Flatten nested sequences if any
    flattened_decisions: List[Path] = []
    for item in raw_decisions:
        if isinstance(item, (list, tuple)):
            for sub in item:
                flattened_decisions.append(Path(sub))
        else:
            flattened_decisions.append(Path(item))

    # Validate input files and compute checksums
    validated_files: List[Tuple[Path, str]] = []
    for p in flattened_decisions:
        v_path = validate_input_file(p, "Decisions input file")
        v_sha = compute_sha256(v_path)
        validated_files.append((v_path, v_sha))

    # Phase 1: Parse and validate JSON syntax and object structure across all input files
    parsed_files: List[Tuple[Path, str, List[Tuple[int, Dict[str, Any]]]]] = []
    for file_path, file_sha in validated_files:
        rows = parse_decisions_file(file_path)
        parsed_files.append((file_path, file_sha, rows))

    # Phase 2: Schema validation, deduplication, and conflict checking
    raw_rows_total = 0
    duplicate_identical_rows = 0
    seen_records: Dict[str, Tuple[Dict[str, Any], Path, int]] = {}
    provenance_list: List[Dict[str, Any]] = []
    per_input_counts: Dict[str, int] = {}

    for file_path, file_sha, rows in parsed_files:
        file_row_count = 0
        for line_idx, row in rows:
            validated_row = validate_decision_row(row, file_path, line_idx)
            raw_rows_total += 1
            file_row_count += 1

            rec_id = validated_row["id"]

            if rec_id in seen_records:
                prev_row, prev_path, prev_line = seen_records[rec_id]
                check_record_conflicts(
                    rec_id=rec_id,
                    prev_row=prev_row,
                    prev_path=prev_path,
                    prev_line=prev_line,
                    curr_row=validated_row,
                    curr_path=file_path,
                    curr_line=line_idx,
                )
                duplicate_identical_rows += 1
            else:
                seen_records[rec_id] = (validated_row, file_path, line_idx)

        file_key = str(file_path)
        per_input_counts[file_key] = file_row_count
        provenance_list.append({
            "path": file_key,
            "sha256": file_sha,
            "row_count": file_row_count,
        })

    # Sort records deterministically by global ID
    records_sorted = [
        normalize_record(rec_tuple[0])
        for rec_tuple in sorted(seen_records.values(), key=lambda t: t[0]["id"])
    ]

    # Explicit counts for all allowed decisions (zero if absent)
    decision_counts = {
        "accept_for_training": sum(1 for r in records_sorted if r.get("decision") == "accept_for_training"),
        "hold": sum(1 for r in records_sorted if r.get("decision") == "hold"),
        "reject": sum(1 for r in records_sorted if r.get("decision") == "reject"),
    }

    output_data: Dict[str, Any] = {
        "status": "CURATION_HISTORY_ONLY",
        "accepted_imported": 0,
        "splits_assigned": 0,
        "unique_images_reviewed": len(records_sorted),
        "raw_rows": raw_rows_total,
        "duplicate_identical_rows": duplicate_identical_rows,
        "decision_counts": decision_counts,
        "provenance": provenance_list,
        "per_input": per_input_counts,
        "per_input_row_counts": per_input_counts,
        "records": records_sorted,
    }

    # Atomic write to destination parent directory
    staging_file = resolved_output.parent / f"{resolved_output.name}.staging.{os.getpid()}"
    if staging_file.exists():
        raise FileExistsError(
            f"Staging file already exists (refusing overwrite): {staging_file}"
        )

    try:
        resolved_output.parent.mkdir(parents=True, exist_ok=True)
        with open(staging_file, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
            f.write("\n")

        if resolved_output.exists():
            raise FileExistsError(
                f"Output destination appeared during write (refusing overwrite): {resolved_output}"
            )

        os.replace(staging_file, resolved_output)
    except Exception:
        if staging_file.exists():
            try:
                staging_file.unlink()
            except OSError:
                pass
        raise

    return output_data


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for summarizing curation history."""
    parser = argparse.ArgumentParser(
        description="Derive cumulative curation history from multiple reviewer decision JSONL files."
    )
    parser.add_argument(
        "--decisions",
        required=True,
        nargs="+",
        action="extend",
        type=Path,
        help="One or more paths to reviewer decision JSONL files.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output JSON file path (must not exist).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Main CLI entrypoint."""
    args = parse_args(argv)
    try:
        summary = summarize_curation_history(
            decisions=args.decisions,
            output=args.output,
        )
        sys.stdout.write(
            f"Successfully summarized curation history: {summary['unique_images_reviewed']} unique images "
            f"reviewed ({summary['raw_rows']} raw rows, {summary['duplicate_identical_rows']} duplicates) "
            f"written to {args.output}\n"
        )
        return 0
    except Exception as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())

