#!/usr/bin/env python3
"""select_curation_batch.py - Deterministic curation batch selector.

Selects candidate records from an unreviewed queue for manual curation packets.
Fail-closed validation, deterministic multi-key ranking, prior review exclusion,
atomic output generation, and source immutability.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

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


def validate_input_file(path: Path, description: str) -> Path:
    """Validate that path exists, is a regular file, and is not a symlink or directory."""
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
    return resolved


CANONICAL_SOURCE_CONFIG: Dict[str, Dict[str, Any]] = {
    "gdut": {
        "aliases": {"gdut"},
        "id_prefixes": ("gdut_", "gdut-", "gdut"),
        "expected_host": "github.com",
        "expected_path": "/wujixiu/helmet-detection",
    },
    "construction_ppe": {
        "aliases": {"construction_ppe", "construction-ppe"},
        "id_prefixes": (
            "construction_ppe_",
            "construction-ppe_",
            "construction_ppe-",
            "construction-ppe-",
            "construction_ppe",
            "construction-ppe",
        ),
        "expected_host": "docs.ultralytics.com",
        "expected_path": "/datasets/detect/construction-ppe",
    },
}


def normalize_url_host_path(url: Any) -> Optional[Tuple[str, str]]:
    """Extract and normalize host and path from a URL string."""
    if not isinstance(url, str) or not url.strip():
        return None
    raw = url.strip()
    if "://" not in raw:
        raw = "https://" + raw
    try:
        parsed = urllib.parse.urlsplit(raw)
        netloc = parsed.netloc.strip().lower()
        if not netloc:
            return None
        host = netloc.split(":")[0]
        raw_path = parsed.path.strip()
        path = "/" + raw_path.strip("/") if raw_path.strip("/") else "/"
        return host, path
    except Exception:
        return None


def get_canonical_source_key(source_filter: str) -> Optional[str]:
    """Map source filter string to canonical dataset key if recognized."""
    if not isinstance(source_filter, str):
        return None
    norm = source_filter.strip().lower()
    for key, cfg in CANONICAL_SOURCE_CONFIG.items():
        if norm in cfg["aliases"]:
            return key
    return None


def get_small_head_boxes_count(rec: Dict[str, Any]) -> int:
    """Extract small_head_boxes_count from record or nested counts. Fail-closed if absent."""
    if "small_head_boxes_count" in rec:
        val = rec["small_head_boxes_count"]
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"Record '{rec.get('id')}' invalid 'small_head_boxes_count': {val!r}.")
        return val
    counts = rec.get("counts")
    if isinstance(counts, dict) and "small_head_boxes_count" in counts:
        val = counts["small_head_boxes_count"]
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"Record '{rec.get('id')}' invalid counts.small_head_boxes_count: {val!r}.")
        return val
    raise ValueError(
        f"Record '{rec.get('id')}' missing required count field 'small_head_boxes_count' "
        f"(or counts.small_head_boxes_count); missing count is unknown."
    )


def get_total_mapped_boxes(rec: Dict[str, Any]) -> int:
    """Extract total_mapped_boxes from record, nested counts, or mapped_boxes length."""
    if "total_mapped_boxes" in rec:
        val = rec["total_mapped_boxes"]
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"Record '{rec.get('id')}' invalid 'total_mapped_boxes': {val!r}.")
        return val
    counts = rec.get("counts")
    if isinstance(counts, dict) and "total_mapped_boxes" in counts:
        val = counts["total_mapped_boxes"]
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"Record '{rec.get('id')}' invalid counts.total_mapped_boxes: {val!r}.")
        return val
    if "mapped_boxes" in rec and isinstance(rec["mapped_boxes"], list):
        return len(rec["mapped_boxes"])
    return 0


def record_matches_source(rec: Dict[str, Any], source_filter: str) -> bool:
    """Check if record matches the specified source filter.

    Supports:
    1. Explicit source/source_dataset/dataset fields (preserving existing behavior).
    2. Canonical source aliases ('gdut', 'construction_ppe', 'construction-ppe')
       matched by exact normalized URL host/path AND matching ID prefix.
    Unknown source filters return False.
    """
    if not isinstance(source_filter, str) or not source_filter.strip():
        return False

    clean_filter = source_filter.strip()
    canonical_key = get_canonical_source_key(clean_filter)

    # 1. Preserve existing explicit source/source_dataset compatibility
    raw_source = rec.get("source")
    if isinstance(raw_source, str):
        cleaned_src = raw_source.strip()
        if cleaned_src == clean_filter or cleaned_src.lower() == clean_filter.lower():
            return True
        if canonical_key and cleaned_src.lower() in CANONICAL_SOURCE_CONFIG[canonical_key]["aliases"]:
            return True
    elif isinstance(raw_source, dict):
        name = raw_source.get("name")
        ds = raw_source.get("dataset")
        for val in (name, ds):
            if isinstance(val, str):
                cleaned_val = val.strip()
                if cleaned_val == clean_filter or cleaned_val.lower() == clean_filter.lower():
                    return True
                if canonical_key and cleaned_val.lower() in CANONICAL_SOURCE_CONFIG[canonical_key]["aliases"]:
                    return True

    dataset_field = rec.get("source_dataset") or rec.get("dataset")
    if isinstance(dataset_field, str):
        cleaned_ds = dataset_field.strip()
        if cleaned_ds == clean_filter or cleaned_ds.lower() == clean_filter.lower():
            return True
        if canonical_key and cleaned_ds.lower() in CANONICAL_SOURCE_CONFIG[canonical_key]["aliases"]:
            return True

    # 2. Canonical URL host/path AND matching ID prefix
    if not canonical_key:
        return False

    cfg = CANONICAL_SOURCE_CONFIG[canonical_key]

    # Verify ID prefix
    rec_id = rec.get("id")
    if not isinstance(rec_id, str) or not rec_id.strip():
        return False
    clean_id = rec_id.strip().lower()
    if not any(clean_id.startswith(pfx) for pfx in cfg["id_prefixes"]):
        return False

    # Verify exact normalized URL host and path
    source_page = rec.get("source_page")
    if not isinstance(source_page, str) or not source_page.strip():
        return False

    normalized = normalize_url_host_path(source_page)
    if normalized is None:
        return False
    host, path = normalized

    if host != cfg["expected_host"] or path != cfg["expected_path"]:
        return False

    return True


def validate_queue_data(queue_data: Any) -> List[Dict[str, Any]]:
    """Validate queue array structure, required fields, and hash formats fail-closed."""
    if not isinstance(queue_data, list):
        raise TypeError(
            f"Queue root must be a JSON array (list), got {type(queue_data).__name__}."
        )

    seen_ids: Set[str] = set()
    validated_records: List[Dict[str, Any]] = []

    for idx, rec in enumerate(queue_data):
        if not isinstance(rec, dict):
            raise TypeError(
                f"Queue record at index {idx} must be a JSON object, got {type(rec).__name__}."
            )

        for req_field in (
            "id",
            "file_sha256",
            "label_sha256",
            "mapped_boxes_sha256",
            "status",
            "accepted",
            "project_split",
        ):
            if req_field not in rec:
                raise ValueError(
                    f"Queue record at index {idx} missing required field '{req_field}'."
                )

        qid = rec["id"]
        if not is_safe_id(qid):
            raise ValueError(
                f"Queue record at index {idx} has invalid or unsafe 'id': {qid!r}."
            )
        if qid in seen_ids:
            raise ValueError(
                f"Duplicate record ID '{qid}' found in queue at index {idx}."
            )
        seen_ids.add(qid)

        file_sha = rec["file_sha256"]
        if not is_hex_sha256(file_sha):
            raise ValueError(
                f"Queue record '{qid}' 'file_sha256' must be 64-character hex string, got {file_sha!r}."
            )

        label_sha = rec["label_sha256"]
        if not is_hex_sha256(label_sha):
            raise ValueError(
                f"Queue record '{qid}' 'label_sha256' must be 64-character hex string, got {label_sha!r}."
            )

        mb_sha = rec["mapped_boxes_sha256"]
        if not is_hex_sha256(mb_sha):
            raise ValueError(
                f"Queue record '{qid}' 'mapped_boxes_sha256' must be 64-character hex string, got {mb_sha!r}."
            )

        status_val = rec["status"]
        if not isinstance(status_val, str) or not status_val.strip():
            raise ValueError(
                f"Queue record '{qid}' 'status' must be a non-empty string, got {status_val!r}."
            )

        accepted_val = rec["accepted"]
        if not isinstance(accepted_val, bool):
            raise TypeError(
                f"Queue record '{qid}' 'accepted' must be a boolean, got {type(accepted_val).__name__}."
            )

        split_val = rec["project_split"]
        if split_val is not None and not isinstance(split_val, str):
            raise TypeError(
                f"Queue record '{qid}' 'project_split' must be null or string, got {type(split_val).__name__}."
            )

        if "mapped_boxes" in rec and not isinstance(rec["mapped_boxes"], list):
            raise TypeError(
                f"Queue record '{qid}' 'mapped_boxes' must be a list, got {type(rec['mapped_boxes']).__name__}."
            )

        # Validate count fields if explicitly provided
        get_small_head_boxes_count(rec)
        get_total_mapped_boxes(rec)

        validated_records.append(rec)

    return validated_records


def load_and_validate_prior_decisions(
    prior_paths: Sequence[Path],
) -> Tuple[Set[str], List[Dict[str, Any]]]:
    """Load prior decisions JSONL files, checking for conflicts fail-closed."""
    prior_ids: Set[str] = set()
    prior_rows_by_id: Dict[str, Dict[str, Any]] = {}
    provenance_list: List[Dict[str, Any]] = []

    for path in prior_paths:
        resolved_path = validate_input_file(path, "Prior decisions file")
        file_sha = compute_sha256(resolved_path)
        provenance_list.append({
            "path": str(resolved_path),
            "sha256": file_sha,
        })

        try:
            with open(resolved_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
        except Exception as exc:
            raise ValueError(f"Failed to read prior decisions file {resolved_path}: {exc}") from exc

        for line_num, raw_line in enumerate(lines, 1):
            line = raw_line.strip()
            if not line:
                continue

            try:
                row = json.loads(line)
            except Exception as exc:
                raise ValueError(
                    f"Prior decisions file {resolved_path} line {line_num} malformed JSON: {exc}"
                ) from exc

            if not isinstance(row, dict):
                raise TypeError(
                    f"Prior decisions file {resolved_path} line {line_num} must be a JSON object, got {type(row).__name__}."
                )

            if "id" not in row or "decision" not in row:
                raise ValueError(
                    f"Prior decisions file {resolved_path} line {line_num} missing required 'id' or 'decision'."
                )

            rec_id = row["id"]
            if not is_safe_id(rec_id):
                raise ValueError(
                    f"Prior decisions file {resolved_path} line {line_num} has invalid/unsafe 'id': {rec_id!r}."
                )

            decision = row["decision"]
            if not isinstance(decision, str) or decision not in ALLOWED_DECISIONS:
                raise ValueError(
                    f"Prior decisions file {resolved_path} line {line_num} invalid decision {decision!r} "
                    f"for record '{rec_id}'. Allowed: {sorted(ALLOWED_DECISIONS)}."
                )

            for hash_fld in ("file_sha256", "label_sha256", "mapped_boxes_sha256"):
                if hash_fld in row and row[hash_fld] is not None:
                    h_val = row[hash_fld]
                    if not is_hex_sha256(h_val):
                        raise ValueError(
                            f"Prior decisions file {resolved_path} line {line_num} record '{rec_id}' "
                            f"'{hash_fld}' must be 64 hex characters, got {h_val!r}."
                        )

            # Detect conflicting duplicate prior decisions
            if rec_id in prior_rows_by_id:
                prev_row = prior_rows_by_id[rec_id]
                prev_decision = prev_row["decision"]
                if prev_decision != decision:
                    raise ValueError(
                        f"Conflicting duplicate prior decisions for record '{rec_id}': "
                        f"previously saw decision {prev_decision!r}, now saw conflicting decision {decision!r}."
                    )
                for hash_fld in ("file_sha256", "label_sha256", "mapped_boxes_sha256"):
                    if hash_fld in prev_row and hash_fld in row and prev_row[hash_fld] != row[hash_fld]:
                        raise ValueError(
                            f"Conflicting duplicate prior decision metadata for record '{rec_id}': "
                            f"{hash_fld} mismatch ({prev_row[hash_fld]!r} vs {row[hash_fld]!r})."
                        )
            else:
                prior_rows_by_id[rec_id] = row
                prior_ids.add(rec_id)

    return prior_ids, provenance_list


def select_curation_batch(
    queue_path: Union[str, Path],
    arg2: Any = None,
    arg3: Any = None,
    *,
    prior_decisions: Optional[Union[Sequence[Union[str, Path]], Union[str, Path]]] = None,
    prior_decision_paths: Optional[Union[Sequence[Union[str, Path]], Union[str, Path]]] = None,
    output_path: Optional[Union[str, Path]] = None,
    limit: int = 50,
    source_filter: Optional[str] = None,
    source: Optional[str] = None,
    min_small_head_boxes: Optional[int] = None,
) -> Dict[str, Any]:
    """Select the next manual curation batch deterministically and fail-closed.

    Selects only candidates with status NOT_READY_FOR_TRAINING, project_split null,
    accepted false, and no id present in any prior decisions.
    Ranks candidates by:
      1. construction_status == 'pending' first
      2. descending small_head_boxes_count
      3. descending total_mapped_boxes
      4. id ascending
    """
    # Resolve flexible parameter signatures
    effective_priors_raw = prior_decisions if prior_decisions is not None else prior_decision_paths
    effective_output_raw = output_path
    effective_source_filter = source_filter if source_filter is not None else source

    if effective_priors_raw is None and arg2 is not None:
        if isinstance(arg2, (list, tuple)):
            effective_priors_raw = arg2
            if effective_output_raw is None and arg3 is not None:
                effective_output_raw = arg3
        elif str(arg2).endswith(".jsonl"):
            effective_priors_raw = [arg2]
            if effective_output_raw is None and arg3 is not None:
                effective_output_raw = arg3
        else:
            if effective_output_raw is None:
                effective_output_raw = arg2
            if arg3 is not None and effective_priors_raw is None:
                effective_priors_raw = arg3 if isinstance(arg3, (list, tuple)) else [arg3]

    if effective_output_raw is None:
        raise ValueError("output_path must be specified.")

    resolved_output = Path(effective_output_raw).resolve()
    if resolved_output.exists():
        raise FileExistsError(
            f"Output destination already exists (refusing overwrite): {resolved_output}"
        )
    if resolved_output.is_dir():
        raise FileExistsError(
            f"Output destination is an existing directory: {resolved_output}"
        )

    # Validate limit
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError(f"Limit must be an integer, got {limit!r}.")
    if limit < 1 or limit > 100:
        raise ValueError(f"Unsafe limit: {limit}. Limit must be in range [1, 100].")

    # Validate min_small_head_boxes
    if min_small_head_boxes is not None:
        if isinstance(min_small_head_boxes, bool) or not isinstance(min_small_head_boxes, int) or min_small_head_boxes < 0:
            raise ValueError(
                f"min_small_head_boxes must be a non-negative integer, got {min_small_head_boxes!r}."
            )

    # Validate and load queue
    resolved_queue = validate_input_file(Path(queue_path), "Queue file")
    queue_sha256 = compute_sha256(resolved_queue)

    try:
        with open(resolved_queue, "r", encoding="utf-8") as f:
            queue_raw = json.load(f)
    except Exception as exc:
        raise ValueError(f"Failed to parse queue JSON from {resolved_queue}: {exc}") from exc

    queue_records = validate_queue_data(queue_raw)

    # Validate and load prior decisions
    normalized_prior_paths: List[Path] = []
    if effective_priors_raw is not None:
        if isinstance(effective_priors_raw, (str, Path)):
            normalized_prior_paths.append(Path(effective_priors_raw))
        else:
            for item in effective_priors_raw:
                if isinstance(item, (list, tuple)):
                    for sub in item:
                        normalized_prior_paths.append(Path(sub))
                else:
                    normalized_prior_paths.append(Path(item))

    prior_ids, prior_provenance = load_and_validate_prior_decisions(normalized_prior_paths)

    # Candidate filtering
    candidates: List[Dict[str, Any]] = []
    for rec in queue_records:
        if rec["status"] != "NOT_READY_FOR_TRAINING":
            continue
        if rec["project_split"] is not None:
            continue
        if rec["accepted"] is not False:
            continue
        if rec["id"] in prior_ids:
            continue

        if effective_source_filter is not None and not record_matches_source(rec, effective_source_filter):
            continue

        sh_count = get_small_head_boxes_count(rec)
        if min_small_head_boxes is not None and sh_count < min_small_head_boxes:
            continue

        candidates.append(rec)

    # Deterministic ranking
    # 1. construction_status == 'pending' first (0 for pending, 1 otherwise)
    # 2. descending small_head_boxes_count (-sh_count)
    # 3. descending total_mapped_boxes (-mb_count)
    # 4. id ascending (rec["id"])
    def candidate_sort_key(r: Dict[str, Any]) -> Tuple[int, int, int, str]:
        c_status = str(r.get("construction_status", "")).strip().lower()
        is_pending = 0 if c_status == "pending" else 1
        sh = get_small_head_boxes_count(r)
        mb = get_total_mapped_boxes(r)
        return (is_pending, -sh, -mb, r["id"])

    ranked_candidates = sorted(candidates, key=candidate_sort_key)
    selected_raw = ranked_candidates[:limit]

    # Preserve full record evidence and assign 1-based selection_rank
    selected_records: List[Dict[str, Any]] = []
    for rank_idx, cand in enumerate(selected_raw, 1):
        rec_copy = copy.deepcopy(cand)
        rec_copy["selection_rank"] = rank_idx
        if "small_head_boxes_count" not in rec_copy:
            rec_copy["small_head_boxes_count"] = get_small_head_boxes_count(cand)
        if "total_mapped_boxes" not in rec_copy:
            rec_copy["total_mapped_boxes"] = get_total_mapped_boxes(cand)
        selected_records.append(rec_copy)

    # Build output artifact
    source_hashes_dict: Dict[str, Any] = {
        "queue_path": str(resolved_queue),
        "queue_sha256": queue_sha256,
        "prior_decisions": prior_provenance,
    }
    if prior_provenance:
        source_hashes_dict["decisions_path"] = prior_provenance[0]["path"]
        source_hashes_dict["decisions_sha256"] = prior_provenance[0]["sha256"]

    criteria_dict: Dict[str, Any] = {
        "limit": limit,
        "source_filter": effective_source_filter,
        "min_small_head_boxes": min_small_head_boxes,
        "status_filter": "NOT_READY_FOR_TRAINING",
        "project_split_filter": None,
        "accepted_filter": False,
        "ranking_order": [
            "construction_status pending first",
            "descending small_head_boxes_count",
            "descending total_mapped_boxes",
            "id ascending",
        ],
    }

    output_data: Dict[str, Any] = {
        "status": "BATCH_SELECTION_PENDING",
        "accepted": 0,
        "splits_assigned": 0,
        "candidate_count": len(ranked_candidates),
        "selected_count": len(selected_records),
        "criteria": criteria_dict,
        "source_hashes": source_hashes_dict,
        "records": selected_records,
        "selected_records": selected_records,
    }

    # Atomic write to destination parent directory
    staging_file = resolved_output.parent / f"{resolved_output.name}.staging.{os.getpid()}"
    if staging_file.exists():
        raise FileExistsError(
            f"Staging file already exists (refusing overwrite): {staging_file}"
        )

    try:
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
    """Parse CLI arguments for curation batch selection."""
    parser = argparse.ArgumentParser(
        description="Deterministic fail-closed selector for manual curation batches."
    )
    parser.add_argument(
        "--queue",
        required=True,
        type=Path,
        help="Path to review queue JSON file.",
    )
    parser.add_argument(
        "--prior-decisions",
        action="extend",
        nargs="+",
        type=Path,
        default=[],
        help="Path(s) to reviewer decisions JSONL files (repeatable).",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output JSON file path (must not exist).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Maximum candidates to select (1..100, default: 50).",
    )
    parser.add_argument(
        "--source",
        "--source-filter",
        dest="source_filter",
        type=str,
        default=None,
        help="Optional source dataset filter.",
    )
    parser.add_argument(
        "--min-small-head-boxes",
        type=int,
        default=None,
        help="Optional minimum small head boxes count filter.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Main CLI entrypoint."""
    args = parse_args(argv)
    try:
        summary = select_curation_batch(
            queue_path=args.queue,
            prior_decisions=args.prior_decisions,
            output_path=args.output,
            limit=args.limit,
            source_filter=args.source_filter,
            min_small_head_boxes=args.min_small_head_boxes,
        )
        sys.stdout.write(
            f"Successfully selected {summary['selected_count']} candidates "
            f"(out of {summary['candidate_count']} eligible) to {args.output} "
            f"(status: {summary['status']})\n"
        )
        return 0
    except Exception as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
