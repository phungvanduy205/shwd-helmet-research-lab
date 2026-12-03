#!/usr/bin/env python3
"""Safe report-only planner for combining reviewed construction PPE candidates with the frozen SHWD dataset.

Implements a strictly immutable, non-training reporting planner. Never mutates
source files, never copies images, never assigns splits, and never claims model accuracy.
Produces deterministic JSON containing dataset balance analysis, eligibility filtering,
strata statistics, and arithmetic scenario projections.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

PLAN_STATUS = "BALANCED_SUPPLEMENT_PLAN_ONLY"
REVIEWED_STATUSES = frozenset({"reviewed", "accepted", "reviewed_accepted", "approved"})
REVIEW_PASS_STATUSES = frozenset({"pass", "approved", "accepted", "reviewed", "confirmed", "reviewed_accepted"})
CONSTRUCTION_REVIEW_STATUSES = frozenset({"pass", "confirmed", "reviewed", "accepted", "approved", "reviewed_accepted"})
REJECTED_REVIEW_STATUSES = frozenset({"rejected", "reject", "fail", "failed", "pending", "unreviewed", "draft"})
DEFAULT_TARGET_HAT_RATIO = 0.25

# Small object threshold matching COCO evaluation standard (32x32 pixels = 1024 px area)
SMALL_HEAD_PIXEL_AREA = 1024
# Normalized area threshold corresponding to 32x32 pixels on a 640x640 image
SMALL_HEAD_NORMALIZED_AREA = 1024 / (640 * 640)  # 0.0025

AMBIGUOUS_HEADWEAR_TYPES = frozenset({
    "ordinary_hat",
    "cap",
    "baseball_cap",
    "beanie",
    "sun_hat",
    "knit_hat",
    "motorcycle_helmet",
    "bike_helmet",
    "bicycle_helmet",
    "hood",
    "turban",
    "headscarf",
    "hijab",
    "cloth",
    "non_head_covering",
    "box",
    "book",
})


def _validate_count(val: Any, field_name: str) -> int:
    """Validate and return strict nonnegative integer count (reject bool, noninteger float, NaN/inf, negative)."""
    if isinstance(val, bool):
        raise ValueError(f"Invalid count for {field_name}: boolean {val!r} is not an integer")
    if isinstance(val, int):
        if val < 0:
            raise ValueError(f"Invalid count for {field_name}: negative value {val} is not allowed")
        return val
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            raise ValueError(f"Invalid count for {field_name}: non-finite float {val!r} is not allowed")
        if not val.is_integer():
            raise ValueError(f"Invalid count for {field_name}: noninteger float {val!r} is not allowed")
        if val < 0:
            raise ValueError(f"Invalid count for {field_name}: negative value {val} is not allowed")
        return int(val)
    raise ValueError(f"Invalid count for {field_name}: {val!r} is not a valid integer count")


def extract_box_counts(record: Dict[str, Any]) -> Tuple[int, int]:
    """Safely extract (hat_count, person_count) with strict nonnegative integer validation.

    Both class values must be explicitly present in direct hat_count/person_count or
    mapped_class_counts/class_counts/objects. If no structured complete counts exist, an explicit
    mapped_boxes list may be counted only by exact internal class_id 0/1 (rejecting bool/unknown,
    contradictory names). Never infers head status from raw annotations, person, or helmet names.
    Missing or partial count information raises ValueError, not zero.
    """
    if not isinstance(record, dict):
        raise ValueError(f"Record must be a dict, got {type(record).__name__}")

    # 1. Direct explicit counts
    has_hat = "hat_count" in record
    has_person = "person_count" in record
    if has_hat or has_person:
        if not (has_hat and has_person):
            raise ValueError(
                f"Partial count information in record: both 'hat_count' and 'person_count' must be present, "
                f"got hat_count={'present' if has_hat else 'missing'}, person_count={'present' if has_person else 'missing'}"
            )
        hat = _validate_count(record["hat_count"], "hat_count")
        person = _validate_count(record["person_count"], "person_count")
        return hat, person

    # 2. Structured objects: mapped_class_counts, class_counts, objects
    for obj_key in ("mapped_class_counts", "class_counts", "objects"):
        if obj_key in record:
            obj = record[obj_key]
            if not isinstance(obj, dict):
                raise ValueError(f"Field '{obj_key}' must be a dict, got {type(obj).__name__}")

            hat_val = None
            for hk in ("0", 0, "hat"):
                if hk in obj:
                    hat_val = obj[hk]
                    break

            person_val = None
            for pk in ("1", 1, "person", "head"):
                if pk in obj:
                    person_val = obj[pk]
                    break

            if hat_val is None or person_val is None:
                raise ValueError(
                    f"Partial count information in '{obj_key}': both hat and person counts must be explicitly present"
                )

            hat = _validate_count(hat_val, f"{obj_key}.hat")
            person = _validate_count(person_val, f"{obj_key}.person")
            return hat, person

    # 3. Explicit mapped_boxes list
    if "mapped_boxes" in record:
        boxes = record["mapped_boxes"]
        if not isinstance(boxes, list):
            raise ValueError(f"Field 'mapped_boxes' must be a list, got {type(boxes).__name__}")

        hat = 0
        person = 0
        CONTRADICTORY_HAT_NAMES = frozenset({"person", "head", "no-helmet", "no_helmet", "nohelmet"})
        CONTRADICTORY_PERSON_NAMES = frozenset({"hat", "helmet", "hardhat", "hard_hat"})

        for idx, box in enumerate(boxes):
            if not isinstance(box, dict):
                raise ValueError(f"Box at index {idx} in mapped_boxes is not a dict")
            if "class_id" not in box:
                raise ValueError(f"Box at index {idx} in mapped_boxes missing required 'class_id'")
            cid = box["class_id"]
            if isinstance(cid, bool) or cid not in (0, 1):
                raise ValueError(
                    f"Box at index {idx} has invalid class_id {cid!r}; must be exact internal integer 0 or 1"
                )
            name = str(box.get("name", "")).strip().lower()
            if cid == 0:
                if name in CONTRADICTORY_HAT_NAMES:
                    raise ValueError(
                        f"Box at index {idx} has contradictory class_id 0 and name {name!r}"
                    )
                hat += 1
            elif cid == 1:
                if name in CONTRADICTORY_PERSON_NAMES:
                    raise ValueError(
                        f"Box at index {idx} has contradictory class_id 1 and name {name!r}"
                    )
                person += 1
        return hat, person

    # 4. No structured complete counts exist
    raise ValueError(
        "Missing box count information in record: expected complete hat_count/person_count, "
        "mapped_class_counts, class_counts, objects, or mapped_boxes."
    )


def extract_record_image_count(record: Dict[str, Any]) -> int:
    """Safely extract image count from record (1 for single image records, N for aggregated split records)."""
    for key in ("images", "image_count", "num_images", "total_images"):
        val = record.get(key)
        if isinstance(val, int) and val > 0:
            return val
    return 1


def extract_existing_manifest(manifest_path: Path) -> Dict[str, Any]:
    """Read existing manifest as array or {records: [...]}; safely extract splits and counts without inventing values."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Existing manifest file not found: {manifest_path}")

    try:
        content = manifest_path.read_text(encoding="utf-8-sig")
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Manifest file is not valid JSON: {manifest_path} ({exc})") from exc

    if isinstance(data, list):
        records = data
    elif isinstance(data, dict) and "records" in data and isinstance(data["records"], list):
        records = data["records"]
    else:
        raise ValueError(
            f"Manifest at {manifest_path} must be a JSON array or an object containing a 'records' list."
        )

    if not records:
        raise ValueError(f"Manifest at {manifest_path} contains no records.")

    splits_data: Dict[str, Dict[str, Any]] = {}
    provenance_present_counts = {
        "split": 0,
        "image": 0,
        "group": 0,
        "source_group": 0,
        "accepted": 0,
        "imported": 0,
        "status": 0,
        "provenance": 0,
    }

    total_images = 0
    total_hat = 0
    total_person = 0

    for i, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Record at index {i} in manifest is not a JSON object.")

        # split
        split_raw = record.get("split") or record.get("project_split")
        if split_raw is not None and str(split_raw).strip() != "":
            split_name = str(split_raw).strip()
            provenance_present_counts["split"] += 1
        else:
            split_name = "unassigned"

        hat_cnt, person_cnt = extract_box_counts(record)
        img_cnt = extract_record_image_count(record)

        total_images += img_cnt
        total_hat += hat_cnt
        total_person += person_cnt

        if split_name not in splits_data:
            splits_data[split_name] = {
                "records": 0,
                "images": 0,
                "hat_count": 0,
                "person_count": 0,
                "total_boxes": 0,
            }

        s_entry = splits_data[split_name]
        s_entry["records"] += 1
        s_entry["images"] += img_cnt
        s_entry["hat_count"] += hat_cnt
        s_entry["person_count"] += person_cnt
        s_entry["total_boxes"] += (hat_cnt + person_cnt)

        # Provenance field presence tracking without inventing missing values
        if record.get("image") or record.get("image_path") or record.get("image_name") or record.get("file_name") or record.get("id"):
            provenance_present_counts["image"] += 1
        if record.get("group") is not None:
            provenance_present_counts["group"] += 1
        if record.get("source_group") or record.get("source"):
            provenance_present_counts["source_group"] += 1
        if record.get("accepted") is not None:
            provenance_present_counts["accepted"] += 1
        if record.get("imported") is not None:
            provenance_present_counts["imported"] += 1
        if record.get("status") is not None:
            provenance_present_counts["status"] += 1
        if record.get("provenance") or record.get("source_url") or record.get("dataset"):
            provenance_present_counts["provenance"] += 1

    split_counts_summary: Dict[str, Dict[str, Any]] = {}
    for s_name in sorted(splits_data.keys()):
        s_info = splits_data[s_name]
        s_tot = s_info["total_boxes"]
        s_hat = s_info["hat_count"]
        s_info["hat_ratio"] = round(s_hat / s_tot, 6) if s_tot > 0 else None
        split_counts_summary[s_name] = s_info

    global_total_boxes = total_hat + total_person
    global_hat_ratio = round(total_hat / global_total_boxes, 6) if global_total_boxes > 0 else None

    return {
        "total_records": len(records),
        "total_images": total_images,
        "global_counts": {
            "hat_count": total_hat,
            "person_count": total_person,
            "total_boxes": global_total_boxes,
            "hat_ratio": global_hat_ratio,
        },
        "split_counts": split_counts_summary,
        "provenance_summary": {
            "records_evaluated": len(records),
            "fields_present_count": provenance_present_counts,
        },
    }


def check_candidate_eligibility(candidate: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Check candidate eligibility against strict gates.

    A candidate is eligible only if:
      - accepted is explicit True (boolean)
      - imported is explicit False or absent (reject all other values)
      - project_split is null or absent
      - status is an explicit reviewed/accepted state
      - actual nonempty image/image_path string (id does not count)
      - actual nonempty label/label_path string (mapped_boxes does not count)
      - source_page or source_url is a valid http(s) URL (source_split does not count)
      - actual non-pending license string plus evidence
      - explicit annotation, semantic, scene, and construction review PASS
      - no pending review flags
      - scene_group and source_group are not pending or unknown if present
    """
    reasons: List[str] = []

    # 1. accepted is explicit True
    if candidate.get("accepted") is not True:
        reasons.append("accepted_is_not_true")

    # 2. imported explicit false or absent (reject other values)
    imp = candidate.get("imported")
    if imp is True:
        reasons.append("already_imported")
    elif imp is not None and imp is not False:
        reasons.append("imported_is_not_false_or_absent")

    # 3. project_split is null or absent
    if candidate.get("project_split") is not None:
        reasons.append(f"project_split_already_assigned ({candidate.get('project_split')!r})")

    # 4. status is an explicit reviewed/accepted state
    st = candidate.get("status")
    if not isinstance(st, str) or st.strip().lower() not in REVIEWED_STATUSES:
        reasons.append(f"status_not_reviewed_or_accepted ({st!r})")

    # 5. image: actual nonempty image/image_path string (id does NOT count)
    img = candidate.get("image_path") if candidate.get("image_path") is not None else candidate.get("image")
    if not isinstance(img, str) or not img.strip():
        reasons.append("missing_image_field")

    # 6. label: actual nonempty label/label_path string (mapped_boxes does NOT count)
    lbl = candidate.get("label_path") if candidate.get("label_path") is not None else candidate.get("label")
    if not isinstance(lbl, str) or not lbl.strip():
        reasons.append("missing_label_field")

    # 7. source: source_page or source_url valid http(s) URL (source_split does NOT count)
    src = candidate.get("source_url") or candidate.get("source_page")
    if (
        not isinstance(src, str)
        or not (src.startswith("http://") or src.startswith("https://"))
        or len(src.split("://", 1)[-1].strip()) == 0
    ):
        reasons.append("missing_source_field")

    # 8. license: actual non-pending license string plus evidence
    lic = candidate.get("license") or candidate.get("license_name")
    if not isinstance(lic, str) or not lic.strip():
        reasons.append("missing_license_string")
    elif "pending" in lic.lower() or "unknown" in lic.lower():
        reasons.append("license_string_is_pending_or_unknown")

    lic_ev = candidate.get("license_evidence")
    if not isinstance(lic_ev, str) or not lic_ev.strip():
        reasons.append("missing_license_evidence")
    elif "pending" in lic_ev.lower() or "unknown" in lic_ev.lower():
        reasons.append("license_evidence_marked_pending")

    if candidate.get("rights_review_pending") is True:
        reasons.append("rights_review_pending")
    if candidate.get("license_review_pending") is True:
        reasons.append("license_review_pending")
    if str(candidate.get("license_status", "")).strip().lower() == "pending":
        reasons.append("license_status_is_pending")

    # 9. explicit annotation/semantic/scene/construction review PASS
    # Missing reviews are not passes. False or rejected reviews cannot pass.
    review_gates = [
        ("annotation", ("annotation_review_status", "annotation_review")),
        ("semantic", ("semantic_review_status", "semantic_review")),
        ("scene", ("scene_review_status", "scene_review")),
        (
            "construction",
            (
                "construction_review_status",
                "construction_review",
                "construction_context_review_status",
                "construction_context_review",
                "construction_status",
            ),
        ),
    ]

    for gate_name, keys in review_gates:
        val = None
        for k in keys:
            if k in candidate and candidate[k] is not None:
                val = candidate[k]
                break
        if val is None:
            reasons.append(f"{gate_name}_review_missing")
        elif val is False:
            reasons.append(f"{gate_name}_review_rejected")
        elif val is True:
            pass  # Explicit boolean True pass
        elif isinstance(val, str):
            clean = val.strip().lower()
            if clean in REVIEW_PASS_STATUSES:
                pass  # Explicit reviewed pass status
            elif clean in REJECTED_REVIEW_STATUSES or "pending" in clean or "reject" in clean or "fail" in clean:
                reasons.append(f"{gate_name}_review_rejected_or_pending")
            else:
                reasons.append(f"{gate_name}_review_not_passed")
        else:
            reasons.append(f"{gate_name}_review_not_passed")

    # 10. Check pending flags
    if candidate.get("pending_visual_review") is True or candidate.get("visual_review_pending") is True:
        reasons.append("visual_review_pending")
    if candidate.get("pending_scene_review") is True or candidate.get("scene_review_pending") is True:
        reasons.append("scene_review_pending")
    if candidate.get("pending_semantic_review") is True or candidate.get("semantic_review_pending") is True:
        reasons.append("semantic_review_pending")
    if candidate.get("pending_annotation_review") is True or candidate.get("annotation_review_pending") is True:
        reasons.append("annotation_review_pending")
    if candidate.get("pending_construction_review") is True or candidate.get("construction_review_pending") is True:
        reasons.append("construction_review_pending")

    for rev_key in ("visual_review_status", "scene_review_status", "semantic_review_status", "annotation_review_status", "construction_review_status"):
        if str(candidate.get(rev_key, "")).strip().lower() == "pending" and f"{rev_key}_is_pending" not in reasons:
            reasons.append(f"{rev_key}_is_pending")

    for k, v in candidate.items():
        if k.endswith("_pending") and v is True and f"{k}_is_true" not in reasons and k not in (
            "rights_review_pending",
            "license_review_pending",
            "pending_visual_review",
            "visual_review_pending",
            "pending_scene_review",
            "scene_review_pending",
            "pending_semantic_review",
            "semantic_review_pending",
            "pending_annotation_review",
            "annotation_review_pending",
            "pending_construction_review",
            "construction_review_pending",
        ):
            reasons.append(f"{k}_is_true")

    # 11. Reject scene_group / source_group if pending or unknown
    if "scene_group" in candidate:
        sg = candidate["scene_group"]
        if sg is None or not isinstance(sg, str) or sg.strip().lower() in ("", "pending", "unknown") or "pending" in sg.lower() or "unknown" in sg.lower():
            reasons.append("scene_group_is_pending_or_unknown")
    if "source_group" in candidate:
        srg = candidate["source_group"]
        if srg is None or not isinstance(srg, str) or srg.strip().lower() in ("", "pending", "unknown") or "pending" in srg.lower() or "unknown" in srg.lower():
            reasons.append("source_group_is_pending_or_unknown")

    return (len(reasons) == 0, reasons)


def classify_candidate_strata(candidate: Dict[str, Any]) -> Dict[str, bool]:
    """Classify candidate into strata counts based strictly on explicit fields.

    Strata:
      - hat_only: hat > 0 and person == 0
      - person_only: person > 0 and hat == 0
      - both: hat > 0 and person > 0
      - small_head: explicit boolean True or mapped_boxes bounding box area <= 1024 px
                   with explicit valid positive numeric image dimensions (never assumes 640)
      - construction_context: explicit boolean True or explicit reviewed status PASS/confirmed
                              for construction_context_review/construction_status; no URL/ID inference
      - hard_negative: explicit hard negative flag or ambiguous headwear ONLY IF semantics
                       are explicitly reviewed (PASS/approved/accepted/reviewed) and no pending semantic flags
    """
    hat_count, person_count = extract_box_counts(candidate)

    hat_only = (hat_count > 0 and person_count == 0)
    person_only = (person_count > 0 and hat_count == 0)
    both = (hat_count > 0 and person_count > 0)

    # small_head detection: explicit boolean True or mapped_boxes with valid positive dimensions
    small_head = (
        candidate.get("small_head") is True
        or candidate.get("has_small_head") is True
        or candidate.get("is_small_head") is True
    )
    if not small_head:
        boxes = candidate.get("mapped_boxes")
        width = candidate.get("width")
        height = candidate.get("height")
        # Do not infer small_head without valid positive numeric geometry and image dimensions
        valid_dimensions = (
            isinstance(width, (int, float))
            and not isinstance(width, bool)
            and not (math.isnan(width) or math.isinf(width))
            and width > 0
            and isinstance(height, (int, float))
            and not isinstance(height, bool)
            and not (math.isnan(height) or math.isinf(height))
            and height > 0
        )
        if valid_dimensions and isinstance(boxes, list):
            for b in boxes:
                if not isinstance(b, dict):
                    continue
                bbox = b.get("bbox")
                if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
                    try:
                        bw = float(bbox[2])
                        bh = float(bbox[3])
                        if (
                            not (math.isnan(bw) or math.isinf(bw) or math.isnan(bh) or math.isinf(bh))
                            and bw > 0
                            and bh > 0
                        ):
                            if bw <= 1.0 and bh <= 1.0:
                                px_area = (bw * float(width)) * (bh * float(height))
                            else:
                                px_area = bw * bh
                            if px_area <= SMALL_HEAD_PIXEL_AREA:
                                small_head = True
                                break
                    except (ValueError, TypeError):
                        pass

    # construction_context detection: explicit boolean True or explicit reviewed PASS/confirmed status
    # No URL/ID/dataset inference. String "false" does NOT count.
    construction_context = (
        candidate.get("construction_context") is True
        or candidate.get("is_construction") is True
        or candidate.get("construction_scene") is True
        or any(
            str(candidate.get(k, "")).strip().lower() in CONSTRUCTION_REVIEW_STATUSES
            for k in (
                "construction_context_review",
                "construction_context_review_status",
                "construction_status",
                "construction_review",
                "construction_review_status",
            )
        )
    )

    # hard_negative detection: hard_negative=true still requires explicit semantic review
    # PASS/approved/accepted/reviewed and no pending semantic flags.
    semantics_reviewed = (
        candidate.get("semantics_reviewed") is True
        or str(candidate.get("semantic_review_status", "")).strip().lower() in REVIEW_PASS_STATUSES
        or str(candidate.get("semantic_review", "")).strip().lower() in REVIEW_PASS_STATUSES
    )
    no_pending_semantic = not (
        candidate.get("pending_semantic_review") is True
        or candidate.get("semantic_review_pending") is True
        or str(candidate.get("semantic_review_status", "")).strip().lower() == "pending"
        or str(candidate.get("semantic_review", "")).strip().lower() == "pending"
    )

    candidate_flag_or_ambiguous = (
        candidate.get("hard_negative") is True
        or candidate.get("is_hard_negative") is True
    )
    if not candidate_flag_or_ambiguous:
        headwear_type = str(candidate.get("headwear_type", "")).strip().lower()
        if (
            headwear_type in AMBIGUOUS_HEADWEAR_TYPES
            or candidate.get("ordinary_headwear") is True
            or candidate.get("motorcycle_helmet") is True
            or candidate.get("non_head_covering") is True
        ):
            candidate_flag_or_ambiguous = True

    hard_negative = bool(candidate_flag_or_ambiguous and semantics_reviewed and no_pending_semantic)

    return {
        "hat_only": hat_only,
        "person_only": person_only,
        "both": both,
        "small_head": small_head,
        "construction_context": construction_context,
        "hard_negative": hard_negative,
    }


def evaluate_candidate_pool(candidates_path: Path) -> Dict[str, Any]:
    """Read candidate pool JSON array and compute eligibility and strata counts."""
    if not candidates_path.is_file():
        raise FileNotFoundError(f"Candidates file not found: {candidates_path}")

    try:
        content = candidates_path.read_text(encoding="utf-8-sig")
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Candidates file is not valid JSON: {candidates_path} ({exc})") from exc

    if not isinstance(data, list):
        raise ValueError(f"Candidates file at {candidates_path} must be a JSON array.")

    total_candidates = len(data)
    eligible_candidates: List[Dict[str, Any]] = []
    ineligible_reasons_tally: Dict[str, int] = {}

    pool_hat_boxes = 0
    pool_person_boxes = 0

    pool_strata_counts = {
        "hat_only": 0,
        "person_only": 0,
        "both": 0,
        "small_head": 0,
        "construction_context": 0,
        "hard_negative": 0,
    }

    eligible_strata_counts = {
        "hat_only": 0,
        "person_only": 0,
        "both": 0,
        "small_head": 0,
        "construction_context": 0,
        "hard_negative": 0,
    }

    eligible_hat_boxes = 0
    eligible_person_boxes = 0

    evaluated_candidates: List[Dict[str, Any]] = []

    for i, candidate in enumerate(data):
        if not isinstance(candidate, dict):
            raise ValueError(f"Candidate at index {i} is not a JSON object.")

        hat_cnt, person_cnt = extract_box_counts(candidate)
        pool_hat_boxes += hat_cnt
        pool_person_boxes += person_cnt

        strata = classify_candidate_strata(candidate)
        for s_name, is_present in strata.items():
            if is_present:
                pool_strata_counts[s_name] += 1

        is_eligible, reasons = check_candidate_eligibility(candidate)
        cand_id = candidate.get("id", f"candidate_{i}")

        evaluated_candidates.append({
            "id": cand_id,
            "hat_count": hat_cnt,
            "person_count": person_cnt,
            "strata": strata,
            "is_eligible": is_eligible,
            "reasons": reasons,
        })

        if is_eligible:
            eligible_candidates.append(candidate)
            eligible_hat_boxes += hat_cnt
            eligible_person_boxes += person_cnt
            for s_name, is_present in strata.items():
                if is_present:
                    eligible_strata_counts[s_name] += 1
        else:
            for r in reasons:
                ineligible_reasons_tally[r] = ineligible_reasons_tally.get(r, 0) + 1

    sorted_reasons = dict(sorted(ineligible_reasons_tally.items(), key=lambda item: item[0]))

    return {
        "total_candidates": total_candidates,
        "eligible_candidates_count": len(eligible_candidates),
        "ineligible_candidates_count": total_candidates - len(eligible_candidates),
        "ineligibility_reasons": sorted_reasons,
        "pool_box_counts": {
            "hat_count": pool_hat_boxes,
            "person_count": pool_person_boxes,
            "total_boxes": pool_hat_boxes + pool_person_boxes,
        },
        "eligible_box_counts": {
            "hat_count": eligible_hat_boxes,
            "person_count": eligible_person_boxes,
            "total_boxes": eligible_hat_boxes + eligible_person_boxes,
        },
        "strata_counts": pool_strata_counts,
        "eligible_strata_counts": eligible_strata_counts,
        "evaluated_candidates": evaluated_candidates,
        "eligible_candidates": eligible_candidates,
    }


def compute_scenarios(
    train_hat: int,
    train_person: int,
    eligible_candidates: List[Dict[str, Any]],
    evaluated_candidates: List[Dict[str, Any]],
    target_hat_ratio: float,
    max_candidates: Optional[int],
) -> Dict[str, Any]:
    """Generate scenario tables for merge-ready and exploratory candidate pool projections."""
    if (
        isinstance(target_hat_ratio, bool)
        or not isinstance(target_hat_ratio, (int, float))
        or math.isnan(target_hat_ratio)
        or math.isinf(target_hat_ratio)
        or target_hat_ratio <= 0.0
        or target_hat_ratio >= 1.0
    ):
        raise ValueError(
            f"target_hat_ratio must be a finite float between 0.0 and 1.0 exclusive, got {target_hat_ratio!r}"
        )

    if max_candidates is not None:
        if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or max_candidates <= 0:
            raise ValueError(f"max_candidates must be a positive integer > 0, got {max_candidates!r}")

    train_total = train_hat + train_person
    current_ratio = round(train_hat / train_total, 6) if train_total > 0 else None

    # 1. Merge-ready scenarios (based strictly on eligible candidates)
    baseline_scenario = {
        "scenario_id": "frozen_train_baseline",
        "description": "Current frozen train split without supplement additions",
        "candidates_selected": 0,
        "added_hat_boxes": 0,
        "added_person_boxes": 0,
        "resulting_train_hat_boxes": train_hat,
        "resulting_train_person_boxes": train_person,
        "resulting_train_total_boxes": train_total,
        "resulting_train_hat_ratio": current_ratio,
        "ratio_delta": 0.0 if current_ratio is not None else None,
        "is_merge_ready": True,
        "evidence_status": "not_training_evidence; baseline dataset counts",
    }
    merge_ready_scenarios = [baseline_scenario]

    if eligible_candidates:
        sorted_eligible = sorted(
            eligible_candidates,
            key=lambda c: (-extract_box_counts(c)[0], extract_box_counts(c)[1], str(c.get("id", ""))),
        )
        total_eligible = len(sorted_eligible)
        limit = min(total_eligible, max_candidates) if max_candidates else total_eligible

        steps: List[int] = []
        for step in (50, 100, 250, 500, limit):
            if 0 < step <= limit and step not in steps:
                steps.append(step)
        steps.sort()

        for k in steps:
            selected = sorted_eligible[:k]
            add_h = sum(extract_box_counts(c)[0] for c in selected)
            add_p = sum(extract_box_counts(c)[1] for c in selected)
            res_h = train_hat + add_h
            res_p = train_person + add_p
            res_tot = res_h + res_p
            res_ratio = round(res_h / res_tot, 6) if res_tot > 0 else None
            ratio_delta = (
                round(res_ratio - current_ratio, 6)
                if (res_ratio is not None and current_ratio is not None)
                else None
            )

            merge_ready_scenarios.append({
                "scenario_id": f"eligible_hat_priority_top_{k}",
                "description": f"Select top {k} eligible candidates prioritized by hat box yield",
                "candidates_selected": k,
                "added_hat_boxes": add_h,
                "added_person_boxes": add_p,
                "resulting_train_hat_boxes": res_h,
                "resulting_train_person_boxes": res_p,
                "resulting_train_total_boxes": res_tot,
                "resulting_train_hat_ratio": res_ratio,
                "ratio_delta": ratio_delta,
                "is_merge_ready": True,
                "evidence_status": "not_training_evidence; arithmetic estimate only",
            })

    # 2. Exploratory unreviewed pool scenarios (purely hypothetical projections)
    sorted_pool = sorted(
        evaluated_candidates,
        key=lambda c: (-c["hat_count"], c["person_count"], str(c.get("id", ""))),
    )
    total_pool = len(sorted_pool)
    pool_limit = min(total_pool, max_candidates) if max_candidates else total_pool

    exploratory_scenarios: List[Dict[str, Any]] = []
    pool_steps: List[int] = []
    for step in (50, 100, 250, 500, pool_limit):
        if 0 < step <= pool_limit and step not in pool_steps:
            pool_steps.append(step)
    pool_steps.sort()

    for k in pool_steps:
        selected_pool = sorted_pool[:k]
        add_h = sum(c["hat_count"] for c in selected_pool)
        add_p = sum(c["person_count"] for c in selected_pool)
        res_h = train_hat + add_h
        res_p = train_person + add_p
        res_tot = res_h + res_p
        res_ratio = round(res_h / res_tot, 6) if res_tot > 0 else None
        proj_delta = (
            round(res_ratio - current_ratio, 6)
            if (res_ratio is not None and current_ratio is not None)
            else None
        )

        exploratory_scenarios.append({
            "scenario_id": f"unreviewed_hat_priority_top_{k}",
            "description": f"Hypothetical projection of top {k} unreviewed candidates if reviewed and approved",
            "candidates_count": k,
            "added_hat_boxes": add_h,
            "added_person_boxes": add_p,
            "projected_train_hat_boxes": res_h,
            "projected_train_person_boxes": res_p,
            "projected_train_total_boxes": res_tot,
            "projected_train_hat_ratio": res_ratio,
            "projected_ratio_delta": proj_delta,
            "is_merge_ready": False,
            "evidence_status": "not_training_evidence; unreviewed candidate pool arithmetic projection only",
        })

    # 3. Target ratio deficit analysis
    if current_ratio is not None and 0.0 < target_hat_ratio < 1.0:
        if current_ratio < target_hat_ratio:
            pure_hat_needed = math.ceil(
                (target_hat_ratio * train_total - train_hat) / (1.0 - target_hat_ratio)
            )
        else:
            pure_hat_needed = 0
    elif train_total == 0:
        pure_hat_needed = 1 if target_hat_ratio > 0 else 0
    else:
        pure_hat_needed = 0

    pool_total_hats = sum(c["hat_count"] for c in evaluated_candidates)
    pool_total_persons = sum(c["person_count"] for c in evaluated_candidates)
    all_pool_res_h = train_hat + pool_total_hats
    all_pool_res_p = train_person + pool_total_persons
    all_pool_tot = all_pool_res_h + all_pool_res_p
    all_pool_ratio = round(all_pool_res_h / all_pool_tot, 6) if all_pool_tot > 0 else None
    can_reach = (all_pool_ratio >= target_hat_ratio) if all_pool_ratio is not None else False

    target_analysis = {
        "target_hat_ratio": round(target_hat_ratio, 6),
        "current_train_hat_ratio": current_ratio,
        "additional_pure_hat_boxes_needed": pure_hat_needed,
        "total_hat_boxes_in_unreviewed_pool": pool_total_hats,
        "remaining_deficit_if_all_pool_hats_admitted": max(0, pure_hat_needed - pool_total_hats),
        "projected_ratio_if_entire_pool_admitted": all_pool_ratio,
        "can_reach_target_with_current_pool_alone": can_reach,
        "evidence_status": "not_training_evidence; arithmetic estimate only",
    }

    return {
        "merge_ready_scenarios": merge_ready_scenarios,
        "exploratory_unreviewed_pool_scenarios": exploratory_scenarios,
        "target_ratio_analysis": target_analysis,
    }


def save_output_refusing_overwrite(output_path: Path, data: Dict[str, Any]) -> None:
    """Save report JSON atomically, strictly refusing to overwrite an existing file."""
    output_path = output_path.resolve()
    if output_path.exists():
        raise FileExistsError(
            f"Atomic refusal: Output file already exists and will not be overwritten: {output_path}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.parent / f".tmp_{output_path.name}_{os.getpid()}_{time.time_ns()}"
    serialized = json.dumps(data, indent=2, ensure_ascii=False) + "\n"

    try:
        with temp_path.open("w", encoding="utf-8") as f:
            f.write(serialized)
        if output_path.exists():
            raise FileExistsError(
                f"Atomic refusal: Output file already exists: {output_path}"
            )
        temp_path.replace(output_path)
    except Exception:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
        raise


def plan_balanced_supplement(
    existing_manifest_path: Path,
    candidates_path: Path,
    output_path: Path,
    target_hat_ratio: float = DEFAULT_TARGET_HAT_RATIO,
    max_candidates: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute balanced supplement planning and return deterministic output report dictionary."""
    if (
        isinstance(target_hat_ratio, bool)
        or not isinstance(target_hat_ratio, (int, float))
        or math.isnan(target_hat_ratio)
        or math.isinf(target_hat_ratio)
        or target_hat_ratio <= 0.0
        or target_hat_ratio >= 1.0
    ):
        raise ValueError(
            f"target_hat_ratio must be a finite float between 0.0 and 1.0 exclusive, got {target_hat_ratio!r}"
        )

    if max_candidates is not None:
        if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or max_candidates <= 0:
            raise ValueError(f"max_candidates must be a positive integer > 0, got {max_candidates!r}")

    output_path = output_path.resolve()
    if output_path.exists():
        raise FileExistsError(
            f"Atomic refusal: Output file already exists and will not be overwritten: {output_path}"
        )

    manifest_data = extract_existing_manifest(existing_manifest_path)
    candidate_eval = evaluate_candidate_pool(candidates_path)

    # Determine baseline train counts: use split 'train' if present, else fallback to global
    split_counts = manifest_data["split_counts"]
    if "train" in split_counts:
        train_hat = split_counts["train"]["hat_count"]
        train_person = split_counts["train"]["person_count"]
    else:
        train_hat = manifest_data["global_counts"]["hat_count"]
        train_person = manifest_data["global_counts"]["person_count"]

    scenarios = compute_scenarios(
        train_hat=train_hat,
        train_person=train_person,
        eligible_candidates=candidate_eval["eligible_candidates"],
        evaluated_candidates=candidate_eval["evaluated_candidates"],
        target_hat_ratio=target_hat_ratio,
        max_candidates=max_candidates,
    )

    recommendations = {
        "priorities": [
            {
                "priority": 1,
                "stratum": "hat_scarcity",
                "rationale": "Severe historical imbalance: 9,590 hat vs 77,342 no-helmet head boxes in train split (hat ratio ~11.0%).",
                "action": "Prioritize candidates with high hat box density to raise the hat representation towards target ratio."
            },
            {
                "priority": 2,
                "stratum": "person_only_hard_negatives",
                "rationale": "Verified head boxes without helmets in construction context teach true negative helmet discrimination.",
                "action": "Admit person-only candidates only when heads are verified free of hardhats. Keep ordinary hats, motorcycle helmets, and non-head coverings as hard negatives ONLY if their semantics are explicitly reviewed. Do not relabel whole-body Person boxes as head boxes."
            },
            {
                "priority": 3,
                "stratum": "small_heads",
                "rationale": "Distant worker heads (bounding box area <= 1024 px, i.e. 32x32 pixels) represent a primary source of false negatives in surveillance.",
                "action": "Review small head annotations carefully for spatial localization precision before accepting candidates."
            },
            {
                "priority": 4,
                "stratum": "mixed_scenes (both)",
                "rationale": "Images containing both helmeted and unhelmeted workers provide intra-scene contrast under matching illumination and distance.",
                "action": "Prioritize complex multi-person construction scenes with reviewed annotations."
            }
        ],
        "hard_negative_policy": "Ordinary hats, caps, motorcycle helmets, and non-head coverings must only be counted as hard negatives if their semantics are explicitly reviewed. Unreviewed ambiguous head coverings must remain excluded.",
        "box_relabeling_policy": "Do not relabel whole-body 'Person' boxes as head boxes. SHWD class 1 represents head/no-helmet, not full human body.",
        "dataset_freeze_policy": "The global exact9000 dataset remains strictly immutable; zero candidate images are copied, accepted, or assigned splits by this planner."
    }

    report = {
        "status": PLAN_STATUS,
        "frozen_dataset_unchanged": True,
        "merge_ready": bool(candidate_eval["eligible_candidates_count"] > 0),
        "configuration": {
            "existing_manifest": str(existing_manifest_path),
            "candidates": str(candidates_path),
            "output": str(output_path),
            "target_hat_ratio": round(target_hat_ratio, 6),
            "max_candidates": max_candidates,
        },
        "existing_dataset": {
            "total_records": manifest_data["total_records"],
            "total_images": manifest_data["total_images"],
            "global_counts": manifest_data["global_counts"],
            "split_counts": manifest_data["split_counts"],
            "provenance_summary": manifest_data["provenance_summary"],
        },
        "candidate_pool": {
            "total_candidates": candidate_eval["total_candidates"],
            "eligible_candidates_count": candidate_eval["eligible_candidates_count"],
            "ineligible_candidates_count": candidate_eval["ineligible_candidates_count"],
            "ineligibility_reasons": candidate_eval["ineligibility_reasons"],
            "pool_box_counts": candidate_eval["pool_box_counts"],
            "eligible_box_counts": candidate_eval["eligible_box_counts"],
            "strata_counts": candidate_eval["strata_counts"],
            "eligible_strata_counts": candidate_eval["eligible_strata_counts"],
        },
        "scenarios": scenarios,
        "recommendations": recommendations,
    }

    save_output_refusing_overwrite(output_path, report)
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Safe report-only planner for combining reviewed construction PPE candidates with the frozen SHWD dataset."
    )
    parser.add_argument(
        "--existing-manifest",
        required=True,
        type=Path,
        help="Path to the frozen existing manifest JSON (array or {records: [...]}).",
    )
    parser.add_argument(
        "--candidates",
        required=True,
        type=Path,
        help="Path to the candidate pool JSON array.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Path where the report JSON will be written. Must not already exist (atomic refusal).",
    )
    parser.add_argument(
        "--target-hat-ratio",
        type=float,
        default=DEFAULT_TARGET_HAT_RATIO,
        help=f"Target hat box ratio hat/(hat+person) for scenario deficit analysis (default: {DEFAULT_TARGET_HAT_RATIO}). Must be between 0.0 and 1.0 exclusive.",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=None,
        help="Maximum candidate selection limit for numeric scenarios (default: all candidates). Must be > 0.",
    )
    args = parser.parse_args(argv)

    if (
        math.isnan(args.target_hat_ratio)
        or math.isinf(args.target_hat_ratio)
        or args.target_hat_ratio <= 0.0
        or args.target_hat_ratio >= 1.0
    ):
        parser.error(f"--target-hat-ratio must be a finite float between 0.0 and 1.0 exclusive, got {args.target_hat_ratio}")

    if args.max_candidates is not None and args.max_candidates <= 0:
        parser.error(f"--max-candidates must be an integer > 0, got {args.max_candidates}")

    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        args = parse_args(argv)
        report = plan_balanced_supplement(
            existing_manifest_path=args.existing_manifest,
            candidates_path=args.candidates,
            output_path=args.output,
            target_hat_ratio=args.target_hat_ratio,
            max_candidates=args.max_candidates,
        )
        print(
            f"Successfully generated balanced supplement plan: {args.output} "
            f"(merge_ready={report['merge_ready']}, eligible={report['candidate_pool']['eligible_candidates_count']})"
        )
        return 0
    except (FileNotFoundError, ValueError, FileExistsError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
