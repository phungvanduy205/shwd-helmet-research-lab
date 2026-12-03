"""Offline analyzer for HTTP head losses across reviewed development regions.

Evaluates saved HTTP journal responses against manually reviewed annotations.
Partitions all reviewed target heads into mutually exclusive diagnostic categories
based on actual raw detector evidence (>= 0.05 internal floor and >= user confidence)
and final returned detections.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.score_reviewed_regions import iou, match_objects, validate_box, validate_class_id

# Diagnostic category constants
CATEGORY_RAW_TARGET_ABSENT_IN_FINAL = "raw_target_absent_in_final"
CATEGORY_WEAK_RAW_BELOW_USER_THRESHOLD = "weak_raw_below_user_threshold"
CATEGORY_NO_FULL_FRAME_RAW_MATCH = "no_full_frame_raw_match"
CATEGORY_SUPPLEMENTAL_OR_CHANGED_GEOMETRY = "supplemental_or_changed_geometry"
CATEGORY_FINAL_WRONG_CLASS = "final_wrong_class"
CATEGORY_FINAL_CORRECT = "final_correct"

# Explicit mutually exclusive evaluation order.
# Every reviewed head belongs to exactly one category:
# Priority 1: raw_target_absent_in_final: raw detector found target at >= user confidence, but final response missed it.
# Priority 2: weak_raw_below_user_threshold: raw detector found target only below user confidence (>= 0.05), and final response missed it.
# Priority 3: no_full_frame_raw_match: no full-frame raw match found (even at >= 0.05), and final response missed it.
# Priority 4: supplemental_or_changed_geometry: final response located target, but raw detector did not locate it at user confidence (e.g. tile rescue or refined geometry).
# Priority 5: final_wrong_class: final response located target (with raw match at user confidence), but assigned wrong class.
# Priority 6: final_correct: final response located target (with raw match at user confidence), and assigned correct class.
CATEGORY_PRIORITY: tuple[dict[str, str], ...] = (
    {
        "category": CATEGORY_RAW_TARGET_ABSENT_IN_FINAL,
        "description": "Raw full-frame detector located target at >= user confidence, but final HTTP response missed it.",
    },
    {
        "category": CATEGORY_WEAK_RAW_BELOW_USER_THRESHOLD,
        "description": "Raw detector had weak match (0.05 <= conf < user_conf), but final HTTP response missed it.",
    },
    {
        "category": CATEGORY_NO_FULL_FRAME_RAW_MATCH,
        "description": "No raw full-frame match even at weak 0.05 floor, and final HTTP response missed it.",
    },
    {
        "category": CATEGORY_SUPPLEMENTAL_OR_CHANGED_GEOMETRY,
        "description": "Final HTTP response located target, but no raw match existed at user confidence (e.g. tile rescue or refined geometry).",
    },
    {
        "category": CATEGORY_FINAL_WRONG_CLASS,
        "description": "Final HTTP response located target, but assigned incorrect class.",
    },
    {
        "category": CATEGORY_FINAL_CORRECT,
        "description": "Final HTTP response located target and assigned correct class.",
    },
)

CSV_FIELDNAMES: tuple[str, ...] = (
    "case",
    "model",
    "head_id",
    "true_class",
    "short_side_px",
    "input_sha256",
    "raw_at_user_conf_found",
    "raw_at_user_conf_confidence",
    "raw_at_user_conf_predicted_class",
    "weak_raw_found",
    "weak_raw_confidence",
    "weak_raw_predicted_class",
    "final_found",
    "final_confidence",
    "final_predicted_class",
    "raw_class_correct",
    "final_class_correct",
    "category",
    "allow_training",
    "keep_outside_train_val_test",
)


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def assert_no_symlinks(path: Path, context: str = "Path") -> None:
    """Assert that path and all ancestor directories contain no symlinks or junctions."""
    curr = path
    while True:
        if curr.is_symlink() or os.path.islink(str(curr)) or (hasattr(curr, "is_junction") and curr.is_junction()):
            raise ValueError(f"{context} contains symlink: {curr}")
        if curr.parent == curr or not str(curr.parent):
            break
        curr = curr.parent

    curr_abs = path.resolve()
    while True:
        if curr_abs.is_symlink() or os.path.islink(str(curr_abs)) or (hasattr(curr_abs, "is_junction") and curr_abs.is_junction()):
            raise ValueError(f"{context} contains symlink in resolved hierarchy: {curr_abs}")
        if curr_abs.parent == curr_abs:
            break
        curr_abs = curr_abs.parent


def assert_within_workspace(path: Path, base_dir: Path, context: str = "Path") -> None:
    """Assert that path resolves strictly inside workspace root."""
    resolved_base = base_dir.resolve()
    resolved_path = path.resolve()
    try:
        resolved_path.relative_to(resolved_base)
    except ValueError:
        raise ValueError(f"{context} must be inside workspace {resolved_base}: {resolved_path}")


def validate_confidence(val: Any, context: str = "confidence", min_val: float = 0.0, max_val: float = 1.0) -> float:
    """Validate finite numeric confidence probability."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{context} must be a float, got: {val!r}")
    f_val = float(val)
    if not math.isfinite(f_val):
        raise ValueError(f"{context} must be finite, got: {val!r}")
    if f_val <= min_val or f_val > max_val:
        raise ValueError(f"{context} must be in ({min_val}, {max_val}], got: {f_val}")
    return f_val


def validate_iou_threshold(val: Any) -> float:
    """Validate finite IoU threshold in (0, 1]."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"IoU threshold must be a float, got: {val!r}")
    f_val = float(val)
    if not math.isfinite(f_val) or f_val <= 0.0 or f_val > 1.0:
        raise ValueError(f"IoU threshold must be finite in (0, 1], got: {val!r}")
    return f_val


def validate_detection_item(
    det: Any,
    index: int,
    stream_name: str,
    user_confidence: float | None = None,
) -> dict[str, Any]:
    """Validate detection item structure, finite coordinates, and score bounds."""
    if not isinstance(det, dict):
        raise ValueError(f"Detection at index {index} in {stream_name} must be a dict")
    validate_class_id(det.get("classId"), context=f"Detection {index} classId in {stream_name}")
    validate_box(det.get("box"), context=f"Detection {index} box in {stream_name}")

    conf = det.get("confidence")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)):
        raise ValueError(f"Detection {index} in {stream_name} has invalid confidence: {conf!r}")
    f_conf = float(conf)
    if not math.isfinite(f_conf) or f_conf < 0.0 or f_conf > 1.0:
        raise ValueError(f"Detection {index} in {stream_name} confidence must be in [0, 1], got: {f_conf}")

    if user_confidence is not None:
        # Final returned detections below user threshold must fail integrity check
        if f_conf < (user_confidence - 1e-9):
            raise ValueError(
                f"Final detection {index} confidence ({f_conf}) is below user confidence ({user_confidence})"
            )

    return {
        "box": [float(v) for v in det["box"]],
        "classId": int(det["classId"]),
        "confidence": f_conf,
    }


def _class_preferred_geometry_matching(objects, detections, iou_thresh):
    """Minimize wrong classes among maximum-cardinality geometric assignments."""
    count_objects, count_detections = len(objects), len(detections)
    sink = count_objects + count_detections + 1
    graph = [[] for _ in range(sink + 1)]

    def add_edge(start, end, cost):
        forward = [end, len(graph[end]), 1, cost]
        reverse = [start, len(graph[start]), 0, -cost]
        graph[start].append(forward)
        graph[end].append(reverse)
        return forward

    assignments = []
    for index, obj in enumerate(objects):
        node = index + 1
        add_edge(0, node, 0)
        candidates = [j for j, det in enumerate(detections) if iou(obj['box'], det['box']) >= iou_thresh]
        for j in sorted(candidates, key=lambda k: -iou(obj['box'], detections[k]['box'])):
            edge = add_edge(node, 1 + count_objects + j, int(obj['classId'] != detections[j]['classId']))
            assignments.append((obj['id'], j, edge))
    for index in range(count_detections):
        add_edge(1 + count_objects + index, sink, 0)

    # Residual reverse edges let a later target reassign earlier detections.
    while True:
        distance = [math.inf] * len(graph)
        parent = [None] * len(graph)
        distance[0] = 0
        pending, queued = deque([0]), {0}
        while pending:
            node = pending.popleft()
            queued.remove(node)
            for edge_index, edge in enumerate(graph[node]):
                end, _, capacity, cost = edge
                if capacity and distance[node] + cost < distance[end]:
                    distance[end] = distance[node] + cost
                    parent[end] = (node, edge_index)
                    if end not in queued:
                        pending.append(end)
                        queued.add(end)
        if parent[sink] is None:
            break
        node = sink
        while node:
            previous, edge_index = parent[node]
            edge = graph[previous][edge_index]
            edge[2] -= 1
            graph[node][edge[1]][2] += 1
            node = previous
    return {object_id: detection_index for object_id, detection_index, edge in assignments if edge[2] == 0}


def match_stream(
    objects: list[dict[str, Any]],
    detections: list[dict[str, Any]],
    iou_thresh: float,
) -> dict[Any, dict[str, Any]]:
    """Match detection stream to objects using maximum-cardinality one-to-one bipartite matching.

    Preserve maximum geometric cardinality, then minimize class mismatches in
    that single assignment. Separate class-aware matching is diagnostic only;
    combining two independent assignments would double-count some predictions.
    """
    if not objects or not detections:
        return {
            obj["id"]: {
                "found": False,
                "confidence": None,
                "predicted_class": None,
                "class_correct": False,
                "alternate_class_match": False,
            }
            for obj in objects
        }

    # Keep maximum geometric cardinality and prefer correct classes within one assignment.
    geometric = match_objects(objects, detections, iou_threshold=iou_thresh, require_class=False)
    loc_matches = _class_preferred_geometry_matching(objects, detections, iou_thresh)
    if len(loc_matches) != len(geometric):
        raise RuntimeError("Class preference changed geometric matching cardinality")
    cls_matches = match_objects(objects, detections, iou_threshold=iou_thresh, require_class=True)

    results: dict[Any, dict[str, Any]] = {}
    for obj in objects:
        oid = obj["id"]
        true_cid = obj["classId"]

        if oid in loc_matches:
            det_idx = loc_matches[oid]
            det = detections[det_idx]
            class_correct = det["classId"] == true_cid
            results[oid] = {
                "found": True,
                "confidence": det["confidence"],
                "predicted_class": det["classId"],
                "class_correct": class_correct,
                "alternate_class_match": (oid in cls_matches),
            }
        else:
            # Not geometrically located in maximum-cardinality matching; do not claim located.
            results[oid] = {
                "found": False,
                "confidence": None,
                "predicted_class": None,
                "class_correct": False,
                "alternate_class_match": (oid in cls_matches),
            }

    return results


def assign_category(
    raw_at_user_conf_found: bool,
    weak_raw_found: bool,
    final_found: bool,
    final_class_correct: bool,
) -> str:
    """Assign mutually exclusive diagnostic category according to explicit priority."""
    if not final_found:
        if raw_at_user_conf_found:
            return CATEGORY_RAW_TARGET_ABSENT_IN_FINAL
        if weak_raw_found:
            return CATEGORY_WEAK_RAW_BELOW_USER_THRESHOLD
        return CATEGORY_NO_FULL_FRAME_RAW_MATCH
    else:
        if not raw_at_user_conf_found:
            return CATEGORY_SUPPLEMENTAL_OR_CHANGED_GEOMETRY
        if not final_class_correct:
            return CATEGORY_FINAL_WRONG_CLASS
        return CATEGORY_FINAL_CORRECT


def evaluate_negative_regions(
    negative_regions: list[dict[str, Any]],
    detections: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Record detection hits inside explicitly reviewed negative regions.

    Unmatched detections outside negative regions are not false positives on partial reviews.
    """
    hits: list[dict[str, Any]] = []
    for idx, det in enumerate(detections):
        x1, y1, x2, y2 = det["box"]
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        for reg in negative_regions:
            rx1, ry1, rx2, ry2 = reg["box"]
            if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                hits.append({
                    "predictionIndex": idx,
                    "regionId": reg["id"],
                    "classId": det["classId"],
                    "confidence": det["confidence"],
                    "box": det["box"],
                })
    return hits


def analyze_http_head_losses(
    input_path: str | Path,
    annotations_path: str | Path,
    iou_threshold: float = 0.50,
    confidence_override: float | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate HTTP journal evidence and annotations, and compute loss analysis."""
    project_root = (base_dir or ROOT).resolve()

    in_p = Path(input_path)
    ann_p = Path(annotations_path)

    assert_no_symlinks(in_p, context="Input report path")
    assert_no_symlinks(ann_p, context="Annotations path")

    in_resolved = in_p.resolve()
    ann_resolved = ann_p.resolve()

    assert_within_workspace(in_resolved, project_root, context="Input report path")
    assert_within_workspace(ann_resolved, project_root, context="Annotations path")

    if not in_resolved.is_file():
        raise FileNotFoundError(f"Input HTTP journal report not found: {in_resolved}")
    if not ann_resolved.is_file():
        raise FileNotFoundError(f"Annotations file not found: {ann_resolved}")

    # Validate IoU threshold
    iou_thresh = validate_iou_threshold(iou_threshold)

    # Compute actual annotations SHA256
    actual_ann_sha = compute_file_sha256(ann_resolved)
    actual_in_sha = compute_file_sha256(in_resolved)

    # Load annotations
    try:
        annotations = json.loads(ann_resolved.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse annotations JSON: {exc}") from exc

    if not isinstance(annotations, dict):
        raise ValueError("Annotations root must be a JSON object")
    if "scope" not in annotations or not isinstance(annotations["scope"], str):
        raise ValueError("Annotations JSON missing valid string 'scope'")
    cases_dict = annotations.get("cases")
    if not isinstance(cases_dict, dict) or not cases_dict:
        raise ValueError("Annotations JSON missing valid non-empty 'cases' dictionary")

    validated_cases: dict[str, dict[str, Any]] = {}
    for c_name, c_data in cases_dict.items():
        if not isinstance(c_data, dict):
            raise ValueError(f"Case '{c_name}' in annotations must be a dict")
        img_rel = c_data.get("image")
        if not isinstance(img_rel, str) or not img_rel.strip():
            raise ValueError(f"Case '{c_name}' missing valid 'image' string")

        c_sha = c_data.get("inputSha256")
        if c_sha is not None and (not isinstance(c_sha, str) or not c_sha.strip()):
            raise ValueError(f"Case '{c_name}' has invalid 'inputSha256'")

        objects_raw = c_data.get("objects", [])
        if not isinstance(objects_raw, list):
            raise ValueError(f"Case '{c_name}' 'objects' must be a list")
        seen_obj_ids: set[Any] = set()
        val_objects: list[dict[str, Any]] = []
        for o_idx, obj in enumerate(objects_raw):
            if not isinstance(obj, dict):
                raise ValueError(f"Object {o_idx} in case '{c_name}' must be a dict")
            oid = obj.get("id")
            if oid is None:
                raise ValueError(f"Object {o_idx} in case '{c_name}' missing 'id'")
            if oid in seen_obj_ids:
                raise ValueError(f"Duplicate object id '{oid}' in case '{c_name}'")
            seen_obj_ids.add(oid)
            cid = validate_class_id(obj.get("classId"), context=f"Case '{c_name}' object '{oid}' classId")
            box = validate_box(obj.get("box"), context=f"Case '{c_name}' object '{oid}' box")
            val_objects.append({
                "id": oid,
                "classId": cid,
                "box": box,
            })

        neg_raw = c_data.get("negativeRegions", [])
        if not isinstance(neg_raw, list):
            raise ValueError(f"Case '{c_name}' 'negativeRegions' must be a list")
        seen_neg_ids: set[Any] = set()
        val_negs: list[dict[str, Any]] = []
        for n_idx, neg in enumerate(neg_raw):
            if not isinstance(neg, dict):
                raise ValueError(f"Negative region {n_idx} in case '{c_name}' must be a dict")
            nid = neg.get("id")
            if nid is None:
                raise ValueError(f"Negative region {n_idx} in case '{c_name}' missing 'id'")
            if nid in seen_neg_ids:
                raise ValueError(f"Duplicate negative region id '{nid}' in case '{c_name}'")
            seen_neg_ids.add(nid)
            nbox = validate_box(neg.get("box"), context=f"Case '{c_name}' negativeRegion '{nid}' box")
            val_negs.append({"id": nid, "box": nbox})

        validated_cases[c_name] = {
            "image": img_rel,
            "inputSha256": c_sha.lower() if isinstance(c_sha, str) else None,
            "objects": val_objects,
            "negativeRegions": val_negs,
        }

    # Load HTTP journal report
    try:
        journal = json.loads(in_resolved.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse input HTTP report JSON: {exc}") from exc

    if not isinstance(journal, dict):
        raise ValueError("Input report root must be a JSON object")
    if "scope" not in journal or not isinstance(journal["scope"], str):
        raise ValueError("Input report missing valid string 'scope'")

    # Determine user confidence
    if confidence_override is not None:
        user_conf = validate_confidence(confidence_override, context="confidence_override")
    else:
        raw_conf = journal.get("confidence")
        if raw_conf is None:
            raise ValueError("Input report missing 'confidence'; provide confidence or --confidence override")
        user_conf = validate_confidence(raw_conf, context="journal confidence")

    # Validate annotation SHA declaration if present
    decl_ann_sha = journal.get("annotationSha256")
    if decl_ann_sha is not None:
        if not isinstance(decl_ann_sha, str) or decl_ann_sha.strip().lower() != actual_ann_sha:
            raise ValueError(
                f"Report annotationSha256 ({decl_ann_sha}) does not match actual annotations SHA256 ({actual_ann_sha})"
            )

    rows = journal.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Input report missing valid non-empty 'rows' list")

    seen_pairs: set[tuple[str, str]] = set()
    model_order: list[str] = []
    model_case_rows: dict[str, list[dict[str, Any]]] = {}

    for r_idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Row {r_idx} must be a dict")
        case_name = row.get("case")
        if not isinstance(case_name, str) or not case_name:
            raise ValueError(f"Row {r_idx} missing valid 'case' string")
        if case_name not in validated_cases:
            raise ValueError(f"Row {r_idx} references undeclared case '{case_name}'")

        model_name = row.get("model")
        if not isinstance(model_name, str) or not model_name:
            raise ValueError(f"Row {r_idx} missing valid 'model' string")

        pair = (case_name, model_name)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate row for case='{case_name}', model='{model_name}'")
        seen_pairs.add(pair)

        if model_name not in model_order:
            model_order.append(model_name)
            model_case_rows[model_name] = []

        status = row.get("status")
        if isinstance(status, bool) or not isinstance(status, int) or status != 200:
            raise ValueError(f"Row {r_idx} for case='{case_name}', model='{model_name}' has non-200 status: {status!r}")

        row_sha = row.get("inputSha256")
        if not isinstance(row_sha, str) or not row_sha.strip():
            raise ValueError(f"Row {r_idx} for case='{case_name}', model='{model_name}' missing valid 'inputSha256'")

        expected_case_sha = validated_cases[case_name]["inputSha256"]
        if expected_case_sha is not None and row_sha.strip().lower() != expected_case_sha:
            raise ValueError(
                f"Row {r_idx} inputSha256 ({row_sha}) does not match declared case SHA ({expected_case_sha}) for case '{case_name}'"
            )

        resp = row.get("response")
        if not isinstance(resp, dict):
            raise ValueError(f"Row {r_idx} for case='{case_name}', model='{model_name}' missing response dict")

        if "rawDetections" not in resp:
            raise ValueError(
                f"Row {r_idx} for case='{case_name}', model='{model_name}' missing required 'rawDetections' key"
            )
        raw_dets_raw = resp["rawDetections"]
        if not isinstance(raw_dets_raw, list):
            raise ValueError(f"Row {r_idx} 'rawDetections' must be a list")

        if "detections" not in resp:
            raise ValueError(
                f"Row {r_idx} for case='{case_name}', model='{model_name}' missing required 'detections' key"
            )
        final_dets_raw = resp["detections"]
        if not isinstance(final_dets_raw, list):
            raise ValueError(f"Row {r_idx} 'detections' must be a list")

        # Validate all detections
        val_raw_dets = [
            validate_detection_item(d, d_idx, f"rawDetections (row {r_idx})")
            for d_idx, d in enumerate(raw_dets_raw)
        ]
        val_final_dets = [
            validate_detection_item(d, d_idx, f"detections (row {r_idx})", user_confidence=user_conf)
            for d_idx, d in enumerate(final_dets_raw)
        ]

        model_case_rows[model_name].append({
            "case": case_name,
            "inputSha256": row_sha.strip().lower(),
            "rawDetections": val_raw_dets,
            "finalDetections": val_final_dets,
        })

    # Execute matching and loss breakdown
    per_head_csv_rows: list[dict[str, Any]] = []
    models_summary: dict[str, Any] = {}

    for model_name in model_order:
        m_rows = model_case_rows[model_name]

        total_reviewed_objects = 0
        total_raw_user_located = 0
        total_raw_user_correct = 0
        total_weak_raw_located = 0
        total_final_located = 0
        total_final_correct = 0
        total_final_wrong_class = 0
        total_raw_strong_lost = 0
        total_negative_hits = 0

        category_counts: dict[str, int] = {item["category"]: 0 for item in CATEGORY_PRIORITY}
        cases_summary: dict[str, Any] = {}

        for entry in m_rows:
            case_name = entry["case"]
            input_sha = entry["inputSha256"]
            case_info = validated_cases[case_name]
            objects = case_info["objects"]
            negs = case_info["negativeRegions"]

            raw_all = entry["rawDetections"]
            raw_user_conf = [d for d in raw_all if d["confidence"] >= user_conf]
            weak_raw = [d for d in raw_all if d["confidence"] >= 0.05]
            final_dets = entry["finalDetections"]

            raw_user_res = match_stream(objects, raw_user_conf, iou_thresh)
            weak_raw_res = match_stream(objects, weak_raw, iou_thresh)
            final_res = match_stream(objects, final_dets, iou_thresh)

            case_neg_hits = evaluate_negative_regions(negs, final_dets)
            total_negative_hits += len(case_neg_hits)

            case_raw_user_loc = 0
            case_raw_user_corr = 0
            case_weak_loc = 0
            case_final_loc = 0
            case_final_corr = 0
            case_final_wrong = 0
            case_raw_strong_lost = 0
            case_category_counts: dict[str, int] = {item["category"]: 0 for item in CATEGORY_PRIORITY}

            for obj in objects:
                oid = obj["id"]
                true_cid = obj["classId"]
                bx1, by1, bx2, by2 = obj["box"]
                short_side = min(bx2 - bx1, by2 - by1)

                r_user = raw_user_res.get(oid, {"found": False, "confidence": None, "predicted_class": None, "class_correct": False})
                r_weak = weak_raw_res.get(oid, {"found": False, "confidence": None, "predicted_class": None, "class_correct": False})
                f_res = final_res.get(oid, {"found": False, "confidence": None, "predicted_class": None, "class_correct": False})

                cat = assign_category(
                    raw_at_user_conf_found=r_user["found"],
                    weak_raw_found=r_weak["found"],
                    final_found=f_res["found"],
                    final_class_correct=f_res["class_correct"],
                )

                if r_user["found"]:
                    case_raw_user_loc += 1
                    if r_user["class_correct"]:
                        case_raw_user_corr += 1
                if r_weak["found"]:
                    case_weak_loc += 1
                if f_res["found"]:
                    case_final_loc += 1
                    if f_res["class_correct"]:
                        case_final_corr += 1
                    else:
                        case_final_wrong += 1
                if r_user["found"] and not f_res["found"]:
                    case_raw_strong_lost += 1

                case_category_counts[cat] += 1
                category_counts[cat] += 1

                per_head_csv_rows.append({
                    "case": case_name,
                    "model": model_name,
                    "head_id": oid,
                    "true_class": true_cid,
                    "short_side_px": round(short_side, 2),
                    "input_sha256": input_sha,
                    "raw_at_user_conf_found": r_user["found"],
                    "raw_at_user_conf_confidence": f"{r_user['confidence']:.4f}" if r_user["confidence"] is not None else "",
                    "raw_at_user_conf_predicted_class": r_user["predicted_class"] if r_user["predicted_class"] is not None else "",
                    "weak_raw_found": r_weak["found"],
                    "weak_raw_confidence": f"{r_weak['confidence']:.4f}" if r_weak["confidence"] is not None else "",
                    "weak_raw_predicted_class": r_weak["predicted_class"] if r_weak["predicted_class"] is not None else "",
                    "final_found": f_res["found"],
                    "final_confidence": f"{f_res['confidence']:.4f}" if f_res["confidence"] is not None else "",
                    "final_predicted_class": f_res["predicted_class"] if f_res["predicted_class"] is not None else "",
                    "raw_class_correct": r_user["class_correct"],
                    "final_class_correct": f_res["class_correct"],
                    "category": cat,
                    "allow_training": False,
                    "keep_outside_train_val_test": True,
                })

            total_reviewed_objects += len(objects)
            total_raw_user_located += case_raw_user_loc
            total_raw_user_correct += case_raw_user_corr
            total_weak_raw_located += case_weak_loc
            total_final_located += case_final_loc
            total_final_correct += case_final_corr
            total_final_wrong_class += case_final_wrong
            total_raw_strong_lost += case_raw_strong_lost

            cases_summary[case_name] = {
                "inputSha256": input_sha,
                "reviewedObjects": len(objects),
                "rawAtUserConfLocated": case_raw_user_loc,
                "rawAtUserConfCorrect": case_raw_user_corr,
                "weakRawLocated": case_weak_loc,
                "finalLocated": case_final_loc,
                "finalCorrect": case_final_corr,
                "finalWrongClass": case_final_wrong,
                "rawStrongLost": case_raw_strong_lost,
                "negativeRegionHits": case_neg_hits,
                "categories": case_category_counts,
            }

        models_summary[model_name] = {
            "totals": {
                "reviewedCases": len(m_rows),
                "reviewedObjects": total_reviewed_objects,
                "rawAtUserConfLocated": total_raw_user_located,
                "rawAtUserConfCorrect": total_raw_user_correct,
                "weakRawLocated": total_weak_raw_located,
                "finalLocated": total_final_located,
                "finalCorrect": total_final_correct,
                "finalWrongClass": total_final_wrong_class,
                "rawStrongLost": total_raw_strong_lost,
                "negativeRegionHits": total_negative_hits,
                "categories": category_counts,
            },
            "cases": cases_summary,
        }

    analysis_result: dict[str, Any] = {
        "metadata": {
            "scope": journal.get("scope", "reviewed_head_loss_analysis"),
            "inputReport": str(in_resolved),
            "inputSha256": actual_in_sha,
            "analyzerSourceSha256": compute_file_sha256(Path(__file__)),
            "annotationsFile": str(ann_resolved),
            "annotationSha256": actual_ann_sha,
            "userConfidence": user_conf,
            "weakConfidence": 0.05,
            "matchingIoU": iou_thresh,
            "matchingProtocol": f"maximum-cardinality one-to-one, then minimum class mismatches, IoU >= {iou_thresh:.2f}; partial development regions only",
            "startedAt": journal.get("startedAt"),
            "finishedAt": journal.get("finishedAt"),
            "baseUrl": journal.get("baseUrl"),
            "generatedAt": datetime.now(timezone.utc).isoformat(),
            "independentTestClaim": False,
            "globalMetricsClaim": False,
            "note": "Partial development regions only; unmatched predictions are not global false positives. Image-level P/R/AP remain unknown.",
            "categoryPriority": list(CATEGORY_PRIORITY),
        },
        "models": models_summary,
    }

    return {
        "jsonReport": analysis_result,
        "csvRows": per_head_csv_rows,
    }


def write_analysis_outputs(
    analysis_payload: dict[str, Any],
    output_json_path: str | Path,
    output_csv_path: str | Path,
    input_path: str | Path,
    annotations_path: str | Path,
    base_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Validate output targets and write JSON summary and CSV rows atomically."""
    project_root = (base_dir or ROOT).resolve()

    out_json = Path(output_json_path)
    out_csv = Path(output_csv_path)

    assert_no_symlinks(out_json, context="Output JSON path")
    assert_no_symlinks(out_csv, context="Output CSV path")

    out_json_res = out_json.resolve()
    out_csv_res = out_csv.resolve()

    assert_within_workspace(out_json_res, project_root, context="Output JSON path")
    assert_within_workspace(out_csv_res, project_root, context="Output CSV path")

    in_res = Path(input_path).resolve()
    ann_res = Path(annotations_path).resolve()

    # Refuse overwriting inputs
    if out_json_res == in_res:
        raise ValueError(f"Output JSON cannot overwrite input file: {out_json_res}")
    if out_json_res == ann_res:
        raise ValueError(f"Output JSON cannot overwrite annotations file: {out_json_res}")
    if out_csv_res == in_res:
        raise ValueError(f"Output CSV cannot overwrite input file: {out_csv_res}")
    if out_csv_res == ann_res:
        raise ValueError(f"Output CSV cannot overwrite annotations file: {out_csv_res}")

    # Refuse aliased output targets
    if out_json_res == out_csv_res:
        raise ValueError(f"Output JSON and CSV targets cannot be the same file: {out_json_res}")

    # Refuse overwriting existing outputs
    if out_json_res.exists():
        raise FileExistsError(f"Output JSON file already exists; cannot overwrite: {out_json_res}")
    if out_csv_res.exists():
        raise FileExistsError(f"Output CSV file already exists; cannot overwrite: {out_csv_res}")

    # Missing parents created only after full validation
    out_json_res.parent.mkdir(parents=True, exist_ok=True)
    out_csv_res.parent.mkdir(parents=True, exist_ok=True)

    # Write JSON report
    json_payload = analysis_payload["jsonReport"]
    tmp_json = out_json_res.with_suffix(out_json_res.suffix + f".tmp.{os.getpid()}")
    try:
        tmp_json.write_text(
            json.dumps(json_payload, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        os.replace(tmp_json, out_json_res)
    finally:
        if tmp_json.exists():
            try:
                tmp_json.unlink()
            except OSError:
                pass

    # Write CSV report
    csv_rows = analysis_payload["csvRows"]
    tmp_csv = out_csv_res.with_suffix(out_csv_res.suffix + f".tmp.{os.getpid()}")
    try:
        with open(tmp_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(CSV_FIELDNAMES))
            writer.writeheader()
            for r in csv_rows:
                writer.writerow(r)
        os.replace(tmp_csv, out_csv_res)
    finally:
        if tmp_csv.exists():
            try:
                tmp_csv.unlink()
            except OSError:
                pass

    return out_json_res, out_csv_res


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Analyze HTTP head losses against reviewed annotations.",
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to saved HTTP journal JSON report",
    )
    parser.add_argument(
        "--annotations",
        required=True,
        type=Path,
        help="Path to reviewed regions annotations JSON file",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Path to output JSON summary report",
    )
    parser.add_argument(
        "--csv",
        required=True,
        type=Path,
        help="Path to output CSV detailed per-head breakdown",
    )
    parser.add_argument(
        "--iou",
        default=0.50,
        type=float,
        help="Matching IoU threshold (default: 0.50)",
    )
    parser.add_argument(
        "--confidence",
        default=None,
        type=float,
        help="Optional override for user confidence threshold (defaults to report value)",
    )
    parser.add_argument(
        "--base-dir",
        default=None,
        type=Path,
        help="Optional workspace root directory for path containment check",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        results = analyze_http_head_losses(
            input_path=args.input,
            annotations_path=args.annotations,
            iou_threshold=args.iou,
            confidence_override=args.confidence,
            base_dir=args.base_dir,
        )
        out_j, out_c = write_analysis_outputs(
            analysis_payload=results,
            output_json_path=args.output,
            output_csv_path=args.csv,
            input_path=args.input,
            annotations_path=args.annotations,
            base_dir=args.base_dir,
        )
        print(f"Loss analysis complete.\nJSON: {out_j}\nCSV: {out_c}")
        return 0
    except Exception as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
