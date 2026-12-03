"""Offline paired semantic classifier evaluation on FIXED head boxes from archived browser responses.

Evaluates size-aware, multi-context candidate classifiers (minimumGrouping and medianGrouping)
strictly on fixed baseline proposals without altering geometry, detector confidence, or active serving configuration.

Limitations:
- Offline diagnostic on fixed detection boxes from archived browser responses only.
- Cannot recover heads missed by YOLO detectors; does not evaluate full end-to-end detection recall.
- Partial manually-reviewed regions only; cannot compute global false positive rates, precision, or mAP.
- No hyperparameter tuning or winner selection performed on challenge photos.
- No automatic serving activation or modification to user confidence thresholds.
- Processing latency measures classifier-only extra offline crop inference, not web serving latency or camera FPS.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.helmet_verifier import EXPECTED_CLIP_SHA256
from backend.supervised_head import (
    FEATURE_DIM,
    TARGET_CLASSES,
    load_clip_encoder,
    predict_prob,
    sanitize_box,
    validate_head_params,
)
from scripts.score_reviewed_regions import (
    match_objects,
    score_case,
    validate_box,
    validate_class_id,
)

CONTEXT_EXPANSIONS: tuple[float, ...] = (0.0, 0.12, 0.25)


def atomic_json(path: Path, value: Any, attempts: int = 40) -> None:
    """Safely write JSON file with atomic rename and Windows retry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(f".tmp.{os.getpid()}")
    temp_path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    for attempt in range(attempts):
        try:
            os.replace(temp_path, path)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.1)


def compute_sha256(file_path: Path) -> str:
    """Compute lowercase SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


def compute_bytes_sha256(data: bytes) -> str:
    """Compute lowercase SHA-256 hash of raw bytes."""
    return hashlib.sha256(data).hexdigest().lower()


def normalize_device(device_str: str) -> str:
    """Normalize and validate device string: '0' -> 'cuda:0', 'cpu' -> 'cpu', etc."""
    dev = str(device_str).strip().lower()
    if dev == "cpu":
        return "cpu"
    if dev == "0":
        return "cuda:0"
    if dev.isdigit():
        return f"cuda:{dev}"
    if dev == "cuda":
        return "cuda:0"
    if dev.startswith("cuda:"):
        idx = dev.split(":", 1)[1]
        if idx.isdigit():
            return dev
    raise ValueError(
        f"Invalid device '{device_str}': must be 'cpu', integer GPU index (e.g. '0'), or 'cuda[:index]'"
    )


def resolve_bounded_path(base: Path, rel: str | Path) -> Path:
    """Resolve a relative path inside base, rejecting absolute/anchored paths and path traversal."""
    if not isinstance(rel, (str, Path)):
        raise TypeError(f"rel must be str or Path, got {type(rel)!r}")
    rel_str = str(rel).strip()
    if not rel_str:
        raise ValueError("Empty relative path rejected")
    if rel_str.startswith("/") or rel_str.startswith("\\"):
        raise ValueError(f"Anchored path rejected: {rel_str}")
    if os.name == "nt" and len(rel_str) >= 2 and rel_str[1] == ":":
        raise ValueError(f"Drive-relative path rejected: {rel_str}")

    resolved_base = base.resolve()
    target = (resolved_base / rel_str).resolve()
    try:
        target.relative_to(resolved_base)
    except ValueError:
        raise ValueError(f"Path traversal escape rejected: {rel_str} outside {resolved_base}")
    return target


def validate_output_file(output_path: str | Path, project_root: Path) -> Path:
    """Validate that output path is a strict descendant of runs/ and does not overwrite existing file."""
    out = Path(output_path)
    if not out.is_absolute():
        out = (project_root / out).resolve()
    else:
        out = out.resolve()

    root_res = project_root.resolve()
    runs_res = (root_res / "runs").resolve()

    try:
        out.relative_to(root_res)
    except ValueError:
        raise ValueError(f"Output path must be inside project root {root_res}: {out}")

    try:
        rel = out.relative_to(runs_res)
        if str(rel) in (".", ""):
            raise ValueError(f"Output path must be inside runs/ subdirectory, not runs/ itself: {out}")
    except ValueError:
        raise ValueError(f"Output path must be a strict descendant of {runs_res}: {out}")

    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output file: {out}")

    return out


@contextlib.contextmanager
def gpu_lease(device: str):
    """Hold acquire_gpu_workflow lease during GPU execution, release on completion."""
    if device.startswith("cuda"):
        from scripts.full_workflow import acquire_gpu_workflow

        handle = acquire_gpu_workflow()
        try:
            yield handle
        finally:
            try:
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            finally:
                handle.close()
    else:
        yield None


def validate_selected_crops(
    cand_dir: Path,
    expected_manifest_sha: str,
) -> dict[str, Any]:
    """Validate selected-crops.json schema matching training source scripts/train_v11_context_head.py."""
    sel_crops_file = cand_dir / "selected-crops.json"
    if not sel_crops_file.is_file():
        raise FileNotFoundError(f"Missing required candidate selected-crops.json: {sel_crops_file}")

    data = json.loads(sel_crops_file.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("selected-crops.json root must be a dict")

    prov = data.get("provenance")
    if not isinstance(prov, dict):
        raise ValueError("selected-crops.json missing 'provenance' dict")

    m_sha = str(prov.get("manifestSha256", "")).lower()
    if m_sha != expected_manifest_sha.lower():
        raise ValueError(
            f"selected-crops.json manifestSha256 mismatch: expected {expected_manifest_sha}, got {m_sha}"
        )

    train_crops = data.get("trainCrops")
    if not isinstance(train_crops, list):
        raise ValueError("selected-crops.json missing 'trainCrops' list")

    val_crops = data.get("valCrops")
    if not isinstance(val_crops, list):
        raise ValueError("selected-crops.json missing 'valCrops' list")

    exp_train_count = prov.get("trainCropsCount")
    if exp_train_count is not None and exp_train_count != len(train_crops):
        raise ValueError(
            f"selected-crops.json trainCropsCount mismatch: provenance has {exp_train_count}, actual list has {len(train_crops)}"
        )

    exp_val_count = prov.get("valCropsCount")
    if exp_val_count is not None and exp_val_count != len(val_crops):
        raise ValueError(
            f"selected-crops.json valCropsCount mismatch: provenance has {exp_val_count}, actual list has {len(val_crops)}"
        )

    for idx, c in enumerate(train_crops):
        if not isinstance(c, dict):
            raise ValueError(f"trainCrops[{idx}] must be a dict")
        if not c.get("image_rel") or not isinstance(c.get("image_rel"), str):
            raise ValueError(f"trainCrops[{idx}] missing valid 'image_rel'")
        if c.get("class_id") not in (0, 1):
            raise ValueError(f"trainCrops[{idx}] invalid 'class_id': {c.get('class_id')}")
        if not isinstance(c.get("crop_box"), (list, tuple)) or len(c["crop_box"]) != 4:
            raise ValueError(f"trainCrops[{idx}] invalid 'crop_box': {c.get('crop_box')}")
        if not isinstance(c.get("base_box"), (list, tuple)) or len(c["base_box"]) != 4:
            raise ValueError(f"trainCrops[{idx}] invalid 'base_box': {c.get('base_box')}")

    return data


def extract_training_isolation_entries(sel_crops_data: dict[str, Any]) -> dict[str, set[str]]:
    """Extract paths, file names, and image digests of training crops to enforce challenge isolation."""
    train_crops = sel_crops_data.get("trainCrops", [])
    trained_rels: set[str] = set()
    trained_names: set[str] = set()
    trained_shas: set[str] = set()

    for c in train_crops:
        img_rel = c.get("image_rel")
        if img_rel and isinstance(img_rel, str):
            rel_norm = str(img_rel).replace("\\", "/").strip().lower()
            trained_rels.add(rel_norm)
            trained_names.add(Path(rel_norm).name.lower())
        exp_sha = c.get("expected_image_sha256")
        if exp_sha and isinstance(exp_sha, str) and len(exp_sha.strip()) == 64:
            trained_shas.add(exp_sha.strip().lower())

    return {
        "rels": trained_rels,
        "names": trained_names,
        "shas": trained_shas,
    }


def validate_candidate_artifacts(
    candidate_dir: Path,
    project_root: Path = ROOT,
    expected_encoder_sha: str = EXPECTED_CLIP_SHA256,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], float, float]:
    """Validate candidate head.json, summary.json, progress.json, and selected-crops.json.

    Returns (head_params, summary, progress, sel_crops_data, thresh_min, thresh_med).
    """
    cand_dir = candidate_dir.resolve()
    if not cand_dir.is_dir():
        raise NotADirectoryError(f"Candidate directory not found: {cand_dir}")

    progress_file = cand_dir / "progress.json"
    summary_file = cand_dir / "summary.json"
    head_file = cand_dir / "head.json"

    if not progress_file.is_file():
        raise FileNotFoundError(f"Missing candidate progress.json: {progress_file}")
    if not summary_file.is_file():
        raise FileNotFoundError(f"Missing candidate summary.json: {summary_file}")
    if not head_file.is_file():
        raise FileNotFoundError(f"Missing candidate head.json: {head_file}")

    progress = json.loads(progress_file.read_text(encoding="utf-8"))
    if progress.get("phase") != "completed":
        raise ValueError(
            f"Candidate progress phase is '{progress.get('phase')}', expected 'completed'"
        )

    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    if summary.get("noServingActivation") is not True:
        raise ValueError("Candidate summary noServingActivation must be true")
    if summary.get("noTestOpened") is not True:
        raise ValueError("Candidate summary noTestOpened must be true")

    prov = summary.get("provenance", {})
    if not isinstance(prov, dict):
        raise ValueError("Candidate summary provenance must be a dict")

    sum_enc_sha = str(prov.get("encoderSha256", "")).lower()
    if sum_enc_sha != expected_encoder_sha.lower():
        raise ValueError(
            f"Candidate summary encoderSha256 mismatch: expected {expected_encoder_sha}, got {sum_enc_sha}"
        )

    sum_man_sha = str(prov.get("manifestSha256", "")).lower()
    if not sum_man_sha or len(sum_man_sha) != 64:
        raise ValueError(f"Candidate summary manifestSha256 invalid: {sum_man_sha}")

    head_raw = json.loads(head_file.read_text(encoding="utf-8"))
    head_params = validate_head_params(head_raw)

    head_enc_sha = str(head_params.get("encoder_sha256", "")).lower()
    if head_enc_sha != expected_encoder_sha.lower():
        raise ValueError(
            f"Candidate head encoder_sha256 mismatch: expected {expected_encoder_sha}, got {head_enc_sha}"
        )

    head_manifest_sha = str(
        head_params.get("dataset_manifest_sha256")
        or head_params.get("source_manifest_sha256")
        or ""
    ).lower()
    if not head_manifest_sha or len(head_manifest_sha) != 64:
        raise ValueError(
            f"Candidate head dataset_manifest_sha256 missing or invalid: {head_manifest_sha!r}"
        )
    if head_manifest_sha != sum_man_sha:
        raise ValueError(
            f"Candidate head manifest SHA256 mismatch: head has {head_manifest_sha}, summary has {sum_man_sha}"
        )

    # Require referenced dataset manifest in summary provenance and verify SHA
    cand_dataset_path_str = prov.get("datasetPath") or prov.get("manifestPath")
    if not cand_dataset_path_str or not isinstance(cand_dataset_path_str, str) or not cand_dataset_path_str.strip():
        raise ValueError(
            "Candidate summary provenance missing required 'datasetPath' or 'manifestPath' referencing dataset manifest"
        )

    root_res = project_root.resolve()
    cand_p = Path(cand_dataset_path_str.strip())
    if cand_p.is_absolute():
        try:
            resolved_cand_p = cand_p.resolve()
            resolved_cand_p.relative_to(root_res)
        except ValueError:
            raise ValueError(
                f"Candidate dataset path is foreign/unbounded outside project root ({root_res}): {cand_p}"
            )
    else:
        try:
            resolved_cand_p = resolve_bounded_path(root_res, cand_p)
        except ValueError as e:
            raise ValueError(f"Candidate dataset path is invalid or escaping project root: {e}")

    if resolved_cand_p.is_file():
        cand_man_path = resolved_cand_p
    elif resolved_cand_p.is_dir():
        cand_man_path = resolved_cand_p / "manifest.json"
        if not cand_man_path.is_file():
            alt_man = resolved_cand_p / "reports" / "split_manifest.json"
            if alt_man.is_file():
                cand_man_path = alt_man
            else:
                raise FileNotFoundError(
                    f"Referenced dataset manifest not found in directory: {resolved_cand_p}"
                )
    else:
        raise FileNotFoundError(f"Referenced dataset path does not exist: {resolved_cand_p}")

    actual_man_bytes = cand_man_path.read_bytes()
    actual_man_sha = hashlib.sha256(actual_man_bytes).hexdigest().lower()
    if actual_man_sha != sum_man_sha:
        raise ValueError(
            f"Dataset manifest SHA256 mismatch on disk: expected {sum_man_sha}, got {actual_man_sha} ({cand_man_path})"
        )

    # Validate selected-crops.json
    sel_crops_data = validate_selected_crops(cand_dir, sum_man_sha)

    val_eval = summary.get("valEvaluation", {})
    if not isinstance(val_eval, dict):
        raise ValueError("Candidate summary valEvaluation must be a dict")

    min_group = val_eval.get("minimumGrouping", {})
    med_group = val_eval.get("medianGrouping", {})
    if not isinstance(min_group, dict) or not isinstance(med_group, dict):
        raise ValueError("valEvaluation minimumGrouping and medianGrouping must be dicts")

    thresh_min = min_group.get("chosenThreshold")
    thresh_med = med_group.get("chosenThreshold")

    for name, t in (("minimumGrouping", thresh_min), ("medianGrouping", thresh_med)):
        if (
            isinstance(t, bool)
            or not isinstance(t, (int, float))
            or not math.isfinite(t)
            or not (0.0 <= float(t) <= 1.0)
        ):
            raise ValueError(f"Candidate {name} chosenThreshold must be in [0.0, 1.0], got: {t!r}")

    return head_params, summary, progress, sel_crops_data, float(thresh_min), float(thresh_med)


def score_case_detailed(
    case: dict[str, Any],
    detections: list[dict[str, Any]],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Score detections against annotation case and compute unambiguous class breakdowns."""
    base_score = score_case(case, detections, iou_threshold=iou_threshold)
    objects = case.get("objects", [])

    located_map = match_objects(objects, detections, threshold=iou_threshold)
    classified_map = match_objects(objects, detections, threshold=iou_threshold, require_class=True)

    c0_rev = sum(1 for o in objects if o.get("classId") == 0)
    c0_loc = sum(1 for o in objects if o.get("classId") == 0 and o.get("id") in located_map)
    c0_cor = sum(1 for o in objects if o.get("classId") == 0 and o.get("id") in classified_map)

    c1_rev = sum(1 for o in objects if o.get("classId") == 1)
    c1_loc = sum(1 for o in objects if o.get("classId") == 1 and o.get("id") in located_map)
    c1_cor = sum(1 for o in objects if o.get("classId") == 1 and o.get("id") in classified_map)

    base_score["classBreakdown"] = {
        "class0_hardhat": {
            "reviewed": c0_rev,
            "located": c0_loc,
            "correctLocationAndClass": c0_cor,
        },
        "class1_person": {
            "reviewed": c1_rev,
            "located": c1_loc,
            "correctLocationAndClass": c1_cor,
        },
    }
    return base_score


def validate_raw_cohort(
    raw_path: Path,
    ann_path: Path,
    project_root: Path = ROOT,
    training_isolation: dict[str, set[str]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    """Validate raw JSON and annotation JSON schemas, parities, and image files.

    Returns (raw_data, ann_data, verified_image_hashes).
    """
    raw_file = raw_path.resolve()
    ann_file = ann_path.resolve()

    if not raw_file.is_file():
        raise FileNotFoundError(f"Raw input file not found: {raw_file}")
    if not ann_file.is_file():
        raise FileNotFoundError(f"Annotation file not found: {ann_file}")

    raw_data = json.loads(raw_file.read_text(encoding="utf-8"))
    ann_data = json.loads(ann_file.read_text(encoding="utf-8"))

    if not isinstance(raw_data, dict):
        raise ValueError("Raw JSON root must be a dict")
    if not isinstance(ann_data, dict):
        raise ValueError("Annotation JSON root must be a dict")

    if raw_data.get("state") != "completed":
        raise ValueError(f"Raw input state must be 'completed', got {raw_data.get('state')!r}")

    archive_conf = raw_data.get("confidence", 0.35)
    if (
        isinstance(archive_conf, bool)
        or not isinstance(archive_conf, (int, float))
        or not math.isfinite(archive_conf)
        or not (0.0 <= float(archive_conf) <= 1.0)
    ):
        raise ValueError(f"Raw archive confidence must be in [0.0, 1.0], got {archive_conf!r}")
    archive_conf = float(archive_conf)

    rows = raw_data.get("rows")
    if not isinstance(rows, list) or len(rows) == 0:
        raise ValueError("Raw input must contain a non-empty 'rows' list")

    ann_cases = ann_data.get("cases")
    if not isinstance(ann_cases, dict) or len(ann_cases) == 0:
        raise ValueError("Annotation JSON must contain a non-empty 'cases' dict")

    cases_by_model: dict[str, set[str]] = {}
    seen_pairs: set[tuple[str, str]] = set()

    verified_image_hashes: dict[str, str] = {}

    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Row {idx} must be a dict")

        case_id = row.get("case")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"Row {idx} missing valid 'case'")

        model = row.get("model")
        if model not in ("yolov8", "yolo11"):
            raise ValueError(f"Row {idx} model must be 'yolov8' or 'yolo11', got {model!r}")

        pair = (case_id, model)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate (case, model) pair in raw rows: {pair}")
        seen_pairs.add(pair)
        cases_by_model.setdefault(case_id, set()).add(model)

        status = row.get("status")
        if status != 200:
            raise ValueError(f"Row {idx} status must be 200, got {status!r}")

        # Annotation case check
        if case_id not in ann_cases:
            raise ValueError(
                f"Raw input contains extra case(s) not in annotations: [{case_id!r}]"
            )

        ann_case = ann_cases[case_id]
        if not isinstance(ann_case, dict):
            raise ValueError(f"Annotation case '{case_id}' must be a dict")

        img_rel = row.get("input")
        if not isinstance(img_rel, str) or not img_rel.strip():
            raise ValueError(f"Row {idx} missing 'input' path")

        ann_img_rel = ann_case.get("image")
        if ann_img_rel != img_rel:
            raise ValueError(
                f"Image path mismatch for case '{case_id}': raw has '{img_rel}', annotation has '{ann_img_rel}'"
            )

        # Check Test isolation and challenge-into-train isolation
        img_path = resolve_bounded_path(project_root, img_rel)
        rel_parts = [p.lower() for p in img_path.relative_to(project_root.resolve()).parts]
        if "test" in rel_parts[:-1]:
            raise ValueError(f"Image path {img_rel} is located inside Test split directory")

        input_sha = str(row.get("inputSha256", "")).lower()
        if len(input_sha) != 64:
            raise ValueError(f"Row {idx} invalid inputSha256: {input_sha!r}")

        ann_sha = str(ann_case.get("inputSha256", "")).lower()
        if ann_sha != input_sha:
            raise ValueError(
                f"inputSha256 mismatch for case '{case_id}': raw has {input_sha}, annotation has {ann_sha}"
            )

        if training_isolation:
            rel_norm = img_rel.replace("\\", "/").strip().lower()
            if rel_norm in training_isolation["rels"]:
                raise ValueError(
                    f"Image '{img_rel}' violates challenge-into-train isolation: Challenge image matches training crop relative path"
                )
            if img_path.name.lower() in training_isolation["names"]:
                raise ValueError(
                    f"Image '{img_rel}' violates challenge-into-train isolation: Challenge image filename matches training crop filename"
                )
            if input_sha in training_isolation["shas"]:
                raise ValueError(
                    f"Image '{img_rel}' violates challenge-into-train isolation: Challenge image SHA-256 matches training crop"
                )

        # Verify actual image bytes and dimensions on disk (once per unique image path)
        if img_rel not in verified_image_hashes:
            if not img_path.is_file():
                raise FileNotFoundError(f"Image file not found: {img_path}")
            raw_img_bytes = img_path.read_bytes()
            actual_sha = hashlib.sha256(raw_img_bytes).hexdigest().lower()
            if actual_sha != input_sha:
                raise ValueError(
                    f"Actual image SHA256 mismatch for '{img_rel}': expected {input_sha}, got {actual_sha}"
                )
            if training_isolation and actual_sha in training_isolation["shas"]:
                raise ValueError(
                    f"Image '{img_rel}' violates challenge-into-train isolation: Challenge image SHA-256 matches training crop"
                )
            with Image.open(io.BytesIO(raw_img_bytes)) as probe_im:
                act_w, act_h = probe_im.size
            exp_w = ann_case.get("width")
            exp_h = ann_case.get("height")
            if act_w != exp_w or act_h != exp_h:
                raise ValueError(
                    f"Image dimension mismatch for '{img_rel}': disk has ({act_w}, {act_h}), annotation has ({exp_w}, {exp_h})"
                )
            verified_image_hashes[img_rel] = actual_sha

        # Recompute response / UI count parity
        resp = row.get("response")
        if not isinstance(resp, dict):
            raise ValueError(f"Row {idx} missing 'response' dict")

        detections = resp.get("detections")
        if not isinstance(detections, list):
            raise ValueError(f"Row {idx} response missing 'detections' list")

        counts = resp.get("counts")
        if not isinstance(counts, dict):
            raise ValueError(f"Row {idx} response missing 'counts' dict")

        ui_counts = row.get("uiCounts")
        if not isinstance(ui_counts, dict):
            raise ValueError(f"Row {idx} missing 'uiCounts' dict")

        det_hat = 0
        det_person = 0
        img_w = int(ann_case["width"])
        img_h = int(ann_case["height"])

        for d_idx, det in enumerate(detections):
            if not isinstance(det, dict):
                raise ValueError(f"Detection {d_idx} in row {idx} must be a dict")
            cid = validate_class_id(det.get("classId"), context=f"Detection {d_idx} in case '{case_id}'")
            box = validate_box(det.get("box"), context=f"Detection {d_idx} in case '{case_id}'")

            # Check box within image boundaries
            if box[0] < 0 or box[1] < 0 or box[2] > img_w or box[3] > img_h:
                raise ValueError(
                    f"Detection {d_idx} in case '{case_id}' exceeds image bounds ({img_w}, {img_h}): {box}"
                )

            conf = det.get("confidence")
            if (
                isinstance(conf, bool)
                or not isinstance(conf, (int, float))
                or not math.isfinite(conf)
                or not (0.0 <= float(conf) <= 1.0)
            ):
                raise ValueError(f"Detection {d_idx} in case '{case_id}' invalid confidence: {conf!r}")

            # Confidence all retained >= archive confidence
            if float(conf) < archive_conf - 1e-6:
                raise ValueError(
                    f"Detection {d_idx} in case '{case_id}' confidence {conf} < archive confidence {archive_conf}"
                )

            if cid == 0:
                det_hat += 1
            else:
                det_person += 1

        if counts.get("hat") != det_hat or counts.get("person") != det_person:
            raise ValueError(
                f"Row {idx} ('{case_id}', '{model}') response counts mismatch: "
                f"counted hat={det_hat}, person={det_person}, response has {counts}"
            )

        if (
            ui_counts.get("hat") != det_hat
            or ui_counts.get("person") != det_person
            or ui_counts.get("total") != (det_hat + det_person)
        ):
            raise ValueError(
                f"Row {idx} ('{case_id}', '{model}') uiCounts mismatch: "
                f"counted total={det_hat + det_person}, uiCounts has {ui_counts}"
            )

        ui_parity = row.get("uiParity")
        ui_resp_parity = row.get("uiResponseParity")
        if ui_parity is not True and ui_resp_parity is not True:
            raise ValueError(
                f"Row {idx} ('{case_id}', '{model}') parity flag is not True (uiParity={ui_parity}, uiResponseParity={ui_resp_parity})"
            )

    # Validate both model/case pairs cover annotation cases exactly (no missing or extra cases)
    ann_case_set = set(ann_cases.keys())
    raw_case_set = set(cases_by_model.keys())

    missing_cases = ann_case_set - raw_case_set
    if missing_cases:
        raise ValueError(
            f"Raw input is missing case(s) present in annotations: {sorted(missing_cases)}"
        )

    extra_cases = raw_case_set - ann_case_set
    if extra_cases:
        raise ValueError(
            f"Raw input contains extra case(s) not in annotations: {sorted(extra_cases)}"
        )

    for case_id in sorted(ann_case_set):
        models = cases_by_model.get(case_id, set())
        if models != {"yolov8", "yolo11"}:
            missing_models = {"yolov8", "yolo11"} - models
            raise ValueError(
                f"Case '{case_id}' missing model: {sorted(missing_models)} (found {sorted(models)})"
            )

    return raw_data, ann_data, verified_image_hashes


def validate_crop_probabilities(
    probs: Any,
    expected_detection_count: int,
) -> list[float]:
    """Validate that predict_prob output has exactly len(detections)*3 finite probabilities in [0.0, 1.0].

    Rejects truncated or extra predictions, non-finite values, and invalid types.
    Handles empty detections safely (expected_detection_count=0 -> exactly 0 probabilities).
    """
    if (
        isinstance(expected_detection_count, bool)
        or not isinstance(expected_detection_count, int)
        or expected_detection_count < 0
    ):
        raise ValueError(
            f"expected_detection_count must be a non-negative integer, got {expected_detection_count!r}"
        )
    expected_prob_count = expected_detection_count * 3
    if not isinstance(probs, list):
        raise ValueError(f"predict_prob output must be a list, got {type(probs).__name__}")
    if len(probs) != expected_prob_count:
        raise ValueError(
            f"predict_prob returned {len(probs)} probabilities, expected exactly {expected_prob_count} "
            f"(3 per detection for {expected_detection_count} detections)"
        )
    clean_probs: list[float] = []
    for idx, p in enumerate(probs):
        if (
            isinstance(p, bool)
            or not isinstance(p, (int, float))
            or not math.isfinite(p)
            or not (0.0 <= float(p) <= 1.0)
        ):
            raise ValueError(
                f"predict_prob returned non-finite or out-of-range probability at index {idx}: {p!r}"
            )
        clean_probs.append(float(p))
    return clean_probs


def evaluate_cohort(
    raw_data: dict[str, Any],
    ann_data: dict[str, Any],
    head_params: dict[str, Any],
    thresh_min: float,
    thresh_med: float,
    encoder: Any,
    preprocess: Any,
    device: str,
    batch_size: int,
    project_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any], float]:
    """Execute fixed-box crop extraction and batch encoding.

    Returns (evaluated_rows, cohort_summary_aggregates, elapsed_latency).
    """
    weights = head_params["coefficients"]
    bias = head_params["bias"]
    ann_cases = ann_data["cases"]

    rows = raw_data["rows"]
    evaluated_rows: list[dict[str, Any]] = []

    # Cache opened RGB PIL images for multi-context crop extraction
    opened_images: dict[str, Image.Image] = {}

    t0 = time.perf_counter()

    for row in rows:
        case_id = row["case"]
        model = row["model"]
        ann_case = ann_cases[case_id]
        img_rel = row["input"]
        img_w = int(ann_case["width"])
        img_h = int(ann_case["height"])

        if img_rel not in opened_images:
            img_path = resolve_bounded_path(project_root, img_rel)
            raw_bytes = img_path.read_bytes()
            with Image.open(io.BytesIO(raw_bytes)) as im:
                opened_images[img_rel] = im.convert("RGB")

        source_img = opened_images[img_rel]
        baseline_dets = row["response"]["detections"]

        if not baseline_dets:
            # Validate predict_prob contract on empty detections (expects 0 probabilities)
            empty_features = torch.empty((0, len(weights)), dtype=torch.float32)
            raw_empty_probs = predict_prob(empty_features, weights, bias)
            validate_crop_probabilities(raw_empty_probs, 0)

            # Handle empty detection list safely
            baseline_score = score_case_detailed(ann_case, [], iou_threshold=0.5)
            min_score = score_case_detailed(ann_case, [], iou_threshold=0.5)
            med_score = score_case_detailed(ann_case, [], iou_threshold=0.5)

            evaluated_rows.append({
                "case": case_id,
                "model": model,
                "input": img_rel,
                "detectionCount": 0,
                "baselineDetections": [],
                "candidateDetectionsMinimum": [],
                "candidateDetectionsMedian": [],
                "classChangedMinimum": 0,
                "classChangedMedian": 0,
                "baselineScore": baseline_score,
                "candidateMinimumScore": min_score,
                "candidateMedianScore": med_score,
            })
            continue

        # Extract 3 crops per detection: exactly [0.0, 0.12, 0.25]
        crop_tensors: list[torch.Tensor] = []
        for det in baseline_dets:
            box = det["box"]
            for exp in CONTEXT_EXPANSIONS:
                crop_box = sanitize_box(box, img_w, img_h, min_side=1, crop_expansion=exp)
                if crop_box is None:
                    raise ValueError(f"Failed to sanitize crop for box {box} at expansion {exp}")
                crop_im = source_img.crop(crop_box)
                tensor = preprocess(crop_im)
                crop_tensors.append(tensor)

        # Batch encode crops
        all_features_list: list[torch.Tensor] = []
        with torch.inference_mode():
            for i in range(0, len(crop_tensors), batch_size):
                batch = torch.stack(crop_tensors[i : i + batch_size]).to(device)
                feats = encoder.encode_image(batch)
                if not torch.all(torch.isfinite(feats)):
                    raise ValueError("Non-finite features produced by CLIP encoder")
                norms = torch.norm(feats, p=2, dim=-1, keepdim=True)
                if torch.any(norms <= 1e-7) or not torch.all(torch.isfinite(norms)):
                    raise ValueError("Zero or non-finite norm produced by CLIP encoder")
                feats = feats / norms
                all_features_list.append(feats.cpu())

        all_features = torch.cat(all_features_list, dim=0)
        raw_probs = predict_prob(all_features, weights, bias)
        probs = validate_crop_probabilities(raw_probs, len(baseline_dets))

        cand_dets_min: list[dict[str, Any]] = []
        cand_dets_med: list[dict[str, Any]] = []

        for d_idx, det in enumerate(baseline_dets):
            p0 = probs[d_idx * 3]
            p12 = probs[d_idx * 3 + 1]
            p25 = probs[d_idx * 3 + 2]

            p_min = min(p0, p12, p25)
            # Lower median: for 3 elements, middle is index 1
            s_p = sorted([p0, p12, p25])
            p_med = s_p[1]

            orig_box = list(det["box"])
            orig_conf = float(det["confidence"])
            orig_cid = int(det["classId"])

            # minimumGrouping
            cid_min = 0 if p_min >= thresh_min else 1
            lbl_min = "hat" if cid_min == 0 else "person"
            c_det_min = copy.deepcopy(det)
            c_det_min["classId"] = cid_min
            c_det_min["label"] = lbl_min
            c_det_min["box"] = orig_box
            c_det_min["confidence"] = orig_conf
            c_det_min["rawClassId"] = orig_cid
            c_det_min["rawConfidence"] = orig_conf
            c_det_min["semanticCandidate"] = {
                "mode": "minimumGrouping",
                "threshold": thresh_min,
                "pHardhat": p_min,
                "probsByContext": {"0.0": p0, "0.12": p12, "0.25": p25},
                "predictedClassId": cid_min,
                "predictedLabel": lbl_min,
                "origin": "v11_context_head",
            }
            cand_dets_min.append(c_det_min)

            # medianGrouping
            cid_med = 0 if p_med >= thresh_med else 1
            lbl_med = "hat" if cid_med == 0 else "person"
            c_det_med = copy.deepcopy(det)
            c_det_med["classId"] = cid_med
            c_det_med["label"] = lbl_med
            c_det_med["box"] = orig_box
            c_det_med["confidence"] = orig_conf
            c_det_med["rawClassId"] = orig_cid
            c_det_med["rawConfidence"] = orig_conf
            c_det_med["semanticCandidate"] = {
                "mode": "medianGrouping",
                "threshold": thresh_med,
                "pHardhat": p_med,
                "probsByContext": {"0.0": p0, "0.12": p12, "0.25": p25},
                "predictedClassId": cid_med,
                "predictedLabel": lbl_med,
                "origin": "v11_context_head",
            }
            cand_dets_med.append(c_det_med)

        # Strict fixed-box and confidence preservation verification
        if len(cand_dets_min) != len(baseline_dets) or len(cand_dets_med) != len(baseline_dets):
            raise ValueError(f"Detection count altered for case '{case_id}'")
        for orig, cm, cmed in zip(baseline_dets, cand_dets_min, cand_dets_med):
            if cm["box"] != orig["box"] or cmed["box"] != orig["box"]:
                raise ValueError(f"Box coordinates mutated for case '{case_id}'")
            if cm["confidence"] != orig["confidence"] or cmed["confidence"] != orig["confidence"]:
                raise ValueError(f"Detector confidence mutated for case '{case_id}'")

        class_changed_min = sum(
            1 for b, c in zip(baseline_dets, cand_dets_min) if b["classId"] != c["classId"]
        )
        class_changed_med = sum(
            1 for b, c in zip(baseline_dets, cand_dets_med) if b["classId"] != c["classId"]
        )

        baseline_score = score_case_detailed(ann_case, baseline_dets, iou_threshold=0.5)
        min_score = score_case_detailed(ann_case, cand_dets_min, iou_threshold=0.5)
        med_score = score_case_detailed(ann_case, cand_dets_med, iou_threshold=0.5)

        evaluated_rows.append({
            "case": case_id,
            "model": model,
            "input": img_rel,
            "detectionCount": len(baseline_dets),
            "baselineDetections": baseline_dets,
            "candidateDetectionsMinimum": cand_dets_min,
            "candidateDetectionsMedian": cand_dets_med,
            "classChangedMinimum": class_changed_min,
            "classChangedMedian": class_changed_med,
            "baselineScore": baseline_score,
            "candidateMinimumScore": min_score,
            "candidateMedianScore": med_score,
        })

    elapsed_latency = time.perf_counter() - t0

    for im in opened_images.values():
        im.close()

    return evaluated_rows, compute_cohort_aggregates(evaluated_rows), elapsed_latency


def aggregate_score_list(score_items: list[tuple[dict[str, Any], int]]) -> dict[str, Any]:
    """Sum metrics across scored case items: list of (score_dict, class_changed_count)."""
    rev_total = 0
    loc_total = 0
    cor_total = 0
    neg_hits_total = 0
    changed_total = 0

    c0_rev = 0
    c0_loc = 0
    c0_cor = 0

    c1_rev = 0
    c1_loc = 0
    c1_cor = 0

    for sc, changed in score_items:
        rev_total += sc.get("reviewedObjects", 0)
        loc_total += sc.get("locatedReviewedObjects", 0)
        cor_total += sc.get("correctlyClassifiedReviewedObjects", 0)
        neg_hits_total += len(sc.get("negativeRegionHits", []))
        changed_total += changed

        cb = sc.get("classBreakdown", {})
        cb0 = cb.get("class0_hardhat", {})
        cb1 = cb.get("class1_person", {})

        c0_rev += cb0.get("reviewed", 0)
        c0_loc += cb0.get("located", 0)
        c0_cor += cb0.get("correctLocationAndClass", 0)

        c1_rev += cb1.get("reviewed", 0)
        c1_loc += cb1.get("located", 0)
        c1_cor += cb1.get("correctLocationAndClass", 0)

    return {
        "reviewedObjects": rev_total,
        "locatedReviewedObjects": loc_total,
        "correctLocationAndClass": cor_total,
        "negativeRegionHits": neg_hits_total,
        "classChanged": changed_total,
        "class0_hardhat": {
            "reviewed": c0_rev,
            "located": c0_loc,
            "correctLocationAndClass": c0_cor,
        },
        "class1_person": {
            "reviewed": c1_rev,
            "located": c1_loc,
            "correctLocationAndClass": c1_cor,
        },
    }


def compute_cohort_aggregates(evaluated_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute separate cohort/model/mode aggregates."""
    by_model: dict[str, list[dict[str, Any]]] = {"yolov8": [], "yolo11": []}
    for r in evaluated_rows:
        by_model.setdefault(r["model"], []).append(r)

    aggregates: dict[str, Any] = {}

    for model_name in ("yolov8", "yolo11"):
        m_rows = by_model.get(model_name, [])
        aggregates[model_name] = {
            "baseline": aggregate_score_list([(r["baselineScore"], 0) for r in m_rows]),
            "minimumGrouping": aggregate_score_list(
                [(r["candidateMinimumScore"], r["classChangedMinimum"]) for r in m_rows]
            ),
            "medianGrouping": aggregate_score_list(
                [(r["candidateMedianScore"], r["classChangedMedian"]) for r in m_rows]
            ),
        }

    aggregates["combinedModels"] = {
        "baseline": aggregate_score_list([(r["baselineScore"], 0) for r in evaluated_rows]),
        "minimumGrouping": aggregate_score_list(
            [(r["candidateMinimumScore"], r["classChangedMinimum"]) for r in evaluated_rows]
        ),
        "medianGrouping": aggregate_score_list(
            [(r["candidateMedianScore"], r["classChangedMedian"]) for r in evaluated_rows]
        ),
    }

    return aggregates


def run_candidate_evaluation(
    candidate_dir: Path,
    cohorts: list[tuple[Path, Path]],
    output_path: Path,
    device: str = "cpu",
    batch_size: int = 16,
    project_root: Path = ROOT,
    encoder: Any | None = None,
    preprocess: Any | None = None,
) -> dict[str, Any]:
    """Full offline paired evaluation pipeline."""
    norm_dev = normalize_device(device)
    out_file = validate_output_file(output_path, project_root)

    # Hashes before run
    active_models_path = project_root / "backend" / "models" / "active.json"
    verifier_cfg_path = project_root / "backend" / "verifier" / "config.json"
    active_sha_before = compute_sha256(active_models_path) if active_models_path.is_file() else None
    verifier_sha_before = compute_sha256(verifier_cfg_path) if verifier_cfg_path.is_file() else None

    # Load and validate candidate artifacts
    head_params, summary, progress, sel_crops_data, thresh_min, thresh_med = validate_candidate_artifacts(
        candidate_dir, project_root
    )

    # Extract training isolation entries from selected-crops.json
    training_isolation = extract_training_isolation_entries(sel_crops_data)

    # Validate raw cohorts
    validated_cohorts: list[dict[str, Any]] = []
    cohort_hashes_before: list[dict[str, str]] = []

    for c_idx, (r_path, a_path) in enumerate(cohorts):
        r_sha = compute_sha256(r_path)
        a_sha = compute_sha256(a_path)
        cohort_hashes_before.append({
            "cohortIndex": c_idx,
            "rawPath": str(r_path),
            "rawSha256": r_sha,
            "annotationPath": str(a_path),
            "annotationSha256": a_sha,
        })
        raw_data, ann_data, img_hashes = validate_raw_cohort(
            r_path, a_path, project_root=project_root, training_isolation=training_isolation
        )
        validated_cohorts.append({
            "index": c_idx,
            "rawPath": str(r_path),
            "annotationPath": str(a_path),
            "rawData": raw_data,
            "annData": ann_data,
            "imageHashes": img_hashes,
        })

    # Load encoder under gpu_lease
    loaded_encoder_sha = EXPECTED_CLIP_SHA256
    with gpu_lease(norm_dev):
        torch.set_num_threads(4)
        if encoder is None or preprocess is None:
            encoder, preprocess, loaded_encoder_sha, _ = load_clip_encoder(
                project_root, device=norm_dev
            )

        if loaded_encoder_sha.lower() != EXPECTED_CLIP_SHA256.lower():
            raise ValueError("Loaded encoder SHA256 mismatch against expected official CLIP hash")

        all_cohort_results: list[dict[str, Any]] = []
        total_eval_rows: list[dict[str, Any]] = []
        total_latency = 0.0

        for c_info in validated_cohorts:
            c_rows, c_aggs, c_lat = evaluate_cohort(
                raw_data=c_info["rawData"],
                ann_data=c_info["annData"],
                head_params=head_params,
                thresh_min=thresh_min,
                thresh_med=thresh_med,
                encoder=encoder,
                preprocess=preprocess,
                device=norm_dev,
                batch_size=batch_size,
                project_root=project_root,
            )
            total_latency += c_lat
            total_eval_rows.extend(c_rows)
            all_cohort_results.append({
                "cohortIndex": c_info["index"],
                "rawPath": c_info["rawPath"],
                "annotationPath": c_info["annotationPath"],
                "processingLatencySeconds": round(c_lat, 4),
                "aggregates": c_aggs,
                "rows": c_rows,
            })

    # Overall aggregates across all cohorts
    overall_aggregates = compute_cohort_aggregates(total_eval_rows)

    # Verify hashes after run
    active_sha_after = compute_sha256(active_models_path) if active_models_path.is_file() else None
    verifier_sha_after = compute_sha256(verifier_cfg_path) if verifier_cfg_path.is_file() else None
    if active_sha_before != active_sha_after:
        raise RuntimeError("active.json was mutated during candidate evaluation!")
    if verifier_sha_before != verifier_sha_after:
        raise RuntimeError("verifier config.json was mutated during candidate evaluation!")

    for c_h in cohort_hashes_before:
        curr_r_sha = compute_sha256(Path(c_h["rawPath"]))
        curr_a_sha = compute_sha256(Path(c_h["annotationPath"]))
        if curr_r_sha != c_h["rawSha256"]:
            raise RuntimeError(f"Raw input file mutated: {c_h['rawPath']}")
        if curr_a_sha != c_h["annotationSha256"]:
            raise RuntimeError(f"Annotation file mutated: {c_h['annotationPath']}")

    output_payload: dict[str, Any] = {
        "metadata": {
            "evaluatedAt": datetime.now(timezone.utc).isoformat(),
            "candidateDir": str(candidate_dir.resolve()),
            "outputPath": str(out_file.resolve()),
            "device": norm_dev,
            "batchSize": batch_size,
            "noServingActivation": True,
            "noTestOpened": True,
            "fixedBoxesPreserved": True,
            "torchThreads": 4,
        },
        "provenance": {
            "candidate": {
                "headSha256": compute_sha256(candidate_dir / "head.json"),
                "summarySha256": compute_sha256(candidate_dir / "summary.json"),
                "progressSha256": compute_sha256(candidate_dir / "progress.json"),
                "selectedCropsSha256": compute_sha256(candidate_dir / "selected-crops.json"),
                "minimumGroupingThreshold": thresh_min,
                "medianGroupingThreshold": thresh_med,
                "encoderSha256": loaded_encoder_sha,
                "manifestSha256": summary.get("provenance", {}).get("manifestSha256"),
            },
            "system": {
                "activeModelsSha256": active_sha_after,
                "verifierConfigSha256": verifier_sha_after,
            },
            "code": {
                "evaluateScriptSha256": compute_sha256(Path(__file__).resolve()),
            },
            "cohorts": cohort_hashes_before,
        },
        "limitations": [
            "Offline diagnostic on fixed detection boxes from archived browser responses only.",
            "Cannot recover heads missed by YOLO detectors; does not evaluate full end-to-end detection recall.",
            "Partial manually-reviewed regions only; cannot compute global false positive rates, precision, or mAP.",
            "No hyperparameter tuning or winner selection performed on challenge photos.",
            "No automatic serving activation or modification to user confidence thresholds.",
            "Processing latency measures classifier-only extra offline crop inference, not web serving latency or camera FPS.",
        ],
        "latency": {
            "classifierOnlyExtraOfflineProcessingLatencySeconds": round(total_latency, 4),
        },
        "overallAggregates": overall_aggregates,
        "cohorts": all_cohort_results,
    }

    atomic_json(out_file, output_payload)
    return output_payload


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser for evaluate_v11_context_candidate."""
    parser = argparse.ArgumentParser(
        description="Offline paired semantic classifier evaluation on fixed head boxes."
    )
    parser.add_argument(
        "--candidate-dir",
        type=Path,
        required=True,
        help="Path to candidate run directory containing head.json, summary.json, progress.json.",
    )
    parser.add_argument(
        "--cohort",
        nargs=2,
        action="append",
        required=True,
        metavar=("RAW_JSON", "ANNOTATION_JSON"),
        help="Repeatable cohort pair: RAW_JSON ANNOTATION_JSON",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Strict descendant of runs/ for output results.json (refuses overwrite).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Execution device: 'cpu' or GPU index (e.g. '0', 'cuda:0').",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size for crop encoding (default 16).",
    )
    return parser


def main() -> int:
    """CLI entrypoint for evaluate_v11_context_candidate."""
    parser = build_parser()
    args = parser.parse_args()

    cohort_pairs = [(Path(r), Path(a)) for r, a in args.cohort]

    run_candidate_evaluation(
        candidate_dir=args.candidate_dir,
        cohorts=cohort_pairs,
        output_path=args.output,
        device=args.device,
        batch_size=args.batch,
        project_root=ROOT,
    )
    print(f"Candidate evaluation completed successfully. Results saved to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
