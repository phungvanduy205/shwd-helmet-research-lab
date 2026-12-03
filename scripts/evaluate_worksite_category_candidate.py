"""Offline candidate evaluation of worksite headwear category negative gate.

Evaluates the hypothesis that adding matched-context negative headwear categories
(specifically conical_straw_hat and soft_wide_brim_work_hat) at context expansion 0.12
to the robust serving pipeline demotes non-construction headwear false alarms without
impairing confirmed hardhat detections.

Patches ONLY app.verify_serving_heads locally via an in-memory context manager.
Never writes active configurations, weights, or model registries.
Results represent local ground-truth crop and detection diagnostics on seen
development photos; does not claim global precision/recall or deployment readiness.
"""
from __future__ import annotations

import argparse
import copy
from contextlib import contextmanager
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Generator, Sequence

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import app as app_mod
from backend.head_cascade import match_detections_to_ground_truth
from backend.helmet_verifier import _get_clip_module
from backend.supervised_head import sanitize_box
from scripts.probe_worksite_headwear_prompts import (
    PROMPTS,
    encode_text_prototypes,
    resolve_image_path,
)

MODELS: list[str] = ["yolov8", "yolo11"]
PROBE_EXPANSION: float = 0.12
TARGET_NEGATIVE_CATEGORIES: tuple[str, str] = (
    "conical_straw_hat",
    "soft_wide_brim_work_hat",
)

LIMITATIONS: list[str] = [
    "Partial annotation: annotations support reviewed regions only, not complete scene ground truth.",
    "Seen development photos: evaluated on development photos, NOT the frozen independent Test split.",
    "Uncalibrated zero threshold: decision threshold explicitly 0.0 is an exploratory diagnostic margin, not production calibrated.",
    "Offline research only: this is an offline diagnostic candidate probe, not active in serving or deployed to production.",
    "Local GT matching: score_case reports local reviewed overlap at IoU 0.5 only; does not claim global precision or recall.",
]


def _compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_source_hashes(root: Path, annotations_path: Path) -> dict[str, str]:
    """Compute SHA256 digests of source files to guarantee stability before and after run."""
    files = {
        "annotations": annotations_path,
        "app": root / "backend" / "app.py",
        "small_head_profile": root / "backend" / "small_head_profile.py",
        "head_cascade": root / "backend" / "head_cascade.py",
        "helmet_verifier": root / "backend" / "helmet_verifier.py",
        "probe_prompts": root / "scripts" / "probe_worksite_headwear_prompts.py",
        "active_registry": root / "backend" / "models" / "active.json",
    }
    hashes: dict[str, str] = {}
    for name, p in files.items():
        if p.is_file():
            hashes[name] = _file_sha256(p)
        else:
            hashes[name] = "missing"
    return hashes


def score_case(
    detections: Sequence[dict[str, Any]],
    ground_truths: Sequence[dict[str, Any]],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Score detections against reviewed ground truth objects at IoU threshold."""
    return match_detections_to_ground_truth(detections, ground_truths, iou_threshold=iou_threshold)


@contextmanager
def patch_verify_serving_heads(wrapper_fn: Callable) -> Generator[None, None, None]:
    """Locally patch app_mod.verify_serving_heads in-memory during context execution."""
    original_fn = app_mod.verify_serving_heads
    app_mod.verify_serving_heads = wrapper_fn
    try:
        yield
    finally:
        app_mod.verify_serving_heads = original_fn


def make_candidate_wrapper(
    original_fn: Callable,
    cached_prototypes: dict[tuple[int, str], tuple[torch.Tensor, dict[str, torch.Tensor]]],
    evidence_collector: list[dict[str, Any]],
    demotions_counter: list[int],
    fallback_device: str = "cpu",
) -> Callable:
    """Construct wrapper around verify_serving_heads that evaluates worksite headwear gate."""

    def wrapper(
        verifier: Any,
        image: Image.Image,
        detections: list[dict[str, Any]],
        small_profile: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        # 1. Call original verify_serving_heads unchanged
        results = original_fn(verifier, image, detections, small_profile=small_profile)
        if len(results) != len(detections):
            raise ValueError(f"Length mismatch: {len(results)} results != {len(detections)} detections")

        # 2. Extract verifier resources
        encoder = getattr(verifier, "_model", None)
        preprocess = getattr(verifier, "_preprocess", None)
        dev = getattr(verifier, "_device", fallback_device)
        tokenize_fn = (
            getattr(verifier, "_tokenize_fn", None)
            or getattr(verifier, "_tokenize", None)
            or _get_clip_module(ROOT).tokenize
        )

        if encoder is None or preprocess is None:
            return results

        cache_key = (id(encoder), str(dev))
        if cache_key not in cached_prototypes:
            pos_p, neg_ps = encode_text_prototypes(encoder, tokenize_fn, str(dev))
            cached_prototypes[cache_key] = (pos_p, neg_ps)
        pos_proto, neg_protos = cached_prototypes[cache_key]

        conical_proto = neg_protos["conical_straw_hat"]
        brim_proto = neg_protos["soft_wide_brim_work_hat"]

        img_w, img_h = image.width, image.height

        # 3. For every original SOURCE class0 whose RESULT class0 and rawClassId0:
        for i, (source, result) in enumerate(zip(detections, results)):
            if not isinstance(source, dict) or not isinstance(result, dict):
                continue

            src_cid = source.get("classId")
            res_cid = result.get("classId")
            raw_cid = result.get("rawClassId", source.get("rawClassId"))

            # Only existing accepted hats
            if src_cid != 0 or res_cid != 0 or raw_cid != 0:
                continue

            s_box = source.get("box")
            if not isinstance(s_box, (list, tuple)) or len(s_box) != 4:
                continue

            try:
                coords = [float(v) for v in s_box]
            except (TypeError, ValueError):
                continue

            if not all(math.isfinite(v) for v in coords):
                continue

            # source box at expansion .12
            crop_box = sanitize_box(coords, img_w, img_h, min_side=1, crop_expansion=PROBE_EXPANSION)
            if crop_box is None:
                continue

            crop_img = image.crop(crop_box)
            if crop_img.mode != "RGB":
                crop_img = crop_img.convert("RGB")

            tensor = preprocess(crop_img).unsqueeze(0).to(dev)
            with torch.inference_mode():
                feat = encoder.encode_image(tensor).float()
                if not torch.all(torch.isfinite(feat)):
                    raise ValueError("CLIP image encoder produced non-finite feature")
                norm = feat.norm(dim=-1, keepdim=True)
                if norm.item() == 0 or not math.isfinite(norm.item()):
                    raise ValueError("CLIP image feature norm is zero or non-finite")
                feat_l2 = feat / norm

                pos_cos = float(torch.matmul(feat_l2, pos_proto.T).item())
                conical_cos = float(torch.matmul(feat_l2, conical_proto.T).item())
                brim_cos = float(torch.matmul(feat_l2, brim_proto.T).item())

            conical_margin = pos_cos - conical_cos
            brim_margin = pos_cos - brim_cos
            should_demote = bool(conical_margin < 0.0 or brim_margin < 0.0)

            evidence_item = {
                "detectionIndex": i,
                "sourceBox": coords,
                "cropBox": list(crop_box),
                "expansion": PROBE_EXPANSION,
                "positiveCosine": round(pos_cos, 6),
                "categoryCosines": {
                    "conical_straw_hat": round(conical_cos, 6),
                    "soft_wide_brim_work_hat": round(brim_cos, 6),
                },
                "categoryMargins": {
                    "conical_straw_hat": round(conical_margin, 6),
                    "soft_wide_brim_work_hat": round(brim_margin, 6),
                },
                "threshold": 0.0,
                "demoted": should_demote,
            }
            evidence_collector.append(evidence_item)

            if should_demote:
                demotions_counter[0] += 1
                result["classId"] = 1
                result["label"] = "person"
                # Keep original rawConfidence, rawClassId, geometry
                result["rawConfidence"] = source.get("rawConfidence", result.get("rawConfidence"))
                result["rawClassId"] = 0
                v_dict = copy.deepcopy(result.get("verification") or {})
                v_dict["status"] = "rejected"
                v_dict["reason"] = "non_construction_work_hat"
                v_dict["candidateWorksiteGate"] = {
                    "status": "rejected",
                    "reason": "non_construction_work_hat",
                    "threshold": 0.0,
                    "exploratory": True,
                    "categoryMargins": {
                        "conical_straw_hat": round(conical_margin, 6),
                        "soft_wide_brim_work_hat": round(brim_margin, 6),
                    },
                    "categoryCosines": {
                        "conical_straw_hat": round(conical_cos, 6),
                        "soft_wide_brim_work_hat": round(brim_cos, 6),
                    },
                    "positiveCosine": round(pos_cos, 6),
                    "expansion": PROBE_EXPANSION,
                }
                result["verification"] = v_dict

        return results

    return wrapper


def _append_journal(path: Path, entry: dict[str, Any]) -> None:
    line = json.dumps(entry, sort_keys=True) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()


def run_evaluation(
    annotations_path: Path,
    output_path: Path,
    device: str = "auto",
    confidence: float = 0.35,
) -> None:
    """Run offline evaluation of worksite headwear category candidate on detection pipeline."""
    if output_path.exists():
        raise FileExistsError(f"Output file already exists (refusing to overwrite): {output_path}")

    journal_path = output_path.with_name(f"{output_path.stem}.journal.jsonl")
    if journal_path.exists():
        raise FileExistsError(f"Journal file already exists (refusing to overwrite): {journal_path}")

    if not annotations_path.is_file():
        raise FileNotFoundError(f"Annotations file not found: {annotations_path}")

    # Set local inference device environment variable
    os.environ["SHWD_INFERENCE_DEVICE"] = str(device)

    ann_bytes = annotations_path.read_bytes()
    annotation_hash = _compute_sha256(ann_bytes)
    ann_data = json.loads(ann_bytes.decode("utf-8"))

    if not isinstance(ann_data, dict) or not isinstance(ann_data.get("cases"), dict) or not ann_data["cases"]:
        raise ValueError("Annotations must contain a non-empty cases mapping")
    cases: dict[str, dict[str, Any]] = ann_data["cases"]

    ann_dir = annotations_path.parent
    source_hashes_before = compute_source_hashes(ROOT, annotations_path)

    # Cache text prototypes across models/runs
    prototype_cache: dict[tuple[int, str], tuple[torch.Tensor, dict[str, torch.Tensor]]] = {}

    rows: list[dict[str, Any]] = []

    for model_key in MODELS:
        m_weight_path = app_mod.weight_path(model_key)
        m_weight_sha = _file_sha256(m_weight_path) if m_weight_path.is_file() else "missing"

        for case_idx, (case_id, case) in enumerate(cases.items()):
            if not isinstance(case, dict):
                continue

            raw_img = case.get("image")
            if not isinstance(raw_img, str) or not raw_img.strip():
                continue

            img_path = resolve_image_path(raw_img, ann_dir)
            img_bytes = img_path.read_bytes()
            input_hash = _compute_sha256(img_bytes)

            # Extract ground-truth objects for reviewed GT scoring
            raw_objects = case.get("objects", [])
            gt_objects: list[dict[str, Any]] = []
            if isinstance(raw_objects, Sequence):
                for obj in raw_objects:
                    if not isinstance(obj, dict):
                        continue
                    cid = obj.get("classId", obj.get("class_id"))
                    if isinstance(cid, bool) or cid not in (0, 1):
                        continue
                    box = obj.get("box")
                    if not isinstance(box, (list, tuple)) or len(box) != 4:
                        continue
                    try:
                        coords = [float(v) for v in box]
                    except (TypeError, ValueError):
                        continue
                    if not all(math.isfinite(v) for v in coords):
                        continue
                    if coords[2] <= coords[0] or coords[3] <= coords[1]:
                        continue
                    gt_objects.append({
                        "id": obj.get("id", f"gt_{len(gt_objects)}"),
                        "classId": int(cid),
                        "box": coords,
                    })

            # Record running journal entry
            _append_journal(
                journal_path,
                {
                    "status": "running",
                    "model": model_key,
                    "caseId": str(case_id),
                    "timestamp": time.time(),
                },
            )

            # 1. Baseline Run: original unpatched app.infer
            t0 = time.perf_counter()
            baseline_resp = app_mod.infer(
                raw=img_bytes,
                key=model_key,
                confidence=float(confidence),
                pipeline="robust",
            )
            baseline_elapsed = time.perf_counter() - t0
            baseline_score = score_case(
                baseline_resp.get("detections", []),
                gt_objects,
                iou_threshold=0.5,
            )

            # 2. Candidate Run: patched verify_serving_heads with worksite gate
            evidence_collector: list[dict[str, Any]] = []
            demotions_counter: list[int] = [0]
            candidate_wrapper = make_candidate_wrapper(
                original_fn=app_mod.verify_serving_heads,
                cached_prototypes=prototype_cache,
                evidence_collector=evidence_collector,
                demotions_counter=demotions_counter,
                fallback_device=device if device != "auto" else "cpu",
            )

            t1 = time.perf_counter()
            with patch_verify_serving_heads(candidate_wrapper):
                candidate_resp = app_mod.infer(
                    raw=img_bytes,
                    key=model_key,
                    confidence=float(confidence),
                    pipeline="robust",
                )
            candidate_elapsed = time.perf_counter() - t1
            candidate_score = score_case(
                candidate_resp.get("detections", []),
                gt_objects,
                iou_threshold=0.5,
            )

            demotions_count = demotions_counter[0]

            row_entry = {
                "model": model_key,
                "caseId": str(case_id),
                "image": raw_img,
                "resolvedImagePath": str(img_path),
                "inputHash": input_hash,
                "modelWeightPath": str(m_weight_path),
                "modelWeightSha256": m_weight_sha,
                "pipeline": "robust",
                "confidence": float(confidence),
                "gtObjectsCount": len(gt_objects),
                "demotionsCount": demotions_count,
                "stageCounts": {
                    "baseline": {
                        "rawDetectionsCount": len(baseline_resp.get("rawDetections", [])),
                        "finalDetectionsCount": len(baseline_resp.get("detections", [])),
                        "counts": copy.deepcopy(baseline_resp.get("counts", {})),
                    },
                    "candidate": {
                        "rawDetectionsCount": len(candidate_resp.get("rawDetections", [])),
                        "finalDetectionsCount": len(candidate_resp.get("detections", [])),
                        "counts": copy.deepcopy(candidate_resp.get("counts", {})),
                        "demotionsCount": demotions_count,
                    },
                },
                "candidateCategoryEvidence": evidence_collector,
                "baseline": {
                    "elapsedSeconds": round(baseline_elapsed, 4),
                    "score": baseline_score,
                    "response": baseline_resp,
                },
                "candidate": {
                    "elapsedSeconds": round(candidate_elapsed, 4),
                    "score": candidate_score,
                    "response": candidate_resp,
                },
            }
            rows.append(row_entry)

            # Record completed journal entry
            _append_journal(
                journal_path,
                {
                    "status": "completed",
                    "model": model_key,
                    "caseId": str(case_id),
                    "timestamp": time.time(),
                    "demotionsCount": demotions_count,
                    "baselineCounts": baseline_resp.get("counts"),
                    "candidateCounts": candidate_resp.get("counts"),
                    "baselineMatchedCorrect": baseline_score.get("matched_correct_labels"),
                    "candidateMatchedCorrect": candidate_score.get("matched_correct_labels"),
                    "baselineFalseHardhats": baseline_score.get("false_hardhat_count"),
                    "candidateFalseHardhats": candidate_score.get("false_hardhat_count"),
                },
            )

    source_hashes_after = compute_source_hashes(ROOT, annotations_path)

    # Compute summary per model
    model_summaries: dict[str, Any] = {}
    for model_key in MODELS:
        m_rows = [r for r in rows if r["model"] == model_key]
        total_demotions = sum(r["demotionsCount"] for r in m_rows)
        b_correct = sum(r["baseline"]["score"].get("matched_correct_labels", 0) for r in m_rows)
        c_correct = sum(r["candidate"]["score"].get("matched_correct_labels", 0) for r in m_rows)
        b_false_hat = sum(r["baseline"]["score"].get("false_hardhat_count", 0) for r in m_rows)
        c_false_hat = sum(r["candidate"]["score"].get("false_hardhat_count", 0) for r in m_rows)
        b_hats = sum(r["baseline"]["response"].get("counts", {}).get("hat", 0) for r in m_rows)
        c_hats = sum(r["candidate"]["response"].get("counts", {}).get("hat", 0) for r in m_rows)
        b_persons = sum(r["baseline"]["response"].get("counts", {}).get("person", 0) for r in m_rows)
        c_persons = sum(r["candidate"]["response"].get("counts", {}).get("person", 0) for r in m_rows)

        model_summaries[model_key] = {
            "casesEvaluated": len(m_rows),
            "totalDemotions": total_demotions,
            "baselineCounts": {"hat": b_hats, "person": b_persons},
            "candidateCounts": {"hat": c_hats, "person": c_persons},
            "baselineMatchedCorrectLabels": b_correct,
            "candidateMatchedCorrectLabels": c_correct,
            "baselineFalseHardhatCount": b_false_hat,
            "candidateFalseHardhatCount": c_false_hat,
        }

    output_payload = {
        "protocol": "worksite-category-candidate-evaluation-v1",
        "provenance": {
            "annotationsPath": str(annotations_path.resolve()),
            "annotationHash": annotation_hash,
            "device": device,
            "confidence": float(confidence),
            "pipeline": "robust",
            "models": MODELS,
            "targetNegativeCategories": list(TARGET_NEGATIVE_CATEGORIES),
            "probeExpansion": PROBE_EXPANSION,
            "sourceHashesBefore": source_hashes_before,
            "sourceHashesAfter": source_hashes_after,
            "hashesStable": bool(source_hashes_before == source_hashes_after),
        },
        "limitations": LIMITATIONS,
        "summary": {
            "totalCases": len(cases),
            "modelsEvaluated": MODELS,
            "totalRows": len(rows),
            "modelSummaries": model_summaries,
        },
        "rows": rows,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline evaluation of worksite headwear category candidate on detection pipeline."
    )
    parser.add_argument("--annotations", required=True, type=Path, help="Path to input annotations JSON file")
    parser.add_argument("--output", required=True, type=Path, help="Path to output JSON file (must not exist)")
    parser.add_argument(
        "--device",
        default="auto",
        help="Device to use: auto, cpu, or CUDA device index (default: auto)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.35,
        help="Detection confidence threshold (default: 0.35)",
    )
    args = parser.parse_args()

    run_evaluation(
        annotations_path=args.annotations,
        output_path=args.output,
        device=args.device,
        confidence=args.confidence,
    )


if __name__ == "__main__":
    main()
