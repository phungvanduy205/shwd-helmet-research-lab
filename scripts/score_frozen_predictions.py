"""Score a hashed detector cache at one declared confidence, without inference."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.summarize_v11_cached_predictions import (
    check_path_protection, compute_iou, compute_metrics_for_subset, compute_sha256,
    evaluate_matches, load_and_validate_manifest, load_and_validate_predictions,
    load_and_validate_val_ground_truth,
)


def score_cache(dataset: Path, split: str, predictions: Path, confidence: float,
                expected_manifest_sha256: str) -> dict:
    if split not in ("val", "test"):
        raise ValueError("Only val/test splits are permitted")
    if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence) or not 0 < confidence <= 1):
        raise ValueError("Confidence must be finite and in (0, 1]")
    if expected_manifest_sha256 is None:
        raise ValueError("An explicit frozen manifest digest is required")
    dataset = Path(dataset).resolve()
    predictions = Path(predictions).resolve()
    manifest = dataset / "manifest.json"
    rows, manifest_sha = load_and_validate_manifest(
        manifest, enforce_counts=False, expected_manifest_sha256=expected_manifest_sha256,
    )
    selected = [row for row in rows if row["split"] == split]
    if not selected:
        raise ValueError(f"No images in selected split: {split}")
    # This existing strict loader is Val-specific. Adapt copies, never split files.
    images, _ = load_and_validate_val_ground_truth(
        [dict(row, split="val") for row in selected], dataset,
    )
    preds, prediction_sha = load_and_validate_predictions(predictions, images)
    gt_state, pred_state = evaluate_matches(images, preds, confidence)
    filtered = [p for p in preds if p["score"] >= confidence]
    metrics = compute_metrics_for_subset(list(images.values()), filtered, gt_state, pred_state)
    errors = {name: {key: 0 for key in (
        "background", "classConfusion", "duplicateOrCompeting",
    )} for name in ("hat", "person")}
    for pred in filtered:
        if pred_state[pred["orig_idx"]]["class_matched"]:
            continue
        overlaps = [gt for gt in images[pred["file_name"]]["annotations"]
                    if compute_iou(pred["bbox"], gt["bbox"]) >= .5]
        reason = ("background" if not overlaps else "duplicateOrCompeting"
                  if any(gt["category_id"] == pred["category_id"] for gt in overlaps)
                  else "classConfusion")
        errors[("hat", "person")[pred["category_id"] - 1]][reason] += 1
    for name, counts in errors.items():
        if sum(counts.values()) != metrics["per_class"][name]["fp"]:
            raise RuntimeError("False-positive partition does not match FP count")
    gt_count = metrics["localization"]["gt_count"]
    joint_tp = sum(v["tp"] for v in metrics["per_class"].values())
    if compute_sha256(manifest) != manifest_sha or compute_sha256(predictions) != prediction_sha:
        raise RuntimeError("Input changed during scoring")
    return {
        "split": split, "confidence": confidence, "matchingIoU": .5,
        "imageCount": len(images), "manifestSha256": manifest_sha,
        "predictionsSha256": prediction_sha, "metrics": metrics,
        "jointRecall": joint_tp / gt_count if gt_count else None,
        "unmatchedHatPredictions": metrics["per_class"]["hat"]["fp"],
        "falsePositivePartition": errors,
        "method": "Score-greedy one-to-one IoU>=0.5; original-pixel min(width,height) bins <16, [16,32), >=32.",
        "scope": "Cached raw detector predictions; not HTTP, camera or acceptance. Cache completeness requires evaluation-run evidence. Background means no annotated-head overlap at IoU>=0.5, not semantic proof.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--confidence", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    check_path_protection(args.output, args.dataset, args.predictions, args.dataset / "manifest.json")
    report = score_cache(args.dataset, args.split, args.predictions, args.confidence, args.manifest_sha256)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(json.dumps({"output": str(args.output), "metrics": report["metrics"]["per_class"],
                      "localization": report["metrics"]["localization"]}, allow_nan=False))


if __name__ == "__main__":
    main()
