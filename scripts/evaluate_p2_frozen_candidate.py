"""Matched frozen Val and real HTTP gate for an inactive P2 checkpoint."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import time

from scripts.evaluate_smallhead_hard_cases import run_http, summarize_rows
from scripts.evaluate_smallhead_pilot_val import fixed_predictions
from scripts.render_smallhead_expansion_review import sha
from scripts.score_frozen_predictions import score_cache

ROOT = Path(__file__).resolve().parents[1]


def completed_checkpoint(candidate: Path) -> dict:
    candidate = candidate.resolve()
    path = candidate.parent.parent / "metadata.json"
    if not path.is_file():
        raise ValueError("Completed training metadata is required")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if (metadata.get("status") != "completed" or metadata.get("completed") is not True
            or metadata.get("testEvaluated") is not False
            or metadata.get("architecture") != "yolov8-p2"
            or candidate != Path(metadata.get("weights", "")).resolve()
            or not candidate.is_file() or sha(candidate) != metadata.get("weightsSha256")):
        raise ValueError("Candidate must be the completed, hash-bound inactive P2 checkpoint")
    return metadata


def target_status(metrics: dict) -> dict:
    per_class = {}
    for name in ("hat", "person"):
        values = metrics.get("per_class", {}).get(name, {})
        precision, recall = values.get("precision"), values.get("recall")
        known = all(isinstance(value, (int, float)) and not isinstance(value, bool)
                    and math.isfinite(value) and 0 <= value <= 1 for value in (precision, recall))
        per_class[name] = {"precision": precision, "recall": recall,
                           "met": precision >= .92 and recall >= .89 if known else None}
    met = [item["met"] for item in per_class.values()]
    return {"precisionMinimum": .92, "recallMinimum": .89, "perClass": per_class,
            "allClassesMet": False if False in met else None if None in met else True,
            "scope": "Raw frozen Val target only; HTTP and new-scene acceptance remain separate.",
            "activationApproved": False}


def hard_gate(baseline_rows: list[dict], candidate_rows: list[dict]) -> dict:
    reasons = []
    baseline = {row["case"]: row for row in baseline_rows}
    candidate = {row["case"]: row for row in candidate_rows}
    if (not baseline or set(baseline) != set(candidate) or "distant-workers" not in baseline
            or len(baseline) != len(baseline_rows) or len(candidate) != len(candidate_rows)):
        return {"passed": False, "reasons": ["incomplete_cohort"], "activationApproved": False}
    gains = []
    for name, before in baseline.items():
        after = candidate[name]
        old_score, new_score = before["score"], after["score"]
        gains.append(new_score["correctlyClassifiedReviewedObjects"] - old_score["correctlyClassifiedReviewedObjects"])
        if set(new_score["notCorrectlyClassifiedIds"]) - set(old_score["notCorrectlyClassifiedIds"]):
            reasons.append("previous_correct_head_lost")
        if len(new_score["negativeRegionHits"]) > len(old_score["negativeRegionHits"]):
            reasons.append("negative_region_hits_increased")
        if after.get("knownNoHatPassed") is False:
            reasons.append("known_false_hardhat_regression")
        if before.get("contractPassed") is not True or after.get("contractPassed") is not True:
            reasons.append("http_contract_failed")
    distant_gain = candidate["distant-workers"]["score"]["correctlyClassifiedReviewedObjects"] - baseline["distant-workers"]["score"]["correctlyClassifiedReviewedObjects"]
    if distant_gain < 3:
        reasons.append("distant_gain_below_three")
    if sum(gains) <= 0:
        reasons.append("no_aggregate_gain")
    return {"passed": not reasons, "reasons": sorted(set(reasons)),
            "distantCorrectGain": distant_gain, "totalCorrectGain": sum(gains),
            "activationApproved": False}


def run(candidate: Path, output: Path, guard="on", new_scenes: Path | None = None):
    candidate, output = candidate.resolve(), output.resolve()
    if not candidate.is_relative_to(ROOT) or not output.is_relative_to(ROOT) or output.exists():
        raise ValueError("Use an existing in-project checkpoint and new output")
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    training = completed_checkpoint(candidate)
    if new_scenes is not None:
        new_scenes = new_scenes.resolve()
        if not new_scenes.is_relative_to(ROOT) or not new_scenes.is_file():
            raise ValueError("Extra scene annotations must be an existing in-project file")
    registry_path = ROOT / "backend/models/active.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    dataset = ROOT / "datasets/shwd_reviewed_v11"
    manifest = dataset / "manifest.json"
    manifest_hash = sha(manifest)
    if manifest_hash != "fa9bada692f2020edb6de63d2ac2a95b781eba5e063797ce1c2707b01e4c545c":
        raise ValueError("Original frozen manifest changed")
    records = json.loads(manifest.read_text(encoding="utf-8"))
    paths = [(dataset / row["image"]).resolve() for row in records if row["split"] == "val"]
    expected_names = {path.name for path in paths}
    if len(paths) != 1500 or len(expected_names) != 1500:
        raise ValueError("Frozen Val coverage invalid")
    weights = {key: ROOT / registry["models"][key]["weights"] for key in ("yolov8", "yolo11")}
    weights["p2_candidate"] = candidate
    for key in ("yolov8", "yolo11"):
        if sha(weights[key]) != registry["models"][key]["sha256"]:
            raise ValueError("Active checkpoint identity mismatch")
    protected = {str(path): sha(path) for path in [manifest, registry_path, *weights.values(), candidate.parent.parent / "metadata.json"]}
    if new_scenes is not None:
        protected[str(new_scenes)] = sha(new_scenes)
    output.mkdir(parents=True)
    report = {"status": "running", "scope": "Frozen Val raw and reused partial-region HTTP development gate. Not independent Test, new-scene validation or activation.",
              "confidence": .35, "matchingIoU": .5, "imgsz": 960, "maxDet": 400,
              "testEvaluated": False, "activationApproved": False, "sourceHashes": protected,
              "models": {}, "training": training, "createdAt": datetime.now(timezone.utc).isoformat()}
    def save():
        (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    save()
    try:
        import torch
        from ultralytics import YOLO
        torch.set_num_threads(4)
        for name, checkpoint in weights.items():
            model = YOLO(str(checkpoint), task="detect")
            if model.names != {0: "hat", 1: "person"}:
                raise ValueError("Unexpected class mapping")
            seen, predictions = set(), []
            started = time.perf_counter()
            for result in model.predict(source=str(dataset / "images/val"), stream=True, device="0",
                                        imgsz=960, rect=False, conf=.35, iou=.7, max_det=400,
                                        save=False, verbose=False, batch=1):
                name_of_file = Path(result.path).name
                if name_of_file in seen or name_of_file not in expected_names:
                    raise ValueError("Duplicate or unexpected Val prediction")
                seen.add(name_of_file)
                predictions.extend(fixed_predictions(result))
                if len(seen) % 250 == 0:
                    print(json.dumps({"model": name, "valImages": len(seen), "total": len(paths)}), flush=True)
            if seen != expected_names:
                raise ValueError("Incomplete Val inference")
            cache = output / f"{name}-predictions.json"
            cache.write_text(json.dumps(predictions, allow_nan=False), encoding="utf-8")
            scored = score_cache(dataset, "val", cache, .35, manifest_hash)
            report["models"][name] = {"weights": str(checkpoint), "weightsSha256": sha(checkpoint),
                                      "wallSeconds": time.perf_counter() - started, "scored": scored,
                                      "rawValTarget": target_status(scored["metrics"]),
                                      "completedValImages": len(seen)}
            save()
            del result
            del model
            gc.collect()
            torch.cuda.empty_cache()
        # The existing HTTP evaluator routes through the yolo11 API slot.
        # The candidate is explicitly a YOLOv8-P2 checkpoint, not YOLO11.
        http = run_http({"baseline_yolo11": weights["yolo11"], "candidate_yolov8_p2": candidate},
                        ROOT / "docs/model-quality/expanded-hard-construction-20261105/audited-regions-with-dimensions-20261105.json",
                        output / "http-hard45", "0", {"SHWD_AMBIGUOUS_HAT_GUARD": guard})
        report["httpHardGate"] = hard_gate(http["models"]["baseline_yolo11"]["rows"],
                                           http["models"]["candidate_yolov8_p2"]["rows"])
        save()
        if new_scenes is not None:
            names = set(json.loads(new_scenes.read_text(encoding="utf-8"))["cases"])
            if not names:
                raise ValueError("Extra scene cohort is empty")
            extra = run_http({"baseline_yolov8": weights["yolov8"], "baseline_yolo11": weights["yolo11"],
                              "candidate_yolov8_p2": candidate}, new_scenes, output / "http-extra-scenes", "0",
                             {"SHWD_AMBIGUOUS_HAT_GUARD": guard})
            report["httpExtraScenes"] = {"annotations": str(new_scenes), "cohortCount": len(names),
                "scope": "Additional partial-region development scenes, not independent Test or global P/R.", "models": {}}
            for name, model_report in extra["models"].items():
                selected = [row for row in model_report["rows"] if row["case"] in names]
                if len(selected) != len(names) or {row["case"] for row in selected} != names:
                    raise ValueError("Incomplete extra-scene HTTP coverage")
                report["httpExtraScenes"]["models"][name] = {"summary": summarize_rows(selected),
                    "contractPassed": all(row["contractPassed"] for row in selected), "rows": selected}
        for path, digest in protected.items():
            if sha(Path(path)) != digest:
                raise ValueError(f"Protected input changed: {path}")
        report.update(status="completed", activeChanged=False)
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["updatedAt"] = datetime.now(timezone.utc).isoformat()
        save()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--guard", choices=("on", "off"), default="on")
    parser.add_argument("--new-scenes", type=Path, default=ROOT / "docs/model-quality/p2-extra-scenes-20261110/reviewed-regions.json")
    args = parser.parse_args()
    run(args.candidate, args.output, args.guard, args.new_scenes)
