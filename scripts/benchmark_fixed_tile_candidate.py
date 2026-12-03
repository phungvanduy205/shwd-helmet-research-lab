"""Paired, inactive full-frame versus fixed-tile probe on frozen development cases."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import time

from PIL import Image

from scripts.evaluate_smallhead_hard_cases import _detections, score_reviewed_case, summarize_rows
from scripts.render_smallhead_expansion_review import sha
from scripts.tiled_head_candidate import predict_tiled

ROOT = Path(__file__).resolve().parents[1]


def load_cases():
    paths = [ROOT / "docs/model-quality/expanded-hard-construction-20261105/audited-regions-with-dimensions-20261105.json",
             ROOT / "docs/model-quality/construction-regression-20261029/reviewed-regions.json",
             ROOT / "docs/model-quality/construction-regression-20261029/final-http-regression.json"]
    cases = {}
    for path in paths[:2]:
        cases.update(json.loads(path.read_text(encoding="utf-8"))["cases"])
    for row in json.loads(paths[2].read_text(encoding="utf-8"))["rows"]:
        if row["case"] not in cases:
            cases[row["case"]] = {"image": row["input"], "objects": [], "negativeRegions": [],
                                  "knownExpectedNoHat": row["case"] in ("cloth", "food-caps", "motorcycle", "notebook")}
    # Always execute the most relevant known scenes first, without changing
    # membership or using their scores to remove difficult images.
    cases = dict(sorted(cases.items(), key=lambda pair: (pair[0] not in ("distant-workers", "two-white-hardhats"), pair[0])))
    return cases, paths


def run(output: Path, model_keys=("yolov8", "yolo11"), known_only=False):
    output = output.resolve()
    if output.exists() or not output.is_relative_to(ROOT):
        raise ValueError("Output must be a new directory inside the project")
    cases, annotation_paths = load_cases()
    if known_only:
        cases = {key: case for key, case in cases.items() if key in ("distant-workers", "two-white-hardhats") or case.get("knownExpectedNoHat")}
    registry_path = ROOT / "backend/models/active.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    protected = [registry_path, *annotation_paths, *[ROOT / case["image"] for case in cases.values()]]
    for key in model_keys:
        protected.append(ROOT / registry["models"][key]["weights"])
    hashes = {path.relative_to(ROOT).as_posix(): sha(path) for path in protected}
    report = {"status": "running", "createdAt": datetime.now(timezone.utc).isoformat(),
              "scope": "Reused, partial-region DEVELOPMENT evidence; not global P/R, independent Test, HTTP or activation acceptance.",
              "protocol": {"confidence": .35, "discoveryConfidence": .05, "matchingIoU": .5,
                           "fullImgsz": 960, "tileImgsz": 960, "overlap": .25, "mergeIoU": .5},
              "sourceHashes": hashes, "sourceCodeHashes": {str(Path(__file__).relative_to(ROOT)): sha(Path(__file__)),
                        "scripts/tiled_head_candidate.py": sha(ROOT / "scripts/tiled_head_candidate.py")},
              "models": {}, "activeChanged": None, "accepted": False}
    output.mkdir(parents=True)

    def save():
        (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    save()
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "backend/ultralytics-settings"))
    from ultralytics import YOLO
    try:
        for key in model_keys:
            checkpoint = ROOT / registry["models"][key]["weights"]
            if sha(checkpoint) != registry["models"][key]["sha256"]:
                raise ValueError("Checkpoint does not match active registry")
            model = YOLO(str(checkpoint), task="detect")
            if model.names != {0: "hat", 1: "person"}:
                raise ValueError("Unexpected model classes")
            configs = {"full960": None, "tile320": 320, "tile512": 512, "tile640": 640}
            results = {config: {"rows": []} for config in configs}
            report["models"][key] = {"checkpoint": str(checkpoint.relative_to(ROOT)), "weightsSha256": sha(checkpoint), "variants": results}
            model.predict(Image.new("RGB", (64, 64)), device="0", imgsz=960, verbose=False)
            for name, case in cases.items():
                with Image.open(ROOT / case["image"]) as source:
                    image = source.convert("RGB")
                for config, tile_size in configs.items():
                    started = time.perf_counter()
                    if tile_size is None:
                        raw = model.predict(image, imgsz=960, conf=.05, iou=.7, max_det=400,
                                            rect=False, device="0", verbose=False)[0]
                        detections = [det for det in _detections(raw) if det["confidence"] >= .35]
                        evidence = {"detections": detections, "passes": 1}
                    else:
                        evidence = predict_tiled(model, image, tile_size=tile_size, overlap=.25,
                                                 tile_imgsz=960, full_imgsz=960, confidence=.35, device="0")
                    detections = evidence["detections"]
                    image_key = Path(case["image"]).as_posix()
                    row = {"case": name, "input": case["image"], "inputSha256": hashes[image_key],
                           "latencyMs": round((time.perf_counter() - started) * 1000, 2),
                           "passes": evidence["passes"], "detections": detections,
                           "score": score_reviewed_case(case, detections),
                           "knownNoHatPassed": not any(det["classId"] == 0 for det in detections) if case.get("knownExpectedNoHat") else None}
                    results[config]["rows"].append(row)
                    print(json.dumps({"model": key, "variant": config, "case": name,
                                      "correct": row["score"]["correctlyClassifiedReviewedObjects"],
                                      "located": row["score"]["locatedReviewedObjects"],
                                      "ms": row["latencyMs"], "noHatPassed": row["knownNoHatPassed"]}), flush=True)
                save()
            for config, result in results.items():
                result["summary"] = summarize_rows(result["rows"])
                result["latencyMedianMs"] = statistics.median(row["latencyMs"] for row in result["rows"])
                result["knownNoHatFailures"] = [row["case"] for row in result["rows"] if row["knownNoHatPassed"] is False]
            del model
            save()
        for path, digest in hashes.items():
            if sha(ROOT / path) != digest:
                raise ValueError(f"Frozen input changed: {path}")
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
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--known-only", action="store_true")
    args = parser.parse_args()
    run(args.output, known_only=args.known_only)
