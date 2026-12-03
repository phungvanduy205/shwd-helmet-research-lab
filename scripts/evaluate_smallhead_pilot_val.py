"""Compare an inactive completed pilot with both active detectors on frozen Val."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.render_smallhead_expansion_review import sha
from scripts.score_frozen_predictions import score_cache
from scripts.summarize_v11_cached_predictions import load_and_validate_manifest, load_and_validate_val_ground_truth


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True, allow_nan=False)+"\n", encoding="utf-8")


def check_completed_run(run, dataset):
    config = json.loads((run/"shwd-run.json").read_text(encoding="utf-8"))
    if config.get("completed") is not True or config.get("datasetManifestSha256") != sha(dataset/"manifest.json"):
        raise ValueError("Candidate must be completed and bound to this exact training catalog")
    if config.get("imgsz") != 960 or config.get("model") != "yolo11":
        raise ValueError("This paired pilot protocol requires YOLO11 at 960px")
    weights = run/"weights/best.pt"
    if not weights.is_file():
        raise FileNotFoundError(weights)
    return config, weights


def fixed_predictions(result):
    records = []
    if result.boxes is None:
        return records
    for box in result.boxes.cpu():
        cid = int(box.cls.item())
        score = float(box.conf.item())
        x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
        if cid not in (0, 1) or not math.isfinite(score):
            raise ValueError("Unexpected class or confidence")
        records.append({"file_name": Path(result.path).name, "category_id": cid+1,
                        "bbox": [x1, y1, x2-x1, y2-y1], "score": score})
    return records


def resolve_val_catalog(rows, dataset, paths):
    normalized_paths = [p.resolve() for p in paths]
    by_exact_path = {p: p for p in normalized_paths}
    by_name = {}
    for path in normalized_paths:
        key = path.name.casefold()
        if key in by_name:
            by_name[key] = None
        else:
            by_name[key] = path
    selected = [row for row in rows if row["split"] == "val"]
    if len(by_exact_path) != len(paths) or len(selected) != len(paths):
        raise ValueError("Duplicate/incomplete Val pathlist")
    resolved = []
    consumed = set()
    for row in selected:
        declared = Path(row["image"])
        source_image_raw = str(row.get("source_image", "")).strip()
        source_image = Path(source_image_raw).resolve() if source_image_raw else None
        actual = by_exact_path.get(source_image) if source_image is not None else None
        if actual is None:
            actual = by_name.get(declared.name.casefold())
        if actual is None:
            raise ValueError("Val image absent from pathlist")
        if actual in consumed:
            raise ValueError("Duplicate Val source path consumed by manifest")
        expected_image = declared if declared.is_absolute() else dataset / declared
        if source_image is not None and actual != expected_image.resolve() and actual != source_image:
            raise ValueError("Pathlist does not match catalog or declared immutable source")
        image_parts = list(actual.parts)
        source_label_raw = str(row.get("source_label", "")).strip()
        if source_label_raw:
            actual_label = Path(source_label_raw).resolve()
        else:
            image_parts_lower = [part.casefold() for part in image_parts]
            if "images" not in image_parts_lower:
                raise ValueError("Cannot resolve YOLO label directory")
            image_parts[image_parts_lower.index("images")] = "labels"
            actual_label = Path(*image_parts).with_suffix(".txt")
        if sha(actual) != row["sha256"] or sha(actual_label) != row["label_sha256"]:
            raise ValueError("Val source bytes differ from manifest")
        consumed.add(actual)
        resolved.append({**row, "image": str(actual), "label": str(actual_label)})
    if consumed != set(normalized_paths):
        raise ValueError("Val pathlist contains an unreferenced source image")
    return resolved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    run, dataset, output = (p.resolve() for p in (args.run, args.dataset, args.output))
    if any(not p.is_relative_to(ROOT) for p in (run, dataset, output)):
        raise ValueError("All paths must stay in project")
    config, candidate = check_completed_run(run, dataset)
    if output.exists():
        raise FileExistsError(output)
    manifest_hash = sha(dataset/"manifest.json")
    rows, _ = load_and_validate_manifest(dataset/"manifest.json", enforce_counts=False,
                                       expected_manifest_sha256=manifest_hash)
    # This strict loader reads Val image/label bytes only; Test is never evaluated.
    val_paths = [Path(line).resolve() for line in (dataset/"val_paths.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    val_rows = resolve_val_catalog(rows, dataset, val_paths)
    val, _ = load_and_validate_val_ground_truth(val_rows, dataset)
    expected_names = set(val)
    if len(val_paths) != len(expected_names) or {p.name for p in val_paths} != expected_names:
        raise ValueError("Val pathlist and manifest differ")
    active_path = ROOT/"backend/models/active.json"
    active_hash = sha(active_path)
    frozen_inputs = {str(path): sha(path) for path in (
        dataset / "manifest.json", dataset / "val_paths.txt", dataset / "test_paths.txt", active_path,
    )}
    active = json.loads(active_path.read_text(encoding="utf-8"))["models"]
    if config.get("sourceCheckpointSha256") != active["yolo11"]["sha256"]:
        raise ValueError("Pilot initialization is not the active YOLO11 baseline")
    models = {name: (ROOT/row["weights"], row["sha256"]) for name, row in active.items() if name in ("yolov8", "yolo11")}
    models["yolo11_pilot197"] = candidate, sha(candidate)
    for weights, digest in models.values():
        if sha(weights) != digest:
            raise ValueError("Checkpoint identity mismatch")
    output.mkdir(parents=True, exist_ok=False)
    catalog = output/"resolved-val-catalog"
    catalog.mkdir()
    write(catalog/"manifest.json", val_rows)
    catalog_hash = sha(catalog/"manifest.json")
    report = {"status": "running", "startedAt": datetime.now(timezone.utc).isoformat(),
              "scope": "Raw detectors on identical frozen Val only. Not HTTP, not independent test, not deployment acceptance.",
              "confidence": .35, "matchingIoU": .5, "nmsIoU": .7, "imgsz": 960, "maxDet": 400,
              "manifestSha256": manifest_hash, "trainingRun": str(run), "dataset": str(dataset),
              "resolvedValCatalogSha256": catalog_hash,
              "trainingImages": sum(row["split"] == "train" for row in rows),
              "validationImages": len(val), "models": {}, "frozenInputSha256": frozen_inputs,
              "targetPerClassPR": .93, "activeChanged": False}
    write(output/"report.json", report)
    try:
        from ultralytics import YOLO
        for name, (weights, digest) in models.items():
            if any(sha(Path(path)) != expected for path, expected in frozen_inputs.items()):
                raise ValueError("Frozen dataset paths/manifest or registry changed")
            model = YOLO(str(weights))
            if model.names != {0: "hat", 1: "person"}:
                raise ValueError("Unexpected checkpoint ontology")
            seen, predictions = set(), []
            started = time.perf_counter()
            for result in model.predict(source=str(dataset/"val_paths.txt"), stream=True, device=args.device,
                                        imgsz=960, batch=1, rect=False, conf=.35, iou=.7, max_det=400,
                                        save=False, verbose=False):
                filename = Path(result.path).name
                if filename not in expected_names or filename in seen:
                    raise ValueError("Unexpected/duplicate validation image")
                seen.add(filename)
                predictions.extend(fixed_predictions(result))
                if len(seen) % 250 == 0:
                    print(json.dumps({"model": name, "imagesCompleted": len(seen),
                                      "imagesTotal": len(expected_names)}), flush=True)
            if seen != expected_names or sha(weights) != digest or sha(active_path) != active_hash:
                raise ValueError("Coverage/checkpoint/active registry changed")
            if any(sha(Path(path)) != expected for path, expected in frozen_inputs.items()):
                raise ValueError("Frozen dataset paths/manifest or registry changed")
            cache = output/f"{name}-predictions.json"
            write(cache, predictions)
            scored = score_cache(catalog, "val", cache, .35, catalog_hash)
            per_class = scored["metrics"]["per_class"]
            scored["passesPerClassPR93"] = all(per_class[c][k] is not None and per_class[c][k] >= .93
                                               for c in ("hat", "person") for k in ("precision", "recall"))
            report["models"][name] = {"weights": str(weights), "weightsSha256": digest,
                                      "wallSeconds": time.perf_counter()-started, "scored": scored}
            write(output/"report.json", report)
            print(json.dumps({"model": name, "perClass": per_class, "localization": scored["metrics"]["localization"]}), flush=True)
            del model
        report["status"] = "completed"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["updatedAt"] = datetime.now(timezone.utc).isoformat()
        write(output/"report.json", report)


if __name__ == "__main__":
    main()
