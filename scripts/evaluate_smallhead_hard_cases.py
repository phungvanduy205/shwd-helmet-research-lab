"""Paired raw-detector check on the reviewed difficult construction scenes."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from scripts.render_smallhead_expansion_review import sha
from scripts.score_reviewed_regions import score_case

ROOT = Path(__file__).resolve().parents[1]


def validate_http_overrides(overrides: dict[str, str] | None) -> dict[str, str]:
    """Allow only bounded, explicit serving ablations used by this evaluator."""
    overrides = dict(overrides or {})
    allowed = {"SHWD_AMBIGUOUS_HAT_GUARD", "SHWD_REFINEMENT_IMGSZ", "SHWD_SEMANTIC_THRESHOLD_FLOOR", "SHWD_PRESERVE_PROPOSAL_SOURCE"}
    if set(overrides) - allowed:
        raise ValueError("Unsupported HTTP ablation override")
    if "SHWD_AMBIGUOUS_HAT_GUARD" in overrides and overrides["SHWD_AMBIGUOUS_HAT_GUARD"] not in {"on", "off"}:
        raise ValueError("SHWD_AMBIGUOUS_HAT_GUARD must be on/off")
    if "SHWD_PRESERVE_PROPOSAL_SOURCE" in overrides and overrides["SHWD_PRESERVE_PROPOSAL_SOURCE"] not in {"on", "off"}:
        raise ValueError("SHWD_PRESERVE_PROPOSAL_SOURCE must be on/off")
    if "SHWD_REFINEMENT_IMGSZ" in overrides:
        try:
            value = int(overrides["SHWD_REFINEMENT_IMGSZ"])
        except (TypeError, ValueError):
            raise ValueError("SHWD_REFINEMENT_IMGSZ must be an integer")
        if value not in {640, 960}:
            raise ValueError("SHWD_REFINEMENT_IMGSZ must be 640 or 960")
        overrides["SHWD_REFINEMENT_IMGSZ"] = str(value)
    if "SHWD_SEMANTIC_THRESHOLD_FLOOR" in overrides:
        try:
            value = float(overrides["SHWD_SEMANTIC_THRESHOLD_FLOOR"])
        except (TypeError, ValueError):
            raise ValueError("SHWD_SEMANTIC_THRESHOLD_FLOOR must be numeric")
        if not 0.50 <= value <= 0.90:
            raise ValueError("SHWD_SEMANTIC_THRESHOLD_FLOOR must be between 0.50 and 0.90")
        overrides["SHWD_SEMANTIC_THRESHOLD_FLOOR"] = str(value)
    return overrides


def http_contract_passed(payload: dict, overrides: dict[str, str]) -> bool:
    params = payload.get('robustParameters', {})
    checks = {'SHWD_SEMANTIC_THRESHOLD_FLOOR': ('semanticThresholdFloor', float),
              'SHWD_REFINEMENT_IMGSZ': ('refinementImageSize', int),
              'SHWD_PRESERVE_PROPOSAL_SOURCE': ('preserveProposalSource', lambda v: v == 'on')}
    for name, (field, convert) in checks.items():
        if name in overrides and params.get(field) != convert(overrides[name]):
            return False
    if 'SHWD_AMBIGUOUS_HAT_GUARD' in overrides:
        if params.get('ambiguousHatGuard', {}).get('enabled') != (overrides['SHWD_AMBIGUOUS_HAT_GUARD'] == 'on'):
            return False
    return (params.get('scanScope') == 'full_frame' and all(
        d['classId'] in (0, 1) and d['confidence'] >= .35
        and d['confidence'] == d.get('rawConfidence', d['confidence'])
        for d in payload['detections']))


def score_reviewed_case(case: dict, detections: list[dict]) -> dict:
    result = score_case(case, detections, iou_threshold=0.5)
    per_class = {}
    for class_id, name in ((0, "hat"), (1, "person")):
        reviewed = sum(obj["classId"] == class_id for obj in case.get("objects", []))
        correct = sum(
            obj["classId"] == class_id and obj["id"] not in result["notCorrectlyClassifiedIds"]
            for obj in case.get("objects", [])
        )
        per_class[name] = {"reviewed": reviewed, "correct": correct}
    return {**result, "perClassReviewed": per_class}


def summarize_rows(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("Cannot summarize an empty hard-case cohort")
    reviewed = sum(r["score"]["reviewedObjects"] for r in rows)
    located = sum(r["score"]["locatedReviewedObjects"] for r in rows)
    correct = sum(r["score"]["correctlyClassifiedReviewedObjects"] for r in rows)
    missed = sum(len(r["score"]["missedReviewedIds"]) for r in rows)
    wrong = located - correct
    negative = sum(len(r["score"]["negativeRegionHits"]) for r in rows)
    per_class = {}
    for name in ("hat", "person"):
        per_class[name] = {
            "reviewed": sum(r["score"]["perClassReviewed"][name]["reviewed"] for r in rows),
            "correct": sum(r["score"]["perClassReviewed"][name]["correct"] for r in rows),
        }
    return {
        "reviewedObjects": reviewed,
        "locatedReviewedObjects": located,
        "correctlyClassifiedReviewedObjects": correct,
        "missedReviewed": missed,
        "wrongClassReviewed": wrong,
        "negativeRegionHits": negative,
        "correctRate": correct / reviewed if reviewed else None,
        "locatedRate": located / reviewed if reviewed else None,
        "perClassReviewed": per_class,
        "globalPrecision": None,
    }


def _detections(result) -> list[dict]:
    output = []
    if result.boxes is None:
        return output
    for box in result.boxes.cpu():
        class_id = int(box.cls.item())
        confidence = float(box.conf.item())
        coords = [float(v) for v in box.xyxy[0].tolist()]
        if class_id not in (0, 1) or not math.isfinite(confidence):
            raise ValueError("Unexpected detector output")
        output.append({"classId": class_id, "confidence": confidence, "box": coords})
    return output


def run(weights: dict[str, Path], annotations: Path, output: Path, device: str = "0") -> dict:
    if output.exists():
        raise FileExistsError(output)
    data = json.loads(annotations.read_text(encoding="utf-8"))
    cases = data.get("cases")
    if not isinstance(cases, dict) or not cases:
        raise ValueError("Hard-case annotations contain no cases")
    for path in weights.values():
        if not path.is_file() or not path.is_relative_to(ROOT):
            raise ValueError(f"Invalid in-project checkpoint: {path}")

    from ultralytics import YOLO

    report = {
        "status": "running",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "scope": "Raw detector on partial reviewed difficult scenes; not global precision/recall, HTTP, independent Test, or activation acceptance.",
        "confidence": 0.35,
        "matchingIoU": 0.5,
        "imgsz": 960,
        "annotationSha256": sha(annotations),
        "models": {},
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    try:
        for name, checkpoint in weights.items():
            model = YOLO(str(checkpoint))
            rows = []
            started = time.perf_counter()
            for case_name, case in cases.items():
                image = (ROOT / case["image"]).resolve()
                if not image.is_file():
                    raise FileNotFoundError(image)
                result = model.predict(source=str(image), stream=False, device=device,
                                       imgsz=960, rect=False, conf=0.35, iou=0.7,
                                       max_det=400, save=False, verbose=False)[0]
                detections = _detections(result)
                rows.append({"case": case_name, "input": case["image"],
                             "inputSha256": hashlib.sha256(image.read_bytes()).hexdigest(),
                             "score": score_reviewed_case(case, detections),
                             "detections": detections})
            report["models"][name] = {
                "weights": str(checkpoint), "weightsSha256": sha(checkpoint),
                "wallSeconds": time.perf_counter() - started,
                "summary": summarize_rows(rows), "rows": rows,
            }
            (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            del model
        report["status"] = "completed"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["updatedAt"] = datetime.now(timezone.utc).isoformat()
        (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def http_model_binding(model_key: str) -> tuple[str, str]:
    if model_key not in ('yolov8', 'yolo11'):
        raise ValueError('HTTP evaluation requires an explicit supported model slot')
    return f'SHWD_{model_key.upper()}_WEIGHTS', model_key


def run_http(weights: dict[str, Path], annotations: Path, output: Path, device: str,
             overrides: dict[str, str] | None = None, model_key: str = 'yolo11') -> dict:
    """Launch and stop only evaluation-owned services with isolated checkpoint copies."""
    import requests
    weights_variable, api_model = http_model_binding(model_key)
    overrides = validate_http_overrides(overrides)

    if output.exists() or not output.is_relative_to(ROOT):
        raise ValueError("HTTP output must be a new in-project directory")
    data = json.loads(annotations.read_text(encoding="utf-8"))
    cases = dict(data["cases"])
    known_path = ROOT / "docs/model-quality/construction-regression-20261029/reviewed-regions.json"
    known = json.loads(known_path.read_text(encoding="utf-8"))["cases"]
    cases.update(known)
    input_report = ROOT / "docs/model-quality/construction-regression-20261029/final-http-regression.json"
    for row in json.loads(input_report.read_text(encoding="utf-8"))["rows"]:
        if row["case"] not in cases:
            cases[row["case"]] = {"image": row["input"], "objects": [], "negativeRegions": [],
                                   "knownExpectedNoHat": row["case"] in ("cloth", "food-caps", "motorcycle", "notebook")}
    protected_paths = [ROOT / "backend/models/active.json", ROOT / "backend/verifier/config.json",
                       annotations, known_path, input_report]
    protected_paths.extend((ROOT / "backend").glob("*.py"))
    frozen = {str(p): sha(p) for p in protected_paths}
    for case in cases.values():
        image = (ROOT / case["image"]).resolve()
        if not image.is_relative_to(ROOT) or not image.is_file():
            raise ValueError("Invalid hard-case image path")
        digest = sha(image)
        if case.get("inputSha256") and case["inputSha256"] != digest:
            raise ValueError("Hard-case image bytes changed")
        frozen[str(image)] = digest
    output.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "scope": "Actual local HTTP on reused difficult development scenes and old regressions; partial annotations, no global P/R or independent Test claims.",
              "confidence": 0.35, "matchingIoU": 0.5, "pipeline": "robust", "apiModelSlot": api_model,
              "sourceHashes": frozen, "models": {}, "activeChanged": None}

    def save_report():
        (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    save_report()
    try:
        for name, source in weights.items():
            directory = output / name
            directory.mkdir()
            checkpoint = directory / "best.pt"
            source_hash = sha(source)
            shutil.copy2(source, checkpoint)
            if sha(checkpoint) != source_hash:
                raise ValueError("Isolated checkpoint copy differs from source")
            (directory / "best.json").write_text(json.dumps({"dataset": "SHWD", "model": api_model,
                "classes": ["hat", "person"], "sha256": source_hash}), encoding="utf-8")
            env = {key: value for key, value in os.environ.items() if not key.startswith("SHWD_")}
            env[weights_variable] = str(checkpoint)
            env.update(SHWD_INFERENCE_DEVICE=device,
                       SHWD_INFERENCE_THREADS="4", PYTHONUTF8="1", YOLO_CONFIG_DIR=str(ROOT / "backend/ultralytics-settings"))
            env.update(validate_http_overrides(overrides))
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            api = f"http://127.0.0.1:{port}"
            rows = []
            with (directory / "service.log").open("w", encoding="utf-8") as log:
                proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.app:app", "--host", "127.0.0.1", "--port", str(port)],
                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                model_report = {"sourceWeights": str(source), "weightsSha256": source_hash,
                    "isolatedWeights": str(checkpoint), "servicePid": proc.pid, "baseUrl": api,
                    "effectiveOverrides": {k: env[k] for k in env if k.startswith("SHWD_")}, "rows": rows}
                report["models"][name] = model_report
                try:
                    deadline = time.monotonic() + 60
                    while True:
                        if proc.poll() is not None:
                            raise RuntimeError(f"Evaluation service exited: {directory / 'service.log'}")
                        try:
                            ready = requests.get(api + "/api/health", timeout=2)
                            if ready.ok:
                                model_report["health"] = ready.json()
                                break
                        except requests.RequestException:
                            pass
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Evaluation service did not become ready")
                        time.sleep(0.5)
                    for case_name, case in cases.items():
                        image = (ROOT / case["image"]).resolve()
                        started = time.perf_counter()
                        response = requests.post(api + "/api/predict", params={"model": api_model, "confidence": 0.35, "pipeline": "robust"},
                            files={"file": (image.name, image.read_bytes(), "image/png")}, timeout=300)
                        response.raise_for_status()
                        payload = response.json()
                        detections = payload["detections"]
                        contract = http_contract_passed(payload, overrides)
                        rows.append({"case": case_name, "input": case["image"], "inputSha256": sha(image),
                            "status": response.status_code, "wallSeconds": time.perf_counter() - started,
                            "contractPassed": contract, "score": score_reviewed_case(case, detections),
                            "knownNoHatPassed": not any(d["classId"] == 0 for d in detections) if case.get("knownExpectedNoHat") else None,
                            "response": payload})
                        print(json.dumps({"model": name, "case": case_name, "completed": len(rows), "total": len(cases),
                            "reviewed": rows[-1]["score"]["reviewedObjects"], "correct": rows[-1]["score"]["correctlyClassifiedReviewedObjects"],
                            "located": rows[-1]["score"]["locatedReviewedObjects"]}), flush=True)
                        save_report()
                    if sha(source) != source_hash or sha(checkpoint) != source_hash:
                        raise ValueError("Checkpoint changed during HTTP evaluation")
                    model_report["summary"] = summarize_rows(rows)
                    model_report["contractPassed"] = all(r["contractPassed"] for r in rows)
                    model_report["knownNoHatFailures"] = [r["case"] for r in rows if r["knownNoHatPassed"] is False]
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=10)
                    model_report["serviceStopped"] = proc.poll() is not None
                    save_report()
        for path, digest in frozen.items():
            if sha(Path(path)) != digest:
                raise ValueError(f"Frozen input changed during evaluation: {path}")
        report.update(status="completed", activeChanged=False)
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["updatedAt"] = datetime.now(timezone.utc).isoformat()
        save_report()
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, default=ROOT / "docs/model-quality/expanded-hard-construction-20261105/audited-regions-with-dimensions-20261105.json")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--http", action="store_true")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--ambiguous-guard", choices=("on", "off"), default="on")
    parser.add_argument("--refinement-imgsz", choices=("640", "960"), default="640")
    parser.add_argument("--semantic-floor", choices=("0.58", "0.62", "0.68"), default="0.68")
    parser.add_argument("--preserve-proposal-source", choices=("on", "off"), default="off")
    args = parser.parse_args()
    weights = {"yolo11_baseline": args.baseline.resolve()}
    if not args.baseline_only:
        weights["yolo11_pilot197"] = args.candidate.resolve()
    if args.http:
        result = run_http(weights, args.annotations.resolve(), args.output.resolve(), args.device,
                          {"SHWD_AMBIGUOUS_HAT_GUARD": args.ambiguous_guard,
                           "SHWD_REFINEMENT_IMGSZ": args.refinement_imgsz,
                           "SHWD_SEMANTIC_THRESHOLD_FLOOR": args.semantic_floor,
                           "SHWD_PRESERVE_PROPOSAL_SOURCE": args.preserve_proposal_source})
    else:
        result = run(weights, args.annotations.resolve(), args.output.resolve(), args.device)
    for name, value in result["models"].items():
        print(json.dumps({"model": name, "summary": value["summary"]}), flush=True)


if __name__ == "__main__":
    main()
