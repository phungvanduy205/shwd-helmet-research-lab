"""Publish measured focus-run results for the UI without changing serving weights."""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.audit_dataset_lineage import audit_overlap

RUN = ROOT / "runs/yolo11n_construction_v4_focus_20261104"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def web_comparison(baseline: dict, candidate: dict, captured_at: str) -> dict:
    expected_dataset = (ROOT / "datasets/shwd_construction_v4").resolve()
    for item in (baseline, candidate):
        if (item.get("trainingUse") is not False or item.get("model") != "yolo11"
                or Path(item["dataset"]).resolve() != expected_dataset):
            raise ValueError("Unexpected HTTP evaluation source")
        if not item.get("rows") or any(row.get("scanScope") != "full_frame" for row in item["rows"]):
            raise ValueError("Incomplete full-frame HTTP evaluation")
    if baseline["confidence"] != candidate["confidence"]:
        raise ValueError("HTTP confidence mismatch")

    def cohort(item: dict) -> dict:
        result = {}
        for row in item["rows"]:
            identity = (row["id"], row["image"])
            if identity in result:
                raise ValueError("Duplicate HTTP cohort image")
            result[identity] = tuple(row["metrics"][key] for key in ("gt_count", "gt_0", "gt_1"))
        return result

    if cohort(baseline) != cohort(candidate):
        raise ValueError("HTTP cohort/ground-truth mismatch")

    def measured(item: dict, label: str) -> dict:
        a = item["aggregate"]
        if any(a[key] != sum(row["metrics"][key] for row in item["rows"])
               for key in ("gt_count", "gt_0", "gt_1", "loc_matched", "total_false_hardhat")):
            raise ValueError("HTTP aggregate does not match rows")
        return {"label": label, "localizationPrecision": a["loc_precision"],
                "localizationRecall": a["loc_recall"], "hatPrecision": a["p_0"],
                "hatRecall": a["r_0"], "noHelmetPrecision": a["p_1"],
                "noHelmetRecall": a["r_1"], "falseHardhat": a["total_false_hardhat"],
                "matchedHeads": a["loc_matched"]}

    return {"scope": "test-subset-http", "images": len(baseline["rows"]),
            "heads": baseline["aggregate"]["gt_count"], "confidence": baseline["confidence"],
            "capturedAt": captured_at,
            "baseline": measured(baseline, "Bản phục vụ lúc đo"),
            "candidate": measured(candidate, "Bản thử nghiệm")}


def main() -> None:
    config = read(RUN / "shwd-run.json")
    audit = read(ROOT / "datasets/shwd_construction_v4/audit.json")
    weight_sha = hashlib.sha256((RUN / "weights/best.pt").read_bytes()).hexdigest()
    if config["datasetManifestSha"] != audit["manifestSha"]:
        raise ValueError("Focus run does not match current dataset audit")

    evaluation_integrity: dict
    try:
        source_weights_val = config.get("sourceWeights") or config.get("sourceweights")
        if not source_weights_val:
            raise ValueError("Focus run config missing sourceWeights")
        source_weights_path = (ROOT / source_weights_val).resolve()
        if not source_weights_path.is_relative_to(ROOT.resolve()):
            raise ValueError("sourceWeights escapes ROOT")
        ancestor_run_dir = source_weights_path.parent.parent
        ancestor_config_path = ancestor_run_dir / "shwd-run.json"
        if not ancestor_config_path.is_file():
            raise FileNotFoundError(f"Ancestor run config not found: {ancestor_config_path}")
        ancestor_config = read(ancestor_config_path)
        ancestor_dataset_root_val = ancestor_config.get("datasetRoot")
        if not ancestor_dataset_root_val:
            raise ValueError("Ancestor run config missing datasetRoot")
        ancestor_dataset_root = Path(ancestor_dataset_root_val)
        if not ancestor_dataset_root.is_absolute():
            ancestor_dataset_root = (ROOT / ancestor_dataset_root).resolve()
        else:
            ancestor_dataset_root = ancestor_dataset_root.resolve()
        if not ancestor_dataset_root.is_relative_to(ROOT.resolve()):
            raise ValueError("Ancestor datasetRoot escapes ROOT")
        if not ancestor_dataset_root.is_dir():
            raise FileNotFoundError(f"Ancestor datasetRoot is not a directory: {ancestor_dataset_root}")

        audit_res = audit_overlap((ROOT / "datasets/shwd_construction_v4").resolve(), [ancestor_dataset_root])
        if audit_res.get("status") == "failed":
            evaluation_integrity = {
                "status": "failed",
                "reason": "Ảnh đánh giá trùng với tập train của model nguồn; kết quả không độc lập.",
                "overlapCounts": audit_res["overlapCounts"],
                "protocol": audit_res.get("protocol", "exact-image-sha256-ancestor-train-v1"),
            }
        elif audit_res.get("status") == "passed":
            evaluation_integrity = {
                "status": "passed",
                "scope": audit_res.get("scope", "exact-byte-only"),
                "protocol": audit_res.get("protocol", "exact-image-sha256-ancestor-train-v1"),
            }
        else:
            raise ValueError("Unknown lineage audit status")
    except (ValueError, FileNotFoundError, KeyError, OSError):
        evaluation_integrity = {
            "status": "unverified",
            "reason": "Chưa xác minh được lịch sử phân chia dữ liệu.",
        }

    sources = []
    evaluations = []
    for folder in ("evaluation_test_v4_retry", "evaluation_test_v4_1280"):
        path = RUN / folder / "summary.json"
        data = read(path)
        if data["weightsSha256"] != weight_sha or data["split"] != "test":
            raise ValueError("Checkpoint/split mismatch in focus evaluation")
        if Path(data["dataset"]).resolve() != (ROOT / "datasets/shwd_construction_v4").resolve():
            raise ValueError("Evaluation dataset mismatch")
        evaluations.append({"imgsz": data["imgsz"], "metrics": data["metrics"],
                            "perClass": data["perClass"]})
        sources.append({"path": path.relative_to(ROOT).as_posix(),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    path = RUN / "hard_test_v4_balanced_1280/results.json"
    hard = read(path)
    if hard["trainingUse"] is not False or Path(hard["weights"]).resolve() != (RUN / "weights/best.pt").resolve():
        raise ValueError("Unexpected hard-cohort source")
    a = hard["aggregate"]
    sources.append({"path": path.relative_to(ROOT).as_posix(),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    http_paths = [ROOT / "docs/reports/http-current-yolo11-v4-hard-20261104/results.json",
                  ROOT / "docs/reports/http-focus-yolo11-v4-hard-20261104/results.json"]
    http_comparison = web_comparison(
        *(read(path) for path in http_paths),
        captured_at=datetime.fromtimestamp(max(path.stat().st_mtime for path in http_paths), timezone.utc).isoformat(),
    )
    sources.extend({"path": path.relative_to(ROOT).as_posix(),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in http_paths)
    payload = {"version": 1, "publishedAt": datetime.now(timezone.utc).isoformat(),
               "measuredAt": datetime.fromtimestamp(max((ROOT / s["path"]).stat().st_mtime for s in sources), timezone.utc).isoformat(),
               "model": "YOLO11n", "runId": RUN.name, "checkpointSha256": weight_sha,
               "dataset": "SHWD + GDUT v4", "datasetManifestSha": audit["manifestSha"],
               "testImages": audit["splits"]["combined"]["test"],
               "epochsCompleted": config["epochsCompleted"], "epochsPlanned": config["epochs"],
               "stoppedEarly": config["stoppedEarly"], "servingChanged": False,
               "precisionRecallTarget": 0.93,
               "evaluationIntegrity": evaluation_integrity,
               "evaluations": evaluations,
               "hardCohort": {"scope": "test-subset", "images": len(hard["rows"]),
                              "imgsz": hard["imgsz"], "confidence": hard["confidence"],
                              "heads": a["gt_count"], "matchedHeads": a["loc_matched"],
                              "localizationPrecision": a["loc_precision"],
                              "localizationRecall": a["loc_recall"],
                              "hatPrecision": a["p_0"], "hatRecall": a["r_0"],
                              "noHelmetPrecision": a["p_1"], "noHelmetRecall": a["r_1"],
                              "falseHardhat": a["total_false_hardhat"]},
               "webComparison": http_comparison, "sources": sources}
    destination = ROOT / "frontend/public/data/focus-evaluation.json"
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(destination), "testImages": payload["testImages"],
                      "resolutions": [e["imgsz"] for e in evaluations],
                      "hardImages": payload["hardCohort"]["images"]}))


if __name__ == "__main__":
    main()
