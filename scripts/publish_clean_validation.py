"""Publish matched Validation measurements without changing serving models."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_dataset_lineage import audit_overlap

DATASET = ROOT / "datasets/shwd_reviewed_v11"
METRICS = ("precision", "recall", "map50", "map5095")


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rates(raw: dict) -> dict:
    out = {}
    for key in METRICS:
        value = raw[key]
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                  or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError(f"Invalid measured metric: {key}")
        out[key] = value
    return out


def main() -> None:
    manifest = DATASET / "reports/split_manifest.csv"
    audit = read(DATASET / "audit.json")
    manifest_sha = audit.get("manifestSha")
    if not isinstance(manifest_sha, str) or len(manifest_sha) != 64:
        raise ValueError("Dataset audit is missing manifestSha")
    if audit.get("state") != "passed" or sha(DATASET / "manifest.json") != manifest_sha:
        raise ValueError("Dataset catalog does not match audit")
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        counts = Counter(row["split"] for row in csv.DictReader(stream))
    if counts != {"train": 7000, "val": 1500, "test": 1500}:
        raise ValueError(f"Unexpected dataset split: {dict(counts)}")
    # Byte hashing is a split-integrity check, not prediction or tuning on Test.
    integrity = audit_overlap(DATASET, [DATASET])
    if integrity["status"] != "passed":
        raise ValueError(f"Dataset train/evaluation overlap: {integrity['overlapCounts']}")
    registry = read(ROOT / "backend/models/active.json")
    models = []
    sources = []
    for key, label, run_id in (
        ("yolov8", "YOLOv8", "yolov8n_10k_small_20261031"),
        ("yolo11", "YOLO11", "yolo11n_10k_small_20261031"),
    ):
        run = ROOT / "runs" / run_id
        metadata_path = run / "shwd-run.json"
        summary_path = run / "clean_val_960_20261104/summary.json"
        config = read(metadata_path)
        summary = read(summary_path)
        weight_path = run / "weights/best.pt"
        weight_sha = sha(weight_path)
        registered = registry["models"][key]
        if (Path(config["datasetRoot"]).resolve() != DATASET.resolve()
                or config["datasetManifestSha256"] != manifest_sha
                or not config["completed"]
                or Path(summary["dataset"]).resolve() != DATASET.resolve()
                or Path(summary["weights"]).resolve() != weight_path.resolve()
                or summary["weightsSha256"] != weight_sha
                or summary["split"] != "val" or summary["imgsz"] != 960
                or (ROOT / registered["weights"]).resolve() != weight_path.resolve()
                or registered["sha256"] != weight_sha):
            raise ValueError(f"Measurement identity mismatch: {key}")
        models.append({
            "id": key, "label": label, "runId": run_id,
            "checkpointSha256": weight_sha,
            "measuredAt": datetime.fromtimestamp(summary_path.stat().st_mtime, timezone.utc).isoformat(),
            "metrics": rates(summary["metrics"]),
            "perClass": {name: rates(summary["perClass"][name]) for name in ("hat", "person")},
        })
        for path in (summary_path, metadata_path):
            sources.append({"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)})
    sources.append({"path": manifest.relative_to(ROOT).as_posix(), "sha256": sha(manifest),
                    "manifestSha": manifest_sha})
    payload = {
        "version": 1, "scope": "validation-detector-only",
        "publishedAt": datetime.now(timezone.utc).isoformat(),
        "dataset": {"name": "SHWD reviewed v11", "images": sum(counts.values()),
                    "split": "val", "splitImages": counts["val"], "manifestSha256": manifest_sha},
        "imgsz": 960, "target": .93, "models": models, "sources": sources,
        "evaluationIntegrity": {"status": "passed", "scope": "exact-byte-only",
                                "protocol": integrity["protocol"], "overlapCounts": integrity["overlapCounts"]},
    }
    destination = ROOT / "frontend/public/data/clean-validation.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, destination)
    print(json.dumps({"output": str(destination), "models": [{"id": m["id"], **m["metrics"]} for m in models]}))


if __name__ == "__main__":
    main()
