"""Validation-only resolution probe for the frozen 10k checkpoints."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "YOLOv8": ROOT / "runs/yolov8n_10k_small_20261031",
    "YOLO11": ROOT / "runs/yolo11n_10k_small_20261031",
}
OUT = ROOT / "runs/resolution_probe_10k_20261031"


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUT}")
    import torch
    from ultralytics import YOLO

    OUT.mkdir(parents=True)
    data = ROOT / "datasets/shwd_reviewed_v11/data.yaml"
    manifest_sha = hashlib.sha256((ROOT / "datasets/shwd_reviewed_v11/manifest.json").read_bytes()).hexdigest()
    rows = []
    for label, run in RUNS.items():
        weight = run / "weights/best.pt"
        metrics = YOLO(str(weight)).val(
            data=str(data), split="val", imgsz=1280, batch=1, workers=0,
            device="0", half=False, conf=0.001, iou=0.7, max_det=300,
            rect=False, plots=False, project=str(OUT), name=label.lower(), exist_ok=False,
        )
        per_class = {}
        for position, index in enumerate(metrics.box.ap_class_index):
            precision, recall, map50, map5095 = metrics.box.class_result(position)
            per_class[("hat", "person")[int(index)]] = {
                "precision": float(precision), "recall": float(recall),
                "map50": float(map50), "map5095": float(map5095),
            }
        latency = sum(float(metrics.speed.get(key, 0.0)) for key in ("preprocess", "inference", "postprocess"))
        rows.append({
            "model": label,
            "split": "val",
            "imgsz": 1280,
            "metrics": {
                "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
                "map50": float(metrics.box.map50), "map5095": float(metrics.box.map),
                "latencyMs": latency, "fps": 1000.0 / latency if latency else None,
            },
            "perClass": per_class,
            "weightsSha256": hashlib.sha256(weight.read_bytes()).hexdigest(),
            "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor(),
            "speedMs": metrics.speed,
        })
    report = {
        "scope": "validation-only resolution probe",
        "dataset": "datasets/shwd_reviewed_v11",
        "datasetManifestSha256": manifest_sha,
        "rows": rows,
        "limitations": [
            "No checkpoint or production dataset was changed.",
            "This is validation evidence at imgsz=1280, not a new independent test result.",
            "Camera end-to-end FPS and real-world head-covering errors still require unseen_real_test.",
        ],
    }
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# 10k validation-only resolution probe", "",
        "Same frozen checkpoints and validation split; only `imgsz=1280` changes.", "",
        "| Model | Precision | Recall | mAP50 | mAP50-95 | Latency | FPS |", "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        m = row["metrics"]
        lines.append(f"| {row['model']} | {m['precision']*100:.2f}% | {m['recall']*100:.2f}% | {m['map50']*100:.2f}% | {m['map5095']*100:.2f}% | {m['latencyMs']:.2f} ms | {m['fps']:.2f} |" )
    lines += ["", "Không tự động thay đổi model hoạt động; cần đối chiếu với test và unseen_real_test trước khi kết luận."]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
