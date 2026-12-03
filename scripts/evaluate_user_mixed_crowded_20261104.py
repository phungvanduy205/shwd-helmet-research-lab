"""Re-run the held-out mixed crowded cohort through the current web pipeline."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.evaluate_head_detectors import aggregate_metrics, compute_metrics, match_detections_to_ground_truth, parse_ground_truth

DATASET = ROOT / "datasets" / "shwd_9000_v6"
RANKING = ROOT / "docs" / "reports" / "hard-crowded-mixed-test-candidates-20261102.json"
REPORT_DIR = ROOT / "docs" / "reports" / "hard-crowded-user-mixed-20261104"
API = "http://127.0.0.1:8000/api/predict"


def main() -> None:
    ranking = json.loads(RANKING.read_text(encoding="utf-8"))["ranking"][:16]
    rows = []
    for model in ("yolov8", "yolo11"):
        for index, item in enumerate(ranking, 1):
            image_path = DATASET / item["image"]
            label_path = DATASET / item["label"]
            raw = image_path.read_bytes()
            width, height = Image.open(image_path).size
            started = time.perf_counter()
            response = requests.post(
                API,
                params={"model": model, "confidence": 0.20, "pipeline": "robust"},
                files={"file": (image_path.name, raw, "image/jpeg")},
                timeout=900,
            )
            response.raise_for_status()
            payload = response.json()
            detections = [
                {"classId": int(d["classId"]), "label": d.get("label"), "confidence": float(d.get("confidence", 0)), "box": d["box"]}
                for d in payload.get("detections", [])
            ]
            gt = parse_ground_truth(label_path, width, height)
            metrics = compute_metrics(detections, gt, match_detections_to_ground_truth(detections, gt))
            row = {
                "model": model,
                "rank": index,
                "id": item["id"],
                "image": item["image"],
                "gtHat": sum(g["classId"] == 0 for g in gt),
                "gtPerson": sum(g["classId"] == 1 for g in gt),
                "gtCount": len(gt),
                "predicted": payload.get("counts"),
                "metrics": metrics,
                "latencySeconds": round(time.perf_counter() - started, 3),
            }
            rows.append(row)
            print(model, item["id"], "gt", row["gtCount"], "hat/person", row["gtHat"], row["gtPerson"], "locR", metrics["loc_recall"], "hatR", metrics["r_0"], flush=True)
    aggregate = {model: aggregate_metrics([r["metrics"] for r in rows if r["model"] == model]) for model in ("yolov8", "yolo11")}
    report = {
        "createdAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "16 difficult mixed crowded images from held-out test split",
        "confidence": 0.20,
        "split": "test",
        "trainingUse": False,
        "selection": ranking,
        "rows": rows,
        "aggregate": aggregate,
        "groundTruth": "Held-out YOLO labels; no tuning or checkpoint selection",
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Kiểm thử ảnh đông người có mũ và không mũ (04/11/2026)", "",
        "- 16 ảnh khó từ tập test giữ lại, có nhiều đầu nhỏ và có cả hai lớp mũ/không mũ.",
        "- Chạy đúng HTTP robust pipeline của giao diện ở confidence 0,20; không dùng để train hoặc tinh chỉnh.", "",
        "| Model | GT heads | Dự đoán | Loc P | Loc R | Hat P | Hat R | No-helmet P | No-helmet R | False hardhat |", 
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model, m in aggregate.items():
        lines.append(f"| {model} | {m['gt_count']} | {m['pred_count']} | {m['loc_precision']} | {m['loc_recall']} | {m['p_0']} | {m['r_0']} | {m['p_1']} | {m['r_1']} | {m['total_false_hardhat']} |")
    lines += ["", "- Đây là bằng chứng kiểm thử stress, chưa phải chứng nhận đạt mục tiêu toàn bộ tập test."]
    (REPORT_DIR / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("REPORT_WRITTEN", REPORT_DIR)


if __name__ == "__main__":
    main()
