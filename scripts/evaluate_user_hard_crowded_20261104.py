"""Evaluate both serving models on the hardest crowded, tiny-head test images."""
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

from scripts.evaluate_head_detectors import (
    aggregate_metrics,
    compute_metrics,
    match_detections_to_ground_truth,
    parse_ground_truth,
)

DATASET = ROOT / "datasets" / "shwd_9000_v6"
RANKING = ROOT / "docs" / "reports" / "hard-crowded-test-candidates-20261102.json"
REPORT_DIR = ROOT / "docs" / "reports" / "hard-crowded-user-test-20261104"
API = "http://127.0.0.1:8000/api/predict"
COHORT_SIZE = 12
CONFIDENCES = (0.20, 0.35)


def run_one(model: str, confidence: float, item: dict) -> dict:
    image_path = DATASET / item["image"]
    label_path = DATASET / item["label"]
    raw = image_path.read_bytes()
    width, height = Image.open(image_path).size
    started = time.perf_counter()
    response = requests.post(
        API,
        params={"model": model, "confidence": confidence, "pipeline": "robust"},
        files={"file": (image_path.name, raw, "image/jpeg")},
        timeout=900,
    )
    elapsed = time.perf_counter() - started
    response.raise_for_status()
    payload = response.json()
    detections = [
        {
            "classId": int(det["classId"]),
            "label": det.get("label"),
            "confidence": float(det.get("confidence", 0.0)),
            "box": det["box"],
        }
        for det in payload.get("detections", [])
    ]
    ground_truth = parse_ground_truth(label_path, width, height)
    matching = match_detections_to_ground_truth(detections, ground_truth)
    return {
        "model": model,
        "confidence": confidence,
        "id": item["id"],
        "image": item["image"],
        "gtCount": len(ground_truth),
        "gtHat": sum(g["classId"] == 0 for g in ground_truth),
        "gtNoHelmet": sum(g["classId"] == 1 for g in ground_truth),
        "status": response.status_code,
        "latencySeconds": round(elapsed, 3),
        "counts": payload.get("counts"),
        "metrics": compute_metrics(detections, ground_truth, matching),
        "scanScope": payload.get("robustParameters", {}).get("scanScope"),
        "supplemental": payload.get("robustParameters", {}).get("supplementalScansEnabled"),
    }


def main() -> None:
    ranking = json.loads(RANKING.read_text(encoding="utf-8"))["ranking"]
    cohort = ranking[:COHORT_SIZE]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for confidence in CONFIDENCES:
        for model in ("yolov8", "yolo11"):
            for item in cohort:
                row = run_one(model, confidence, item)
                rows.append(row)
                metrics = row["metrics"]
                print(
                    model,
                    f"conf={confidence:.2f}",
                    row["id"],
                    f"gt={row['gtCount']}",
                    f"pred={metrics['pred_count']}",
                    f"locR={metrics['loc_recall']}",
                    f"hatR={metrics['r_0']}",
                    f"noHelmetR={metrics['r_1']}",
                    flush=True,
                )

    aggregates = {
        f"{model}@{confidence:.2f}": aggregate_metrics(
            [r["metrics"] for r in rows if r["model"] == model and r["confidence"] == confidence]
        )
        for confidence in CONFIDENCES
        for model in ("yolov8", "yolo11")
    }
    report = {
        "createdAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "12 hardest crowded tiny-head images selected from held-out SHWD test split",
        "selection": {
            "source": str(RANKING.relative_to(ROOT)),
            "criterion": "highest ranked head count and smallest boxes",
            "images": cohort,
        },
        "split": "test",
        "trainingUse": False,
        "rows": rows,
        "aggregate": aggregates,
        "groundTruth": "YOLO labels from the held-out test split; no tuning or checkpoint selection",
    }
    (REPORT_DIR / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Kiểm thử ảnh đông người, đầu nhỏ ở xa (04/11/2026)",
        "",
        f"- Cohort gồm {COHORT_SIZE} ảnh khó nhất được xếp hạng từ tập test giữ lại; mỗi ảnh có nhiều đầu nhỏ, không dùng ảnh 1–2 người.",
        "- Ảnh và nhãn không được dùng trong train, val, hiệu chỉnh confidence hay chọn checkpoint.",
        "- Chạy đúng HTTP robust pipeline của giao diện, kiểm tra cả YOLOv8 và YOLO11 ở confidence 0,20 và 0,35.",
        "",
        "## Tổng hợp",
        "",
        "| Cấu hình | GT heads | Dự đoán | Precision định vị | Recall định vị | Recall mũ | Recall không mũ | False hardhat | Độ trễ TB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, metric in aggregates.items():
        conf = float(key.rsplit("@", 1)[1])
        model = key.split("@", 1)[0]
        times = [r["latencySeconds"] for r in rows if r["model"] == model and r["confidence"] == conf]
        lines.append(
            f"| {model} @ {conf:.2f} | {metric['gt_count']} | {metric['pred_count']} | "
            f"{metric['loc_precision']} | {metric['loc_recall']} | {metric['r_0']} | {metric['r_1']} | "
            f"{metric['total_false_hardhat']} | {sum(times) / len(times):.2f}s |"
        )
    lines += [
        "",
        "## Kết luận kiểm thử",
        "",
        "- Đây là bài stress test nhiều người và đầu nhỏ; kết quả được dùng để chỉ ra lỗi bỏ sót thực tế, không dùng để tuyên bố đạt chuẩn toàn dự án.",
        "- Ảnh có recall thấp sẽ được giữ nguyên trong danh sách lỗi để lần cải thiện sau kiểm tra lại; không đưa ngược vào train trong lượt này.",
        "",
    ]
    (REPORT_DIR / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print("REPORT_WRITTEN", REPORT_DIR)


if __name__ == "__main__":
    main()
