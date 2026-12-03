import json
import time
from pathlib import Path

import requests
from PIL import Image

from scripts.evaluate_head_detectors import (
    aggregate_metrics,
    compute_metrics,
    match_detections_to_ground_truth,
    parse_ground_truth,
)

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "datasets" / "shwd_9000_v6"
RANK = json.loads(
    (ROOT / "docs" / "reports" / "hard-crowded-test-candidates-20261102.json").read_text(encoding="utf-8")
)["ranking"][8:24]
CONFIDENCE = 0.20


def main() -> None:
    rows = []
    for model in ("yolov8", "yolo11"):
        for index, item in enumerate(RANK, 1):
            image_path = DATASET / item["image"]
            label_path = DATASET / item["label"]
            raw = image_path.read_bytes()
            width, height = Image.open(image_path).size
            started = time.perf_counter()
            response = requests.post(
                "http://127.0.0.1:8001/api/predict",
                params={"model": model, "confidence": CONFIDENCE, "pipeline": "robust"},
                files={"file": (image_path.name, raw, "image/jpeg")},
                timeout=900,
            )
            elapsed = time.perf_counter() - started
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
            metrics = compute_metrics(detections, ground_truth, matching)
            row = {
                "model": model,
                "rank": index,
                "id": item["id"],
                "image": item["image"],
                "gtCount": len(ground_truth),
                "status": response.status_code,
                "latencySeconds": round(elapsed, 3),
                "counts": payload.get("counts"),
                "metrics": metrics,
                "scanScope": payload.get("robustParameters", {}).get("scanScope"),
                "supplemental": payload.get("robustParameters", {}).get("supplementalScansEnabled"),
            }
            rows.append(row)
            print(
                model,
                index,
                item["id"],
                "gt",
                len(ground_truth),
                "pred",
                payload.get("counts"),
                "locR",
                metrics.get("loc_recall"),
                "time",
                round(elapsed, 2),
                flush=True,
            )

    aggregate = {
        model: aggregate_metrics([row["metrics"] for row in rows if row["model"] == model])
        for model in ("yolov8", "yolo11")
    }
    report = {
        "createdAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "8 hardest crowded small-head images from held-out test split",
        "split": "test",
        "pipeline": "robust",
        "confidence": CONFIDENCE,
        "selection": RANK,
        "rows": rows,
        "aggregate": aggregate,
        "groundTruth": "YOLO labels from held-out test split; no training or tuning changes",
    }
    out = ROOT / "docs" / "reports" / "hard-crowded-microheads-conf20-runtime-20261103-new16.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Hard crowded micro-head runtime evaluation (2026-11-03)",
        "",
        "- Cohort: 16 additional held-out test images with 74–77 very small heads per image; none overlap the prior 8-image cohort.",
        "- Images and labels stayed outside all training, validation, calibration, and model-selection inputs.",
        "- Pipeline: the robust HTTP path used by the web UI; confidence 0.20.",
        "",
        "## Aggregate metrics",
    ]
    for model, summary in aggregate.items():
        lines.append(
            f"- **{model}**: localization P={summary['loc_precision']}, "
            f"R={summary['loc_recall']}; hat P={summary['p_0']}, R={summary['r_0']}; "
            f"person P={summary['p_1']}, R={summary['r_1']}; "
            f"false hardhats={summary['total_false_hardhat']}; "
            f"predicted={summary['pred_count']} / ground truth={summary['gt_count']}"
        )
    lines += [
        "",
        "## Per-image",
        "",
        "| Model | Image | GT heads | Predicted | Loc P | Loc R | Hat R | Person R | Time |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        metrics = row["metrics"]
        counts = row["counts"] or {}
        lines.append(
            f"| {row['model']} | `{row['id']}` | {row['gtCount']} | "
            f"{sum(counts.values())} | {metrics['loc_precision']} | {metrics['loc_recall']} | "
            f"{metrics['r_0']} | {metrics['r_1']} | {row['latencySeconds']:.2f}s |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "This is a deliberately difficult crowded-small-head stress test. It is evidence for the current serving path, not a full test-set certification.",
    ]
    (ROOT / "docs" / "reports" / "hard-crowded-microheads-conf20-runtime-20261103-new16.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("REPORT_WRITTEN")


if __name__ == "__main__":
    main()


