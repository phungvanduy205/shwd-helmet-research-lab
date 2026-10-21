"""Collect measured artifacts into a versioned acceptance report; never run training."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.quality_metrics import assess_run

TARGET_NOTE = "Mục tiêu nghiệm thu do nhóm đề xuất, không phải tiêu chuẩn pháp lý hoặc chuẩn chung cho mọi công trường."
LIMITATIONS = [
    "Test SHWD lịch sử đã được đánh giá ở các lượt trước; không phải tập kiểm thử công trường mới chưa từng quan sát.",
    "Mũ lưỡi trai, mũ len và mũ xe máy thuộc nhóm không có mũ bảo hộ công trường; đầu bị che hoàn toàn không được tự coi là an toàn.",
    "P/R của evaluator và P/R tại confidence camera là hai phép đo khác nhau. F1 từ macro-P/R không phải trung bình F1 từng lớp.",
    "FPS suy luận ảnh tĩnh không bao gồm camera, JPEG, HTTP, verifier và hiển thị. FPS camera chưa đo không được thay bằng nghịch đảo thời gian suy luận.",
    "Không dùng kết quả test để chọn checkpoint hoặc confidence. Mục tiêu chưa đạt vẫn phải ghi chưa đạt.",
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def attach_details(item, root, run_name):
    path = root / "runs/quality_details" / f"{run_name}-{item['split']}" / "details.json"
    if not path.is_file():
        return
    details = read(path)
    if details.get("weightsSha256") != item.get("checkpointSha256"):
        return
    item["smallObjects"] = details.get("smallObjects")
    item["confusion"] = details.get("confusion")
    item["operatingPoint"] = details.get("operatingPoint")
    item["fixedMetrics"] = details.get("fixedMetrics")
    item.setdefault("artifacts", []).append({"label": "Đánh giá COCO và confidence", "url": f"/api/artifacts/quality_details/{run_name}-{item['split']}/details.json"})


def collect(root):
    runs = []
    for folder in sorted((root / "runs").glob("*")):
        manifest = folder / "shwd-run.json"
        weights = folder / "weights/best.pt"
        if not manifest.is_file() or not weights.is_file():
            continue
        config = read(manifest)
        if not config.get("completed"):
            continue
        sha = digest(weights)
        for split in ("train", "val", "test"):
            source = folder / f"metrics-{split}.json"
            if not source.is_file():
                continue
            payload = read(source)
            if payload.get("provenance", {}).get("weightsSha256") != sha:
                continue
            for measured in payload.get("runs", []):
                if measured.get("split") != split:
                    continue
                item = {
                    "id": measured["id"], "model": measured["model"], "split": split,
                    "checkpointSha256": sha, "trainedEpochs": config.get("epochsCompleted"),
                    "aggregate": measured["metrics"], "perClass": measured.get("perClass", {}),
                    "speed": payload.get("provenance", {}).get("speedMs"),
                    "metadata": {"scope": "Baseline SHWD lịch sử; checkpoint đã hoàn thành", "hardware": measured.get("hardware"), "source": str(source.relative_to(root)).replace("\\", "/")},
                    "artifacts": [],
                }
                confusion = folder / f"confusion-{split}.json"
                if confusion.is_file():
                    item["confusion"] = read(confusion)
                if split == "test":
                    val = folder / "metrics-val.json"
                    if val.is_file():
                        vp = read(val)
                        item["pairedSha256"] = vp.get("provenance", {}).get("weightsSha256")
                        item["valAggregate"] = vp["runs"][0]["metrics"]
                attach_details(item, root, folder.name)
                image = folder / f"evaluation_{split}/confusion_matrix.png"
                if image.is_file():
                    item["artifacts"].append({"label": "Ma trận evaluator (confidence 0,001)", "url": f"/api/artifacts/{folder.name}/evaluation_{split}/confusion_matrix.png"})
                if (folder / f"evaluation_{split}/BoxF1_curve.png").is_file():
                    item["artifacts"].append({"label": "Đường cong F1 của evaluator", "url": f"/api/artifacts/{folder.name}/evaluation_{split}/BoxF1_curve.png"})
                runs.append(assess_run(item))
    # Completed supplemental runs have their own evidence and must stay separate from baselines.
    historical = root / "docs/model-quality/hard_examples_20261021/evaluation.json"
    if historical.is_file():
        for key, model in read(historical).get("models", {}).items():
            training = model["training"]
            sha = training["best_sha256"]
            folder = root / "runs" / Path(training["run_name"]).name
            # Historical reports cannot be attached to a subsequently replaced checkpoint.
            if not (folder / "weights/best.pt").is_file() or digest(folder / "weights/best.pt") != sha:
                continue
            def rename(values):
                return {"precision": values.get("precision"), "recall": values.get("recall"), "map50": values.get("mAP50"), "map5095": values.get("mAP50_95")}
            vr = training.get("results_dict", {})
            item = {
                "id": folder.name + "-test", "model": "YOLOv8" if key == "yolov8" else "YOLO11", "split": "test",
                "checkpointSha256": sha, "trainedEpochs": training["completed_epochs"],
                "aggregate": rename(model["after_test"]["aggregate"]),
                "perClass": {label: rename(values) for label, values in model["after_test"]["per_class"].items()},
                "metadata": {"scope": "Học bổ sung 20 epoch; test SHWD đã dùng trước đây; chưa thay model camera", "source": str(historical.relative_to(root)).replace("\\", "/")},
                "artifacts": [],
                "pairedSha256": sha,
                "valAggregate": {"precision": vr.get("metrics/precision(B)"), "recall": vr.get("metrics/recall(B)"), "map50": vr.get("metrics/mAP50(B)"), "map5095": vr.get("metrics/mAP50-95(B)")},
            }
            attach_details(item, root, folder.name)
            runs.append(assess_run(item))
    return runs


def format_value(row):
    value = row["value"]
    if value is None:
        return "Chưa đo"
    if row["unit"] in ("percent", "pp"):
        return f"{value * 100:.2f}" + ("%" if row["unit"] == "percent" else " điểm %")
    return f"{value:.2f} {row['unit']}"


def export_word(out, data, root):
    dependencies = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node"
    module_path = root / "scripts/report/node_modules"
    if not module_path.is_dir():
        module_path = dependencies / "node_modules"
    env = {**os.environ, "NODE_PATH": os.environ.get("NODE_PATH", str(module_path))}
    node = shutil.which("node") or str(dependencies / "bin/node.exe")
    subprocess.run([node, str(root / "scripts/report_quality.cjs"), str(out)], env=env, check=True)
    data["reports"].append({"label": "Báo cáo Word", "url": "/api/quality/reports/assessment.docx"})
    atomic_json(out / "latest.json", data)


def build(root=ROOT, word=False):
    out = root / "runs/quality"
    data = {"version": 1, "generatedAt": datetime.now(timezone.utc).isoformat(), "targetNote": TARGET_NOTE, "limitations": LIMITATIONS, "runs": collect(root), "reports": [{"label": "Báo cáo Markdown", "url": "/api/quality/reports/assessment.md"}, {"label": "Bảng CSV", "url": "/api/quality/reports/assessment.csv"}]}
    lines = ["# Đánh giá mục tiêu mô hình", "", data["generatedAt"], "", TARGET_NOTE, "", *["- " + text for text in LIMITATIONS], ""]
    status = {"pass": "Đạt", "fail": "Chưa đạt", "missing": "Chưa đo"}
    out.mkdir(parents=True, exist_ok=True)
    with (out / "assessment.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "model", "split", "weights_sha256", "metric", "value", "unit", "target", "status", "method"])
        for item in data["runs"]:
            lines += ["## " + item["id"], "", f"Checkpoint SHA256: `{item['checkpointSha256']}`", "", item["metadata"]["scope"], "", "| Chỉ số | Thực đo | Mục tiêu | Trạng thái |", "|---|---:|---|---|"]
            for row in item["rows"]:
                lines.append(f"| {row['label']} | {format_value(row)} | {row['target']} | {status[row['status']]} |")
                writer.writerow([item["id"], item["model"], item["split"], item["checkpointSha256"], row["label"], row["value"], row["unit"], row["target"], row["status"], row["detail"]])
            lines += ["", *[f"- {r['label']}: {r['detail']}" for r in item["rows"]], ""]
    (out / "assessment.md").write_text("\n".join(lines), encoding="utf-8")
    atomic_json(out / "latest.json", data)
    if word:
        export_word(out, data, root)
    print(f"Collected {len(data['runs'])} measured runs into {out}")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docx", action="store_true")
    args = parser.parse_args()
    build(word=args.docx)
