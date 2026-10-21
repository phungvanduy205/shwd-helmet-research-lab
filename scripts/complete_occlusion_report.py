#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/complete_occlusion_report.py
Academic evaluation, speed benchmark, loss analysis, and DOCX supplemental report generator.
Outputs inside <experiment>/details/ for Project_Report_Machine_Learning_Group1.docx.
"""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in [str(ROOT), str(ROOT / "scripts")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from report_occlusion import fmt_diff, fmt_pct, load_and_validate, sha256_file


def parse_args():
    parser = argparse.ArgumentParser(
        description="Supplemental evaluation, benchmark, and DOCX report generator for occlusion models."
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default="docs/model-quality/occlusion_20261021_cpu",
        help="Path to experiment directory (relative to ROOT or absolute)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="datasets/shwd_construction_occlusion_v3",
        help="Path to dataset directory (relative to ROOT or absolute)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu"],
        help="Device for evaluation and benchmarking (CPU only)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=8,
        help="Batch size for validation runs (default: 8)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="DataLoader workers for CPU validation (default: 0)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Image size for evaluation (default: 640)",
    )
    return parser.parse_args()


def calc_diff(val_a, val_b):
    """Unknown-safe difference helper: returns None if either value is None or non-finite."""
    if val_a is None or val_b is None:
        return None
    try:
        fa, fb = float(val_a), float(val_b)
        if math.isnan(fa) or math.isnan(fb) or math.isinf(fa) or math.isinf(fb):
            return None
        return fa - fb
    except (ValueError, TypeError):
        return None


def fmt_diff_val(diff_val, fmt="{:+.4f}"):
    """Format safe diff value, returning 'Chưa có' when None."""
    if diff_val is None:
        return "Chưa có"
    return fmt.format(diff_val)


def render_settings_markdown(prov_settings: dict) -> str:
    keys = [
        "device", "epochs", "imgsz", "batch", "workers", "optimizer",
        "lr0", "lrf", "seed", "deterministic", "mosaic", "close_mosaic",
    ]
    parts = []
    for k in keys:
        if k in prov_settings:
            parts.append(f"`{k} = {prov_settings[k]}`")
    return ", ".join(parts) if parts else "Chưa có thông tin"


def extract_challenge_statistics(challenge_data: dict) -> dict:
    stats = {}
    for item in challenge_data.get("before", {}).get("raw", []):
        kind = item.get("kind", "unknown")
        if kind not in stats:
            stats[kind] = {
                "cases": 0,
                "fp_box_before": 0,
                "fp_box_after": 0,
                "fp_img_before": 0,
                "fp_img_after": 0,
            }
        stats[kind]["cases"] += 1
        fp_cnt = int(item.get("fp_count", 0))
        stats[kind]["fp_box_before"] += fp_cnt
        if fp_cnt > 0:
            stats[kind]["fp_img_before"] += 1

    for item in challenge_data.get("after", {}).get("raw", []):
        kind = item.get("kind", "unknown")
        if kind not in stats:
            stats[kind] = {
                "cases": 0,
                "fp_box_before": 0,
                "fp_box_after": 0,
                "fp_img_before": 0,
                "fp_img_after": 0,
            }
        fp_cnt = int(item.get("fp_count", 0))
        stats[kind]["fp_box_after"] += fp_cnt
        if fp_cnt > 0:
            stats[kind]["fp_img_after"] += 1

    return stats


def classify_fp_change(before_box: int, after_box: int, before_img: int, after_img: int) -> str:
    delta_box = after_box - before_box
    if delta_box < 0:
        return (
            f"giảm {abs(delta_box)} FP hộp (từ {before_box} xuống {after_box} hộp; "
            f"số ảnh có FP: {before_img} → {after_img})"
        )
    elif delta_box > 0:
        return (
            f"tăng {delta_box} FP hộp (từ {before_box} lên {after_box} hộp; "
            f"số ảnh có FP: {before_img} → {after_img})"
        )
    else:
        return (
            f"không đổi ({before_box} FP hộp; "
            f"số ảnh có FP: {before_img} → {after_img})"
        )


def analyze_loss_history(hist: list) -> str:
    if not hist:
        return "Chưa có dữ liệu lịch sử huấn luyện."

    t_start = hist[0]["train/box_loss"] + hist[0]["train/cls_loss"] + hist[0]["train/dfl_loss"]
    t_end = hist[-1]["train/box_loss"] + hist[-1]["train/cls_loss"] + hist[-1]["train/dfl_loss"]
    v_start = hist[0]["val/box_loss"] + hist[0]["val/cls_loss"] + hist[0]["val/dfl_loss"]
    v_end = hist[-1]["val/box_loss"] + hist[-1]["val/cls_loss"] + hist[-1]["val/dfl_loss"]

    def _diff_str(start, end):
        diff = end - start
        if diff < 0:
            return f"giảm số học {abs(diff):.4f} (từ {start:.4f} tại epoch 1 xuống {end:.4f} tại epoch {len(hist)})"
        elif diff > 0:
            return f"tăng số học {diff:.4f} (từ {start:.4f} tại epoch 1 lên {end:.4f} tại epoch {len(hist)})"
        else:
            return f"không đổi ({start:.4f})"

    return (
        f"Tổng train loss {_diff_str(t_start, t_end)}; "
        f"Tổng val loss {_diff_str(v_start, v_end)}."
    )


def validate_eval_plot_artifacts(eval_dir: Path):
    if not eval_dir.is_dir():
        return False, f"Evaluation directory {eval_dir} does not exist"

    cm_files = [p for p in eval_dir.glob("*confusion_matrix*.png") if p.is_file() and p.stat().st_size > 0]
    if not cm_files:
        return False, f"Non-empty confusion_matrix.png not found in {eval_dir}"

    pr_files = [p for p in eval_dir.glob("*PR_curve.png") if p.is_file() and p.stat().st_size > 0]
    if not pr_files:
        return False, f"Non-empty *PR_curve.png not found in {eval_dir}"

    f1_files = [p for p in eval_dir.glob("*F1_curve.png") if p.is_file() and p.stat().st_size > 0]
    if not f1_files:
        return False, f"Non-empty *F1_curve.png not found in {eval_dir}"

    pred_files = [p for p in eval_dir.glob("val_batch*_pred.*") if p.is_file() and p.stat().st_size > 0]
    if not pred_files:
        return False, f"Non-empty val_batch*_pred.* not found in {eval_dir}"

    return True, ""


def preflight_check(exp_dir: Path, ds_dir: Path, batch: int, workers: int, imgsz: int):
    if batch <= 0:
        sys.exit(f"ERROR: batch must be > 0, got {batch}")
    if workers < 0:
        sys.exit(f"ERROR: workers must be >= 0, got {workers}")
    if imgsz != 640:
        sys.exit(f"ERROR: imgsz must be exactly 640 for this experiment, got {imgsz}")

    status, result, qr, val = load_and_validate(str(exp_dir), str(ds_dir))
    models = result.get("models", {})
    if set(models.keys()) != {"yolov8n", "yolo11n"}:
        sys.exit(f"ERROR: Expected exactly yolov8n and yolo11n, got {list(models.keys())}")

    loss_fields = [
        "train/box_loss", "train/cls_loss", "train/dfl_loss",
        "val/box_loss", "val/cls_loss", "val/dfl_loss",
    ]
    metric_fields = [
        "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)",
    ]
    histories = {}
    for m in ["yolov8n", "yolo11n"]:
        prov = models[m].get("provenance", {})
        settings = prov.get("settings", {})
        comp_ep = prov.get("completed_epochs")
        set_ep = settings.get("epochs")
        if not isinstance(comp_ep, int) or comp_ep <= 0 or comp_ep != set_ep:
            sys.exit(f"ERROR: Model {m} completed_epochs ({comp_ep}) != settings.epochs ({set_ep})")
        if str(settings.get("device", "")).lower() != "cpu":
            sys.exit(f"ERROR: Model {m} settings.device must be 'cpu', got '{settings.get('device')}'")

        bw_path = Path(prov.get("best_weights", ""))
        bw_path = bw_path if bw_path.is_absolute() else (ROOT / bw_path).resolve()
        res_csv = bw_path.parent.parent / "results.csv"
        if not res_csv.is_file() and settings.get("project") and settings.get("name"):
            res_csv = Path(settings["project"]) / settings["name"] / "results.csv"
        if not res_csv.is_file():
            sys.exit(f"ERROR: Model {m} results.csv not found at: {res_csv}")

        with open(res_csv, "r", encoding="utf-8") as f:
            cleaned = [{k.strip(): v.strip() for k, v in r.items() if k} for r in csv.DictReader(f)]
        if len(cleaned) != comp_ep:
            sys.exit(f"ERROR: Model {m} results.csv rows {len(cleaned)} != epochs {comp_ep}")

        m_hist = []
        for idx, r in enumerate(cleaned, start=1):
            ep_raw = r.get("epoch")
            if ep_raw is None or str(ep_raw).strip() == "":
                sys.exit(f"ERROR: Model {m} results.csv row {idx} missing 'epoch' column")
            try:
                ep_float = float(str(ep_raw).strip())
                if not ep_float.is_integer() or int(ep_float) != idx:
                    sys.exit(f"ERROR: Model {m} results.csv row {idx} epoch invalid or mismatch: {ep_raw} (expected {idx})")
            except ValueError:
                sys.exit(f"ERROR: Model {m} results.csv row {idx} epoch cannot be parsed as number: {ep_raw}")

            entry = {"epoch": idx}
            for fld in loss_fields:
                v_str = r.get(fld)
                if v_str is None or v_str == "":
                    sys.exit(f"ERROR: Model {m} results.csv epoch {idx} missing '{fld}'")
                try:
                    vf = float(v_str)
                except ValueError:
                    sys.exit(f"ERROR: Model {m} results.csv epoch {idx} field '{fld}' cannot be parsed as float: {v_str}")
                if math.isnan(vf) or math.isinf(vf) or vf < 0:
                    sys.exit(f"ERROR: Model {m} results.csv epoch {idx} loss '{fld}' non-finite or < 0: {vf}")
                entry[fld] = vf

            for fld in metric_fields:
                v_str = r.get(fld) or r.get(fld.replace("(B)", ""))
                if v_str is None or v_str == "":
                    sys.exit(f"ERROR: Model {m} results.csv epoch {idx} missing '{fld}'")
                try:
                    vf = float(v_str)
                except ValueError:
                    sys.exit(f"ERROR: Model {m} results.csv epoch {idx} field '{fld}' cannot be parsed as float: {v_str}")
                if math.isnan(vf) or math.isinf(vf) or vf < 0.0 or vf > 1.0:
                    sys.exit(f"ERROR: Model {m} results.csv epoch {idx} metric '{fld}' out of range [0, 1] or non-finite: {vf}")
                entry[fld] = vf

            m_hist.append(entry)
        histories[m] = m_hist
    return status, result, qr, val, histories


def check_existing(details_dir: Path, src_sha: str, ds_sha: str, v8_sha: str, v11_sha: str):
    if not details_dir.exists():
        return False
    st_p, det_p = details_dir / "status.json", details_dir / "details.json"
    if not st_p.is_file() or not det_p.is_file():
        sys.exit(f"ERROR: Output '{details_dir}' exists but is incomplete. Manual cleanup required.")
    with open(st_p, "r", encoding="utf-8") as f:
        st = json.load(f)
    with open(det_p, "r", encoding="utf-8") as f:
        det = json.load(f)

    p = det.get("provenance", {})
    m = det.get("models", {})
    if (st.get("phase") != "completed" or p.get("source_result_sha256") != src_sha
            or p.get("dataset_sha256") != ds_sha or m.get("yolov8n", {}).get("best_sha256") != v8_sha
            or m.get("yolo11n", {}).get("best_sha256") != v11_sha):
        sys.exit(f"ERROR: Conflicting provenance in '{details_dir}'. Manual cleanup required.")

    expected = ["metrics-train.csv", "speed-comparison.csv", "history-yolov8n.csv", "history-yolo11n.csv",
                "loss-and-validation-yolov8n.png", "loss-and-validation-yolo11n.png",
                "confusion-test-yolov8n.json", "confusion-test-yolo11n.json", "bo-sung-bao-cao-docx.md",
                "evaluation-train-yolov8n", "evaluation-train-yolo11n",
                "evaluation-test-yolov8n", "evaluation-test-yolo11n"]
    missing = [name for name in expected if not (details_dir / name).exists()]
    if missing:
        sys.exit(f"ERROR: Existing '{details_dir}' missing artifacts: {missing}")

    for mk in ["yolov8n", "yolo11n"]:
        eval_test_dir = details_dir / f"evaluation-test-{mk}"
        ok, err = validate_eval_plot_artifacts(eval_test_dir)
        if not ok:
            sys.exit(f"ERROR: Existing '{details_dir}' invalid: {err}")

    print(f"Details output in '{details_dir}' already completed and matches provenance. Skipping recomputation.")
    return True


def export_history_and_plots(details_dir: Path, m_key: str, hist: list, plt):
    csv_file = details_dir / f"history-{m_key}.csv"
    with open(csv_file, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_box_loss", "train_cls_loss", "train_dfl_loss",
                    "val_box_loss", "val_cls_loss", "val_dfl_loss",
                    "val_precision", "val_recall", "val_mAP50", "val_mAP50_95"])
        for e in hist:
            w.writerow([e["epoch"], e["train/box_loss"], e["train/cls_loss"], e["train/dfl_loss"],
                        e["val/box_loss"], e["val/cls_loss"], e["val/dfl_loss"],
                        e["metrics/precision(B)"], e["metrics/recall(B)"],
                        e["metrics/mAP50(B)"], e["metrics/mAP50-95(B)"]])

    fig, (ax_l, ax_m) = plt.subplots(1, 2, figsize=(13, 5))
    epochs = [e["epoch"] for e in hist]
    for k, lbl, col, ls in [
        ("train/box_loss", "Train Box Loss", "#1f77b4", "-"),
        ("train/cls_loss", "Train Cls Loss", "#ff7f0e", "-"),
        ("train/dfl_loss", "Train DFL Loss", "#2ca02c", "-"),
        ("val/box_loss", "Val Box Loss", "#1f77b4", "--"),
        ("val/cls_loss", "Val Cls Loss", "#ff7f0e", "--"),
        ("val/dfl_loss", "Val DFL Loss", "#2ca02c", "--"),
    ]:
        ax_l.plot(epochs, [e[k] for e in hist], label=lbl, color=col, linestyle=ls)
    ax_l.set_title(f"{m_key}: Train vs Validation Loss")
    ax_l.set_xlabel("Epoch")
    ax_l.set_ylabel("Loss")
    ax_l.grid(True, linestyle=":", alpha=0.6)
    ax_l.legend(loc="upper right", fontsize=8)

    for k, lbl, col in [
        ("metrics/mAP50(B)", "Val mAP50", "#d62728"),
        ("metrics/mAP50-95(B)", "Val mAP50-95", "#9467bd"),
        ("metrics/precision(B)", "Val Precision", "#8c564b"),
        ("metrics/recall(B)", "Val Recall", "#e377c2"),
    ]:
        ax_m.plot(epochs, [e[k] for e in hist], label=lbl, color=col)
    ax_m.set_title(f"{m_key}: Validation Metrics Across Epochs")
    ax_m.set_xlabel("Epoch")
    ax_m.set_ylabel("Score")
    ax_m.set_ylim(0.0, 1.05)
    ax_m.grid(True, linestyle=":", alpha=0.6)
    ax_m.legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    plt.savefig(details_dir / f"loss-and-validation-{m_key}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_markdown_report(result, qr, train_metrics, test_reval_metrics, cm_data, benchmarks, env_info, histories, eval_settings):
    v8, v11 = result["models"]["yolov8n"], result["models"]["yolo11n"]
    st_v8 = extract_challenge_statistics(v8["challenge"])
    st_v11 = extract_challenge_statistics(v11["challenge"])

    tot_ch = sum(s["cases"] for s in st_v8.values())
    total_challenge_cases = tot_ch
    real_ch = st_v8.get("real_construction", {}).get("cases", 0)
    syn_ch = st_v8.get("synthetic_construction", {}).get("cases", 0)
    user_ch = st_v8.get("known_user_regression", {}).get("cases", 0)

    sp = qr.get("split_counts")
    if not sp or not all(k in sp for k in ["train", "val", "test"]):
        raise ValueError(f"Missing or incomplete split_counts in quality report: {sp}")
    t_cnt, v_cnt, te_cnt = sp["train"], sp["val"], sp["test"]
    tot = t_cnt + v_cnt + te_cnt
    if tot <= 0:
        raise ValueError(f"Invalid dataset total count: {tot}")
    pct_t = (t_cnt / tot) * 100.0
    pct_v = (v_cnt / tot) * 100.0
    pct_te = (te_cnt / tot) * 100.0

    cm8, cm11 = cm_data["yolov8n"]["matrix"], cm_data["yolo11n"]["matrix"]
    th8, th11 = cm_data["yolov8n"]["thresholds"], cm_data["yolo11n"]["thresholds"]
    b8, b11 = benchmarks["yolov8n"], benchmarks["yolo11n"]

    v8_test, v11_test = v8["final_test"]["aggregate"], v11["final_test"]["aggregate"]
    v8_dp = calc_diff(test_reval_metrics["yolov8n"]["aggregate"].get("precision"), v8_test.get("precision"))
    v8_dr = calc_diff(test_reval_metrics["yolov8n"]["aggregate"].get("recall"), v8_test.get("recall"))
    v8_dm50 = calc_diff(test_reval_metrics["yolov8n"]["aggregate"].get("mAP50"), v8_test.get("mAP50"))
    v8_dm95 = calc_diff(test_reval_metrics["yolov8n"]["aggregate"].get("mAP50_95"), v8_test.get("mAP50_95"))

    v11_dp = calc_diff(test_reval_metrics["yolo11n"]["aggregate"].get("precision"), v11_test.get("precision"))
    v11_dr = calc_diff(test_reval_metrics["yolo11n"]["aggregate"].get("recall"), v11_test.get("recall"))
    v11_dm50 = calc_diff(test_reval_metrics["yolo11n"]["aggregate"].get("mAP50"), v11_test.get("mAP50"))
    v11_dm95 = calc_diff(test_reval_metrics["yolo11n"]["aggregate"].get("mAP50_95"), v11_test.get("mAP50_95"))

    tg8 = v8["final_test"].get("counts", {}).get("targets_per_class", [None, None])
    tg11 = v11["final_test"].get("counts", {}).get("targets_per_class", [None, None])
    tg8_s = f"{tg8[0]:,} / {tg8[1]:,}" if (tg8 and tg8[0] is not None) else "Chưa rõ"
    tg11_s = f"{tg11[0]:,} / {tg11[1]:,}" if (tg11 and tg11[0] is not None) else "Chưa rõ"

    v8_prov_settings = v8.get("provenance", {}).get("settings", {})
    v11_prov_settings = v11.get("provenance", {}).get("settings", {})
    v8_train_settings_str = render_settings_markdown(v8_prov_settings)
    v11_train_settings_str = render_settings_markdown(v11_prov_settings)
    v8_comp_ep = v8.get("provenance", {}).get("completed_epochs", v8_prov_settings.get("epochs", "Chưa rõ"))
    v11_comp_ep = v11.get("provenance", {}).get("completed_epochs", v11_prov_settings.get("epochs", "Chưa rõ"))

    v8_loss_text = analyze_loss_history(histories.get("yolov8n", []))
    v11_loss_text = analyze_loss_history(histories.get("yolo11n", []))

    v8_hat_rec_diff = fmt_diff(v8['finetuned_val']['per_class']['hat']['recall'], v8['baseline_val']['per_class']['hat']['recall'])
    v8_hat_ap50_diff = fmt_diff(v8['finetuned_val']['per_class']['hat']['mAP50'], v8['baseline_val']['per_class']['hat']['mAP50'])
    v11_hat_rec_diff = fmt_diff(v11['finetuned_val']['per_class']['hat']['recall'], v11['baseline_val']['per_class']['hat']['recall'])
    v11_hat_ap50_diff = fmt_diff(v11['finetuned_val']['per_class']['hat']['mAP50'], v11['baseline_val']['per_class']['hat']['mAP50'])

    v8_u_box_b = st_v8.get("known_user_regression", {}).get("fp_box_before", 0)
    v8_u_box_a = st_v8.get("known_user_regression", {}).get("fp_box_after", 0)
    v8_u_img_b = st_v8.get("known_user_regression", {}).get("fp_img_before", 0)
    v8_u_img_a = st_v8.get("known_user_regression", {}).get("fp_img_after", 0)
    v8_user_desc = classify_fp_change(v8_u_box_b, v8_u_box_a, v8_u_img_b, v8_u_img_a)

    v11_u_box_b = st_v11.get("known_user_regression", {}).get("fp_box_before", 0)
    v11_u_box_a = st_v11.get("known_user_regression", {}).get("fp_box_after", 0)
    v11_u_img_b = st_v11.get("known_user_regression", {}).get("fp_img_before", 0)
    v11_u_img_a = st_v11.get("known_user_regression", {}).get("fp_img_after", 0)
    v11_user_desc = classify_fp_change(v11_u_box_b, v11_u_box_a, v11_u_img_b, v11_u_img_a)

    challenge_rows = []
    kind_labels = {
        "real_construction": "Ảnh công trường thực tế (Real construction)",
        "synthetic_construction": "Lớp phủ che khuất giả lập (Synthetic 2D overlays)",
        "known_user_regression": "Ca kiểm thử thực tế từ người dùng (Known User - notebook trên đầu)",
    }
    for k in sorted(st_v8.keys()):
        lbl = kind_labels.get(k, k)
        c8 = st_v8[k]["cases"]
        b8_b = st_v8[k]["fp_box_before"]
        b8_a = st_v8[k]["fp_box_after"]
        d8_b = b8_a - b8_b
        i8_b = st_v8[k]["fp_img_before"]
        i8_a = st_v8[k]["fp_img_after"]

        b11_b = st_v11.get(k, {}).get("fp_box_before", 0)
        b11_a = st_v11.get(k, {}).get("fp_box_after", 0)
        d11_b = b11_a - b11_b
        i11_b = st_v11.get(k, {}).get("fp_img_before", 0)
        i11_a = st_v11.get(k, {}).get("fp_img_after", 0)

        challenge_rows.append(
            f"| {lbl} | {c8} | {b8_b} box ({i8_b} ảnh) | {b8_a} box ({i8_a} ảnh) | **{d8_b:+d} box** | {b11_b} box ({i11_b} ảnh) | {b11_a} box ({i11_a} ảnh) | **{d11_b:+d} box** |"
        )
    challenge_table_body = "\n".join(challenge_rows) if challenge_rows else "| Chưa có dữ liệu thử thách | 0 | 0 box (0 ảnh) | 0 box (0 ảnh) | 0 box | 0 box (0 ảnh) | 0 box (0 ảnh) | 0 box |"

    return f"""# BÁO CÁO BỔ SUNG THỰC NGHIỆM ĐÁNH GIÁ MÔ HÌNH (PROJECT REPORT MAPPING)
*Tài liệu cung cấp số liệu thực nghiệm chuẩn hóa đối chiếu với các mục trong Project_Report_Machine_Learning_Group1.docx.*

## Bảng đối chiếu mục báo cáo và nguồn dữ liệu (Section-to-Source Mapping)
| Mục DOCX | Nội dung trọng tâm | Nguồn dữ liệu & Tệp minh chứng |
| :--- | :--- | :--- |
| **2.2** | Tập dữ liệu và nhãn ({t_cnt:,} train, {v_cnt:,} val, {te_cnt:,} test; hat/person; procedural 2D overlays) | `data.yaml`, `quality-report.json`, `details/details.json` |
| **2.5** | Cấu hình huấn luyện và tiêu chí chọn checkpoint validation | `result.json` (provenance.settings), `details/details.json` |
| **2.6** | Phương pháp và quy trình đánh giá (train fit, frozen test re-evaluation, phân định ngưỡng) | `details/details.json`, `data.yaml` |
| **3.1** | Môi trường phần cứng và phần mềm (CPU runner, OS, PyTorch, Ultralytics, threads) | `details/details.json` (provenance.environment) |
| **3.2** | Hàm mất mát và độ chính xác huấn luyện thực tế (epoch metrics là val, bảng train) | `results.csv`, `metrics-train.csv`, `history-<model>.csv`, `loss-and-validation-<model>.png` |
| **3.3** | Kết quả trên tập Validation (so sánh baseline_val vs finetuned_val) | `result.json` (baseline_val, finetuned_val) |
| **3.4** | Đánh giá tập kiểm thử chính tắc và ma trận nhầm lẫn 3x3 | `result.json` (final_test), `confusion-test-<model>.json`, `evaluation-test-<model>/` |
| **3.5** | Giới hạn tốc độ khung hình và độ trễ trên CPU | `speed-comparison.csv`, `details/details.json` (benchmark) |
| **3.6** | Phân tích lỗi, đánh đổi và các trường hợp thử thách (challenge suite) | `result.json` (challenge), `challenge_summary.csv` |

---

## Mục 2.2: Tập dữ liệu và quy ước phân lớp (Dataset & Labels)
- **Phân bổ tập dữ liệu**: Tổng cộng **{tot:,}** ảnh, gồm **{t_cnt:,}** ảnh train ({pct_t:.2f}%), **{v_cnt:,}** ảnh validation ({pct_v:.2f}%), và **{te_cnt:,}** ảnh test ({pct_te:.2f}%).
- **Định nghĩa hai lớp đối tượng**:
  - **Class 0 (`hat`)**: Mũ bảo hộ lao động thực tế đang được đội trên đầu (worn safety helmet).
  - **Class 1 (`person`)**: Phần đầu người trần KHÔNG đội mũ bảo hộ (non-helmet head). Đây là vùng đầu không nón, không phải nhận diện toàn bộ cơ thể người lao động.
- **Bộ ca thử thách bổ sung ({tot_ch} trường hợp)**:
  - `real_construction` ({real_ch} ca): Ảnh chụp thực tế tại hiện trường công trường xây dựng với góc chụp khó và che khuất tự nhiên.
  - `synthetic_construction` ({syn_ch} ca): Ảnh công trường gắn các lớp phủ thủ tục 2D (procedural 2D overlays) gồm 6 loại vật thể nhân tạo: `book_roof`, `closed_notebook`, `cardboard_box`, `fabric_bag`, `cloth`, `wood_board` giả lập che khuất cục bộ, không phải vật thể thật được mang tới công trường chụp.
  - `known_user_regression` ({user_ch} ca): Ảnh chụp thực tế của người dùng với quyển vở/sổ đặt TRÊN ĐẦU (notebook ON head) để kiểm tra khả năng phát sinh dương tính giả trên toàn ảnh (whole-image FP) đối với vật thể không phải mũ bảo hộ, không áp dụng giả định vùng ROI không gian hẹp.
- **Giới hạn dữ liệu và bảo vệ quyền riêng tư**: Quy trình kiểm tra nhãn bằng AI chỉ áp dụng cho việc rà soát và bổ sung các nhãn phụ (supplemental labels), không đồng nghĩa toàn bộ nhãn gốc của tập dữ liệu SHWD đã được rà soát thủ công hoàn toàn; thiếu thông tin định danh công trường (site ID) và định danh người lao động (worker ID). Thiết kế hệ thống tuân thủ nguyên tắc không lưu trữ nhận dạng khuôn mặt công nhân theo mặc định.

## Mục 2.5: Thiết lập huấn luyện và chọn lọc Checkpoint Validation (Training Settings)
- **Cấu hình tinh chỉnh YOLOv8n (Training settings)**: {v8_train_settings_str}.
- **Cấu hình tinh chỉnh YOLO11n (Training settings)**: {v11_train_settings_str}.
- **Cấu hình đánh giá (Evaluation settings)**: `device = {eval_settings.get('device', 'cpu')}`, `imgsz = {eval_settings.get('imgsz', 640)}`, `batch = {eval_settings.get('batch', 8)}`, `workers = {eval_settings.get('workers', 0)}` (DataLoader workers cho quá trình đánh giá độc lập với workers huấn luyện).
- **Thời lượng huấn luyện**: {v8_comp_ep} epochs tinh chỉnh cho YOLOv8n và {v11_comp_ep} epochs tinh chỉnh cho YOLO11n.
- **Lưu ý bất đối xứng lịch sử**: Checkpoint xuất phát của YOLO11n trong lịch sử chỉ được huấn luyện 70 epochs (so với 100 epochs của YOLOv8n), do đó đây là baseline chưa hoàn chỉnh (incomplete baseline). Quá trình tinh chỉnh tiếp tục từ checkpoint này mà không cộng dồn bù trừ epoch cũ (`source_epoch = -1`).
- **Tiêu chí chọn checkpoint**: Checkpoint `best.pt` được chọn tự động dựa trên chỉ số tổng hợp `mAP50-95` cao nhất trên tập validation, tuyệt đối không dùng tập test để chọn lọc trọng số hay kiến trúc.

## Mục 2.6: Phương pháp và quy trình đánh giá (Evaluation Methodology)
- **Tập kiểm thử chính tắc (Canonical Test Split)**: Giữ nguyên vẹn {te_cnt:,} ảnh tập test, hoàn toàn đóng băng không can thiệp trong quá trình huấn luyện và chọn lọc trọng số.
- **Đánh giá trên tập huấn luyện (Train Fit Evaluation)**: Đánh giá trọng số đóng băng `best.pt` trên toàn bộ {t_cnt:,} ảnh tập train để đo lường mức độ khớp dữ liệu (optimistic fit estimate), giúp phát hiện khả năng quá khớp khi đối chiếu với tập val/test.
- **Tái đánh giá tập kiểm thử để xuất ma trận nhầm lẫn (Test Re-evaluation)**: Thực hiện một lượt chạy đánh giá độc lập trên tập test với cùng tham số để thu thập ma trận nhầm lẫn chi tiết (3x3 gồm hat, person, background) và các biểu đồ trực quan; giữ số liệu gốc từ `result.json` làm số liệu chính tắc và báo cáo trung thực mọi sai khác số học (nếu có).
- **Phân định các ngưỡng hoạt động (Threshold boundaries)**:
  - Chỉ số mAP (mAP50, mAP50-95) được tích hợp trên toàn bộ đường cong Precision-Recall (integrated PR metric); Precision và Recall được báo cáo tại điểm làm việc do bộ đánh giá lựa chọn dựa trên F1 tối ưu (evaluator-selected maximum F1 operating point), không phải toàn bộ đường cong.
  - Ma trận nhầm lẫn của Ultralytics áp dụng ngưỡng hoạt động cho cả hai mô hình: YOLOv8n (`confusion_matrix_conf = {th8.get('confusion_matrix_conf')}`, `matching_iou = {th8.get('matching_iou')}`, `nms_iou = {th8.get('nms_iou')}`) và YOLO11n (`confusion_matrix_conf = {th11.get('confusion_matrix_conf')}`, `matching_iou = {th11.get('matching_iou')}`, `nms_iou = {th11.get('nms_iou')}`).
  - Đánh giá lỗi challenge sử dụng ngưỡng hoạt động ứng dụng cố định `conf = 0.35` và `nms_iou = 0.7`.

## Mục 3.1: Môi trường phần cứng và phần mềm (Hardware & Software)
| Thành phần | Chi tiết cấu hình |
| :--- | :--- |
| Hệ điều hành (OS) | `{env_info.get('os')}` |
| Phiên bản Python | `{env_info.get('python')}` |
| Phiên bản PyTorch | `{env_info.get('torch')}` |
| Phiên bản Ultralytics | `{env_info.get('ultralytics')}` |
| Thiết bị thực thi (Device) | `{env_info.get('device')}` (Toàn bộ huấn luyện và benchmark chạy trên CPU) |
| Số luồng CPU thực đo khi benchmark | `{env_info.get('cpu_threads')}` luồng |
*Ghi chú: Toàn bộ quá trình đánh giá và benchmark thực hiện tuần tự trên CPU nhằm giảm thiểu phụ thuộc phần cứng chuyên dụng; kết quả trên CPU có thể chịu dao động nhỏ phụ thuộc vào cơ chế điều phối luồng của hệ điều hành.*

## Mục 3.2: Hàm mất mát và độ chính xác huấn luyện thực tế (Loss Curves & Train Fit)
> **CẢNH BÁO QUAN TRỌNG VỀ MÁY HỌC**: Các chỉ số precision, recall, mAP ghi nhận trong file lịch sử huấn luyện `results.csv` sau mỗi epoch thực chất là các chỉ số đánh giá trên **TẬP VALIDATION**, tuyệt đối không được gọi nhầm là 'độ chính xác huấn luyện' (train accuracy).

### Bảng kết quả đánh giá thực tế trên tập huấn luyện (Optimistic Fit Estimate - {t_cnt:,} ảnh)
| Mô hình | Split | mAP50-95 (All) | mAP50 (All) | Precision (All) | Recall (All) | mAP50 (hat) | Recall (hat) | mAP50 (person) | Recall (person) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **yolov8n** | train | {fmt_pct(train_metrics['yolov8n']['aggregate']['mAP50_95'])} | {fmt_pct(train_metrics['yolov8n']['aggregate']['mAP50'])} | {fmt_pct(train_metrics['yolov8n']['aggregate']['precision'])} | {fmt_pct(train_metrics['yolov8n']['aggregate']['recall'])} | {fmt_pct(train_metrics['yolov8n']['per_class']['hat']['mAP50'])} | {fmt_pct(train_metrics['yolov8n']['per_class']['hat']['recall'])} | {fmt_pct(train_metrics['yolov8n']['per_class']['person']['mAP50'])} | {fmt_pct(train_metrics['yolov8n']['per_class']['person']['recall'])} |
| **yolo11n** | train | {fmt_pct(train_metrics['yolo11n']['aggregate']['mAP50_95'])} | {fmt_pct(train_metrics['yolo11n']['aggregate']['mAP50'])} | {fmt_pct(train_metrics['yolo11n']['aggregate']['precision'])} | {fmt_pct(train_metrics['yolo11n']['aggregate']['recall'])} | {fmt_pct(train_metrics['yolo11n']['per_class']['hat']['mAP50'])} | {fmt_pct(train_metrics['yolo11n']['per_class']['hat']['recall'])} | {fmt_pct(train_metrics['yolo11n']['per_class']['person']['mAP50'])} | {fmt_pct(train_metrics['yolo11n']['per_class']['person']['recall'])} |

- **Phân tích hàm mất mát**: Hàm mất mát phân rã thành 3 thành phần: `box_loss` (hộp bao), `cls_loss` (nhãn phân loại), và `dfl_loss` (phân phối biên). Biểu đồ được lưu tại `details/loss-and-validation-yolov8n.png` và `details/loss-and-validation-yolo11n.png`.
- **Đánh giá diễn biến hàm mất mát**:
  - **YOLOv8n**: {v8_loss_text}
  - **YOLO11n**: {v11_loss_text}
  - *Lưu ý*: Quá trình huấn luyện kéo dài 12 epochs theo ngân sách thực nghiệm đã định. Các kết luận trên chỉ phản ánh biến động số học giữa epoch đầu và epoch cuối của giai đoạn tinh chỉnh 12 epochs; không suy diễn sự hội tụ tuyệt đối hoặc hội tụ toàn cục khi chưa có đánh giá đa chu kỳ mở rộng.

## Mục 3.3: Kết quả trên tập Validation (Validation Results)
| Mô hình | Giai đoạn | mAP50-95 | mAP50 | Precision | Recall | mAP50 (hat) | Recall (hat) | mAP50 (person) | Recall (person) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| YOLOv8n | Baseline | {fmt_pct(v8['baseline_val']['aggregate']['mAP50_95'])} | {fmt_pct(v8['baseline_val']['aggregate']['mAP50'])} | {fmt_pct(v8['baseline_val']['aggregate']['precision'])} | {fmt_pct(v8['baseline_val']['aggregate']['recall'])} | {fmt_pct(v8['baseline_val']['per_class']['hat']['mAP50'])} | {fmt_pct(v8['baseline_val']['per_class']['hat']['recall'])} | {fmt_pct(v8['baseline_val']['per_class']['person']['mAP50'])} | {fmt_pct(v8['baseline_val']['per_class']['person']['recall'])} |
| YOLOv8n | Finetuned | {fmt_pct(v8['finetuned_val']['aggregate']['mAP50_95'])} | {fmt_pct(v8['finetuned_val']['aggregate']['mAP50'])} | {fmt_pct(v8['finetuned_val']['aggregate']['precision'])} | {fmt_pct(v8['finetuned_val']['aggregate']['recall'])} | {fmt_pct(v8['finetuned_val']['per_class']['hat']['mAP50'])} | {fmt_pct(v8['finetuned_val']['per_class']['hat']['recall'])} | {fmt_pct(v8['finetuned_val']['per_class']['person']['mAP50'])} | {fmt_pct(v8['finetuned_val']['per_class']['person']['recall'])} |
| YOLOv8n | **Chênh lệch** | **{fmt_diff(v8['finetuned_val']['aggregate']['mAP50_95'], v8['baseline_val']['aggregate']['mAP50_95'])}** | **{fmt_diff(v8['finetuned_val']['aggregate']['mAP50'], v8['baseline_val']['aggregate']['mAP50'])}** | **{fmt_diff(v8['finetuned_val']['aggregate']['precision'], v8['baseline_val']['aggregate']['precision'])}** | **{fmt_diff(v8['finetuned_val']['aggregate']['recall'], v8['baseline_val']['aggregate']['recall'])}** | **{fmt_diff(v8['finetuned_val']['per_class']['hat']['mAP50'], v8['baseline_val']['per_class']['hat']['mAP50'])}** | **{fmt_diff(v8['finetuned_val']['per_class']['hat']['recall'], v8['baseline_val']['per_class']['hat']['recall'])}** | **{fmt_diff(v8['finetuned_val']['per_class']['person']['mAP50'], v8['baseline_val']['per_class']['person']['mAP50'])}** | **{fmt_diff(v8['finetuned_val']['per_class']['person']['recall'], v8['baseline_val']['per_class']['person']['recall'])}** |
| YOLO11n | Baseline | {fmt_pct(v11['baseline_val']['aggregate']['mAP50_95'])} | {fmt_pct(v11['baseline_val']['aggregate']['mAP50'])} | {fmt_pct(v11['baseline_val']['aggregate']['precision'])} | {fmt_pct(v11['baseline_val']['aggregate']['recall'])} | {fmt_pct(v11['baseline_val']['per_class']['hat']['mAP50'])} | {fmt_pct(v11['baseline_val']['per_class']['hat']['recall'])} | {fmt_pct(v11['baseline_val']['per_class']['person']['mAP50'])} | {fmt_pct(v11['baseline_val']['per_class']['person']['recall'])} |
| YOLO11n | Finetuned | {fmt_pct(v11['finetuned_val']['aggregate']['mAP50_95'])} | {fmt_pct(v11['finetuned_val']['aggregate']['mAP50'])} | {fmt_pct(v11['finetuned_val']['aggregate']['precision'])} | {fmt_pct(v11['finetuned_val']['aggregate']['recall'])} | {fmt_pct(v11['finetuned_val']['per_class']['hat']['mAP50'])} | {fmt_pct(v11['finetuned_val']['per_class']['hat']['recall'])} | {fmt_pct(v11['finetuned_val']['per_class']['person']['mAP50'])} | {fmt_pct(v11['finetuned_val']['per_class']['person']['recall'])} |
| YOLO11n | **Chênh lệch** | **{fmt_diff(v11['finetuned_val']['aggregate']['mAP50_95'], v11['baseline_val']['aggregate']['mAP50_95'])}** | **{fmt_diff(v11['finetuned_val']['aggregate']['mAP50'], v11['baseline_val']['aggregate']['mAP50'])}** | **{fmt_diff(v11['finetuned_val']['aggregate']['precision'], v11['baseline_val']['aggregate']['precision'])}** | **{fmt_diff(v11['finetuned_val']['aggregate']['recall'], v11['baseline_val']['aggregate']['recall'])}** | **{fmt_diff(v11['finetuned_val']['per_class']['hat']['mAP50'], v11['baseline_val']['per_class']['hat']['mAP50'])}** | **{fmt_diff(v11['finetuned_val']['per_class']['hat']['recall'], v11['baseline_val']['per_class']['hat']['recall'])}** | **{fmt_diff(v11['finetuned_val']['per_class']['person']['mAP50'], v11['baseline_val']['per_class']['person']['mAP50'])}** | **{fmt_diff(v11['finetuned_val']['per_class']['person']['recall'], v11['baseline_val']['per_class']['person']['recall'])}** |

## Mục 3.4: Đánh giá tập kiểm thử chính tắc và ma trận nhầm lẫn (Test Evaluation & Confusion Matrix)
### Bảng kết quả chính tắc trên tập kiểm thử ({te_cnt:,} ảnh)
| Mô hình | Targets (hat / person) | mAP50-95 | mAP50 | Precision | Recall | mAP50 (hat) | Recall (hat) | mAP50 (person) | Recall (person) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv8n** | {tg8_s} | {fmt_pct(v8_test['mAP50_95'])} | {fmt_pct(v8_test['mAP50'])} | {fmt_pct(v8_test['precision'])} | {fmt_pct(v8_test['recall'])} | {fmt_pct(v8['final_test']['per_class']['hat']['mAP50'])} | {fmt_pct(v8['final_test']['per_class']['hat']['recall'])} | {fmt_pct(v8['final_test']['per_class']['person']['mAP50'])} | {fmt_pct(v8['final_test']['per_class']['person']['recall'])} |
| **YOLO11n** | {tg11_s} | {fmt_pct(v11_test['mAP50_95'])} | {fmt_pct(v11_test['mAP50'])} | {fmt_pct(v11_test['precision'])} | {fmt_pct(v11_test['recall'])} | {fmt_pct(v11['final_test']['per_class']['hat']['mAP50'])} | {fmt_pct(v11['final_test']['per_class']['hat']['recall'])} | {fmt_pct(v11['final_test']['per_class']['person']['mAP50'])} | {fmt_pct(v11['final_test']['per_class']['person']['recall'])} |

- **Đối chiếu số liệu tái đánh giá so với kiểm thử chính tắc**:
  - YOLOv8n: ΔPrecision = {fmt_diff_val(v8_dp)}, ΔRecall = {fmt_diff_val(v8_dr)}, ΔmAP50 = {fmt_diff_val(v8_dm50)}, ΔmAP50-95 = {fmt_diff_val(v8_dm95)}.
  - YOLO11n: ΔPrecision = {fmt_diff_val(v11_dp)}, ΔRecall = {fmt_diff_val(v11_dr)}, ΔmAP50 = {fmt_diff_val(v11_dm50)}, ΔmAP50-95 = {fmt_diff_val(v11_dm95)}.
  - *Số liệu chính tắc trong `result.json` được bảo lưu làm cơ sở công bố.*

### Ma trận nhầm lẫn kiểm thử 3x3 (YOLOv8n: confusion_matrix_conf={th8.get('confusion_matrix_conf')}, matching_iou={th8.get('matching_iou')}, nms_iou={th8.get('nms_iou')}; YOLO11n: confusion_matrix_conf={th11.get('confusion_matrix_conf')}, matching_iou={th11.get('matching_iou')}, nms_iou={th11.get('nms_iou')})
#### YOLOv8n Test Confusion Matrix
| Nhãn dự đoán \\ Nhãn thực tế | Thực tế: `hat` | Thực tế: `person` | Thực tế: `background` |
| :--- | :---: | :---: | :---: |
| **Dự đoán: `hat`** | **{cm8[0][0]:,}** (TP hat) | {cm8[0][1]:,} (FP nhầm từ person) | {cm8[0][2]:,} (FP nhầm từ nền) |
| **Dự đoán: `person`** | {cm8[1][0]:,} (FN hat nhầm sang person) | **{cm8[1][1]:,}** (TP person) | {cm8[1][2]:,} (FP nhầm từ nền) |
| **Dự đoán: `background`** (Bỏ sót) | {cm8[2][0]:,} (FN hat bỏ sót) | {cm8[2][1]:,} (FN person bỏ sót) | - |

#### YOLO11n Test Confusion Matrix
| Nhãn dự đoán \\ Nhãn thực tế | Thực tế: `hat` | Thực tế: `person` | Thực tế: `background` |
| :--- | :---: | :---: | :---: |
| **Dự đoán: `hat`** | **{cm11[0][0]:,}** (TP hat) | {cm11[0][1]:,} (FP nhầm từ person) | {cm11[0][2]:,} (FP nhầm từ nền) |
| **Dự đoán: `person`** | {cm11[1][0]:,} (FN hat nhầm sang person) | **{cm11[1][1]:,}** (TP person) | {cm11[1][2]:,} (FP nhầm từ nền) |
| **Dự đoán: `background`** (Bỏ sót) | {cm11[2][0]:,} (FN hat bỏ sót) | {cm11[2][1]:,} (FN person bỏ sót) | - |

*Các tệp biểu đồ ma trận nhầm lẫn và đường cong PR trực quan được lưu trữ tại `details/evaluation-test-yolov8n/` và `details/evaluation-test-yolo11n/`.*

## Mục 3.5: Giới hạn tốc độ khung hình và độ trễ (Inference Speed & Latency)
| Mô hình | Thiết bị | Batch | CPU Threads | Số mẫu đo | Mean (ms) | Median (ms) | P95 (ms) | FPS (Pipeline) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv8n** | {b8['device']} | {b8['batch']} | {b8['cpu_threads']} | {b8['measurements']} | {b8['meanMs']:.2f} | {b8['medianMs']:.2f} | {b8['p95Ms']:.2f} | **{b8['fps']:.2f}** |
| **YOLO11n** | {b11['device']} | {b11['batch']} | {b11['cpu_threads']} | {b11['measurements']} | {b11['meanMs']:.2f} | {b11['medianMs']:.2f} | {b11['p95Ms']:.2f} | **{b11['fps']:.2f}** |

> **CẢNH BÁO GIỚI HẠN KỸ THUẬT VỀ TỐC ĐỘ**:
> - Tốc độ FPS đo lường ở trên là tốc độ của **pipeline suy luận Python trên CPU từ ảnh PIL RGB đã decode sẵn trong RAM sang bounding box**.
> - Đây **KHÔNG PHẢI** là tốc độ FPS thực tế khi triển khai camera giám sát hay webcam tại công trường, vì chưa bao gồm độ trễ đọc file từ đĩa, độ trễ decode luồng nén JPEG/H.264, độ trễ truyền tải mạng HTTP/RTSP và độ trễ render giao diện người dùng.
> - Tốc độ FPS trên luồng video thực tế hiện là **chưa đo đạc (unknown)** và tuyệt đối không được tự ý suy diễn từ tốc độ ảnh tĩnh.

## Mục 3.6: Phân tích lỗi, đánh đổi và các ca thử thách (Challenge Suite & Trade-offs)
### Bảng tổng hợp số lượng phát hiện dương tính giả (False Positive) theo từng nhóm thử thách ({total_challenge_cases} ca)
| Nhóm thử thách | Số ca | YOLOv8n Trước | YOLOv8n Sau | Δ FP Box (v8) | YOLO11n Trước | YOLO11n Sau | Δ FP Box (v11) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{challenge_table_body}

- **Đánh giá ca thử nghiệm thực tế từ người dùng (`known_user_regression`)**:
  - Ca kiểm thử người dùng gồm {st_v8.get('known_user_regression', {}).get('cases', 0)} ảnh chụp thực tế người để quyển sổ (`closed_notebook`) trên đầu. Đánh giá FP được tính trên toàn bộ ảnh (không khoanh vùng ROI không gian hẹp).
  - Kết quả với **YOLOv8n**: {v8_user_desc}.
  - Kết quả với **YOLO11n**: {v11_user_desc}.
- **Đánh đổi chỉ số và hiện tượng thoái lui (Trade-offs & Regressions)**:
  - Tinh chỉnh mô hình trên tập bổ sung nhằm giảm FP đối với các vật thể che khuất/dạng vòm có thể gây đánh đổi hoặc thoái lui đối với khả năng nhận diện mũ bảo hộ tiêu chuẩn:
    - **YOLOv8n**: Biến động lớp `hat` trên tập validation: ΔRecall = {v8_hat_rec_diff}, ΔmAP50 = {v8_hat_ap50_diff}.
    - **YOLO11n**: Biến động lớp `hat` trên tập validation: ΔRecall = {v11_hat_rec_diff}, ΔmAP50 = {v11_hat_ap50_diff}.
  - *Cảnh báo ngân sách và tính bất đối xứng lịch sử*: Giai đoạn tinh chỉnh chỉ kéo dài trong ngân sách giới hạn **12 epochs** (so với nền tảng tiền huấn luyện lịch sử bất đối xứng: 100 epochs đối với YOLOv8n và 70 epochs đối với YOLO11n). Tập thử thách {total_challenge_cases} ca mang tính kiểm tra định hướng cục bộ; thực nghiệm **không khẳng định đã xử lý triệt để hoặc vạn năng** mọi trường hợp vật thể che khuất hay mọi quyển sổ/vật thể dạng vòm ngoài thực tế.
  - Mô hình chỉ tập trung vào bài toán nón bảo hộ và vùng đầu người, không có năng lực nhận diện toàn bộ hành vi an toàn lao động hay các trang bị bảo hộ cá nhân khác (áo phản quang, găng tay, đai an toàn).
"""


def main():
    args = parse_args()

    exp_path = Path(args.experiment)
    exp_dir = exp_path if exp_path.is_absolute() else (ROOT / exp_path).resolve()

    ds_path = Path(args.dataset)
    ds_dir = ds_path if ds_path.is_absolute() else (ROOT / ds_path).resolve()

    if not exp_dir.is_dir():
        sys.exit(f"ERROR: Experiment directory not found: {exp_dir}")
    if not ds_dir.is_dir():
        sys.exit(f"ERROR: Dataset directory not found: {ds_dir}")

    # Step 1: Preflight validation
    status, result, qr, val, histories = preflight_check(
        exp_dir, ds_dir, batch=args.batch, workers=args.workers, imgsz=args.imgsz
    )

    details_dir = exp_dir / "details"
    result_json_path = exp_dir / "result.json"
    src_result_sha = sha256_file(str(result_json_path))
    ds_yaml_path = ds_dir / "data.yaml"
    ds_yaml_sha = sha256_file(str(ds_yaml_path))

    v8_best_sha = result["models"]["yolov8n"]["provenance"]["best_sha256"]
    v11_best_sha = result["models"]["yolo11n"]["provenance"]["best_sha256"]

    # Step 2: Check caching / idempotency
    if check_existing(details_dir, src_result_sha, ds_yaml_sha, v8_best_sha, v11_best_sha):
        return

    # Step 3: Initialize output directory and status
    details_dir.mkdir(parents=True, exist_ok=False)

    def write_status(phase, **kwargs):
        st = {"phase": phase, "updated_at": datetime.now(timezone.utc).isoformat(), **kwargs}
        with open(details_dir / "status.json", "w", encoding="utf-8") as f:
            json.dump(st, f, indent=2, allow_nan=False)

    write_status("in_progress", message="Initialized details evaluation")

    try:
        # Step 4: Heavy imports after preflight
        os.environ["YOLO_CONFIG_DIR"] = str((ROOT / "backend" / "ultralytics-settings").resolve())
        os.environ["OMP_NUM_THREADS"] = "4"

        import inspect
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import torch
        from ultralytics import YOLO
        from train_occlusion import parse_metrics, verify_model_names
        from analyze_errors import benchmark_predict

        initial_cpu_threads = torch.get_num_threads()

        env_info = {
            "os": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "ultralytics": importlib.metadata.version("ultralytics"),
            "cpu_threads": initial_cpu_threads,
            "device": args.device,
        }

        test_img_dir = ds_dir / "images" / "test"
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        test_paths = sorted([p for p in test_img_dir.iterdir() if p.suffix.lower() in exts])
        if len(test_paths) < 100:
            raise ValueError(f"Expected at least 100 test images for benchmark, found {len(test_paths)}")

        train_metrics = {}
        test_reval_metrics = {}
        cm_data = {}
        benchmarks = {}
        bench_threads = {}

        # Step 5: Sequential evaluation for each model
        for m_key in ["yolov8n", "yolo11n"]:
            prov = result["models"][m_key]["provenance"]
            best_pt = Path(prov["best_weights"])
            best_pt = best_pt if best_pt.is_absolute() else (ROOT / best_pt).resolve()
            if not best_pt.is_file():
                raise FileNotFoundError(f"Best weights not found: {best_pt}")

            write_status("in_progress", current_model=m_key, subphase="train_evaluation")
            model = YOLO(str(best_pt))
            verify_model_names(model)

            # A. Train evaluation
            train_eval_name = f"evaluation-train-{m_key}"
            train_res = model.val(
                data=str(ds_yaml_path),
                split="train",
                imgsz=args.imgsz,
                batch=args.batch,
                device=args.device,
                workers=args.workers,
                conf=0.001,
                iou=0.7,
                max_det=300,
                plots=False,
                save_json=False,
                project=str(details_dir),
                name=train_eval_name,
                exist_ok=False,
            )
            train_metrics[m_key] = parse_metrics(train_res)

            # B. Test re-evaluation
            write_status("in_progress", current_model=m_key, subphase="test_reevaluation")
            test_eval_name = f"evaluation-test-{m_key}"
            test_res = model.val(
                data=str(ds_yaml_path),
                split="test",
                imgsz=args.imgsz,
                batch=args.batch,
                device=args.device,
                workers=args.workers,
                conf=0.001,
                iou=0.7,
                max_det=300,
                plots=True,
                save_json=False,
                project=str(details_dir),
                name=test_eval_name,
                exist_ok=False,
            )
            test_reval_metrics[m_key] = parse_metrics(test_res)

            test_eval_dir = details_dir / test_eval_name
            ok_plot, err_plot = validate_eval_plot_artifacts(test_eval_dir)
            if not ok_plot:
                raise RuntimeError(f"Test evaluation plot artifacts invalid for {m_key}: {err_plot}")

            cm_obj = getattr(test_res, "confusion_matrix", None)
            if cm_obj is None and hasattr(test_res, "validator"):
                cm_obj = getattr(test_res.validator, "confusion_matrix", None)
            if cm_obj is None or getattr(cm_obj, "matrix", None) is None:
                raise RuntimeError(f"Confusion matrix unavailable for {m_key}")

            raw_names = getattr(cm_obj, "names", None)
            if isinstance(raw_names, (list, tuple)):
                norm_names = {i: str(n) for i, n in enumerate(raw_names)}
            elif isinstance(raw_names, dict):
                norm_names = {int(k): str(v) for k, v in raw_names.items()}
            else:
                raise ValueError(f"Confusion matrix names missing or unsupported format for {m_key}: {raw_names}")

            if norm_names != {0: "hat", 1: "person"}:
                raise ValueError(
                    f"Confusion matrix names mismatch for {m_key}: got {norm_names}, expected {{0: 'hat', 1: 'person'}}"
                )

            try:
                sig = inspect.signature(cm_obj.process_batch)
                matching_iou = float(sig.parameters["iou_thres"].default)
            except Exception:
                matching_iou = 0.45

            cm_matrix = cm_obj.matrix
            if cm_matrix.shape != (3, 3):
                raise ValueError(f"Confusion matrix shape for {m_key} is {cm_matrix.shape}, expected (3, 3)")

            matrix_cells = []
            total_cm = 0
            for r_i, row in enumerate(cm_matrix):
                r_vals = []
                for c_i, cell in enumerate(row):
                    val_c = float(cell)
                    if math.isnan(val_c) or math.isinf(val_c) or val_c < 0:
                        raise ValueError(f"Invalid confusion matrix cell at [{r_i}, {c_i}] for {m_key}: {val_c}")
                    if not val_c.is_integer():
                        raise ValueError(f"Confusion matrix cell at [{r_i}, {c_i}] for {m_key} is non-integer: {val_c}")
                    cnt = int(val_c)
                    r_vals.append(cnt)
                    total_cm += cnt
                matrix_cells.append(r_vals)

            if total_cm <= 0:
                raise ValueError(f"Confusion matrix for {m_key} has all zero counts")

            gt_hat_sum = matrix_cells[0][0] + matrix_cells[1][0] + matrix_cells[2][0]
            gt_person_sum = matrix_cells[0][1] + matrix_cells[1][1] + matrix_cells[2][1]

            ft_counts = result.get("models", {}).get(m_key, {}).get("final_test", {}).get("counts") or {}
            raw_targets = ft_counts.get("targets_per_class") if isinstance(ft_counts, dict) else None

            is_valid_targets = (
                isinstance(raw_targets, (list, tuple))
                and len(raw_targets) == 2
                and raw_targets[0] is not None
                and raw_targets[1] is not None
                and not isinstance(raw_targets[0], bool)
                and not isinstance(raw_targets[1], bool)
                and isinstance(raw_targets[0], (int, float))
                and isinstance(raw_targets[1], (int, float))
                and float(raw_targets[0]).is_integer()
                and float(raw_targets[1]).is_integer()
                and int(raw_targets[0]) >= 0
                and int(raw_targets[1]) >= 0
            )

            if is_valid_targets:
                exp_hat_targets = int(raw_targets[0])
                exp_person_targets = int(raw_targets[1])
                if gt_hat_sum != exp_hat_targets:
                    raise ValueError(
                        f"Confusion matrix GT hat sum ({gt_hat_sum}) != final_test targets ({exp_hat_targets}) for {m_key}"
                    )
                if gt_person_sum != exp_person_targets:
                    raise ValueError(
                        f"Confusion matrix GT person sum ({gt_person_sum}) != final_test targets ({exp_person_targets}) for {m_key}"
                    )
                verification_status = "verified"
                expected_targets = [exp_hat_targets, exp_person_targets]
            else:
                exp_hat_targets = None
                exp_person_targets = None
                verification_status = "unknown"
                expected_targets = None

            cm_data[m_key] = {
                "model": m_key,
                "labels": ["hat", "person", "background"],
                "rows": "predicted",
                "columns": "true",
                "matrix": matrix_cells,
                "conf": 0.001,
                "matching_iou": matching_iou,
                "expected_targets": expected_targets,
                "expected_targets_per_class": expected_targets,
                "verification_status": verification_status,
                "thresholds": {
                    "nms_iou": 0.7,
                    "matching_iou": matching_iou,
                    "confusion_matrix_conf": 0.001,
                    "max_det": 300,
                    "note": f"Confusion matrix matching IoU ({matching_iou}) is distinct from NMS IoU (0.7). Actual confidence threshold passed by DetectionValidator is 0.001.",
                },
            }
            with open(details_dir / f"confusion-test-{m_key}.json", "w", encoding="utf-8") as f:
                json.dump(cm_data[m_key], f, indent=2, allow_nan=False)

            # C. Benchmark
            write_status("in_progress", current_model=m_key, subphase="benchmark")
            th_before = torch.get_num_threads()
            bench = benchmark_predict(model, test_paths, args.imgsz, args.device)
            th_after = torch.get_num_threads()
            if th_before != th_after:
                raise RuntimeError(
                    f"CPU threads mutated during benchmark for {m_key}: before={th_before}, after={th_after}"
                )
            bench_threads[m_key] = th_before

            if bench.get("measurements") != 100:
                raise ValueError(f"Benchmark measurements count must be 100, got {bench.get('measurements')}")
            for k in ["meanMs", "medianMs", "p95Ms", "fps"]:
                vb = bench.get(k)
                if vb is None or math.isnan(vb) or math.isinf(vb) or vb <= 0:
                    raise ValueError(f"Invalid benchmark metric {k}: {vb}")
            expected_fps = 1000.0 / bench["meanMs"]
            if abs(bench["fps"] - expected_fps) > 0.05:
                raise ValueError(f"Benchmark fps {bench['fps']} != 1000/meanMs {expected_fps}")
            bench["device"] = args.device
            bench["cpu_threads"] = th_before
            bench["cpu_threads_before"] = th_before
            bench["cpu_threads_after"] = th_after
            benchmarks[m_key] = bench

            # D. History CSV & Plots
            write_status("in_progress", current_model=m_key, subphase="history_and_plots")
            export_history_and_plots(details_dir, m_key, histories[m_key], plt)

        if bench_threads["yolov8n"] != bench_threads["yolo11n"]:
            raise RuntimeError(
                f"CPU threads mismatch across models: yolov8n={bench_threads['yolov8n']}, yolo11n={bench_threads['yolo11n']}"
            )
        measured_cpu_threads = bench_threads["yolov8n"]
        env_info["cpu_threads"] = measured_cpu_threads

        # Step 6: Write metrics-train.csv
        with open(details_dir / "metrics-train.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([
                "model", "split", "precision_all", "recall_all", "mAP50_all", "mAP50_95_all",
                "precision_hat", "recall_hat", "mAP50_hat", "mAP50_95_hat",
                "precision_person", "recall_person", "mAP50_person", "mAP50_95_person"
            ])
            for m in ["yolov8n", "yolo11n"]:
                tm = train_metrics[m]
                agg = tm["aggregate"]
                h_cls = tm["per_class"].get("hat", {})
                p_cls = tm["per_class"].get("person", {})
                writer.writerow([
                    m, "train",
                    agg.get("precision"), agg.get("recall"), agg.get("mAP50"), agg.get("mAP50_95"),
                    h_cls.get("precision"), h_cls.get("recall"), h_cls.get("mAP50"), h_cls.get("mAP50_95"),
                    p_cls.get("precision"), p_cls.get("recall"), p_cls.get("mAP50"), p_cls.get("mAP50_95"),
                ])

        # Step 7: Write speed-comparison.csv
        with open(details_dir / "speed-comparison.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([
                "model", "device", "batch", "cpu_threads", "measurements",
                "mean_ms", "median_ms", "p95_ms", "fps",
                "ac_power_start", "ac_power_end", "method"
            ])
            for m in ["yolov8n", "yolo11n"]:
                b = benchmarks[m]
                writer.writerow([
                    m, args.device, b["batch"], b["cpu_threads"], b["measurements"],
                    round(b["meanMs"], 2), round(b["medianMs"], 2), round(b["p95Ms"], 2), round(b["fps"], 2),
                    b["acPowerStart"], b["acPowerEnd"], b["method"]
                ])

        # Step 8: Write bo-sung-bao-cao-docx.md
        eval_settings = {
            "imgsz": args.imgsz,
            "batch": args.batch,
            "workers": args.workers,
            "device": args.device,
            "conf": 0.001,
            "iou": 0.7,
            "max_det": 300,
        }
        md_text = build_markdown_report(
            result, qr, train_metrics, test_reval_metrics, cm_data, benchmarks, env_info, histories, eval_settings
        )
        with open(details_dir / "bo-sung-bao-cao-docx.md", "w", encoding="utf-8") as f:
            f.write(md_text)

        # Step 9: Write details.json
        details_data = {
            "provenance": {
                "source_result_sha256": src_result_sha,
                "dataset_sha256": ds_yaml_sha,
                "dataset_path": str(ds_dir),
                "experiment_path": str(exp_dir),
                "environment": env_info,
                "evaluation_settings": eval_settings,
                "benchmark_boundaries": {
                    "warmup": 10,
                    "measurements": 100,
                    "batch": 1,
                    "device": args.device,
                    "scope": "PIL RGB decoded test images to boxes on CPU; synchronized GPU; excludes disk, JPEG decode, HTTP and display. NOT actual video/camera FPS.",
                },
            },
            "models": {
                "yolov8n": {
                    "best_sha256": v8_best_sha,
                    "train_evaluation": train_metrics["yolov8n"],
                    "test_reevaluation": {
                        "canonical": result["models"]["yolov8n"]["final_test"],
                        "reevaluated": test_reval_metrics["yolov8n"],
                        "diff": {
                            "precision": calc_diff(test_reval_metrics["yolov8n"]["aggregate"].get("precision"), result["models"]["yolov8n"]["final_test"]["aggregate"].get("precision")),
                            "recall": calc_diff(test_reval_metrics["yolov8n"]["aggregate"].get("recall"), result["models"]["yolov8n"]["final_test"]["aggregate"].get("recall")),
                            "mAP50": calc_diff(test_reval_metrics["yolov8n"]["aggregate"].get("mAP50"), result["models"]["yolov8n"]["final_test"]["aggregate"].get("mAP50")),
                            "mAP50_95": calc_diff(test_reval_metrics["yolov8n"]["aggregate"].get("mAP50_95"), result["models"]["yolov8n"]["final_test"]["aggregate"].get("mAP50_95")),
                        },
                        "artifacts_dir": "evaluation-test-yolov8n",
                        "confusion_matrix_file": "confusion-test-yolov8n.json",
                        "confusion_matrix": cm_data["yolov8n"]["matrix"],
                    },
                    "benchmark": benchmarks["yolov8n"],
                    "history_file": "history-yolov8n.csv",
                    "loss_curve_plot": "loss-and-validation-yolov8n.png",
                },
                "yolo11n": {
                    "best_sha256": v11_best_sha,
                    "train_evaluation": train_metrics["yolo11n"],
                    "test_reevaluation": {
                        "canonical": result["models"]["yolo11n"]["final_test"],
                        "reevaluated": test_reval_metrics["yolo11n"],
                        "diff": {
                            "precision": calc_diff(test_reval_metrics["yolo11n"]["aggregate"].get("precision"), result["models"]["yolo11n"]["final_test"]["aggregate"].get("precision")),
                            "recall": calc_diff(test_reval_metrics["yolo11n"]["aggregate"].get("recall"), result["models"]["yolo11n"]["final_test"]["aggregate"].get("recall")),
                            "mAP50": calc_diff(test_reval_metrics["yolo11n"]["aggregate"].get("mAP50"), result["models"]["yolo11n"]["final_test"]["aggregate"].get("mAP50")),
                            "mAP50_95": calc_diff(test_reval_metrics["yolo11n"]["aggregate"].get("mAP50_95"), result["models"]["yolo11n"]["final_test"]["aggregate"].get("mAP50_95")),
                        },
                        "artifacts_dir": "evaluation-test-yolo11n",
                        "confusion_matrix_file": "confusion-test-yolo11n.json",
                        "confusion_matrix": cm_data["yolo11n"]["matrix"],
                    },
                    "benchmark": benchmarks["yolo11n"],
                    "history_file": "history-yolo11n.csv",
                    "loss_curve_plot": "loss-and-validation-yolo11n.png",
                },
            },
            "mapping": {
                "DOCX_2.2": "data.yaml; quality-report.json",
                "DOCX_2.5": "result.json: models.<model>.provenance.settings",
                "DOCX_2.6": "details.json: provenance.evaluation_settings, provenance.benchmark_boundaries, models.<model>.test_reevaluation; data.yaml",
                "DOCX_3.1": "details.json: provenance.environment",
                "DOCX_3.2": "runs/<model>/results.csv; history-<model>.csv; metrics-train.csv; loss-and-validation-<model>.png",
                "DOCX_3.3": "result.json: models.<model>.baseline_val, finetuned_val",
                "DOCX_3.4": "result.json: models.<model>.final_test; confusion-test-<model>.json; evaluation-test-<model>/",
                "DOCX_3.5": "speed-comparison.csv; details.json: models.<model>.benchmark",
                "DOCX_3.6": "result.json: models.<model>.challenge; challenge_summary.csv",
            },
        }

        with open(details_dir / "details.json", "w", encoding="utf-8") as f:
            json.dump(details_data, f, indent=2, allow_nan=False)

        # Step 10: Complete status
        write_status("completed", details_file=str(details_dir / "details.json"))
        print(f"Supplemental report artifacts successfully generated in: {details_dir}")

    except Exception as exc:
        if details_dir.exists():
            fail_status = {
                "phase": "failed",
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "failed_at": datetime.now(timezone.utc).isoformat(),
            }
            try:
                with open(details_dir / "status.json", "w", encoding="utf-8") as f:
                    json.dump(fail_status, f, indent=2, allow_nan=False)
            except Exception:
                pass
        raise


if __name__ == "__main__":
    main()
