#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/report_occlusion.py
Deterministic academic experiment reporter for SHWD construction occlusion robustness.
Outputs (inside experiment directory):
  - bao-cao-thuc-nghiem.md  (Vietnamese academic report for DOCX)
  - metrics-comparison.csv  (UTF-8 with BOM for Excel)
  - challenge-by-kind.csv   (UTF-8 with BOM for Excel)
"""

import argparse
import csv
import hashlib
import json
import math
import os
import sys


def fmt_pct(v):
    if v is None:
        return "Chưa có"
    return f"{v * 100.0:.2f}%"


def fmt_diff(v_after, v_before):
    if v_after is None or v_before is None:
        return "Chưa có"
    diff = (v_after - v_before) * 100.0
    sign = "+" if diff > 0 else ""
    return f"{sign}{diff:.2f} pp"


def fmt_num(v, decimals=4):
    if v is None:
        return "Chưa có"
    return f"{v:.{decimals}f}"


def fmt_int(v):
    if v is None:
        return "Chưa có"
    return str(v)


def sha256_file(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_file(path_str, base_dirs):
    if not path_str or not isinstance(path_str, str):
        return None
    candidates = [
        path_str,
        os.path.normpath(path_str),
    ]
    for b in base_dirs:
        candidates.append(os.path.normpath(os.path.join(b, path_str)))
        candidates.append(os.path.normpath(os.path.join(b, os.path.basename(path_str))))
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


def load_and_validate(exp_dir, ds_dir):
    status_path = os.path.join(exp_dir, "status.json")
    result_path = os.path.join(exp_dir, "result.json")
    qr_path = os.path.join(ds_dir, "quality-report.json")
    val_path = os.path.join(ds_dir, "validation.json")

    for p in [status_path, result_path, qr_path, val_path]:
        if not os.path.isfile(p):
            sys.exit(f"ERROR: Input file missing: {p}")

    try:
        with open(status_path, "r", encoding="utf-8") as f:
            status = json.load(f)
        with open(result_path, "r", encoding="utf-8") as f:
            result = json.load(f)
        with open(qr_path, "r", encoding="utf-8") as f:
            qr = json.load(f)
        with open(val_path, "r", encoding="utf-8") as f:
            val = json.load(f)
    except Exception as exc:
        sys.exit(f"ERROR: Failed to parse JSON input: {exc}")

    if status.get("phase") != "completed":
        sys.exit(f"ERROR: status.phase is '{status.get('phase')}', expected 'completed'")
    if val.get("status") != "PASS":
        sys.exit(f"ERROR: validation.status is '{val.get('status')}', expected 'PASS'")

    for gate in ["original_sha_unchanged", "no_user_or_challenge_in_train", "groups_train_challenge_disjoint"]:
        if qr.get(gate) != "PASS":
            sys.exit(f"ERROR: quality-report gate {gate} is '{qr.get(gate)}', expected 'PASS'")

    exp_train = result.get("dataset", {}).get("train_count")
    ds_train = qr.get("split_counts", {}).get("train")
    if exp_train != ds_train:
        sys.exit(f"ERROR: Train count mismatch: result={exp_train} vs quality-report={ds_train}")

    # Dataset YAML SHA integrity check
    data_yaml_path = os.path.join(ds_dir, "data.yaml")
    if not os.path.isfile(data_yaml_path):
        res_ds_path = result.get("dataset", {}).get("path")
        if res_ds_path and os.path.isfile(res_ds_path):
            data_yaml_path = res_ds_path
    if not os.path.isfile(data_yaml_path):
        sys.exit(f"ERROR: Dataset YAML not found: {data_yaml_path}")

    ds_yaml_sha = sha256_file(data_yaml_path)
    res_ds_sha = result.get("dataset", {}).get("sha256")
    if not res_ds_sha:
        sys.exit("ERROR: result.dataset missing sha256")
    if ds_yaml_sha != res_ds_sha:
        sys.exit(f"ERROR: Dataset YAML SHA mismatch: computed {ds_yaml_sha} != result.dataset.sha256 {res_ds_sha}")

    models = result.get("models", {})
    if set(models.keys()) != {"yolov8n", "yolo11n"}:
        sys.exit(f"ERROR: Expected exactly yolov8n and yolo11n in models, found: {list(models.keys())}")

    # Derive expected challenge counts from dataset metadata
    ALLOWED_KINDS = {"real_construction", "synthetic_construction", "known_user_regression"}
    exp_real = qr.get("new_real_counts", {}).get("challenge")
    exp_syn = qr.get("synthetic_counts", {}).get("challenge")
    exp_total = qr.get("challenge_cases_count") or val.get("challenge", {}).get("images")
    exp_user = (exp_total - exp_real - exp_syn) if (exp_total is not None and exp_real is not None and exp_syn is not None) else None
    expected_kind_counts = {
        "real_construction": exp_real,
        "synthetic_construction": exp_syn,
        "known_user_regression": exp_user,
    }

    required_metric_keys = ["precision", "recall", "mAP50", "mAP50_95"]

    for m in ["yolov8n", "yolo11n"]:
        mdata = models[m]
        prov = mdata.get("provenance")
        if not prov:
            sys.exit(f"ERROR: Model {m} missing provenance")

        ep = prov.get("completed_epochs")
        if not isinstance(ep, int) or ep <= 0:
            sys.exit(f"ERROR: Model {m} completed_epochs must be int > 0, got {ep}")

        # Check provenance dataset_sha256
        prov_ds_sha = prov.get("dataset_sha256")
        if not prov_ds_sha:
            sys.exit(f"ERROR: Model {m} provenance missing dataset_sha256")
        if ds_yaml_sha != prov_ds_sha:
            sys.exit(f"ERROR: Model {m} provenance.dataset_sha256 mismatch: {prov_ds_sha} != {ds_yaml_sha}")

        # Check initial_weights
        iw = prov.get("initial_weights")
        if not iw or not isinstance(iw, str):
            sys.exit(f"ERROR: Model {m} missing valid initial_weights path")
        resolved_iw = resolve_file(iw, [exp_dir, os.getcwd()])
        if not resolved_iw:
            sys.exit(f"ERROR: Model {m} initial weights file not found on disk: {iw}")
        iw_sha = sha256_file(resolved_iw)
        expected_init_sha = prov.get("initial_sha256")
        if not expected_init_sha:
            sys.exit(f"ERROR: Model {m} missing initial_sha256 in provenance")
        if iw_sha != expected_init_sha:
            sys.exit(f"ERROR: Model {m} initial weights SHA256 mismatch: computed {iw_sha} != initial_sha256 {expected_init_sha}")
        if prov.get("verified_unchanged") is not True:
            sys.exit(f"ERROR: Model {m} verified_unchanged is not True (source weights modified)")

        # Check best_weights
        bw = prov.get("best_weights")
        if not bw or not isinstance(bw, str):
            sys.exit(f"ERROR: Model {m} missing valid best_weights path")
        resolved_bw = resolve_file(bw, [exp_dir, os.getcwd()])
        if not resolved_bw:
            sys.exit(f"ERROR: Model {m} best weights file not found on disk: {bw}")
        bw_sha = sha256_file(resolved_bw)
        expected_best_sha = prov.get("best_sha256")
        expected_best_hash = prov.get("best_weight_hash")
        if not expected_best_sha and not expected_best_hash:
            sys.exit(f"ERROR: Model {m} missing best_sha256 and best_weight_hash in provenance")
        if expected_best_sha and bw_sha != expected_best_sha:
            sys.exit(f"ERROR: Model {m} best weights SHA256 mismatch: computed {bw_sha} != best_sha256 {expected_best_sha}")
        if expected_best_hash and bw_sha != expected_best_hash:
            sys.exit(f"ERROR: Model {m} best weights hash mismatch: computed {bw_sha} != best_weight_hash {expected_best_hash}")

        # Metric schemas for all 3 phases
        for ph in ["baseline_val", "finetuned_val", "final_test"]:
            if ph not in mdata or not isinstance(mdata[ph], dict):
                sys.exit(f"ERROR: Model {m} missing phase {ph}")
            met = mdata[ph]
            if "aggregate" not in met or not isinstance(met["aggregate"], dict):
                sys.exit(f"ERROR: Model {m} {ph} missing 'aggregate' dict")
            if "per_class" not in met or not isinstance(met["per_class"], dict):
                sys.exit(f"ERROR: Model {m} {ph} missing 'per_class' dict")
            for cls_name in ["hat", "person"]:
                if cls_name not in met["per_class"] or not isinstance(met["per_class"][cls_name], dict):
                    sys.exit(f"ERROR: Model {m} {ph} missing 'per_class.{cls_name}' dict")

            # Validate aggregate keys and values
            for k in required_metric_keys:
                if k not in met["aggregate"]:
                    sys.exit(f"ERROR: Model {m} {ph} aggregate missing required key '{k}'")
                v = met["aggregate"][k]
                if v is not None:
                    if isinstance(v, bool) or not isinstance(v, (int, float)) or math.isnan(v) or math.isinf(v) or not (0.0 <= v <= 1.0):
                        sys.exit(f"ERROR: Model {m} {ph} invalid aggregate {k}: {v}")

            # Validate per_class keys and values
            for cls_name in ["hat", "person"]:
                for k in required_metric_keys:
                    if k not in met["per_class"][cls_name]:
                        sys.exit(f"ERROR: Model {m} {ph} per_class.{cls_name} missing required key '{k}'")
                    vc = met["per_class"][cls_name][k]
                    if vc is not None:
                        if isinstance(vc, bool) or not isinstance(vc, (int, float)) or math.isnan(vc) or math.isinf(vc) or not (0.0 <= vc <= 1.0):
                            sys.exit(f"ERROR: Model {m} {ph} per_class.{cls_name} invalid {k}: {vc}")

        # Challenge before and after validation
        ch = mdata.get("challenge")
        if not ch or not isinstance(ch, dict) or "before" not in ch or "after" not in ch:
            sys.exit(f"ERROR: Model {m} missing challenge before/after data")

        phase_raw_by_id = {}
        for ch_ph in ["before", "after"]:
            if not isinstance(ch[ch_ph], dict):
                sys.exit(f"ERROR: Model {m} challenge {ch_ph} is not a dict")
            raw = ch[ch_ph].get("raw")
            if not isinstance(raw, list) or len(raw) == 0:
                sys.exit(f"ERROR: Model {m} challenge {ch_ph} raw missing or empty")
            if exp_total is not None and len(raw) != exp_total:
                sys.exit(f"ERROR: Model {m} challenge {ch_ph} raw length {len(raw)} != expected {exp_total}")

            seen_ids = set()
            raw_by_id = {}
            raw_kind_counts = {k: 0 for k in ALLOWED_KINDS}
            raw_group_stats = {}

            for c in raw:
                if not isinstance(c, dict):
                    sys.exit(f"ERROR: Model {m} challenge {ch_ph} case is not a dict: {c}")
                cid = c.get("id")
                if cid is None or not isinstance(cid, (str, int)) or str(cid).strip() == "":
                    sys.exit(f"ERROR: Model {m} challenge {ch_ph} case missing valid id: {c}")
                if cid in seen_ids:
                    sys.exit(f"ERROR: Model {m} challenge {ch_ph} duplicate case id: {cid}")
                seen_ids.add(cid)
                raw_by_id[cid] = c

                kind = c.get("kind")
                if kind not in ALLOWED_KINDS:
                    sys.exit(f"ERROR: Model {m} challenge {ch_ph} case {cid} invalid kind '{kind}', allowed: {ALLOWED_KINDS}")
                raw_kind_counts[kind] += 1

                grp = c.get("group")
                if grp is None or not isinstance(grp, (str, int)) or str(grp).strip() == "":
                    sys.exit(f"ERROR: Model {m} challenge {ch_ph} case {cid} missing valid group")
                grp_str = str(grp)

                if c.get("expected_hat_count") != 0:
                    sys.exit(f"ERROR: Model {m} challenge {ch_ph} case {cid} expected_hat_count != 0 (got {c.get('expected_hat_count')})")

                fpc = c.get("fp_count")
                if isinstance(fpc, bool) or not isinstance(fpc, int) or fpc < 0:
                    sys.exit(f"ERROR: Model {m} challenge {ch_ph} case {cid} invalid fp_count: {fpc}")

                fpb = c.get("fp_boxes")
                if not isinstance(fpb, list):
                    sys.exit(f"ERROR: Model {m} challenge {ch_ph} case {cid} fp_boxes is not a list")
                if len(fpb) != fpc:
                    sys.exit(f"ERROR: Model {m} challenge {ch_ph} case {cid} fp_count ({fpc}) != len(fp_boxes) ({len(fpb)})")

                for box_item in fpb:
                    if not isinstance(box_item, dict):
                        sys.exit(f"ERROR: Model {m} challenge {ch_ph} case {cid} malformed box item: {box_item}")
                    conf = box_item.get("conf")
                    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or math.isnan(conf) or math.isinf(conf) or not (0.0 <= conf <= 1.0):
                        sys.exit(f"ERROR: Model {m} challenge {ch_ph} case {cid} malformed box confidence: {conf}")
                    bcoord = box_item.get("box")
                    if not isinstance(bcoord, (list, tuple)) or len(bcoord) != 4:
                        sys.exit(f"ERROR: Model {m} challenge {ch_ph} case {cid} malformed box coords (must have 4 coords): {bcoord}")
                    for coord_val in bcoord:
                        if isinstance(coord_val, bool) or not isinstance(coord_val, (int, float)) or math.isnan(coord_val) or math.isinf(coord_val):
                            sys.exit(f"ERROR: Model {m} challenge {ch_ph} case {cid} non-finite box coord: {coord_val}")

                # Accumulate group stats from raw
                kg_key = f"{kind}|{grp_str}"
                if kg_key not in raw_group_stats:
                    raw_group_stats[kg_key] = {"cases": 0, "fp_cases": 0, "fp_count": 0}
                raw_group_stats[kg_key]["cases"] += 1
                raw_group_stats[kg_key]["fp_count"] += fpc
                if fpc > 0:
                    raw_group_stats[kg_key]["fp_cases"] += 1

            for k_name, exp_k_cnt in expected_kind_counts.items():
                if exp_k_cnt is not None and raw_kind_counts[k_name] != exp_k_cnt:
                    sys.exit(f"ERROR: Model {m} challenge {ch_ph} kind '{k_name}' count {raw_kind_counts[k_name]} != expected {exp_k_cnt}")

            # Verify summary where present
            sum_dict = ch[ch_ph].get("summary")
            if sum_dict is not None:
                if not isinstance(sum_dict, dict):
                    sys.exit(f"ERROR: Model {m} challenge {ch_ph} summary must be a dict")
                if set(sum_dict.keys()) != set(raw_group_stats.keys()):
                    sys.exit(f"ERROR: Model {m} challenge {ch_ph} summary groups mismatch raw groups: {set(sum_dict.keys()) ^ set(raw_group_stats.keys())}")
                for kg_key, actual_st in raw_group_stats.items():
                    sum_entry = sum_dict[kg_key]
                    if not isinstance(sum_entry, dict):
                        sys.exit(f"ERROR: Model {m} challenge {ch_ph} summary entry {kg_key} is not a dict")
                    if sum_entry.get("cases") != actual_st["cases"]:
                        sys.exit(f"ERROR: Model {m} challenge {ch_ph} summary {kg_key} cases mismatch: {sum_entry.get('cases')} != {actual_st['cases']}")
                    if sum_entry.get("fp_cases") != actual_st["fp_cases"]:
                        sys.exit(f"ERROR: Model {m} challenge {ch_ph} summary {kg_key} fp_cases mismatch: {sum_entry.get('fp_cases')} != {actual_st['fp_cases']}")
                    if sum_entry.get("fp_count") != actual_st["fp_count"]:
                        sys.exit(f"ERROR: Model {m} challenge {ch_ph} summary {kg_key} fp_count mismatch: {sum_entry.get('fp_count')} != {actual_st['fp_count']}")

            phase_raw_by_id[ch_ph] = raw_by_id

        # Validate before and after consistency
        b_map = phase_raw_by_id["before"]
        a_map = phase_raw_by_id["after"]
        if set(b_map.keys()) != set(a_map.keys()):
            sys.exit(f"ERROR: Model {m} challenge before/after ID set mismatch: {set(b_map.keys()) ^ set(a_map.keys())}")
        for cid, b_case in b_map.items():
            a_case = a_map[cid]
            if b_case.get("kind") != a_case.get("kind"):
                sys.exit(f"ERROR: Model {m} case {cid} kind mismatch: before='{b_case.get('kind')}' vs after='{a_case.get('kind')}'")
            if str(b_case.get("group")) != str(a_case.get("group")):
                sys.exit(f"ERROR: Model {m} case {cid} group mismatch: before='{b_case.get('group')}' vs after='{a_case.get('group')}'")

    return status, result, qr, val


def aggregate_challenge(raw_cases):
    kinds = ["real_construction", "synthetic_construction", "known_user_regression"]
    agg = {}
    for k in kinds:
        cases = [c for c in raw_cases if c.get("kind") == k]
        groups = set(c.get("group") for c in cases if c.get("group"))
        fp_images = sum(1 for c in cases if c.get("fp_count", 0) > 0)
        fp_boxes = sum(c.get("fp_count", 0) for c in cases)
        total = len(cases)
        rate = (fp_images / total) if total > 0 else 0.0
        agg[k] = {
            "total_cases": total,
            "unique_groups": len(groups),
            "fp_images": fp_images,
            "fp_boxes": fp_boxes,
            "fp_image_rate": rate,
        }
    all_groups = set(c.get("group") for c in raw_cases if c.get("group"))
    all_fp_images = sum(1 for c in raw_cases if c.get("fp_count", 0) > 0)
    all_fp_boxes = sum(c.get("fp_count", 0) for c in raw_cases)
    all_total = len(raw_cases)
    all_rate = (all_fp_images / all_total) if all_total > 0 else 0.0
    agg["total"] = {
        "total_cases": all_total,
        "unique_groups": len(all_groups),
        "fp_images": all_fp_images,
        "fp_boxes": all_fp_boxes,
        "fp_image_rate": all_rate,
    }
    return agg


def write_metrics_csv(exp_dir, result):
    out_path = os.path.join(exp_dir, "metrics-comparison.csv")
    models = ["yolov8n", "yolo11n"]
    phases = ["baseline_val", "finetuned_val", "final_test"]
    classes = ["aggregate", "hat", "person"]
    keys = ["precision", "recall", "mAP50", "mAP50_95"]

    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "phase", "class", "precision", "recall", "mAP50", "mAP50_95"])
        for m in models:
            mdata = result["models"][m]
            for ph in phases:
                ph_data = mdata[ph]
                for c in classes:
                    src = ph_data.get("aggregate", {}) if c == "aggregate" else ph_data.get("per_class", {}).get(c, {})
                    row = [m, ph, c]
                    for k in keys:
                        v = src.get(k)
                        row.append(str(v) if v is not None else "")
                    writer.writerow(row)


def write_challenge_csv(exp_dir, result):
    out_path = os.path.join(exp_dir, "challenge-by-kind.csv")
    models = ["yolov8n", "yolo11n"]
    phases = ["before", "after"]
    kinds = ["real_construction", "synthetic_construction", "known_user_regression", "total"]

    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "phase", "kind", "total_cases", "unique_groups", "fp_images", "fp_boxes", "fp_image_rate"])
        for m in models:
            ch = result["models"][m]["challenge"]
            for ph in phases:
                agg = aggregate_challenge(ch[ph]["raw"])
                for k in kinds:
                    st = agg[k]
                    writer.writerow([
                        m, ph, k,
                        st["total_cases"],
                        st["unique_groups"],
                        st["fp_images"],
                        st["fp_boxes"],
                        f"{st['fp_image_rate']:.4f}",
                    ])


def format_trend_summary(b_box, a_box, b_img, a_img):
    if a_box < b_box:
        cls_box = "giảm"
    elif a_box > b_box:
        cls_box = "tăng"
    else:
        cls_box = "giữ nguyên"

    if a_img < b_img:
        cls_img = "giảm"
    elif a_img > b_img:
        cls_img = "tăng"
    else:
        cls_img = "giữ nguyên"

    if cls_box == cls_img:
        trend = cls_box
    else:
        trend = f"hộp {cls_box}, ảnh {cls_img}"
    return f"{trend} (ảnh FP: {b_img} → {a_img}, hộp FP: {b_box} → {a_box})"


def build_model_conclusion_paragraph(m_label, cb, ca, m_data, is_incomplete_baseline=False):
    real_str = format_trend_summary(
        cb["real_construction"]["fp_boxes"], ca["real_construction"]["fp_boxes"],
        cb["real_construction"]["fp_images"], ca["real_construction"]["fp_images"],
    )
    syn_str = format_trend_summary(
        cb["synthetic_construction"]["fp_boxes"], ca["synthetic_construction"]["fp_boxes"],
        cb["synthetic_construction"]["fp_images"], ca["synthetic_construction"]["fp_images"],
    )
    usr_str = format_trend_summary(
        cb["known_user_regression"]["fp_boxes"], ca["known_user_regression"]["fp_boxes"],
        cb["known_user_regression"]["fp_images"], ca["known_user_regression"]["fp_images"],
    )
    tot_str = format_trend_summary(
        cb["total"]["fp_boxes"], ca["total"]["fp_boxes"],
        cb["total"]["fp_images"], ca["total"]["fp_images"],
    )

    b_hat = m_data.get("baseline_val", {}).get("per_class", {}).get("hat", {})
    f_hat = m_data.get("finetuned_val", {}).get("per_class", {}).get("hat", {})
    b_rec = b_hat.get("recall")
    f_rec = f_hat.get("recall")
    b_map50 = b_hat.get("mAP50")
    f_map50 = f_hat.get("mAP50")
    b_map = b_hat.get("mAP50_95")
    f_map = f_hat.get("mAP50_95")

    tot_b_box = cb["total"]["fp_boxes"]
    tot_a_box = ca["total"]["fp_boxes"]

    if tot_a_box < tot_b_box:
        fp_eval = f"kháng dương tính giả thành công trên tập challenge ({tot_str})"
    elif tot_a_box > tot_b_box:
        fp_eval = f"chưa cải thiện được dương tính giả trên tập challenge ({tot_str})"
    else:
        fp_eval = f"số lượng dương tính giả trên tập challenge không đổi ({tot_str})"

    if b_rec is not None and f_rec is not None:
        rec_diff_val = (f_rec - b_rec) * 100.0
        if rec_diff_val < -0.001:
            tradeoff_text = f"Tuy nhiên, thực nghiệm ghi nhận rõ sự đánh đổi (trade-off) an toàn: độ thu hồi (Recall) lớp Mũ bảo hộ trên tập validation sụt giảm {fmt_diff(f_rec, b_rec)} (từ {fmt_pct(b_rec)} xuống {fmt_pct(f_rec)}), cho thấy mô hình trở nên khắt khe hơn và có nguy cơ bỏ sót mũ thực tế."
        elif rec_diff_val > 0.001:
            tradeoff_text = f"Đồng thời, độ thu hồi (Recall) lớp Mũ bảo hộ trên tập validation tăng {fmt_diff(f_rec, b_rec)} (từ {fmt_pct(b_rec)} lên {fmt_pct(f_rec)}), không xuất hiện sự hao hụt độ thu hồi."
        else:
            tradeoff_text = f"Độ thu hồi (Recall) lớp Mũ bảo hộ trên tập validation duy trì ổn định ở mức {fmt_pct(f_rec)} ({fmt_diff(f_rec, b_rec)})."
    else:
        tradeoff_text = "Chưa đủ dữ liệu để kết luận về sự đánh đổi độ thu hồi."

    extra_note = ""
    if is_incomplete_baseline:
        extra_note = " Cần đặc biệt lưu ý checkpoint baseline YOLO11n trước đây chỉ hoàn thành 70/100 epochs lịch sử; do đó kết quả phản ánh tiến trình so với chính checkpoint ban đầu, không khẳng định ưu thế tuyệt đối về mặt kiến trúc."

    return (
        f"**Đánh giá thực nghiệm mô hình {m_label}**:\n"
        f"- Thử nghiệm che khuất (Stress Challenge): Ghi nhận phân loại theo tình huống thực tế công trường {real_str}; tình huống ghép nhân tạo {syn_str}; ca hồi quy người dùng {usr_str}. Tổng thể toàn bộ tập challenge: {tot_str}.\n"
        f"- Năng lực kiểm định lớp Mũ bảo hộ (0_hat): Recall {fmt_pct(b_rec)} → {fmt_pct(f_rec)} ({fmt_diff(f_rec, b_rec)}); mAP50 {fmt_pct(b_map50)} → {fmt_pct(f_map50)} ({fmt_diff(f_map50, b_map50)}); mAP50-95 {fmt_pct(b_map)} → {fmt_pct(f_map)} ({fmt_diff(f_map, b_map)}).\n"
        f"- Đánh giá đánh đổi (Trade-off): Mô hình {fp_eval}. {tradeoff_text}{extra_note}"
    )


def build_markdown_report(result, qr, val):
    m8 = result["models"]["yolov8n"]
    m11 = result["models"]["yolo11n"]
    p8 = m8["provenance"]
    p11 = m11["provenance"]
    s8 = p8.get("settings", {})
    s11 = p11.get("settings", {})

    # Dataset stats
    sc = qr.get("split_counts", {})
    cc = qr.get("class_counts", {})
    nr = qr.get("new_real_counts", {})
    syn = qr.get("synthetic_counts", {})
    cvr = qr.get("coverage_ranges", {})
    syn_split = qr.get("synthetic_stats_by_split", {})
    tr_syn = syn_split.get("train", {})
    ch_syn = syn_split.get("challenge", {})
    tr_acc = tr_syn.get("accepted_per_type", {})
    tr_rej = tr_syn.get("rejected_per_type", {})
    ch_acc = ch_syn.get("accepted_per_type", {})
    ch_rej = ch_syn.get("rejected_per_type", {})
    all_types = sorted(list(set(list(tr_acc.keys()) + list(tr_rej.keys()) + list(ch_acc.keys()) + list(ch_rej.keys()) + list(qr.get("type_counts", {}).keys()))))

    # Challenge validation stats from validation.json
    vch = val.get("challenge", {})
    vch_imgs = vch.get("images", qr.get("challenge_cases_count", 0))
    vch_lbls = vch.get("labels", 0)
    vch_hat = vch.get("boxes_class_0_hat", 0)
    vch_person = vch.get("boxes_class_1_person", 0)

    # Derive real, syn, user counts
    ch_real_cnt = nr.get("challenge", 0)
    ch_syn_cnt = syn.get("challenge", 0)
    ch_user_cnt = vch_imgs - ch_real_cnt - ch_syn_cnt

    # Challenge aggregations
    c8_bef = aggregate_challenge(m8["challenge"]["before"]["raw"])
    c8_aft = aggregate_challenge(m8["challenge"]["after"]["raw"])
    c11_bef = aggregate_challenge(m11["challenge"]["before"]["raw"])
    c11_aft = aggregate_challenge(m11["challenge"]["after"]["raw"])

    # User regression case details
    u8_bef = [c for c in m8["challenge"]["before"]["raw"] if c.get("kind") == "known_user_regression"]
    u8_aft = [c for c in m8["challenge"]["after"]["raw"] if c.get("kind") == "known_user_regression"]
    u11_bef = [c for c in m11["challenge"]["before"]["raw"] if c.get("kind") == "known_user_regression"]
    u11_aft = [c for c in m11["challenge"]["after"]["raw"] if c.get("kind") == "known_user_regression"]

    u8_b_boxes = u8_bef[0].get("fp_boxes", []) if u8_bef else []
    u8_a_boxes = u8_aft[0].get("fp_boxes", []) if u8_aft else []
    u11_b_boxes = u11_bef[0].get("fp_boxes", []) if u11_bef else []
    u11_a_boxes = u11_aft[0].get("fp_boxes", []) if u11_aft else []

    u8_b_confs = [f"{b.get('conf', 0):.3f}" for b in u8_b_boxes]
    u8_a_confs = [f"{b.get('conf', 0):.3f}" for b in u8_a_boxes]
    u11_b_confs = [f"{b.get('conf', 0):.3f}" for b in u11_b_boxes]
    u11_a_confs = [f"{b.get('conf', 0):.3f}" for b in u11_a_boxes]

    u8_remains = len(u8_a_boxes) > 0
    u11_remains = len(u11_a_boxes) > 0

    lines = []
    lines.append("# BÁO CÁO THỰC NGHIỆM: ĐÁNH GIÁ KHẢ NĂNG KHÁNG DƯƠNG TÍNH GIẢ DO CHE KHUẤT TRÊN MÔ HÌNH YOLO")
    lines.append("")
    lines.append("## 1. Tổng quan tập dữ liệu và Kiểm soát chất lượng nhãn")
    lines.append(f"Thực nghiệm được thực hiện trên phiên bản dữ liệu `datasets/shwd_construction_occlusion_v3`. Nền tảng gốc của bộ dữ liệu bao gồm 7.542 ảnh SHWD nguyên bản kết hợp với 70 ảnh bổ sung thực tế công trường từ phiên bản v2. Phân chia gốc của SHWD là 4.823 train / 1.205 val / 1.514 test, và tập v2 trước đó là 4.893 train / 1.205 val / 1.514 test.")
    lines.append(f"Trong phiên bản v3 này, toàn bộ các mẫu bổ sung mới gồm {nr.get('train', 0)} ảnh thực tế công trường mới và {syn.get('train', 0)} ảnh ghép 2D nhân tạo CHỈ được đưa vào tập huấn luyện (train split đạt tổng cộng {sc.get('train', 0)} ảnh, khớp hoàn toàn với khai báo trong result.json). Các tập kiểm định (val: {sc.get('val', 0)} ảnh) và kiểm thử (test: {sc.get('test', 0)} ảnh) gốc được giữ nguyên vẹn tuyệt đối nhằm bảo đảm tính khách quan.")
    lines.append(f"Tập thử nghiệm áp lực che khuất (challenge set) gồm {vch_imgs} ảnh thử nghiệm ({vch_lbls} tệp nhãn, chứa {vch_hat} hộp lớp 0_hat và {vch_person} hộp lớp 1_person; riêng ca hồi quy người dùng không có nhãn đầu người), nằm hoàn toàn bên ngoài data.yaml và không tham gia huấn luyện.")
    lines.append("")
    lines.append("Quy ước gán nhãn và ranh giới ngữ nghĩa được xác định nghiêm ngặt:")
    lines.append("- **Class 0 (hat)**: Mũ bảo hộ lao động đang được đội trên đầu người (worn safety helmet). Đồ vật, sổ sách, vật liệu hoặc mũ cầm tay tuyệt đối không được gán lớp 0. Đầu người bị che khuất hoàn toàn không thể xác định được loại trừ khỏi gán nhãn.")
    lines.append("- **Class 1 (person)**: Vùng ĐẦU người KHÔNG đội mũ bảo hộ (head without safety helmet, không phải toàn thân/body như COCO).")
    lines.append("- **Kiểm soát chất lượng**: Nhãn bổ sung được rà soát bằng quy trình AI hỗ trợ (AI reviewed), không có gán nhãn thủ công độc lập hoàn toàn từ chuyên gia con người.")
    lines.append("- **Trường hợp người dùng (known user regression)**: Ảnh chụp một người đặt cuốn sổ lên đầu (không phải ảnh cắt từ trang sổ ghi chép); ca thử nghiệm này không có nhãn đầu người (`labels: null`, do đó không đóng góp hộp person nào trong tập nhãn), được cô lập hoàn toàn làm tập kiểm thử hồi quy và tuyệt đối không xuất hiện trong tập train (`no_user_or_challenge_in_train: PASS`).")
    lines.append("- **Cách ly nhóm (`groups_train_challenge_disjoint: PASS`)**: Chỉ được kiểm toán chặt chẽ trên các ảnh và biến thể mới bổ sung; bộ SHWD gốc thiếu mã định danh người/công trường toàn diện nên không tuyên bố cách ly danh tính tuyệt đối trên toàn bộ tập gốc.")
    lines.append("- **Bản quyền**: Dữ liệu SH17 tuân thủ CC BY-NC-SA 4.0; ảnh Pexels được ghi nhận trong `supplement-provenance.json` và `real-review.json`. Không tuyên bố bản quyền thương mại không giới hạn.")
    lines.append("")
    lines.append("### Bảng 1: Thống kê phân chia tập dữ liệu và phân bố lớp")
    lines.append("| Tập dữ liệu | Số ảnh | Lớp 0 (Hat) | Lớp 1 (Person) | Nguồn gốc thay đổi |")
    lines.append("| :--- | :---: | :---: | :---: | :--- |")
    lines.append(f"| Train (v3) | {sc.get('train', 0)} | {cc.get('train', {}).get('0_hat', 0)} | {cc.get('train', {}).get('1_person', 0)} | Gốc 4893 + {nr.get('train', 0)} real + {syn.get('train', 0)} synthetic |")
    lines.append(f"| Val (nguyên bản) | {sc.get('val', 0)} | {cc.get('val', {}).get('0_hat', 0)} | {cc.get('val', {}).get('1_person', 0)} | Giữ nguyên vẹn chuẩn SHWD |")
    lines.append(f"| Test (nguyên bản) | {sc.get('test', 0)} | {cc.get('test', {}).get('0_hat', 0)} | {cc.get('test', {}).get('1_person', 0)} | Giữ nguyên vẹn chuẩn SHWD |")
    lines.append(f"| Challenge (ngoài luồng) | {vch_imgs} | {vch_hat} | {vch_person} | {ch_real_cnt} real + {ch_syn_cnt} syn + {ch_user_cnt} user ({vch_lbls}/{vch_imgs} ảnh có nhãn; ca hồi quy chưa gán nhãn đầu) |")
    lines.append("")
    lines.append("### Bảng 2: Chi tiết 6 dạng che khuất nhân tạo (Synthetic Overlays)")
    lines.append("| Dạng vật thể che khuất | Train chấp nhận | Train từ chối | Challenge chấp nhận | Challenge từ chối |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for tname in all_types:
        lines.append(f"| {tname} | {tr_acc.get(tname, 0)} | {tr_rej.get(tname, 0)} | {ch_acc.get(tname, 0)} | {ch_rej.get(tname, 0)} |")
    lines.append("")
    lines.append(f"Tỷ lệ diện tích che phủ (Coverage) trên toàn bộ các mẫu ghép: Min = {fmt_num(cvr.get('min'))}, Max = {fmt_num(cvr.get('max'))}, Mean = {fmt_num(cvr.get('mean'))}, Median = {fmt_num(cvr.get('median'))}.")
    lines.append("")
    lines.append("## 2. Cấu hình huấn luyện và Nguồn gốc mô hình (Model Provenance)")
    lines.append("Hai kiến trúc được kiểm thử là YOLOv8n và YOLO11n (phiên bản Nano nhẹ nhất, phù hợp triển khai trên thiết bị biên). Cần lưu ý rằng ngân sách huấn luyện lịch sử của hai mô hình không đồng nhất: YOLOv8n baseline đã hoàn thành trọn vẹn 100 epochs, trong khi YOLO11n baseline trước đây chỉ hoàn thành dở dang 70/100 epochs (trường `source_epoch` trong metadata thường ghi nhận -1 do checkpoint bị strip thông tin tối ưu, không tự ý bịa đặt hay cộng dồn bất kỳ giá trị nào). Do đó, mọi so sánh phải đối chiếu mỗi mô hình với chính checkpoint gốc của nó, không quy kết chênh lệch xếp hạng hoàn toàn vào kiến trúc.")
    lines.append("")
    lines.append("### Bảng 3: Nguồn gốc trọng số và cấu hình huấn luyện")
    lines.append("| Thông số / Đặc tính | YOLOv8n | YOLO11n |")
    lines.append("| :--- | :--- | :--- |")
    lines.append(f"| Trọng số ban đầu (Initial Weights) | `{p8.get('initial_weights')}` | `{p11.get('initial_weights')}` |")
    lines.append(f"| SHA256 ban đầu | `{p8.get('initial_sha256')}` | `{p11.get('initial_sha256')}` |")
    lines.append(f"| Xác minh không đổi (Verified Unchanged) | {'PASS (Không đổi)' if p8.get('verified_unchanged') else 'FAIL'} | {'PASS (Không đổi)' if p11.get('verified_unchanged') else 'FAIL'} |")
    lines.append(f"| Số epoch hoàn thành thực tế | {p8.get('completed_epochs')} | {p11.get('completed_epochs')} |")
    lines.append(f"| Trọng số tối ưu mới (Best Weights) | `{p8.get('best_weights')}` | `{p11.get('best_weights')}` |")
    lines.append(f"| SHA256 trọng số tối ưu mới | `{p8.get('best_sha256') or p8.get('best_weight_hash')}` | `{p11.get('best_sha256') or p11.get('best_weight_hash')}` |")
    lines.append(f"| Kích thước ảnh (imgsz) | {s8.get('imgsz', 640)} | {s11.get('imgsz', 640)} |")
    lines.append(f"| Batch size / Optimizer | {s8.get('batch')} / {s8.get('optimizer')} | {s11.get('batch')} / {s11.get('optimizer')} |")
    lines.append(f"| Learning rate (lr0 / lrf) | {s8.get('lr0')} / {s8.get('lrf')} | {s11.get('lr0')} / {s11.get('lrf')} |")
    lines.append(f"| Seed / Tính xác định (Deterministic) | {s8.get('seed')} / {s8.get('deterministic')} | {s11.get('seed')} / {s11.get('deterministic')} |")
    lines.append(f"| Patience / Warmup epochs | {s8.get('patience')} / {s8.get('warmup_epochs')} | {s11.get('patience')} / {s11.get('warmup_epochs')} |")
    lines.append(f"| Mosaic / Close mosaic | {s8.get('mosaic')} / {s8.get('close_mosaic')} | {s11.get('mosaic')} / {s11.get('close_mosaic')} |")
    lines.append("")
    lines.append("## 3. Kết quả kiểm định và Đánh giá trên tập Test gốc")
    lines.append("Các chỉ số kiểm định (validation) và kiểm thử (test) được đo lường theo quy trình đánh giá chuẩn mặc định của Ultralytics (tính toán mAP50 và mAP50-95 trên dải ngưỡng IoU từ 0.5 đến 0.95; Precision và Recall tại điểm F1 tối ưu trên toàn tập dữ liệu, không áp đặt ngưỡng tin cậy cố định). Ngưỡng tin cậy conf = 0.35 và IoU = 0.7 chỉ được áp dụng riêng biệt cho quy trình suy luận trên tập thử nghiệm áp lực che khuất (stress challenge inference) ở Mục 4. Các thay đổi được tính bằng điểm phần trăm (`pp = (after - before) * 100`).")
    lines.append("")
    lines.append("### Bảng 4: So sánh kiểm định Validation (Baseline Val vs Finetuned Val) - YOLOv8n")
    lines.append("| Phân nhóm / Lớp | Chỉ số | Baseline Val | Finetuned Val | Thay đổi (pp) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: |")
    for sec_name, sec_key, cls_key in [("Toàn bộ (Aggregate)", "aggregate", None), ("Mũ bảo hộ (0_hat)", "per_class", "hat"), ("Đầu không mũ (1_person)", "per_class", "person")]:
        b_src = m8["baseline_val"]["aggregate"] if cls_key is None else m8["baseline_val"]["per_class"][cls_key]
        f_src = m8["finetuned_val"]["aggregate"] if cls_key is None else m8["finetuned_val"]["per_class"][cls_key]
        for met in ["precision", "recall", "mAP50", "mAP50_95"]:
            bv = b_src.get(met)
            fv = f_src.get(met)
            lines.append(f"| {sec_name} | {met} | {fmt_pct(bv)} | {fmt_pct(fv)} | {fmt_diff(fv, bv)} |")
    lines.append("")
    lines.append("### Bảng 5: So sánh kiểm định Validation (Baseline Val vs Finetuned Val) - YOLO11n")
    lines.append("| Phân nhóm / Lớp | Chỉ số | Baseline Val | Finetuned Val | Thay đổi (pp) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: |")
    for sec_name, sec_key, cls_key in [("Toàn bộ (Aggregate)", "aggregate", None), ("Mũ bảo hộ (0_hat)", "per_class", "hat"), ("Đầu không mũ (1_person)", "per_class", "person")]:
        b_src = m11["baseline_val"]["aggregate"] if cls_key is None else m11["baseline_val"]["per_class"][cls_key]
        f_src = m11["finetuned_val"]["aggregate"] if cls_key is None else m11["finetuned_val"]["per_class"][cls_key]
        for met in ["precision", "recall", "mAP50", "mAP50_95"]:
            bv = b_src.get(met)
            fv = f_src.get(met)
            lines.append(f"| {sec_name} | {met} | {fmt_pct(bv)} | {fmt_pct(fv)} | {fmt_diff(fv, bv)} |")
    lines.append("")
    lines.append("### Bảng 6: Kết quả trên tập Test gốc nguyên bản (Final Test Set)")
    lines.append("| Mô hình | Phân nhóm / Lớp | Precision | Recall | mAP50 | mAP50-95 | Số ảnh | Số mục tiêu |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for mlabel, mdict in [("YOLOv8n", m8), ("YOLO11n", m11)]:
        tdata = mdict["final_test"]
        tcnt = tdata.get("counts", {})
        imgs = fmt_int(tcnt.get("test_image_count"))
        targets = tcnt.get("targets_per_class", [None, None])
        # aggregate
        ag = tdata.get("aggregate", {})
        tot_targets = sum(targets) if targets and all(isinstance(x, int) for x in targets) else "Chưa có"
        lines.append(f"| {mlabel} | Toàn bộ (Aggregate) | {fmt_pct(ag.get('precision'))} | {fmt_pct(ag.get('recall'))} | {fmt_pct(ag.get('mAP50'))} | {fmt_pct(ag.get('mAP50_95'))} | {imgs} | {tot_targets} |")
        # hat
        ht = tdata.get("per_class", {}).get("hat", {})
        h_tgt = fmt_int(targets[0]) if targets and len(targets) > 0 else "Chưa có"
        lines.append(f"| {mlabel} | Mũ bảo hộ (0_hat) | {fmt_pct(ht.get('precision'))} | {fmt_pct(ht.get('recall'))} | {fmt_pct(ht.get('mAP50'))} | {fmt_pct(ht.get('mAP50_95'))} | - | {h_tgt} |")
        # person
        ps = tdata.get("per_class", {}).get("person", {})
        p_tgt = fmt_int(targets[1]) if targets and len(targets) > 1 else "Chưa có"
        lines.append(f"| {mlabel} | Đầu không mũ (1_person) | {fmt_pct(ps.get('precision'))} | {fmt_pct(ps.get('recall'))} | {fmt_pct(ps.get('mAP50'))} | {fmt_pct(ps.get('mAP50_95'))} | - | {p_tgt} |")
    lines.append("")
    lines.append("## 4. Thử nghiệm áp lực Che khuất và Hồi quy người dùng (Stress Challenge)")
    lines.append("Thử nghiệm áp lực che khuất được thực thi riêng biệt với cấu hình suy luận: ngưỡng tin cậy (confidence) = 0.35, IoU = 0.7, max_det = 300, imgsz = 640. Tất cả các mẫu trong tập challenge đều có `expected_hat_count = 0`. Vì vậy, thử nghiệm này CHỈ đo lường hiện tượng DƯƠNG TÍNH GIẢ (False Positives - FP về mũ trên toàn bộ ảnh), không đo lường độ thu hồi (Recall).")
    lines.append("")
    lines.append("### Bảng 7: Kết quả thử nghiệm che khuất theo phân loại tình huống")
    lines.append("| Mô hình | Tình huống (Kind) | Số ca | Số nhóm | FP Ảnh (B→A) | FP Hộp (B→A) | Tỷ lệ ảnh FP (B→A) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for mname, cb, ca in [("YOLOv8n", c8_bef, c8_aft), ("YOLO11n", c11_bef, c11_aft)]:
        for klabel, kkey in [("Thực tế công trường (real)", "real_construction"), ("Ghép nhân tạo (synthetic)", "synthetic_construction"), ("Hồi quy người dùng (known_user)", "known_user_regression"), ("Tổng cộng (Total)", "total")]:
            sb = cb[kkey]
            sa = ca[kkey]
            lines.append(f"| {mname} | {klabel} | {sb['total_cases']} | {sb['unique_groups']} | {sb['fp_images']} → {sa['fp_images']} | {sb['fp_boxes']} → {sa['fp_boxes']} | {fmt_pct(sb['fp_image_rate'])} → {fmt_pct(sa['fp_image_rate'])} |")
    lines.append("")
    lines.append("### Chi tiết ca hồi quy người dùng (Known User Regression Case)")
    u8_b_str = ", ".join(u8_b_confs) if u8_b_confs else "Không có"
    u8_a_str = ", ".join(u8_a_confs) if u8_a_confs else "Không có"
    u11_b_str = ", ".join(u11_b_confs) if u11_b_confs else "Không có"
    u11_a_str = ", ".join(u11_a_confs) if u11_a_confs else "Không có"
    lines.append(f"- **YOLOv8n**: Trước finetuning phát hiện {len(u8_b_boxes)} hộp FP (conf: {u8_b_str}); sau finetuning phát hiện {len(u8_a_boxes)} hộp FP (conf: {u8_a_str}). Kết luận: {'Vẫn còn hộp dương tính giả trên toàn bộ ảnh.' if u8_remains else 'Không còn bất kỳ hộp mũ dương tính giả nào trên toàn bộ ảnh ở ngưỡng 0.35.'}")
    lines.append(f"- **YOLO11n**: Trước finetuning phát hiện {len(u11_b_boxes)} hộp FP (conf: {u11_b_str}); sau finetuning phát hiện {len(u11_a_boxes)} hộp FP (conf: {u11_a_str}). Kết luận: {'Vẫn còn hộp dương tính giả trên toàn bộ ảnh.' if u11_remains else 'Không còn bất kỳ hộp mũ dương tính giả nào trên toàn bộ ảnh ở ngưỡng 0.35.'}")
    lines.append("Lưu ý phương pháp luận: Không suy diễn mô hình đã 'nhận diện cuốn sổ' nếu không trực tiếp đối chiếu tọa độ bounding box; quy trình đánh giá ghi nhận sự biến mất hoặc tồn tại của các hộp phát hiện lớp 0 trên toàn bộ ảnh do mã nguồn không kiểm tra vùng quan tâm (ROI).")
    lines.append("")
    lines.append("Cảnh báo quy mô thử nghiệm: Tập challenge có quy mô nhỏ (15 ca thử nghiệm) và chứa các biến thể cùng gốc cha (parent variants). Do đó, việc giảm FP trên tập này là minh chứng bước đầu, không phải bằng chứng tuyệt đối khẳng định mô hình miễn nhiễm hoàn toàn với mọi tình huống che khuất thực tế.")
    lines.append("")
    lines.append("## 5. Thảo luận dựa trên bằng chứng và Kết luận")
    lines.append("")
    lines.append("### 5.1. Phân tích kết quả định lượng chi tiết theo mô hình")
    lines.append(build_model_conclusion_paragraph("YOLOv8n", c8_bef, c8_aft, m8, is_incomplete_baseline=p8.get("incomplete_baseline", False)))
    lines.append("")
    lines.append(build_model_conclusion_paragraph("YOLO11n", c11_bef, c11_aft, m11, is_incomplete_baseline=p11.get("incomplete_baseline", True)))
    lines.append("")
    lines.append("### 5.2. Kết luận tổng hợp và Giới hạn nghiên cứu")
    lines.append("1. **Minh chứng về khả năng giảm FP**: Sự cải thiện kháng dương tính giả chỉ được xác nhận nếu số lượng hộp FP và số ảnh có FP thực sự suy giảm trên các bảng số liệu. Nếu số liệu giữ nguyên hoặc tăng, phải ghi nhận trung thực là không có tiến triển hoặc có hiện tượng thoái lui.")
    lines.append("2. **Đánh đổi về độ thu hồi (Recall Trade-off)**: Cần đối chiếu chặt chẽ chỉ số Recall của lớp Mũ bảo hộ (0_hat) trên tập validation và test. Việc ép mô hình cẩn trọng hơn trước các vật thể lạ có thể dẫn đến sụt giảm nhẹ về Recall (bỏ sót mũ thực). Đây là đánh đổi vận hành cần được cân nhắc kỹ lưỡng theo yêu cầu an toàn.")
    lines.append("3. **Cảnh báo về quy mô tập challenge và ngân sách lịch sử**: (a) Tập challenge gồm 15 ca thử nghiệm là thước đo áp lực nhỏ, không phải bằng chứng phổ quát khẳng định mô hình miễn nhiễm 100% với mọi tình huống che khuất công trường (không đưa ra bất kỳ tuyên bố giải quyết triệt để phổ quát - no universal fix claim); (b) Baseline của YOLOv8n (100 epochs) và YOLO11n (70 epochs dở dang) có ngân sách ban đầu khác nhau, nên việc đánh giá phải đối chiếu độc lập từng mô hình với chính checkpoint gốc của nó.")
    lines.append("4. **Trạng thái triển khai (Deployment Candidate)**: Các trọng số tối ưu mới (`best.pt`) chỉ là các ứng viên thực nghiệm (experimental candidates). Hệ thống phục vụ trực tiếp (live serving) và các ngưỡng vận hành hiện tại KHÔNG bị thay đổi bởi thực nghiệm này khi chưa qua phê duyệt.")
    lines.append("5. **Hạn chế nghiên cứu**: (a) Nhãn dữ liệu chỉ được rà soát bằng AI; (b) Các mẫu ghép 2D chưa phản ánh hoàn hảo độ sâu và ánh sáng 3D; (c) Tập thử nghiệm chưa bao phủ toàn bộ các dạng che khuất đa dạng trên công trường xây dựng thực.")
    lines.append("")
    lines.append("### Tài liệu và Tệp nguồn truy xuất")
    lines.append("- Kết quả huấn luyện: `result.json` (Trạng thái: `status.json`)")
    lines.append("- Kiểm định dữ liệu: `quality-report.json`, `validation.json`")
    lines.append("- Nguồn gốc bổ sung: `supplement-provenance.json`, `real-review.json`")
    lines.append("- Dữ liệu bảng chi tiết: `metrics-comparison.csv`, `challenge-by-kind.csv`")
    lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Deterministic Occlusion Robustness Experiment Reporter")
    parser.add_argument("--experiment", default="docs/model-quality/occlusion_20261020", help="Path to experiment directory")
    parser.add_argument("--dataset", default="datasets/shwd_construction_occlusion_v3", help="Path to dataset directory")
    args = parser.parse_args()

    exp_dir = os.path.normpath(args.experiment)
    ds_dir = os.path.normpath(args.dataset)

    # 1. Load and validate strictly before writing any file
    status, result, qr, val = load_and_validate(exp_dir, ds_dir)

    # 2. Write CSV outputs
    write_metrics_csv(exp_dir, result)
    write_challenge_csv(exp_dir, result)

    # 3. Write Markdown report
    report_md = build_markdown_report(result, qr, val)
    report_path = os.path.join(exp_dir, "bao-cao-thuc-nghiem.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    print(f"SUCCESS: Generated reports in {exp_dir}")
    print(f"  - {report_path}")
    print(f"  - {os.path.join(exp_dir, 'metrics-comparison.csv')}")
    print(f"  - {os.path.join(exp_dir, 'challenge-by-kind.csv')}")


if __name__ == "__main__":
    main()
