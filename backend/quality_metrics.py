"""Quality metrics evaluation module for PPE compliance detection.

Pure Python stdlib functions for evaluating runs, metrics validation,
and goal assessment. User-defined goals, not industrial legal standards.
"""

import copy
import math
from typing import Any, Dict, List, Optional, Tuple


def finite(value: Any) -> Optional[float]:
    """Return non-bool finite numeric as float, or None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        val_f = float(value)
        if math.isfinite(val_f):
            return val_f
    return None


def f1(precision: Any, recall: Any) -> Optional[float]:
    """Calculate F1-score from precision and recall rates in [0, 1].

    Returns None if either rate is missing/invalid. Returns 0.0 when both are 0.0.
    """
    p = finite(precision)
    r = finite(recall)
    if p is None or r is None:
        return None
    if not (0.0 <= p <= 1.0 and 0.0 <= r <= 1.0):
        return None
    if p == 0.0 and r == 0.0:
        return 0.0
    denom = p + r
    if denom == 0.0:
        return 0.0
    return (2.0 * p * r) / denom


def _is_64hex(val: Any) -> bool:
    """Check if value is a non-empty 64-character hexadecimal string."""
    if not isinstance(val, str) or len(val) != 64:
        return False
    hex_chars = set("0123456789abcdefABCDEF")
    return all(c in hex_chars for c in val)


def _valid_rate(val: Any) -> Optional[float]:
    """Check if value is a finite float in [0.0, 1.0]."""
    f = finite(val)
    if f is not None and 0.0 <= f <= 1.0:
        return f
    return None


def _find_class_dict(per_class: Any, candidate_keys: List[str]) -> Optional[Dict[str, Any]]:
    """Find a class metrics dictionary from perClass using candidate names."""
    if not isinstance(per_class, dict):
        return None
    for key in candidate_keys:
        if key in per_class and isinstance(per_class[key], dict):
            return per_class[key]
    # Case-insensitive lookup
    lower_map = {str(k).lower(): v for k, v in per_class.items() if isinstance(v, dict)}
    for key in candidate_keys:
        if key.lower() in lower_map:
            return lower_map[key.lower()]
    return None


def _clean_json_finite(obj: Any) -> Any:
    """Recursively clean objects to ensure all floats are finite."""
    if isinstance(obj, bool) or obj is None:
        return obj
    if isinstance(obj, (int, float)):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _clean_json_finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json_finite(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clean_json_finite(v) for v in obj)
    return obj


def assess_run(run: Dict[str, Any]) -> Dict[str, Any]:
    """Assess run metrics against user-defined goals.

    Returns a copy of run with evaluated rows and summary.
    Status is strictly pass, fail, or missing.
    """
    run_copy = copy.deepcopy(run) if isinstance(run, dict) else {}
    rows: List[Dict[str, Any]] = []

    # Operating point metadata check
    metadata = run.get("metadata") if isinstance(run.get("metadata"), dict) else {}
    aligned_op = bool(
        metadata.get("operatingPointAligned")
        or metadata.get("evaluatorMatchesApplicationConfidence")
    )
    if aligned_op:
        op_note = "Metadata xác nhận điểm vận hành đánh giá đồng bộ với ngưỡng tin cậy ứng dụng."
    else:
        op_note = (
            "Điểm vận hành của bộ đánh giá (evaluator operating point) khác với "
            "ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể."
        )

    legal_disclaimer = "Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp."
    ontology_note = (
        "Mũ lưỡi trai, mũ len, mũ bảo hiểm xe máy thuộc ontology Không mũ bảo hộ "
        "công trường; đầu bị che hoàn toàn là chưa xác định, không được coi là an toàn."
    )

    # 1. General Metrics
    agg = run.get("aggregate") if isinstance(run.get("aggregate"), dict) else {}

    p_macro = _valid_rate(agg.get("precision"))
    r_macro = _valid_rate(agg.get("recall"))
    m50_macro = _valid_rate(agg.get("map50"))
    m5095_macro = _valid_rate(agg.get("map5095"))
    f1_macro = f1(p_macro, r_macro)

    general_specs = [
        (
            "precision",
            "Độ chính xác Macro (Precision)",
            p_macro,
            ">= 0.90",
            0.90,
            ">=",
            f"Precision tổng thể trên tập dữ liệu. {op_note} {legal_disclaimer}",
        ),
        (
            "recall",
            "Độ bao phủ Macro (Recall)",
            r_macro,
            ">= 0.90",
            0.90,
            ">=",
            f"Recall tổng thể trên tập dữ liệu. {op_note} {legal_disclaimer}",
        ),
        (
            "map50",
            "Độ chính xác trung bình mAP@0.50",
            m50_macro,
            ">= 0.90",
            0.90,
            ">=",
            f"mAP tại ngưỡng IoU 0.50. {legal_disclaimer}",
        ),
        (
            "map5095",
            "Độ chính xác trung bình mAP@0.50:0.95",
            m5095_macro,
            ">= 0.60",
            0.60,
            ">=",
            f"mAP trung bình trên các ngưỡng IoU từ 0.50 đến 0.95. {legal_disclaimer}",
        ),
        (
            "f1_macro",
            "Điểm F1 tổng hợp (Trung bình điều hòa giữa Macro-P và Macro-R, không phải trung bình F1 từng lớp)",
            f1_macro,
            ">= 0.90",
            0.90,
            ">=",
            f"F1 được tính trực tiếp từ Macro-Precision và Macro-Recall. {op_note} {legal_disclaimer}",
        ),
    ]

    for m_id, label, val, target_str, thresh, op, detail in general_specs:
        if val is None:
            status = "missing"
        elif op == ">=":
            status = "pass" if val >= thresh else "fail"
        else:
            status = "missing"
        rows.append(
            {
                "id": m_id,
                "label": label,
                "group": "general",
                "value": val,
                "target": target_str,
                "unit": "percent",
                "status": status,
                "detail": detail,
            }
        )

    # 2. Per-class Metrics (Hardhat / No-Helmet)
    per_class = run.get("perClass") if isinstance(run.get("perClass"), dict) else {}
    hardhat_dict = _find_class_dict(per_class, ["hardhat", "hat", "helmet", "with_helmet", "0"])
    nohelmet_dict = _find_class_dict(per_class, ["nohelmet", "person", "no_helmet", "without_helmet", "head", "1"])

    hh_p = _valid_rate(hardhat_dict.get("precision")) if hardhat_dict else None
    hh_r = _valid_rate(hardhat_dict.get("recall")) if hardhat_dict else None
    hh_f1 = f1(hh_p, hh_r)

    nh_p = _valid_rate(nohelmet_dict.get("precision")) if nohelmet_dict else None
    nh_r = _valid_rate(nohelmet_dict.get("recall")) if nohelmet_dict else None
    nh_f1 = f1(nh_p, nh_r)

    per_class_specs = [
        (
            "hardhat_precision",
            "Độ chính xác lớp Mũ bảo hộ (Hardhat Precision)",
            hh_p,
            ">= 0.90",
            0.90,
            ">=",
            f"Precision lớp Mũ bảo hộ. {op_note} {legal_disclaimer}",
        ),
        (
            "hardhat_recall",
            "Độ bao phủ lớp Mũ bảo hộ (Hardhat Recall)",
            hh_r,
            ">= 0.90",
            0.90,
            ">=",
            f"Recall lớp Mũ bảo hộ. {op_note} {legal_disclaimer}",
        ),
        (
            "hardhat_f1",
            "Điểm F1 lớp Mũ bảo hộ (Hardhat F1)",
            hh_f1,
            ">= 0.90",
            0.90,
            ">=",
            f"F1-score lớp Mũ bảo hộ (trung bình điều hòa P và R). {legal_disclaimer}",
        ),
        (
            "nohelmet_precision",
            "Độ chính xác lớp Không mũ bảo hộ (No-Helmet Precision)",
            nh_p,
            ">= 0.90",
            0.90,
            ">=",
            f"Precision lớp Không mũ bảo hộ. {ontology_note} {op_note} {legal_disclaimer}",
        ),
        (
            "nohelmet_recall",
            "Độ bao phủ lớp Không mũ bảo hộ (No-Helmet Recall)",
            nh_r,
            ">= 0.95",
            0.95,
            ">=",
            f"Recall lớp Không mũ bảo hộ (yêu cầu phát hiện nguy cơ cao). {ontology_note} {legal_disclaimer}",
        ),
        (
            "nohelmet_f1",
            "Điểm F1 lớp Không mũ bảo hộ (No-Helmet F1)",
            nh_f1,
            ">= 0.90",
            0.90,
            ">=",
            f"F1-score lớp Không mũ bảo hộ. {ontology_note} {legal_disclaimer}",
        ),
    ]

    for m_id, label, val, target_str, thresh, op, detail in per_class_specs:
        if val is None:
            status = "missing"
        elif op == ">=":
            status = "pass" if val >= thresh else "fail"
        else:
            status = "missing"
        rows.append(
            {
                "id": m_id,
                "label": label,
                "group": "per_class",
                "value": val,
                "target": target_str,
                "unit": "percent",
                "status": status,
                "detail": detail,
            }
        )

    # 3. Cross-Confusion Metric
    confusion = run.get("confusion")
    cc_rate: Optional[float] = None
    cc_status = "missing"
    cc_detail = ""

    if isinstance(confusion, dict):
        axes = confusion.get("axes")
        labels = confusion.get("labels")
        counts = confusion.get("counts")
        conf_val = finite(confusion.get("confidence"))
        iou_val = finite(confusion.get("matchingIoU"))

        conf_str = f"{conf_val:.2f}" if conf_val is not None else "N/A"
        iou_str = f"{iou_val:.2f}" if iou_val is not None else "N/A"

        axes_valid = (
            isinstance(axes, dict)
            and str(axes.get("rows")).strip().lower() == "predicted"
            and str(axes.get("columns")).strip().lower() == "true"
        )

        labels_valid = (
            isinstance(labels, (list, tuple))
            and len(labels) == 3
            and str(labels[0]).strip().lower() in ("hat", "hardhat")
            and str(labels[1]).strip().lower() in ("person", "nohelmet", "no_helmet")
            and str(labels[2]).strip().lower() == "background"
        )

        counts_valid = False
        if isinstance(counts, (list, tuple)) and len(counts) == 3:
            all_rows_ok = True
            for r in range(3):
                if not (isinstance(counts[r], (list, tuple)) and len(counts[r]) == 3):
                    all_rows_ok = False
                    break
                for c in range(3):
                    elem = counts[r][c]
                    if isinstance(elem, bool) or not isinstance(elem, int) or elem < 0:
                        all_rows_ok = False
                        break
                if not all_rows_ok:
                    break
            counts_valid = all_rows_ok

        if axes_valid and labels_valid and counts_valid:
            # Denominator: sum of columns 0, 1 across all 3 rows (includes background misses)
            denom = sum(counts[r][0] + counts[r][1] for r in range(3))
            num = counts[0][1] + counts[1][0]
            if denom > 0:
                cc_rate = float(num) / float(denom)
                cc_status = "pass" if cc_rate < 0.05 else "fail"
                cc_detail = (
                    f"Tử số nhầm lẫn chéo ({num}), mẫu số tổng số đầu người ({denom}, gồm cả bỏ sót vào nền). "
                    f"Tỷ lệ: {cc_rate:.4f}. Ngưỡng tin cậy (confidence): {conf_str}, matching IoU: {iou_str}. "
                    f"Giải thích: Chỉ số này loại trừ FP nền và không chứng nhận mức độ an toàn tin cậy tuyệt đối. {legal_disclaimer}"
                )
            else:
                cc_detail = "Mẫu số tổng số đầu người thực tế bằng 0, không thể tính nhầm lẫn chéo."
        else:
            cc_detail = (
                "Ma trận nhầm lẫn không hợp lệ. Yêu cầu axes {rows:predicted, columns:true}, "
                "labels [hat, person, background] đúng thứ tự và counts 3x3 số nguyên không âm."
            )
    else:
        cc_detail = "Không có dữ liệu ma trận nhầm lẫn (confusion matrix)."

    rows.append(
        {
            "id": "cross_confusion",
            "label": "Tỷ lệ nhầm lẫn chéo giữa Mũ bảo hộ và Không mũ bảo hộ (Cross-confusion)",
            "group": "per_class",
            "value": cc_rate,
            "target": "< 0.05",
            "unit": "percent",
            "status": cc_status,
            "detail": cc_detail,
        }
    )

    # 4. Small Objects Metric (AP_S)
    small_objects = run.get("smallObjects")
    aps_val: Optional[float] = None
    aps_status = "missing"
    aps_detail = ""

    if isinstance(small_objects, dict):
        raw_ap = _valid_rate(small_objects.get("ap"))
        method = small_objects.get("method")
        support = small_objects.get("support")

        method_ok = isinstance(method, str) and ("COCO" in method)
        support_ok = isinstance(support, int) and not isinstance(support, bool) and support > 0

        if method_ok and support_ok and raw_ap is not None:
            aps_val = raw_ap
            aps_status = "pass" if aps_val >= 0.50 else "fail"
            aps_detail = (
                f"AP_S đạt chuẩn COCO ({method}), số mẫu nhỏ (support): {support}. "
                f"Giá trị AP: {aps_val:.4f}. {legal_disclaimer}"
            )
        else:
            aps_val = None
            aps_detail = (
                "Chỉ số AP_S không hợp lệ hoặc không chuẩn COCO. Yêu cầu rate [0,1], support > 0 "
                "và method chứa 'COCO' (không chấp nhận AP lọc diện tích tự chế)."
            )
    else:
        aps_detail = "Không có dữ liệu đánh giá vật thể nhỏ (smallObjects)."

    rows.append(
        {
            "id": "small_objects_ap",
            "label": "Độ chính xác phát hiện vật thể nhỏ (AP_S, diện tích < 32² px chuẩn COCO)",
            "group": "test",
            "value": aps_val,
            "target": ">= 0.50",
            "unit": "percent",
            "status": aps_status,
            "detail": aps_detail,
        }
    )

    # 5. Operation Metrics: Latency, Compute FPS, Camera FPS
    speed = run.get("speed")
    total_latency: Optional[float] = None
    compute_fps_val: Optional[float] = None
    latency_status = "missing"
    latency_detail = ""
    compute_fps_status = "missing"
    compute_fps_detail = ""

    if isinstance(speed, dict):
        prep = finite(speed.get("preprocess"))
        inf = finite(speed.get("inference"))
        post = finite(speed.get("postprocess"))

        # Missing component cannot become 0; all 3 must be finite nonnegative and sum > 0
        if prep is not None and inf is not None and post is not None and prep >= 0 and inf >= 0 and post >= 0:
            sum_lat = prep + inf + post
            if sum_lat > 0:
                total_latency = sum_lat
                latency_status = "pass" if total_latency < 30.0 else "fail"
                latency_detail = (
                    f"Tổng độ trễ: {total_latency:.2f} ms (preprocess: {prep:.2f} ms, "
                    f"inference: {inf:.2f} ms, postprocess: {post:.2f} ms). {legal_disclaimer}"
                )
                compute_fps_val = 1000.0 / total_latency
                compute_fps_status = "pass" if compute_fps_val >= 15.0 else "fail"
                compute_fps_detail = (
                    f"Tốc độ xử lý tính toán (nghịch đảo độ trễ phần cứng: 1000/{total_latency:.2f} ms): "
                    f"{compute_fps_val:.1f} fps. Khác biệt rõ ràng với camera FPS. {legal_disclaimer}"
                )
            else:
                latency_detail = "Tổng độ trễ xử lý phải lớn hơn 0."
                compute_fps_detail = "Không thể tính throughput khi độ trễ bằng 0."
        else:
            latency_detail = (
                "Thiếu thành phần độ trễ hoặc giá trị âm. Không cho phép gán mặc định bằng 0 "
                "cho các thành phần preprocess, inference, postprocess bị thiếu."
            )
            compute_fps_detail = "Không thể tính tốc độ xử lý khi thiếu độ trễ hợp lệ."
    else:
        latency_detail = "Không có thông tin độ trễ xử lý (speed)."
        compute_fps_detail = "Không có dữ liệu tính toán throughput."

    rows.append(
        {
            "id": "latency",
            "label": "Tổng độ trễ xử lý phần cứng (Preprocess + Inference + Postprocess)",
            "group": "operation",
            "value": total_latency,
            "target": "< 30",
            "unit": "ms",
            "status": latency_status,
            "detail": latency_detail,
        }
    )

    rows.append(
        {
            "id": "compute_fps",
            "label": "Tốc độ xử lý tính toán (Compute throughput, nghịch đảo độ trễ)",
            "group": "operation",
            "value": compute_fps_val,
            "target": ">= 15",
            "unit": "fps",
            "status": compute_fps_status,
            "detail": compute_fps_detail,
        }
    )

    # Camera FPS (distinct row, missing if not measured)
    camera_fps_raw = run.get("cameraFps")
    cam_fps_val = finite(camera_fps_raw)
    if cam_fps_val is not None and cam_fps_val >= 0:
        cam_fps_status = "pass" if cam_fps_val >= 15.0 else "fail"
        cam_fps_detail = (
            f"Tốc độ khung hình camera thực tế đo được: {cam_fps_val:.1f} fps. {legal_disclaimer}"
        )
    else:
        cam_fps_val = None
        cam_fps_status = "missing"
        cam_fps_detail = "Không đo được hoặc thiếu dữ liệu FPS từ camera thực tế."

    rows.append(
        {
            "id": "camera_fps",
            "label": "Tốc độ khung hình camera thực tế (Camera FPS)",
            "group": "operation",
            "value": cam_fps_val,
            "target": ">= 15",
            "unit": "fps",
            "status": cam_fps_status,
            "detail": cam_fps_detail,
        }
    )

    # 6. General-metric Val-Test Gap (ONLY if split test AND exact 64hex checkpointSha256==pairedSha256 AND all 4 metrics available on both)
    split = str(run.get("split", "")).strip().lower()
    chk_sha = run.get("checkpointSha256")
    paired_sha = run.get("pairedSha256")
    val_agg = run.get("valAggregate") if isinstance(run.get("valAggregate"), dict) else {}

    sha_valid_match = (
        _is_64hex(chk_sha)
        and _is_64hex(paired_sha)
        and (str(chk_sha).lower() == str(paired_sha).lower())
    )

    v_p = _valid_rate(val_agg.get("precision"))
    v_r = _valid_rate(val_agg.get("recall"))
    v_m50 = _valid_rate(val_agg.get("map50"))
    v_m5095 = _valid_rate(val_agg.get("map5095"))

    both_agg_complete = (
        p_macro is not None
        and r_macro is not None
        and m50_macro is not None
        and m5095_macro is not None
        and v_p is not None
        and v_r is not None
        and v_m50 is not None
        and v_m5095 is not None
    )

    if split == "test" and sha_valid_match and both_agg_complete:
        assert p_macro is not None and r_macro is not None and m50_macro is not None and m5095_macro is not None
        assert v_p is not None and v_r is not None and v_m50 is not None and v_m5095 is not None

        gap_p = abs(p_macro - v_p)
        gap_r = abs(r_macro - v_r)
        gap_m50 = abs(m50_macro - v_m50)
        gap_m5095 = abs(m5095_macro - v_m5095)
        worst_gap = max(gap_p, gap_r, gap_m50, gap_m5095)

        gap_status = "pass" if worst_gap <= 0.03 else "fail"
        gap_detail = (
            f"Độ lệch lớn nhất giữa Val và Test: {worst_gap * 100:.2f} điểm % (Precision: {gap_p * 100:.2f}, "
            f"Recall: {gap_r * 100:.2f}, mAP50: {gap_m50 * 100:.2f}, mAP50-95: {gap_m5095 * 100:.2f}). "
            f"Checkpoint SHA256 khớp tuyệt đối ({str(chk_sha)[:8]}...). {legal_disclaimer}"
        )
        rows.append(
            {
                "id": "val_test_gap",
                "label": "Khoảng cách lớn nhất giữa Validation và Test trên các chỉ số tổng hợp (Val-Test Gap)",
                "group": "test",
                "value": worst_gap,
                "target": "<= 0.03",
                "unit": "pp",
                "status": gap_status,
                "detail": gap_detail,
            }
        )

    else:
        rows.append({"id": "val_test_gap", "label": "Chênh lệch Val–Test", "group": "test",
                     "value": None, "target": "≤ 3 điểm %", "unit": "pp", "status": "missing",
                     "detail": "Cần đủ bốn chỉ số Val/Test cùng SHA256 checkpoint; tập train/val không có kết luận test cuối."})

    fixed = run.get("fixedMetrics") or {}
    operating = run.get("operatingPoint") or {}
    point_conf = _valid_rate(operating.get("confidence"))
    fixed_classes = fixed.get("perClass") or {}
    op_ids = set()
    for label_key, title, metric, target in (
        ("person", "Không mũ", "recall", .95), ("person", "Không mũ", "precision", .90),
        ("hat", "Mũ bảo hộ", "recall", .90), ("hat", "Mũ bảo hộ", "precision", .90),
    ):
        row_id = f"operating_{label_key}_{metric}"
        op_ids.add(row_id)
        values = fixed_classes.get(label_key) or {}
        value = _valid_rate(values.get(metric)) if point_conf is not None else None
        rows.append({"id": row_id, "label": f"{metric.title()} {title} · confidence cố định", "group": "per_class",
                     "value": value, "target": f"≥ {target * 100:.0f}%", "unit": "percent",
                     "status": "missing" if value is None else "pass" if value >= target else "fail",
                     "detail": f"Confidence: {point_conf}; ghép cùng lớp IoU ≥ 0,5; nguồn: {operating.get('source', 'chưa đo')}. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera."})

    short_labels = {
        "precision": "Precision tổng hợp", "recall": "Recall tổng hợp", "map50": "mAP@50", "map5095": "mAP@50–95",
        "f1_macro": "F1 từ P/R tổng hợp", "hardhat_precision": "Precision Mũ bảo hộ · evaluator",
        "hardhat_recall": "Recall Mũ bảo hộ · evaluator", "hardhat_f1": "F1 Mũ bảo hộ · evaluator",
        "nohelmet_precision": "Precision Không mũ · evaluator", "nohelmet_recall": "Recall Không mũ · evaluator",
        "nohelmet_f1": "F1 Không mũ · evaluator", "cross_confusion": "Nhầm chéo Mũ ↔ Không mũ",
        "small_objects_ap": "AP vật thể nhỏ · COCO", "latency": "Độ trễ suy luận", "compute_fps": "FPS tính toán", "camera_fps": "FPS camera thực tế", "val_test_gap": "Chênh lệch Val–Test",
    }
    for row in rows:
        row["label"] = short_labels.get(row["id"], row["label"])
        if row["unit"] == "percent" and row["target"].startswith((">= 0.", "< 0.")):
            op, number = row["target"].split()
            row["target"] = f"{op} {float(number) * 100:.0f}%"
        if row["id"] == "val_test_gap":
            row["target"] = "≤ 3 điểm %"

    # Summary and Acceptance calculation
    pass_count = sum(1 for r in rows if r["status"] == "pass")
    fail_count = sum(1 for r in rows if r["status"] == "fail")
    missing_count = sum(1 for r in rows if r["status"] == "missing")
    total_count = len(rows)

    required_row_ids = {
        "precision",
        "recall",
        "map50",
        "map5095",
        "f1_macro",
        "hardhat_precision",
        "hardhat_recall",
        "hardhat_f1",
        "nohelmet_precision",
        "nohelmet_recall",
        "nohelmet_f1",
        "cross_confusion",
        "small_objects_ap",
        "latency",
        "compute_fps",
        "camera_fps",
        "val_test_gap",
    }

    rows_by_id = {r["id"]: r for r in rows}
    required_row_ids.update(op_ids)
    all_required_pass = all(
        (req_id in rows_by_id and rows_by_id[req_id]["status"] == "pass")
        for req_id in required_row_ids
    )

    # accepted ONLY test with all required rows passing incl cameraFPS/AP_S/gap; train/val never full accepted
    is_accepted = bool(
        split == "test"
        and operating.get("source") == "validation_calibrated"
        and operating.get("targetsMet") is True
        and all_required_pass
        and fail_count == 0
        and missing_count == 0
    )

    summary = {
        "pass": pass_count,
        "fail": fail_count,
        "missing": missing_count,
        "total": total_count,
        "accepted": is_accepted,
    }

    run_copy["rows"] = rows
    run_copy["summary"] = summary

    # Ensure all output JSON is finite and preserves no raw invalid values
    return _clean_json_finite(run_copy)
