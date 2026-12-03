#!/usr/bin/env python3
"""Compare scored HTTP development reports on reviewed hard-scene regions.

Validates exact matching annotations, matching IoU threshold, and strict key-set alignment.
Produces structured comparison JSON and concise Vietnamese Markdown report.
Does NOT claim global quality improvements or authorize model deployment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any

HEX64_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def compute_sha256(path: Path | str) -> str:
    """Compute lowercase SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


def _validate_hex64(val: Any, field_name: str) -> str:
    if not isinstance(val, str) or not HEX64_PATTERN.fullmatch(val.lower()):
        raise ValueError(f"{field_name} must be a 64-character hex string, got {val!r}")
    return val.lower()


def _validate_nonneg_int(val: Any, field_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{field_name} must be a non-negative integer, got {val!r}")
    return val


def _validate_iou(val: Any, field_name: str) -> float:
    if (
        isinstance(val, bool)
        or not isinstance(val, (int, float))
        or not math.isfinite(val)
        or val <= 0.0
        or val > 1.0
    ):
        raise ValueError(f"{field_name} must be a finite float in (0, 1], got {val!r}")
    return float(val)


def _classify_case_change(
    cand_correct: int,
    base_correct: int,
    cand_located: int,
    base_located: int,
    cand_neg: int,
    base_neg: int,
) -> str:
    d_correct = cand_correct - base_correct
    d_located = cand_located - base_located
    d_neg = cand_neg - base_neg

    if d_correct == 0 and d_located == 0 and d_neg == 0:
        return "unchanged"

    # Conflicting signals: e.g. more correct classifications but more negative false positives
    if (d_correct > 0 and d_neg > 0) or (d_correct < 0 and d_neg < 0):
        return "mixed"
    if (d_located > 0 and d_correct < 0) or (d_located < 0 and d_correct > 0):
        return "mixed"

    # Pure improvement
    if (d_correct > 0 or d_located > 0 or d_neg < 0) and (
        d_correct >= 0 and d_located >= 0 and d_neg <= 0
    ):
        return "improved"

    # Pure regression
    if (d_correct < 0 or d_located < 0 or d_neg > 0) and (
        d_correct <= 0 and d_located <= 0 and d_neg >= 0
    ):
        return "regressed"

    return "mixed"


def compare_reports(
    baseline_path: Path | str,
    candidate_path: Path | str,
    output_path: Path | str,
    markdown_path: Path | str,
) -> dict[str, Any]:
    base_p = Path(baseline_path).resolve()
    cand_p = Path(candidate_path).resolve()
    out_p = Path(output_path).resolve()
    md_p = Path(markdown_path).resolve()

    if not base_p.is_file():
        raise FileNotFoundError(f"Baseline report file not found: {base_p}")
    if not cand_p.is_file():
        raise FileNotFoundError(f"Candidate report file not found: {cand_p}")

    if out_p == base_p or out_p == cand_p:
        raise ValueError(f"Output path cannot overwrite input reports: {out_p}")
    if md_p == base_p or md_p == cand_p:
        raise ValueError(f"Markdown path cannot overwrite input reports: {md_p}")
    if out_p == md_p:
        raise ValueError(f"Output path and markdown path must be distinct: {out_p}")

    try:
        with open(base_p, "r", encoding="utf-8") as f:
            base_data = json.load(f)
    except Exception as exc:
        raise ValueError(f"Failed to parse baseline report JSON: {exc}") from exc

    try:
        with open(cand_p, "r", encoding="utf-8") as f:
            cand_data = json.load(f)
    except Exception as exc:
        raise ValueError(f"Failed to parse candidate report JSON: {exc}") from exc

    if not isinstance(base_data, dict):
        raise TypeError("Baseline report root must be a JSON object")
    if not isinstance(cand_data, dict):
        raise TypeError("Candidate report root must be a JSON object")

    # 1. Validate matching annotationSha256
    base_ann_sha = _validate_hex64(base_data.get("annotationSha256"), "baseline annotationSha256")
    cand_ann_sha = _validate_hex64(cand_data.get("annotationSha256"), "candidate annotationSha256")
    if base_ann_sha != cand_ann_sha:
        raise ValueError(
            f"Annotation SHA256 mismatch between baseline ({base_ann_sha}) and candidate ({cand_ann_sha})"
        )

    # 2. Validate matchingIoU
    base_iou = _validate_iou(base_data.get("matchingIoU"), "baseline matchingIoU")
    cand_iou = _validate_iou(cand_data.get("matchingIoU"), "candidate matchingIoU")
    if abs(base_iou - cand_iou) > 1e-6:
        raise ValueError(
            f"matchingIoU mismatch between baseline ({base_iou}) and candidate ({cand_iou})"
        )

    # 3. Validate rows
    base_rows = base_data.get("rows")
    if not isinstance(base_rows, list) or len(base_rows) == 0:
        raise ValueError("Baseline report 'rows' must be a non-empty list")

    cand_rows = cand_data.get("rows")
    if not isinstance(cand_rows, list) or len(cand_rows) == 0:
        raise ValueError("Candidate report 'rows' must be a non-empty list")

    def _index_and_validate_rows(raw_rows: list[Any], source_label: str) -> dict[tuple[str, str], dict[str, Any]]:
        indexed: dict[tuple[str, str], dict[str, Any]] = {}
        for idx, row in enumerate(raw_rows):
            if not isinstance(row, dict):
                raise TypeError(f"{source_label} row {idx} is not an object")

            case_name = row.get("case")
            if not isinstance(case_name, str) or not case_name.strip():
                raise ValueError(f"{source_label} row {idx} missing valid 'case' name")

            model_name = row.get("model")
            if not isinstance(model_name, str) or not model_name.strip():
                raise ValueError(f"{source_label} row {idx} missing valid 'model' name")

            key = (case_name.strip(), model_name.strip())
            if key in indexed:
                raise ValueError(f"Duplicate (case, model) key in {source_label}: {key}")
            row_iou = _validate_iou(row.get("matchingIoU"), f"{source_label} row {key} matchingIoU")
            if abs(row_iou - base_iou) > 1e-6:
                raise ValueError(f"{source_label} row {key} matchingIoU differs from report metadata")

            status = row.get("status")
            if isinstance(status, bool) or not isinstance(status, int) or status != 200:
                raise ValueError(f"{source_label} row {key} has non-200 or invalid status: {status!r}")

            input_sha = _validate_hex64(row.get("inputSha256"), f"{source_label} row {key} inputSha256")
            reviewed = _validate_nonneg_int(row.get("reviewedObjects"), f"{source_label} row {key} reviewedObjects")
            located = _validate_nonneg_int(
                row.get("locatedReviewedObjects"), f"{source_label} row {key} locatedReviewedObjects"
            )
            correct = _validate_nonneg_int(
                row.get("correctlyClassifiedReviewedObjects"),
                f"{source_label} row {key} correctlyClassifiedReviewedObjects",
            )

            if not (0 <= correct <= located <= reviewed):
                raise ValueError(
                    f"{source_label} row {key} violates count constraint: "
                    f"0 <= correct ({correct}) <= located ({located}) <= reviewed ({reviewed})"
                )

            neg_hits = row.get("negativeRegionHits")
            if not isinstance(neg_hits, list):
                raise TypeError(f"{source_label} row {key} 'negativeRegionHits' must be a list")

            indexed[key] = {
                "case": case_name.strip(),
                "model": model_name.strip(),
                "status": status,
                "inputSha256": input_sha,
                "reviewedObjects": reviewed,
                "locatedReviewedObjects": located,
                "correctlyClassifiedReviewedObjects": correct,
                "negativeRegionHits": neg_hits,
            }
        return indexed

    base_by_key = _index_and_validate_rows(base_rows, "baseline")
    cand_by_key = _index_and_validate_rows(cand_rows, "candidate")

    if set(base_by_key.keys()) != set(cand_by_key.keys()):
        missing_in_cand = set(base_by_key.keys()) - set(cand_by_key.keys())
        missing_in_base = set(cand_by_key.keys()) - set(base_by_key.keys())
        raise ValueError(
            f"(case, model) key sets do not match. Missing in candidate: {sorted(missing_in_cand)}, "
            f"missing in baseline: {sorted(missing_in_base)}"
        )

    # 4. Validate per-row inputSha256 and reviewedObjects equivalence
    for key, b_row in base_by_key.items():
        c_row = cand_by_key[key]
        if b_row["inputSha256"] != c_row["inputSha256"]:
            raise ValueError(
                f"inputSha256 mismatch for key {key}: baseline={b_row['inputSha256']} vs candidate={c_row['inputSha256']}"
            )
        if b_row["reviewedObjects"] != c_row["reviewedObjects"]:
            raise ValueError(
                f"reviewedObjects mismatch for key {key}: baseline={b_row['reviewedObjects']} vs candidate={c_row['reviewedObjects']}"
            )

    # 5. Compute per-model totals and percentage-point deltas
    all_models = sorted({k[1] for k in base_by_key.keys()})
    models_summary: dict[str, dict[str, Any]] = {}

    for model in all_models:
        model_keys = sorted([k for k in base_by_key.keys() if k[1] == model])
        rev_total = sum(base_by_key[k]["reviewedObjects"] for k in model_keys)
        if rev_total == 0:
            raise ValueError(f"No reviewed objects for model {model}; development rates are undefined")

        b_loc = sum(base_by_key[k]["locatedReviewedObjects"] for k in model_keys)
        b_corr = sum(base_by_key[k]["correctlyClassifiedReviewedObjects"] for k in model_keys)
        b_miss = rev_total - b_loc
        b_wrong = b_loc - b_corr
        b_neg = sum(len(base_by_key[k]["negativeRegionHits"]) for k in model_keys)

        c_loc = sum(cand_by_key[k]["locatedReviewedObjects"] for k in model_keys)
        c_corr = sum(cand_by_key[k]["correctlyClassifiedReviewedObjects"] for k in model_keys)
        c_miss = rev_total - c_loc
        c_wrong = c_loc - c_corr
        c_neg = sum(len(cand_by_key[k]["negativeRegionHits"]) for k in model_keys)

        b_loc_rate_pct = (b_loc / rev_total * 100.0) if rev_total > 0 else 0.0
        b_corr_rate_pct = (b_corr / rev_total * 100.0) if rev_total > 0 else 0.0
        c_loc_rate_pct = (c_loc / rev_total * 100.0) if rev_total > 0 else 0.0
        c_corr_rate_pct = (c_corr / rev_total * 100.0) if rev_total > 0 else 0.0

        d_loc = c_loc - b_loc
        d_corr = c_corr - b_corr
        d_miss = c_miss - b_miss
        d_wrong = c_wrong - b_wrong
        d_neg = c_neg - b_neg
        d_loc_rate_pp = c_loc_rate_pct - b_loc_rate_pct
        d_corr_rate_pp = c_corr_rate_pct - b_corr_rate_pct

        models_summary[model] = {
            "reviewedObjectsTotal": rev_total,
            "baseline": {
                "locatedReviewedObjects": b_loc,
                "correctlyClassifiedReviewedObjects": b_corr,
                "missedReviewedObjects": b_miss,
                "locatedButWrongClassReviewedObjects": b_wrong,
                "negativeRegionHits": b_neg,
                "reviewedRegionDevelopmentLocatedRatePercent": round(b_loc_rate_pct, 4),
                "reviewedRegionDevelopmentCorrectRatePercent": round(b_corr_rate_pct, 4),
            },
            "candidate": {
                "locatedReviewedObjects": c_loc,
                "correctlyClassifiedReviewedObjects": c_corr,
                "missedReviewedObjects": c_miss,
                "locatedButWrongClassReviewedObjects": c_wrong,
                "negativeRegionHits": c_neg,
                "reviewedRegionDevelopmentLocatedRatePercent": round(c_loc_rate_pct, 4),
                "reviewedRegionDevelopmentCorrectRatePercent": round(c_corr_rate_pct, 4),
            },
            "deltaCandidateMinusBaseline": {
                "deltaLocated": d_loc,
                "deltaCorrectlyClassified": d_corr,
                "deltaMissed": d_miss,
                "deltaLocatedButWrongClass": d_wrong,
                "deltaNegativeRegionHits": d_neg,
                "deltaLocatedRatePercentagePoints": round(d_loc_rate_pp, 4),
                "deltaCorrectRatePercentagePoints": round(d_corr_rate_pp, 4),
            },
        }

    # 6. Per-case comparisons in deterministic order
    sorted_keys = sorted(base_by_key.keys(), key=lambda x: (x[1], x[0]))
    per_case_rows: list[dict[str, Any]] = []
    case_status_counts: dict[str, dict[str, int]] = {m: {"improved": 0, "regressed": 0, "mixed": 0, "unchanged": 0} for m in all_models}

    for key in sorted_keys:
        case_name, model_name = key
        b_r = base_by_key[key]
        c_r = cand_by_key[key]

        b_loc = b_r["locatedReviewedObjects"]
        b_corr = b_r["correctlyClassifiedReviewedObjects"]
        b_neg = len(b_r["negativeRegionHits"])
        b_miss = b_r["reviewedObjects"] - b_loc
        b_wrong = b_loc - b_corr

        c_loc = c_r["locatedReviewedObjects"]
        c_corr = c_r["correctlyClassifiedReviewedObjects"]
        c_neg = len(c_r["negativeRegionHits"])
        c_miss = c_r["reviewedObjects"] - c_loc
        c_wrong = c_loc - c_corr

        status_change = _classify_case_change(c_corr, b_corr, c_loc, b_loc, c_neg, b_neg)
        case_status_counts[model_name][status_change] += 1

        per_case_rows.append({
            "case": case_name,
            "model": model_name,
            "inputSha256": b_r["inputSha256"],
            "reviewedObjects": b_r["reviewedObjects"],
            "baseline": {
                "located": b_loc,
                "correctlyClassified": b_corr,
                "missed": b_miss,
                "locatedButWrongClass": b_wrong,
                "negativeRegionHits": b_neg,
            },
            "candidate": {
                "located": c_loc,
                "correctlyClassified": c_corr,
                "missed": c_miss,
                "locatedButWrongClass": c_wrong,
                "negativeRegionHits": c_neg,
            },
            "delta": {
                "deltaLocated": c_loc - b_loc,
                "deltaCorrectlyClassified": c_corr - b_corr,
                "deltaMissed": c_miss - b_miss,
                "deltaLocatedButWrongClass": c_wrong - b_wrong,
                "deltaNegativeRegionHits": c_neg - b_neg,
            },
            "caseStatus": status_change,
        })

    # Base report SHA256 hashes
    base_file_sha = compute_sha256(base_p)
    cand_file_sha = compute_sha256(cand_p)

    final_report = {
        "scope": "Expanded multi-image DEVELOPMENT hard-scene regression comparison; not independent final Test",
        "checkpointIdentity": "unknown (not declared in HTTP reports; identity preserved as unknown)",
        "baselineReportPath": str(base_p),
        "baselineReportSha256": base_file_sha,
        "candidateReportPath": str(cand_p),
        "candidateReportSha256": cand_file_sha,
        "annotationSha256": base_ann_sha,
        "matchingIoU": base_iou,
        "totalEvaluatedScenes": len({k[0] for k in base_by_key.keys()}),
        "models": models_summary,
        "caseSummaryByStatus": case_status_counts,
        "perCase": per_case_rows,
        "methodologicalLimitations": [
            "Partial head-region review; unscored regions remain unknown",
            "Metrics are reviewed-region development rates, NOT global Precision, Recall, or mAP",
            "Evaluated failure scenes must remain strictly outside Train, Val, and Test splits",
            "Does not replace evaluation on the frozen validation set or independent test sets",
        ],
        "verdict": {
            "deploymentAcceptance": "unverified",
            "reason": (
                "Deployment acceptance unverified because matched per-class Val targets "
                "(Precision and Recall >= 93% on each class) and known regression gates remain unmet or unknown. "
                "Development reviewed-region improvements cannot justify candidate activation."
            ),
        },
    }

    # Generate Markdown
    md_content = generate_vietnamese_markdown(final_report)

    # Atomic writes
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_p.with_name(f"{out_p.name}.tmp_{os.getpid()}")
    tmp_out.write_text(json.dumps(final_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_out.replace(out_p)

    md_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_md = md_p.with_name(f"{md_p.name}.tmp_{os.getpid()}")
    tmp_md.write_text(md_content, encoding="utf-8")
    tmp_md.replace(md_p)

    return final_report


def generate_vietnamese_markdown(report: dict[str, Any]) -> str:
    lines = []
    lines.append("# Báo Cáo So Sánh HTTP Development: Baseline vs Candidate")
    lines.append("")
    lines.append(f"**Phạm vi:** Các vùng đầu đã duyệt trên {report['totalEvaluatedScenes']} ảnh khó dùng để kiểm tra trong quá trình phát triển.")
    lines.append("Các tỷ lệ dưới đây là **tỷ lệ phát triển trên vùng khảo sát (reviewed-region development rates)**, **TUYỆT ĐỐI KHÔNG PHẢI** Precision, Recall hay mAP toàn khung hình (global).")
    lines.append("")
    lines.append("## 1. Thông Tin Đối Chiếu & Provenance")
    lines.append(f"- **Baseline Report:** `{report['baselineReportPath']}`")
    lines.append(f"  - SHA-256: `{report['baselineReportSha256']}`")
    lines.append(f"- **Candidate Report:** `{report['candidateReportPath']}`")
    lines.append(f"  - SHA-256: `{report['candidateReportSha256']}`")
    lines.append(f"- **Annotation SHA-256:** `{report['annotationSha256']}` (trùng khớp tuyệt đối)")
    lines.append(f"- **Ngưỡng Matching IoU:** `{report['matchingIoU']:.2f}` (trùng khớp tuyệt đối)")
    lines.append(f"- **Tổng số cảnh (scenes):** `{report['totalEvaluatedScenes']}`")
    lines.append(f"- **Định danh Checkpoint:** `{report['checkpointIdentity']}`")
    lines.append("")

    lines.append("## 2. Bảng Tổng Hợp Theo Model")
    lines.append("")
    lines.append("| Chỉ số | Baseline | Candidate | Chênh lệch (Delta) |")
    lines.append("| :--- | :---: | :---: | :---: |")

    for model, m_data in report["models"].items():
        rev = m_data["reviewedObjectsTotal"]
        b = m_data["baseline"]
        c = m_data["candidate"]
        d = m_data["deltaCandidateMinusBaseline"]

        lines.append(f"| **Model: {model}** (Tổng {rev} đối tượng reviewed) | | | |")
        lines.append(f"| - Đối tượng định vị (Located) | {b['locatedReviewedObjects']}/{rev} | {c['locatedReviewedObjects']}/{rev} | {d['deltaLocated']:+d} |")
        lines.append(f"| - Đúng phân lớp (Correct Class) | {b['correctlyClassifiedReviewedObjects']}/{rev} | {c['correctlyClassifiedReviewedObjects']}/{rev} | {d['deltaCorrectlyClassified']:+d} |")
        lines.append(f"| - Bỏ sót (Missed) | {b['missedReviewedObjects']}/{rev} | {c['missedReviewedObjects']}/{rev} | {d['deltaMissed']:+d} |")
        lines.append(f"| - Định vị nhưng sai lớp (Wrong Class) | {b['locatedButWrongClassReviewedObjects']}/{rev} | {c['locatedButWrongClassReviewedObjects']}/{rev} | {d['deltaLocatedButWrongClass']:+d} |")
        lines.append(f"| - Nhiễm vùng âm (Negative Region Hits) | {b['negativeRegionHits']} | {c['negativeRegionHits']} | {d['deltaNegativeRegionHits']:+d} |")
        lines.append(f"| - Tỷ lệ định vị phát triển (Located Rate) | {b['reviewedRegionDevelopmentLocatedRatePercent']:.2f}% | {c['reviewedRegionDevelopmentLocatedRatePercent']:.2f}% | {d['deltaLocatedRatePercentagePoints']:+.2f} pp |")
        lines.append(f"| - Tỷ lệ đúng phân lớp phát triển (Correct Rate) | {b['reviewedRegionDevelopmentCorrectRatePercent']:.2f}% | {c['reviewedRegionDevelopmentCorrectRatePercent']:.2f}% | {d['deltaCorrectRatePercentagePoints']:+.2f} pp |")

    lines.append("")
    lines.append("## 3. Phân Loại Biến Động Từng Case (Per-Case Breakdown)")
    lines.append("")

    for model, counts in report["caseSummaryByStatus"].items():
        lines.append(f"### Model: {model}")
        lines.append(f"- Cải thiện thuần túy (Improved): **{counts['improved']}**")
        lines.append(f"- Thoái lui thuần túy (Regressed): **{counts['regressed']}**")
        lines.append(f"- Tín hiệu hỗn hợp (Mixed): **{counts['mixed']}**")
        lines.append(f"- Không đổi (Unchanged): **{counts['unchanged']}**")
        lines.append("")

    lines.append("| Model | Case | Reviewed | Base (Corr/Loc/Neg) | Cand (Corr/Loc/Neg) | Delta (Corr/Loc/Neg) | Phân Loại |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")

    for row in report["perCase"]:
        m = row["model"]
        c = row["case"]
        rev = row["reviewedObjects"]
        b = row["baseline"]
        cand = row["candidate"]
        d = row["delta"]
        st = row["caseStatus"]
        b_str = f"{b['correctlyClassified']}/{b['located']}/{b['negativeRegionHits']}"
        c_str = f"{cand['correctlyClassified']}/{cand['located']}/{cand['negativeRegionHits']}"
        d_str = f"{d['deltaCorrectlyClassified']:+d}/{d['deltaLocated']:+d}/{d['deltaNegativeRegionHits']:+d}"
        lines.append(f"| {m} | {c} | {rev} | {b_str} | {c_str} | {d_str} | **{st}** |")

    lines.append("")
    lines.append("## 4. Hạn Chế Phương Pháp & An Toàn Dữ Liệu")
    for lim in report["methodologicalLimitations"]:
        lines.append(f"- {lim}")

    lines.append("")
    lines.append("## 5. Kết Luận Triển Khai (Deployment Verdict)")
    lines.append(f"**Trạng thái chấp nhận triển khai:** `{report['verdict']['deploymentAcceptance'].upper()}`")
    lines.append("")
    lines.append(f"> **Lý do:** {report['verdict']['reason']}")
    lines.append("")
    lines.append("Không được phép kích hoạt checkpoint ứng viên vào `backend/models/active.json` khi chưa vượt qua cổng kiểm định Val đóng băng và các tiêu chuẩn hồi quy độc lập.")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Path to scored baseline report JSON")
    parser.add_argument("--candidate", type=Path, required=True, help="Path to scored candidate report JSON")
    parser.add_argument("--output", type=Path, required=True, help="Path to output comparison JSON")
    parser.add_argument("--markdown", type=Path, required=True, help="Path to output Vietnamese Markdown")

    args = parser.parse_args(argv)

    try:
        report = compare_reports(
            baseline_path=args.baseline,
            candidate_path=args.candidate,
            output_path=args.output,
            markdown_path=args.markdown,
        )
        print(f"Comparison report written successfully to {args.output} and {args.markdown}")
        for m, s in report["models"].items():
            b_rate = s["baseline"]["reviewedRegionDevelopmentCorrectRatePercent"]
            c_rate = s["candidate"]["reviewedRegionDevelopmentCorrectRatePercent"]
            d_pp = s["deltaCandidateMinusBaseline"]["deltaCorrectRatePercentagePoints"]
            print(f"Model {m}: Correct Rate {b_rate:.2f}% -> {c_rate:.2f}% ({d_pp:+.2f} pp)")
        return 0
    except Exception as exc:
        print(f"Error comparing reports: {exc}", file=os.sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
