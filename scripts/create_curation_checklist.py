#!/usr/bin/env python3
"""create_curation_checklist.py - Turn review queue summary into reviewer checklist template.

This is a governance artifact for manual visual review, not auto-labeling or auto-acceptance.
Outputs checklist.jsonl, batches.json, README.md, and summary.json without reading candidate images.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REQUIRED_GATE_NAMES = frozenset({
    "construction_context_review",
    "annotation_review",
    "hard_negative_review",
    "scene_review",
})

README_TEMPLATE = """# Hướng Dẫn Kiểm Duyệt Dữ Liệu Bổ Sung (Reviewer Checklist Guidelines)

## CẢNH BÁO QUẢN TRỊ QUAN TRỌNG (GOVERNANCE NOTICE)
1. **Checklist này KHÔNG THỂ chứng nhận nhãn dữ liệu (CANNOT CERTIFY LABELS)**. Đây là công cụ quản trị quy trình và ghi nhận kết quả đánh giá thị giác, không phải là cơ chế tự động gán nhãn hay tự động chấp nhận dữ liệu (no auto-acceptance).
2. **Bản ghi ứng viên và bảng ảnh đối chiếu (contact sheets) PHẢI ĐƯỢC MỞ ĐỘC LẬP (candidate records and contact sheets must be opened separately)**: Mỗi dòng trong checklist tương ứng với một vị trí `queue_index` (`candidate_record_required: true`). Người kiểm duyệt phải trực tiếp mở và quan sát ảnh ứng viên trong contact sheets và metadata tương ứng trước khi đưa ra quyết định.
3. **Quyết định mặc định luôn là `PENDING`**: Tuyệt đối không được đặt `accept_for_training` làm mặc định.
4. **Quy tắc bảo thủ (Conservative Fail-Closed Rule)**: Bất kỳ trường hợp nào còn nghi ngờ, chưa rõ, mập mờ hoặc trường thông tin bị trống/chưa xác định (**blank/unknown**) **BẮT BUỘC PHẢI GIỮ Ở TRẠNG THÁI `hold`**. Tuyệt đối không được chấp nhận vào tập huấn luyện nếu chưa có sự xác nhận chắc chắn.

---

## CÁC QUY TẮC KIỂM DUYỆT THỊ GIÁC CHI TIẾT

### 1. Phân biệt Mũ Bảo hộ Lao động vs Mũ Bảo hiểm Xe máy / Mũ Lưỡi trai / Mũ Len (Hard-hat vs Motorcycle Helmet / Cap / Knit Cap)
- **Mũ bảo hộ lao động (Hard-hat)**: Chỉ chấp nhận mũ bảo hộ công nghiệp đạt chuẩn công trường xây dựng (vỏ cứng bằng nhựa chịu lực hoặc sợi thủy tinh gia cường, có vành hoặc quai đeo bảo hộ chuyên dụng).
- **Phân biệt nghiêm ngặt với các loại mũ khác**:
  - **Mũ bảo hiểm xe máy (motorcycle helmet)**: Mũ nửa đầu, mũ 3/4, mũ trùm kín cằm (full-face) dùng khi tham gia giao thông. Nếu người trong ảnh đội mũ bảo hiểm xe máy, KHÔNG ĐƯỢC coi là mũ bảo hộ lao động đạt chuẩn công trường.
  - **Mũ lưỡi trai (cap)**, mũ bóng chày, mũ tai bèo, nón lá: Không có chức năng bảo hộ va đập công nghiệp.
  - **Mũ len (knit cap)**, mũ trùm vải, khăn trùm đầu: Không phải mũ bảo hộ.
- Nếu phát hiện gán nhãn mũ bảo hộ cho mũ bảo hiểm xe máy, mũ lưỡi trai hoặc mũ len, cổng `annotation_accuracy` phải đánh dấu không đạt hoặc chuyển `decision` thành `reject`/`hold`.

### 2. Vật thể Che Đầu / Đặt Trên Đầu (Objects Covering Head: Book / Box / Bag / Cloth / Tool)
- Người lao động thường có thói quen đội hoặc che đầu bằng các vật dụng sinh hoạt hoặc công cụ lao động khi trời nắng, mưa hoặc mang vác vật liệu.
- Phải phân biệt rõ ràng giữa mũ bảo hộ và các vật thể che đầu bao gồm:
  - **Sách, báo, tập hồ sơ bản vẽ (book)**.
  - **Hộp carton, thùng xốp, thùng hàng (box)**.
  - **Bao tải, túi nilon, giỏ xách (bag)**.
  - **Mảnh vải, giẻ lau, khăn chống nắng (cloth)**.
  - **Dụng cụ lao động, xô xách vữa, khay đựng đồ nghề (tool)**.
- Các vật thể này che khuất phần đầu nhưng **TUYỆT ĐỐI KHÔNG ĐƯỢC ĐÁNH NHÃN LÀ MŨ BẢO HỘ**. Cần kiểm tra kỹ bounding box xem có bị gán nhãn nhầm hay không.

### 3. Rà soát Toàn Bộ Người và Đầu Người Nhìn Thấy Được (Every Visible Person / Head)
- Người kiểm duyệt phải quét toàn bộ khung hình ảnh để đảm bảo **mọi người và mọi đầu người nhìn thấy được (every visible person/head)** đều được phát hiện và gắn nhãn đầy đủ.
- Không được bỏ sót người đứng ở góc khuất, người bị che khuất một phần (partial occlusion), hoặc người đi lại ở hậu cảnh.
- Nếu ảnh có người nhưng thiếu bounding box, hoặc gán nhãn người mà không gán nhãn đầu/mũ tương ứng, phải ghi nhận vào `annotation_accuracy`.

### 4. Đầu Người Kích Thước Nhỏ và Ở Xa (Small / Distant Heads)
- Chú ý đặc biệt đến các đầu người ở khoảng cách xa, diện tích pixel nhỏ (dưới ngưỡng diện tích tiêu chuẩn).
- Kiểm tra xem nhãn có bị gán sai vị trí do độ phân giải thấp ở hậu cảnh hay không.
- Nếu kích thước đầu người quá nhỏ và mờ nhòe đến mức không thể xác định bằng mắt thường xem có đội mũ bảo hộ hay không, dòng dữ liệu đó phải được xếp vào `hold`.

### 5. Trùng Lặp Khung Cảnh (Scene Duplicates)
- Phát hiện các hình ảnh cùng chụp từ một địa điểm công trường, cùng một góc chụp liên tiếp, hoặc chuỗi khung hình từ cùng một đoạn video.
- Ghi nhận định danh nhóm cảnh vào trường `scene_group`.
- Không được để các ảnh trùng lặp cảnh xuất hiện đồng thời ở các tập dữ liệu khác nhau (data leakage).

---

## HƯỚNG DẪN CÁC TRƯỜNG DỮ LIỆU KIỂM DUYỆT

- `review_id`: Mã định danh kiểm duyệt tuần tự (`review-000001`, `review-000002`, ...).
- `queue_index`: Chỉ số hàng trong hàng đợi review gốc (0-indexed).
- `batch`: Số hiệu lô kiểm duyệt (1-indexed).
- `candidate_record_required`: Luôn là `true` - bắt buộc mở bản ghi ứng viên kèm theo.
- `reviewer_name`: Tên hoặc mã định danh của kiểm duyệt viên (ban đầu là `null`).
- `construction_context`: Đánh giá bối cảnh công trường (`PENDING` -> `PASS` / `FAIL`).
- `annotation_accuracy`: Đánh giá độ chính xác của nhãn (`PENDING` -> `PASS` / `FAIL`).
- `hard_negative`: Đánh giá tính chất âm bản khó (`PENDING` -> `PASS` / `FAIL`).
- `scene_group`: Tên hoặc mã nhóm cảnh (`PENDING` -> mã nhóm hoặc `SINGLE`).
- `decision`: Quyết định cuối cùng (`PENDING` -> một trong các giá trị: `accept_for_training`, `hold`, `reject`).
- `notes`: Ghi chú chi tiết lý do nếu chọn `hold` hoặc `reject` (ban đầu là `null`).
- `reviewed_at`: Thời điểm hoàn thành kiểm duyệt theo chuẩn ISO 8601 (ban đầu là `null`).
- `allowed_decisions`: Danh sách quyết định hợp lệ `["accept_for_training", "hold", "reject"]`.
"""


def compute_sha256(path: Path) -> str:
    """Calculate SHA-256 checksum of a file in 64KB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def validate_summary(summary_data: Any) -> int:
    """Validate summary object fail-closed against governance rules.

    Returns the positive integer queue_representatives count.
    """
    if not isinstance(summary_data, dict):
        raise TypeError("Summary root must be a JSON object.")

    if summary_data.get("status") != "NOT_READY_FOR_TRAINING":
        raise ValueError(
            f"Invalid summary status: expected 'NOT_READY_FOR_TRAINING', "
            f"got {summary_data.get('status')!r}."
        )

    if summary_data.get("accepted") is not False:
        raise ValueError(
            f"Invalid summary accepted flag: expected False, "
            f"got {summary_data.get('accepted')!r}."
        )

    if "project_split" not in summary_data or summary_data["project_split"] is not None:
        raise ValueError(
            f"Invalid project_split: expected None, "
            f"got {summary_data.get('project_split')!r}."
        )

    if summary_data.get("all_gates_pending") is not True:
        raise ValueError(
            f"Invalid all_gates_pending: expected True, "
            f"got {summary_data.get('all_gates_pending')!r}."
        )

    review_gates = summary_data.get("review_gates")
    if not isinstance(review_gates, dict):
        raise TypeError("Summary review_gates must be an object.")

    missing_gates = REQUIRED_GATE_NAMES - set(review_gates.keys())
    if missing_gates:
        raise ValueError(
            f"Summary review_gates missing required gate(s): {sorted(missing_gates)}."
        )

    for gate_name in REQUIRED_GATE_NAMES:
        if review_gates[gate_name] != "PENDING":
            raise ValueError(
                f"Review gate '{gate_name}' must be 'PENDING', "
                f"got {review_gates[gate_name]!r}."
            )

    counts = summary_data.get("counts")
    if not isinstance(counts, dict):
        raise TypeError("Summary counts must be an object.")

    queue_reps = counts.get("queue_representatives")
    if not isinstance(queue_reps, int) or isinstance(queue_reps, bool) or queue_reps <= 0:
        raise ValueError(
            f"Summary counts.queue_representatives must be a positive integer, "
            f"got {queue_reps!r}."
        )

    evidence_hashes = summary_data.get("evidence_hashes")
    if not isinstance(evidence_hashes, dict) or not evidence_hashes:
        raise ValueError("Summary evidence_hashes must be a non-empty object.")

    return queue_reps


def cleanup_staging(staging_dir: Path) -> None:
    """Safely remove staging directory and any written files using pathlib only."""
    if not staging_dir.exists():
        return
    for item in staging_dir.iterdir():
        if item.is_file():
            try:
                item.unlink(missing_ok=True)
            except OSError:
                pass
        elif item.is_dir():
            cleanup_staging(item)
    try:
        staging_dir.rmdir()
    except OSError:
        pass


def create_curation_checklist(
    summary_path: Path,
    output_path: Path,
    limit: int = 0,
    batch_size: int = 100,
) -> Dict[str, Any]:
    """Build reviewer checklist template files and write atomically to output path."""
    # Preflight validations
    if limit < 0:
        raise ValueError(f"--limit cannot be negative, got {limit}")
    if batch_size <= 0:
        raise ValueError(f"--batch-size must be a positive integer, got {batch_size}")

    resolved_summary = summary_path.resolve()
    if not resolved_summary.is_file():
        raise FileNotFoundError(f"Summary file not found: {resolved_summary}")

    resolved_output = output_path.resolve()
    if resolved_output.exists():
        raise FileExistsError(
            f"Output directory already exists (refusing overwrite): {resolved_output}"
        )

    staging_dir = resolved_output.parent / f"{resolved_output.name}.staging.{os.getpid()}"
    if staging_dir.exists():
        raise FileExistsError(
            f"Staging directory already exists (refusing overwrite): {staging_dir}"
        )

    # Compute source summary SHA-256 and parse JSON
    source_sha256 = compute_sha256(resolved_summary)
    with open(resolved_summary, "r", encoding="utf-8") as f:
        summary_raw = json.load(f)

    # Validate fail-closed against governance rules
    queue_reps = validate_summary(summary_raw)

    # Calculate row count: limit or queue_reps, positive min
    target_row_count = min(limit or queue_reps, queue_reps)

    # Calculate batches
    num_batches = math.ceil(target_row_count / batch_size) if target_row_count > 0 else 0
    batches_list: List[Dict[str, Any]] = []
    for b_idx in range(num_batches):
        start_q = b_idx * batch_size
        end_q = min((b_idx + 1) * batch_size, target_row_count)
        item_count = end_q - start_q
        start_id = f"review-{start_q + 1:06d}"
        end_id = f"review-{end_q:06d}"
        batches_list.append({
            "batch": b_idx + 1,
            "item_count": item_count,
            "start_queue_index": start_q,
            "end_queue_index": end_q - 1,
            "start_review_id": start_id,
            "end_review_id": end_id,
        })

    batches_data: Dict[str, Any] = {
        "total_batches": len(batches_list),
        "batch_size": batch_size,
        "total_rows": target_row_count,
        "batches": batches_list,
    }

    # Build checklist rows
    checklist_rows: List[Dict[str, Any]] = []
    for idx in range(target_row_count):
        batch_num = (idx // batch_size) + 1
        row = {
            "review_id": f"review-{idx + 1:06d}",
            "queue_index": idx,
            "batch": batch_num,
            "candidate_record_required": True,
            "reviewer_name": None,
            "construction_context": "PENDING",
            "annotation_accuracy": "PENDING",
            "hard_negative": "PENDING",
            "scene_group": "PENDING",
            "decision": "PENDING",
            "notes": None,
            "reviewed_at": None,
            "allowed_decisions": ["accept_for_training", "hold", "reject"],
        }
        checklist_rows.append(row)

    # Build checklist summary data
    summary_data: Dict[str, Any] = {
        "status": "CHECKLIST_PENDING",
        "source_summary_path": str(resolved_summary),
        "source_summary_sha256": source_sha256,
        "row_count": target_row_count,
        "batch_count": len(batches_list),
        "batch_size": batch_size,
        "accepted_count": 0,
        "decisions": {
            "PENDING": target_row_count,
            "accept_for_training": 0,
            "hold": 0,
            "reject": 0,
        },
        "counts": {
            "row_count": target_row_count,
            "batch_count": len(batches_list),
            "batch_size": batch_size,
            "queue_representatives_total": queue_reps,
            "limit": limit,
            "accepted_count": 0,
        },
        "caveats": [
            "CHECKLIST_PENDING: governance artifact only; images are technical candidates pending visual evaluation.",
            "This checklist template cannot certify labels; candidate records and contact sheets must be opened and inspected separately.",
            "All decisions are initially PENDING; accept_for_training is never populated by default.",
            "Conservative fail-closed policy: blank, uncertain, or unknown items must remain hold.",
            "Reviewers must strictly distinguish hard-hat from motorcycle helmets, caps, knit caps, and objects covering head (book/box/bag/cloth/tool).",
            "Every visible person and head, including small and distant heads, must be audited.",
            "Scene duplicates must be grouped and held from leaking across train/val splits.",
        ],
    }

    # Physical build into staging directory and atomic rename
    try:
        staging_dir.mkdir(parents=True, exist_ok=False)

        # 1. Write checklist.jsonl
        checklist_path = staging_dir / "checklist.jsonl"
        with open(checklist_path, "w", encoding="utf-8", newline="\n") as f:
            for row in checklist_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        # 2. Write batches.json
        batches_path = staging_dir / "batches.json"
        batches_path.write_text(
            json.dumps(batches_data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # 3. Write README.md
        readme_path = staging_dir / "README.md"
        readme_path.write_text(README_TEMPLATE, encoding="utf-8")

        # 4. Write summary.json
        summary_out_path = staging_dir / "summary.json"
        summary_out_path.write_text(
            json.dumps(summary_data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # Final check before atomic rename
        if resolved_output.exists():
            raise FileExistsError(
                f"Output directory appeared during build (refusing overwrite): {resolved_output}"
            )

        # Atomic staging rename
        staging_dir.rename(resolved_output)
        return summary_data
    except Exception:
        cleanup_staging(staging_dir)
        raise


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for curation checklist template generation."""
    parser = argparse.ArgumentParser(
        description="Generate reviewer checklist template from review queue summary."
    )
    parser.add_argument(
        "--summary",
        required=True,
        type=Path,
        help="Path to queue summary JSON from review queue.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output directory path (must not exist).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Row limit (0 means all candidates from summary, negative fails).",
    )
    parser.add_argument(
        "--batch-size",
        dest="batch_size",
        type=int,
        default=100,
        help="Batch size (positive integer only, default: 100).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Main CLI entrypoint."""
    args = parse_args(argv)

    try:
        summary_result = create_curation_checklist(
            summary_path=args.summary,
            output_path=args.output,
            limit=args.limit,
            batch_size=args.batch_size,
        )
        sys.stdout.write(
            f"Successfully generated curation checklist template at: {args.output}\n"
            f"Rows: {summary_result['row_count']}, Batches: {summary_result['batch_count']}, "
            f"Status: {summary_result['status']}\n"
        )
        return 0
    except Exception as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
