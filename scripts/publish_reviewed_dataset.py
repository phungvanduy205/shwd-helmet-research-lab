"""Script to publish reviewed dataset metadata atomically to frontend public directory."""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Union

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.reviewed_dataset import validate_reviewed_catalog


def publish(dataset: Union[Path, str], public: Union[Path, str]) -> Dict[str, Any]:
    """Publish reviewed dataset metadata atomically to frontend public directory."""
    dataset_path = Path(dataset).resolve()
    public_path = Path(public).resolve()

    if not dataset_path.is_dir():
        raise ValueError(f"Dataset directory does not exist: {dataset_path}")

    if public_path == dataset_path or dataset_path in public_path.parents:
        raise ValueError(f"Frontend public path cannot be dataset or inside it: {public_path}")

    target_file = (public_path / "data" / "dataset.json").resolve()
    if target_file == dataset_path or dataset_path in target_file.parents:
        raise ValueError(f"Target path cannot be dataset or inside it: {target_file}")

    if not validate_reviewed_catalog(dataset_path):
        raise ValueError(f"Reviewed dataset at {dataset_path} failed validation.")

    metadata_path = dataset_path / "metadata.json"
    summary_path = dataset_path / "summary.json"

    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    total = summary["totalImages"]
    train_count = total * 14 // 20
    val_count = total * 3 // 20
    test_count = total * 3 // 20
    base_img = summary.get("baseImages", 0)
    added_img = summary.get("addedImages", 0)

    # Filter statistics records: preserve list of records, filter only splits train/val/test,
    # retain every other field in each record (never overwrite with dict of counts).
    raw_stats = meta.get("statistics")
    if isinstance(raw_stats, list):
        filtered_stats = [
            dict(r) for r in raw_stats
            if isinstance(r, dict) and r.get("split") in ("train", "val", "test")
        ]
    else:
        filtered_stats = []

    notes = [
        f"Tổng cộng {total} ảnh (train: {train_count}, val: {val_count}, test: {test_count}); giữ nguyên tỷ lệ 70/15/15.",
        f"Gồm {base_img} ảnh cũ và {added_img} ảnh bổ sung đã kiểm tra trực quan.",
    ]

    synthetic_count = summary.get("syntheticImages")
    if type(synthetic_count) is int and synthetic_count >= 0:
        notes.append(f"Giữ nguyên tập của các ảnh cũ; {synthetic_count} ảnh tổng hợp chỉ thuộc train.")

    notes.extend([
        "Điểm số mô hình thuộc đợt huấn luyện trước; chưa huấn luyện hoặc đánh giá lại bằng đợt ảnh bổ sung này.",
        "Nguồn ảnh bổ sung tuân thủ giấy phép CC BY 4.0 (Mendeley Data 9rcv8mm682/4)."
    ])

    payload = dict(meta)
    payload["statistics"] = filtered_stats
    payload["notes"] = notes

    # Ensure seed and splitMode remain present in published payload
    if "seed" not in payload:
        payload["seed"] = summary.get("seed", 42)
    if "splitMode" not in payload:
        payload["splitMode"] = summary.get("splitMode", "append_preserve_base_70_15_15")

    out_dir = public_path / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "dataset.json"

    tmp = tempfile.NamedTemporaryFile("w", dir=out_dir, delete=False, encoding="utf-8", suffix=".tmp")
    try:
        json.dump(payload, tmp, indent=2, ensure_ascii=False)
        tmp.write("\n")
        tmp.flush()
        tmp.close()
        os.replace(tmp.name, out_file)
    except Exception:
        if os.path.exists(tmp.name):
            os.remove(tmp.name)
        raise

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish reviewed dataset metadata")
    parser.add_argument("--dataset", required=True, type=Path, help="Path to reviewed dataset directory")
    parser.add_argument("--frontend-public", required=True, type=Path, help="Path to frontend public directory")
    args = parser.parse_args()

    data = publish(args.dataset, args.frontend_public)
    st = data.get("statistics")
    if isinstance(st, list):
        split_map = {r.get("split"): r.get("images", 0) for r in st if isinstance(r, dict)}
        train_cnt = split_map.get("train", 0)
        val_cnt = split_map.get("val", 0)
        test_cnt = split_map.get("test", 0)
        total_cnt = sum(r.get("images", 0) for r in st if isinstance(r, dict))
    elif isinstance(st, dict):
        train_cnt = st.get("train", 0)
        val_cnt = st.get("val", 0)
        test_cnt = st.get("test", 0)
        total_cnt = st.get("total", train_cnt + val_cnt + test_cnt)
    else:
        train_cnt = val_cnt = test_cnt = total_cnt = 0

    if total_cnt == 0:
        summary_path = args.dataset / "summary.json"
        if summary_path.is_file():
            try:
                total_cnt = int(json.loads(summary_path.read_text(encoding="utf-8")).get("totalImages", 0))
            except Exception:
                pass

    print(f"Published dataset.json: total={total_cnt}, train={train_cnt}, val={val_cnt}, test={test_cnt}")


if __name__ == "__main__":
    main()
