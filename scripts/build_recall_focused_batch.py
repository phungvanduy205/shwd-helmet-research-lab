"""Build a deterministic, review-only shortlist from staged candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def dump_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def stable_key(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()


def validate_box(box: dict[str, Any]) -> bool:
    coords = box.get("bbox")
    return (
        box.get("class_id") in (0, 1)
        and isinstance(coords, list)
        and len(coords) == 4
        and all(isinstance(v, (int, float)) and math.isfinite(v) for v in coords)
        and 0 < coords[2] <= 1
        and 0 < coords[3] <= 1
        and 0 <= coords[0] <= 1
        and 0 <= coords[1] <= 1
        and coords[0] - coords[2] / 2 >= 0
        and coords[0] + coords[2] / 2 <= 1
        and coords[1] - coords[3] / 2 >= 0
        and coords[1] + coords[3] / 2 <= 1
    )


def validate_candidate(record: dict[str, Any]) -> tuple[bool, str]:
    required = ("id", "image_path", "label_path", "source_group", "file_sha256", "pixel_sha256")
    if any(not record.get(key) for key in required):
        return False, "missing_required_field"
    if not HEX64.fullmatch(str(record["file_sha256"])) or not HEX64.fullmatch(str(record["pixel_sha256"])):
        return False, "invalid_sha256"
    if record.get("is_background"):
        return False, "background_candidate"
    if not Path(record["image_path"]).is_file() or not Path(record["label_path"]).is_file():
        return False, "missing_image_or_label"
    boxes = record.get("mapped_boxes")
    if not isinstance(boxes, list) or not boxes or not all(isinstance(box, dict) and validate_box(box) for box in boxes):
        return False, "invalid_boxes"
    return True, "ok"


def bucket(record: dict[str, Any]) -> str:
    hat = int(record.get("hat_count", 0))
    person = int(record.get("person_count", 0))
    if hat and person:
        return "mixed"
    if hat:
        return "hat_only"
    return "person_only"


def small_head_score(record: dict[str, Any]) -> float:
    boxes = record.get("mapped_boxes", [])
    areas = [float(box["bbox"][2]) * float(box["bbox"][3]) for box in boxes]
    return 1.0 / max(sum(areas) / len(areas), 1e-6) if areas else 0.0


def select_records(records: list[dict[str, Any]], target: int, seed: int) -> list[dict[str, Any]]:
    train_count = round(target * 0.70) if target == 1000 else math.floor(target * 0.70)
    val_count = round(target * 0.15) if target == 1000 else math.floor(target * 0.15)
    splits = [("train", train_count), ("val", val_count), ("test", target - train_count - val_count)]
    buckets = {name: [] for name in ("hat_only", "person_only", "mixed")}
    for source in records:
        item = dict(source)
        item["_bucket"] = bucket(item)
        item["_rank"] = stable_key(seed, str(item["id"]))
        buckets[item["_bucket"]].append(item)
    for values in buckets.values():
        values.sort(key=lambda item: (-small_head_score(item), item["_rank"], str(item["id"])))
    chosen: list[dict[str, Any]] = []
    used_groups: set[str] = set()
    order = ("mixed", "hat_only", "person_only")
    while len(chosen) < target:
        progressed = False
        for name in order:
            while buckets[name] and str(buckets[name][0]["source_group"]) in used_groups:
                buckets[name].pop(0)
            if buckets[name]:
                item = buckets[name].pop(0)
                used_groups.add(str(item["source_group"]))
                chosen.append(item)
                progressed = True
                if len(chosen) >= target:
                    break
        if not progressed:
            raise ValueError(f"only {len(chosen)} source-group-independent records available; need {target}")
    result: list[dict[str, Any]] = []
    cursor = 0
    for split, count in splits:
        for source in chosen[cursor : cursor + count]:
            item = {key: value for key, value in source.items() if not key.startswith("_")}
            item.update({"status": "REVIEW_REQUIRED", "accepted": False, "imported": False, "project_split": split})
            item["review_requirements"] = ["visual_review", "semantic_review", "scene_review", "near_duplicate_review"]
            result.append(item)
        cursor += count
    return result


def build(args: argparse.Namespace) -> int:
    candidate_path = Path(args.candidates).resolve()
    manifest_path = Path(args.manifest).resolve()
    output = Path(args.output).resolve()
    if not candidate_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("candidate catalog and frozen manifest must exist")
    if output.exists() and not args.check_only:
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    candidates = load_json(candidate_path)
    manifest = load_json(manifest_path)
    if not isinstance(candidates, list) or not isinstance(manifest, list):
        raise ValueError("catalog and manifest must be JSON arrays")
    existing_file_hashes = {str(item.get("sha256")) for item in manifest if item.get("sha256")}
    existing_pixel_hashes = {str(item.get("rgb_hash")) for item in manifest if item.get("rgb_hash")}
    valid: list[dict[str, Any]] = []
    rejected: dict[str, int] = {}
    seen_hashes: set[str] = set()
    seen_groups: set[str] = set()
    for record in candidates:
        ok, reason = validate_candidate(record)
        if ok and (str(record["file_sha256"]) in existing_file_hashes or str(record["pixel_sha256"]) in existing_pixel_hashes):
            ok, reason = False, "duplicate_existing_dataset"
        if ok and (str(record["file_sha256"]) in seen_hashes or str(record["pixel_sha256"]) in seen_hashes):
            ok, reason = False, "duplicate_candidate"
        if ok and str(record["source_group"]) in seen_groups:
            ok, reason = False, "duplicate_source_group"
        if ok:
            seen_hashes.update((str(record["file_sha256"]), str(record["pixel_sha256"])))
            seen_groups.add(str(record["source_group"]))
            valid.append(record)
        else:
            rejected[reason] = rejected.get(reason, 0) + 1
    selected = select_records(valid, args.target, args.seed)
    report = {
        "status": "REVIEW_REQUIRED",
        "accepted": False,
        "imported": False,
        "target": args.target,
        "seed": args.seed,
        "candidate_catalog": str(candidate_path),
        "frozen_manifest": str(manifest_path),
        "valid_candidates": len(valid),
        "selected": len(selected),
        "rejected": rejected,
        "split_counts": {split: sum(item["project_split"] == split for item in selected) for split in ("train", "val", "test")},
        "bucket_counts": {name: sum(bucket(item) == name for item in selected) for name in ("hat_only", "person_only", "mixed")},
        "source_groups": len({item["source_group"] for item in selected}),
        "rules": ["no background candidates", "valid image/label and YOLO geometry", "no exact duplicate against frozen manifest", "one record per source_group", "manual visual and semantic review required before training"],
    }
    if args.check_only:
        if not output.is_dir():
            raise FileNotFoundError(f"shortlist directory not found: {output}")
        shortlist = load_json(output / "shortlist.json")
        saved_report = load_json(output / "selection-report.json")
        if len(shortlist) != saved_report.get("selected") or saved_report.get("accepted") is not False:
            raise ValueError("existing shortlist/report failed check-only validation")
        print(json.dumps(saved_report, ensure_ascii=True, indent=2))
        return 0
    output.mkdir(parents=True)
    dump_json(output / "shortlist.json", selected)
    dump_json(output / "selection-report.json", report)
    (output / "README.md").write_text(
        "# Recall-focused shortlist\n\n"
        "Đây là hàng chờ review, không phải dataset huấn luyện. Mọi ảnh phải được duyệt hình, duyệt ngữ nghĩa, kiểm tra cảnh và kiểm tra trùng trước khi nhập.\n\n"
        f"Đã chọn {len(selected)} ứng viên theo seed {args.seed}, chia 70/15/15. Không sửa dataset production và không dùng để kết luận độ chính xác.\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    try:
        return build(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
