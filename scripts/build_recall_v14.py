"""Build an immutable recall-focused dataset from v13 plus reviewed train-only images.

The frozen v13 validation and test records are copied byte-for-byte.  Reviewed
construction additions are appended to train only.  No source image is counted
as new unless it has its own provenance and hash in the supplement manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rgb_hash(path: Path) -> str:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        header = f"{rgb.width}x{rgb.height}:".encode("ascii")
        return hashlib.sha256(header + rgb.tobytes()).hexdigest()


def class_counts(label_path: Path) -> dict[str, int]:
    counts = Counter()
    for line in label_path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5 or fields[0] not in {"0", "1"}:
            raise ValueError(f"Invalid YOLO label: {label_path}: {line!r}")
        counts[fields[0]] += 1
    return {"0": counts["0"], "1": counts["1"]}


def copy_record(src_root: Path, dst_root: Path, row: dict[str, Any]) -> dict[str, Any]:
    split = row["split"]
    image_rel = row["image"].replace("\\", "/")
    label_rel = row["label"].replace("\\", "/")
    src_image = src_root / image_rel
    src_label = src_root / label_rel
    dst_image = dst_root / image_rel
    dst_label = dst_root / label_rel
    dst_image.parent.mkdir(parents=True, exist_ok=True)
    dst_label.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_image, dst_image)
    shutil.copyfile(src_label, dst_label)
    if sha256(dst_image) != row.get("sha256"):
        raise ValueError(f"Base image hash changed: {row['id']}")
    if sha256(dst_label) != row.get("label_sha256"):
        raise ValueError(f"Base label hash changed: {row['id']}")
    return dict(row)


def build(base: Path, supplement: Path, output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset: {output}")
    base_manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    supplement_rows = json.loads((supplement / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(base_manifest, list) or len(base_manifest) != 10000:
        raise ValueError("v13 manifest must contain exactly 10,000 rows")
    if not isinstance(supplement_rows, list) or len(supplement_rows) != 70:
        raise ValueError("construction supplement must contain exactly 70 rows")
    if any(row.get("split") != "train" for row in supplement_rows):
        raise ValueError("supplement rows must remain train-only")

    output.mkdir(parents=True)
    rows = [copy_record(base, output, row) for row in base_manifest]
    existing_sha = {str(row.get("sha256")) for row in rows}
    existing_rgb = {str(row.get("rgb_hash")) for row in rows}
    existing_ids = {str(row.get("id")) for row in rows}
    added: list[dict[str, Any]] = []
    duplicate_sources: list[dict[str, Any]] = []
    for source in supplement_rows:
        source_image = Path(source["path"])
        source_label = supplement / "labels" / "train" / f"{source['id']}.txt"
        if not source_image.is_file() or not source_label.is_file():
            raise FileNotFoundError(f"Missing supplement pair for {source['id']}")
        image_sha = sha256(source_image)
        pixels_sha = rgb_hash(source_image)
        if image_sha in existing_sha or pixels_sha in existing_rgb:
            duplicate_sources.append({
                "id": source["id"],
                "sha256": image_sha,
                "matches_base_id": next((row["id"] for row in rows if row.get("sha256") == image_sha or row.get("rgb_hash") == pixels_sha), None),
                "reason": "already_present_in_v13",
            })
            continue
        new_id = f"supp_v1_{source['id']}"
        if new_id in existing_ids:
            raise ValueError(f"Duplicate supplement id: {new_id}")
        with Image.open(source_image) as image:
            width, height = image.size
        image_rel = f"images/train/{new_id}{source_image.suffix.lower()}"
        label_rel = f"labels/train/{new_id}.txt"
        dst_image = output / image_rel
        dst_label = output / label_rel
        dst_image.parent.mkdir(parents=True, exist_ok=True)
        dst_label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_image, dst_image)
        shutil.copyfile(source_label, dst_label)
        counts = class_counts(dst_label)
        row = {
            "id": new_id,
            "split": "train",
            "origin": "helmet_construction_supplement_v1",
            "is_new": True,
            "synthetic": False,
            "group": f"supp_v1:{source['group']}",
            "source_group": f"supp_v1:{source['group']}",
            "provenance": {
                "source": source.get("source", "SH17"),
                "source_url": source.get("url"),
                "source_page": source.get("source_page"),
                "license": source.get("license"),
                "review": source.get("review"),
            },
            "image": image_rel,
            "label": label_rel,
            "source_image": source_image.resolve().as_posix(),
            "source_label": source_label.resolve().as_posix(),
            "sha256": image_sha,
            "label_sha256": sha256(source_label),
            "rgb_hash": pixels_sha,
            "width": width,
            "height": height,
            "class_counts": counts,
        }
        added.append(row)
        existing_sha.add(image_sha)
        existing_rgb.add(pixels_sha)
        existing_ids.add(new_id)

    combined = rows + added
    manifest_bytes = (json.dumps(combined, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    (output / "manifest.json").write_bytes(manifest_bytes)
    (output / "data.yaml").write_text(
        f"path: {output.resolve().as_posix()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        "nc: 2\nnames:\n  0: hat\n  1: person\n",
        encoding="utf-8",
    )
    split_counts = Counter(row["split"] for row in combined)
    box_counts = Counter()
    for row in combined:
        for cls, count in row["class_counts"].items():
            box_counts[str(cls)] += int(count)
    summary = {
        "status": "prepared_for_training",
        "base_dataset": str(base.resolve()),
        "supplement_dataset": str(supplement.resolve()),
        "base_images": len(rows),
        "added_images": len(added),
        "duplicate_supplement_images": len(duplicate_sources),
        "duplicate_supplement_records": duplicate_sources,
        "total_images": len(combined),
        "split_counts": dict(split_counts),
        "ratios": {key: split_counts[key] / len(combined) for key in ("train", "val", "test")},
        "class_boxes": dict(box_counts),
        "frozen_validation_test": True,
        "crops": "not included; generated separately from train only",
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# SHWD recall v14\n\n"
        "v13 is preserved byte-for-byte. The 70 reviewed construction images are train-only additions. "
        "Validation and test remain the frozen v13 sets; no accuracy claim is made by this builder.\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--supplement", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Keep CLI output ASCII-safe on Windows consoles with a legacy code page.
    print(json.dumps(build(args.base, args.supplement, args.output), ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
