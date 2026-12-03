"""Create train-only context crops for small heads without touching val/test."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any

from PIL import Image


def parse_label(path: Path) -> list[tuple[int, float, float, float, float]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5:
            raise ValueError(f"Invalid label {path}: {line!r}")
        rows.append((int(fields[0]), *(float(value) for value in fields[1:])))
    return rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clip(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


def build(dataset: Path, output: Path, min_projected: float = 38.0, max_crops: int = 4000) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite crops: {output}")
    output.mkdir(parents=True)
    (output / "images" / "train").mkdir(parents=True)
    (output / "labels" / "train").mkdir(parents=True)
    records: list[dict[str, Any]] = []
    candidates = []
    for image_path in sorted((dataset / "images" / "train").glob("*")):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        label_path = dataset / "labels" / "train" / f"{image_path.stem}.txt"
        if not label_path.is_file():
            continue
        with Image.open(image_path) as image:
            width, height = image.size
        labels = parse_label(label_path)
        for index, (cls, xc, yc, bw, bh) in enumerate(labels):
            projected = min(bw * 960.0, bh * 960.0)
            if projected < min_projected:
                candidates.append((image_path, label_path, index, labels, width, height, projected))
    candidates.sort(key=lambda item: (item[0].name, item[2]))
    candidates = candidates[:max_crops]
    for image_path, label_path, index, labels, width, height, projected in candidates:
        cls, xc, yc, bw, bh = labels[index]
        # Keep generous context but make the target substantially larger.
        side = max(bw, bh) * 3.5
        crop_w = clip(side, 0.20, 0.80)
        crop_h = clip(side * height / max(width, 1), 0.20, 0.80)
        left = clip(xc - crop_w / 2, 0.0, 1.0 - crop_w)
        top = clip(yc - crop_h / 2, 0.0, 1.0 - crop_h)
        right = left + crop_w
        bottom = top + crop_h
        with Image.open(image_path) as image:
            crop = image.crop((round(left * width), round(top * height), round(right * width), round(bottom * height)))
            crop_name = f"crop_{image_path.stem}_{index:03d}.jpg"
            crop_path = output / "images" / "train" / crop_name
            crop.convert("RGB").save(crop_path, quality=95)
        crop_rows = []
        for other_cls, other_x, other_y, other_w, other_h in labels:
            ox1, oy1 = other_x - other_w / 2, other_y - other_h / 2
            ox2, oy2 = other_x + other_w / 2, other_y + other_h / 2
            ix1, iy1 = max(ox1, left), max(oy1, top)
            ix2, iy2 = min(ox2, right), min(oy2, bottom)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            nx = ((ix1 + ix2) / 2 - left) / crop_w
            ny = ((iy1 + iy2) / 2 - top) / crop_h
            nw, nh = (ix2 - ix1) / crop_w, (iy2 - iy1) / crop_h
            crop_rows.append(f"{other_cls} {nx:.8f} {ny:.8f} {nw:.8f} {nh:.8f}")
        if not crop_rows:
            crop_path.unlink(missing_ok=True)
            continue
        label_out = output / "labels" / "train" / f"{crop_path.stem}.txt"
        label_out.write_text("\n".join(crop_rows) + "\n", encoding="utf-8")
        records.append({
            "id": crop_path.stem,
            "split": "train",
            "parent_image": str(image_path.resolve()),
            "parent_label": str(label_path.resolve()),
            "target_index": index,
            "target_class": cls,
            "parent_projected_min_side_at_960": projected,
            "image": f"images/train/{crop_path.name}",
            "label": f"labels/train/{label_out.name}",
            "sha256": sha256(crop_path),
            "label_sha256": sha256(label_out),
        })
    manifest = {
        "status": "train_only_derived",
        "source_dataset": str(dataset.resolve()),
        "crop_size": "adaptive context crop",
        "min_projected_target_side_at_960": min_projected,
        "records": records,
        "count": len(records),
        "val_test_invariant": True,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# Recall v14 train-only crops\n\n"
        "Derived only from v14 train images. Never use these crops as validation or test evidence.\n",
        encoding="utf-8",
    )
    return {"count": len(records), "candidates": len(candidates), "min_projected": min_projected}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-projected", type=float, default=38.0)
    parser.add_argument("--max-crops", type=int, default=4000)
    args = parser.parse_args()
    print(json.dumps(build(args.dataset, args.output, args.min_projected, args.max_crops), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
