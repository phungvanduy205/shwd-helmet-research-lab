"""Rank current held-out test images by crowded tiny-head difficulty."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=48)
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    rows = []
    for image_path in sorted((dataset / "images" / "test").glob("*")):
        label_path = dataset / "labels" / "test" / f"{image_path.stem}.txt"
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"} or not label_path.is_file():
            continue
        with Image.open(image_path) as image:
            width, height = image.size
        boxes = []
        class_counts = {0: 0, 1: 0}
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            class_id = int(parts[0])
            if class_id not in class_counts:
                continue
            class_counts[class_id] += 1
            _, _, _, bw, bh = map(float, parts)
            side = min(bw * width, bh * height)
            boxes.append(side)
        if len(boxes) < 6:
            continue
        small = sum(side <= 48 for side in boxes)
        rows.append({
            "id": image_path.stem,
            "image": str(image_path.relative_to(dataset)).replace("\\", "/"),
            "label": str(label_path.relative_to(dataset)).replace("\\", "/"),
            "width": width,
            "height": height,
            "count": len(boxes),
            "hat_count": class_counts[0],
            "person_count": class_counts[1],
            "small_le48": small,
            "min_side": round(min(boxes), 2),
            "median_side": round(sorted(boxes)[len(boxes) // 2], 2),
            "score": round(len(boxes) * 2 + small * 2 + max(0, 24 - min(boxes)), 2),
        })
    rows.sort(key=lambda row: (-row["score"], -row["count"], row["id"]))
    mixed = [row for row in rows if row["hat_count"] and row["person_count"]]
    hat_only = [row for row in rows if row["hat_count"] and not row["person_count"]]
    person_only = [row for row in rows if row["person_count"] and not row["hat_count"]]
    selected = mixed[: max(1, args.limit // 2)]
    selected += hat_only[: max(1, args.limit // 4)]
    selected += person_only[: max(1, args.limit - len(selected))]
    selected = selected[: args.limit]
    result = {
        "dataset": str(dataset),
        "split": "test",
        "trainingUse": False,
        "selection": {"mixed": len(mixed), "hatOnly": len(hat_only), "personOnly": len(person_only)},
        "ranking": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
