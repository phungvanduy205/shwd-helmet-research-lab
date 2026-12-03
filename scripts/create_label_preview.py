"""Create non-destructive images with YOLO boxes and class names drawn on top."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "Official" / "SHWD_10K"
CLASS_NAMES = {0: "MŨ BẢO HỘ", 1: "ĐẦU KHÔNG MŨ"}
COLORS = {0: (24, 150, 88), 1: (220, 72, 48)}


def load_font(size: int):
    for candidate in (
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
    ):
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def draw_labels(image: Image.Image, label_path: Path) -> Image.Image:
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    font = load_font(max(14, min(width, height) // 55))
    line_width = max(2, min(width, height) // 320)
    for raw in label_path.read_text(encoding="utf-8-sig").splitlines():
        parts = raw.split()
        if len(parts) != 5:
            continue
        cls, cx, cy, bw, bh = map(float, parts)
        cls_id = int(cls)
        x1 = max(0, int((cx - bw / 2) * width))
        y1 = max(0, int((cy - bh / 2) * height))
        x2 = min(width - 1, int((cx + bw / 2) * width))
        y2 = min(height - 1, int((cy + bh / 2) * height))
        color = COLORS.get(cls_id, (35, 115, 220))
        name = CLASS_NAMES.get(cls_id, f"CLASS_{cls_id}")
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
        box = draw.textbbox((0, 0), name, font=font)
        text_w, text_h = box[2] - box[0], box[3] - box[1]
        tag_y = max(0, y1 - text_h - 6)
        draw.rectangle((x1, tag_y, x1 + text_w + 8, tag_y + text_h + 5), fill=color)
        draw.text((x1 + 4, tag_y + 2), name, fill=(255, 255, 255), font=font)
    return image


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--limit", type=int, default=60, help="Images per split; 0 means all")
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    output = dataset / "Preview"
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    counts = {}
    for split in ("train", "val", "test"):
        rows = [row for row in manifest if row.get("split") == split]
        rows.sort(key=lambda row: row["id"])
        if args.limit > 0:
            rows = rows[: args.limit]
        split_out = output / split.title()
        split_out.mkdir(parents=True, exist_ok=True)
        for row in rows:
            image_path = dataset / row["image"]
            label_path = dataset / row["label"]
            rendered = draw_labels(Image.open(image_path), label_path)
            rendered.save(split_out / f"{row['id']}.jpg", quality=92, optimize=True)
        counts[split] = len(rows)
    (output / "README.md").write_text(
        "# Xem nhãn trực tiếp\n\n"
        "Ảnh trong thư mục này là bản xem trước, đã vẽ khung và tên lớp từ nhãn YOLO. "
        "Ảnh gốc và nhãn chính thức trong `Train`, `Val`, `Test` không bị thay đổi.\n\n"
        "Màu xanh = `MŨ BẢO HỘ` (có mũ), màu đỏ = `ĐẦU KHÔNG MŨ` (đầu không mũ).\n\n"
        f"Số ảnh xem trước: Train {counts['train']}, Val {counts['val']}, Test {counts['test']}.\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(output), "counts": counts}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
