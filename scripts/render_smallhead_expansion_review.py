"""Render read-only source/overlay/crop evidence for small-head intake review."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def boxes(path, width, height):
    result = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5 or parts[0] not in ("0", "1"):
            raise ValueError(f"Invalid YOLO row {number}: {path}")
        cid = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:])
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in (xc, yc, bw, bh)) or min(bw, bh) <= 0:
            raise ValueError(f"Invalid geometry: {path}:{number}")
        result.append({"class_id": cid, "bbox": [xc, yc, bw, bh],
                       "pixel_box": [(xc-bw/2)*width, (yc-bh/2)*height,
                                     (xc+bw/2)*width, (yc+bh/2)*height],
                       "small": min(bw*width, bh*height) <= 24})
    return result


def render(record, index):
    image_path, label_path = Path(record["image"]), Path(record["label"])
    assert sha(image_path) == record["file_sha256"], record["id"]
    assert sha(label_path) == record["actual_label_sha256"], record["id"]
    assert record["source_split"] == "train"
    with Image.open(image_path) as source:
        im = source.convert("RGB")
    annotations = boxes(label_path, *im.size)
    overlay = im.copy()
    draw = ImageDraw.Draw(overlay)
    for n, box in enumerate(annotations, 1):
        color = "lime" if box["class_id"] == 0 else "red"
        draw.rectangle(box["pixel_box"], outline=color, width=2)
        draw.text((box["pixel_box"][0], max(0, box["pixel_box"][1]-10)), str(n), fill=color)
    rows = math.ceil(len(annotations)/8)
    panel = Image.new("RGB", (640, 354 + rows*88), "#f4f4f4")
    d = ImageDraw.Draw(panel)
    d.text((4, 3), f"SOURCE {index}: {record['id']} | original / overlay", fill="black")
    for x, picture in ((0, im), (320, overlay)):
        thumb = ImageOps.contain(picture, (318, 318))
        panel.paste(thumb, (x+(320-thumb.width)//2, 22+(320-thumb.height)//2))
    for n, box in enumerate(annotations):
        x1, y1, x2, y2 = box["pixel_box"]
        cx, cy = (x1+x2)/2, (y1+y2)/2
        side = max(x2-x1, y2-y1, 8)*1.7
        region = (max(0, int(cx-side/2)), max(0, int(cy-side/2)),
                  min(im.width, math.ceil(cx+side/2)), min(im.height, math.ceil(cy+side/2)))
        crop = ImageOps.contain(im.crop(region), (76, 64), Image.Resampling.NEAREST)
        x, y = (n%8)*80, 354+(n//8)*88
        panel.paste(crop, (x+(80-crop.width)//2, y))
        label = f"{n+1}:{'H' if box['class_id']==0 else 'P'}{' S' if box['small'] else ''}"
        d.text((x+2, y+66), label, fill="black")
    assert sha(label_path) == record["actual_label_sha256"]
    counts = Counter(str(b["class_id"]) for b in annotations)
    small = Counter(str(b["class_id"]) for b in annotations if b["small"])
    return panel, {"source_index": index, "id": record["id"], "image_sha256": sha(image_path),
                   "label_sha256": sha(label_path), "class_boxes_all": dict(counts),
                   "class_boxes_small_le24": dict(small), "source_split": "train",
                   "accepted": False, "status": "PENDING_OBJECT_REVIEW"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = json.loads(args.records.read_text(encoding="utf-8"))
    selection = json.loads(args.selection.read_text(encoding="utf-8"))["source_indices"]
    if len(set(selection)) != len(selection):
        raise ValueError("Duplicate source indices")
    args.output.mkdir(parents=True, exist_ok=False)
    evidence = []
    for start in range(0, len(selection), 4):
        panels = []
        page = f"review-{start//4+1:02d}.png"
        for index in selection[start:start+4]:
            panel, record = render(records[index-1], index)
            panels.append(panel)
            record["evidence_page"] = page
            evidence.append(record)
        heights = [max(p.height for p in panels[i:i+2]) for i in range(0, len(panels), 2)]
        sheet = Image.new("RGB", (1280, sum(heights)), "#cccccc")
        for n, panel in enumerate(panels):
            sheet.paste(panel, ((n%2)*640, sum(heights[:n//2])))
        sheet.save(args.output/page)
    (args.output/"manifest.json").write_text(json.dumps({"source_sha256": sha(args.records),
        "review_method": "coordinator_visual_review", "human_reviewed": False,
        "records": evidence}, indent=2), encoding="utf-8")
    print(f"Rendered {len(evidence)} records in {math.ceil(len(evidence)/4)} pages; all pending.")


if __name__ == "__main__":
    main()
