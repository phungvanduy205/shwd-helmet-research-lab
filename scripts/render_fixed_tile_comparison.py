"""Render actual baseline/candidate HTTP boxes beside partial reviewed regions."""
import json
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]


def main():
    folder = ROOT / "docs/reports/smallhead-fixed-tiles-paired-http45-20261109"
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    cases = json.loads((ROOT / "docs/model-quality/construction-regression-20261029/reviewed-regions.json").read_text(encoding="utf-8"))["cases"]
    case = cases["distant-workers"]
    with Image.open(ROOT / case["image"]) as source:
        image = source.convert("RGB")
    panels = []
    for name, records in [("Reviewed regions (partial; 14 heads)", case["objects"]),
                          *[(name, next(row for row in report["models"][name]["rows"] if row["case"] == "distant-workers")["response"]["detections"])
                            for name in ("baseline", "fixed_tiles")]]:
        panel = Image.new("RGB", (image.width, image.height + 45), "white")
        panel.paste(image, (0, 45))
        draw = ImageDraw.Draw(panel)
        draw.text((8, 8), name, fill="black")
        draw.text((8, 24), "hat=red; no hardhat=blue; no global P/R from partial regions", fill="black")
        for record in records:
            box = [round(v) for v in record["box"]]
            box[1] += 45
            box[3] += 45
            color = "red" if record["classId"] == 0 else "blue"
            draw.rectangle(box, outline=color, width=2)
            if "confidence" in record:
                draw.text((box[0], max(45, box[1] - 12)), f'{record["confidence"]:.2f}', fill=color)
        panels.append(panel)
    canvas = Image.new("RGB", (image.width * 3, image.height + 45), "white")
    for index, panel in enumerate(panels):
        canvas.paste(panel, (image.width * index, 0))
    target = folder / "distant-workers-comparison.png"
    if target.exists():
        raise FileExistsError(target)
    canvas.save(target)
    print(target)


if __name__ == "__main__":
    main()
