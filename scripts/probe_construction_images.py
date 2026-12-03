"""Local development probe; supplied cases are never used as independent test metrics."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SHWD_INFERENCE_DEVICE", "cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("raw", "serving"), default="raw")
    parser.add_argument("--output", default="raw-before.json")
    args = parser.parse_args()
    import torch
    torch.set_num_threads(4)
    from backend.app import infer, weight_path
    from ultralytics import YOLO
    from PIL import Image, ImageDraw
    directory = ROOT / "docs/model-quality/construction-regression-20261029"
    output = directory / args.output
    report = {"purpose": "development regression, not independent test", "stage": args.stage, "results": []}
    images = [directory / "two-white-hardhats.png", directory / "distant-workers.png"]
    for model_name in ("yolov8", "yolo11"):
        weights = weight_path(model_name)
        digest = hashlib.sha256(weights.read_bytes()).hexdigest()
        model = YOLO(str(weights)) if args.stage == "raw" else None
        for image_path in images:
            image = Image.open(image_path).convert("RGB")
            item = {"model": model_name, "image": image_path.name,
                    "weights": str(weights.relative_to(ROOT)), "weightsSha256": digest}
            if args.stage == "raw":
                prediction = model.predict(image, imgsz=960, conf=.05, device="cpu", verbose=False)[0]
                item["detections"] = [dict(box=box, classId=int(cls), confidence=score)
                    for box, cls, score in zip(prediction.boxes.xyxy.tolist(), prediction.boxes.cls.tolist(), prediction.boxes.conf.tolist())]
            else:
                item["response"] = infer(image_path.read_bytes(), model_name, .35, "robust")
                item["detections"] = item["response"]["detections"]
            drawing = ImageDraw.Draw(image)
            for index, detection in enumerate(item["detections"]):
                color = "lime" if detection["classId"] == 0 else "red"
                drawing.rectangle(detection["box"], outline=color, width=2)
                drawing.text(detection["box"][:2], f'{index}: {detection["classId"]} {detection["confidence"]:.2f}', fill=color)
            image.save(directory / f'{args.stage}-{model_name}-{image_path.stem}.png')
            report["results"].append(item)
            output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(model_name, image_path.name, [(d["classId"], round(d["confidence"], 2)) for d in item["detections"]], flush=True)


if __name__ == "__main__":
    main()
