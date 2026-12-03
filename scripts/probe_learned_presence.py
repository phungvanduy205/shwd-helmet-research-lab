"""Evaluate a frozen learned presence candidate without activating serving changes."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "docs/model-quality/construction-regression-20261029"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confidence", type=float, default=.35)
    args = parser.parse_args()
    os.environ["SHWD_INFERENCE_DEVICE"] = "cpu"
    import torch
    import backend.app as app
    from backend.learned_head_presence import filter_learned_regions, load_profile
    from scripts.score_reviewed_regions import score_case
    from PIL import Image, ImageDraw
    torch.set_num_threads(4)
    head_params, _, _ = app.load_robust_resources("cpu")
    profile = load_profile(args.profile, head_params["encoder_sha256"])

    def filter_candidate(image, proposals, encoder, preprocess, root, device="cpu"):
        return filter_learned_regions(image, proposals, encoder, preprocess, profile, device)

    source = json.loads((DIRECTORY / "final-http-regression.json").read_text())
    inputs = {row["case"]: row["input"] for row in source["rows"]}
    reviewed = json.loads((DIRECTORY / "reviewed-regions.json").read_text())["cases"]
    report = {"scope": "Frozen Train/Val learned-gate candidate. Development regression only, not independent Test.",
              "confidence": args.confidence, "profileSha256": profile["sha256"], "rows": []}
    with patch("backend.head_presence.filter_head_regions", filter_candidate):
        for name, relative in inputs.items():
            path = ROOT / relative
            raw = path.read_bytes()
            for model in ("yolov8", "yolo11"):
                start = time.perf_counter()
                response = app.infer(raw, model, args.confidence, "robust")
                row = {"case": name, "model": model, "input": relative,
                       "inputSha256": hashlib.sha256(raw).hexdigest(), "status": 200,
                       "wallSeconds": time.perf_counter()-start, "response": response}
                if name in reviewed:
                    row["reviewedRegions"] = score_case(reviewed[name], response["detections"])
                report["rows"].append(row)
                args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
                print(name, model, response["counts"], row.get("reviewedRegions", {}), flush=True)
                image = Image.open(path).convert("RGB")
                drawing = ImageDraw.Draw(image)
                for index, detection in enumerate(response["detections"]):
                    color = "lime" if detection["classId"] == 0 else "red"
                    drawing.rectangle(detection["box"], outline=color, width=2)
                    drawing.text(detection["box"][:2], f'{index}:{detection["classId"]}', fill=color)
                image.save(args.output.parent / f'{args.output.stem}-{model}-{name}.png')


if __name__ == "__main__":
    main()
