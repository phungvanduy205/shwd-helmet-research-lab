"""Development-only serving candidate; never activates a classifier or edits data."""
import copy
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SHWD_INFERENCE_DEVICE", "cpu")


def main():
    import torch
    from PIL import Image, ImageDraw
    import backend.app as app
    from backend.head_cascade import classify_proposals, associate_with_baseline
    from backend.head_presence import filter_head_regions
    from backend.supervised_head import validate_head_params
    from backend.scale_aware_verification import verify_small_heads

    torch.set_num_threads(4)
    params = validate_head_params(json.loads((ROOT / "runs/native_small_head_20261029_retry1/head.json").read_text()))
    _, encoder, preprocess = app.load_robust_resources("cpu")
    directory = ROOT / "docs/model-quality/construction-regression-20261029"
    report = {"purpose": "development regression only; candidate not activated", "results": []}
    current_image = None
    rejected = []
    original_loader = app.load_verifier

    class CandidateVerifier:
        def __init__(self, verifier):
            self.verifier = verifier

        def __getattr__(self, name):
            return getattr(self.verifier, name)

        def verify(self, image, detections):
            return verify_small_heads(image, detections, self.verifier)

    def verifier_loader(*args, **kwargs):
        return CandidateVerifier(original_loader(*args, **kwargs))

    def classify(image, proposals, **kwargs):
        nonlocal current_image
        current_image = image
        kwargs.update(params={**params, "min_side": 1, "small_head_context_rule": "maximum", "small_head_negative_threshold": .15}, context_expansions=[0, .12, .25, .4, .6])
        return classify_proposals(image, proposals, **kwargs)

    def associate(**kwargs):
        kwargs.update(semantic_threshold=params["threshold"], min_candidate_side=6)
        detections = associate_with_baseline(**kwargs)
        kept, dropped = filter_head_regions(current_image, detections, encoder, preprocess, ROOT)
        rejected[:] = dropped
        return kept

    with patch.object(app, "classify_proposals", classify), patch.object(app, "associate_with_baseline", associate), patch.object(app, "load_verifier", verifier_loader):
        for model in ("yolov8", "yolo11"):
            for name in ("two-white-hardhats", "distant-workers"):
                path = directory / f"{name}.png"
                response = app.infer(path.read_bytes(), model, .35, "robust")
                record = {"model": model, "image": name, "response": response, "rejectedHeadRegions": copy.deepcopy(rejected)}
                report["results"].append(record)
                (directory / "size-aware-candidate.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
                image = Image.open(path).convert("RGB")
                drawing = ImageDraw.Draw(image)
                for index, det in enumerate(response["detections"]):
                    color = "lime" if det["classId"] == 0 else "red"
                    drawing.rectangle(det["box"], outline=color, width=2)
                    drawing.text(det["box"][:2], f'{index}: {det["classId"]} {det["confidence"]:.2f}', fill=color)
                image.save(directory / f"size-aware-{model}-{name}.png")
                print(model, name, response["counts"], "rejected", len(rejected), flush=True)


if __name__ == "__main__":
    main()
