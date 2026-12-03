"""Offline development comparison; no active weights or dataset are modified."""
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
    from backend.supervised_head import validate_head_params

    torch.set_num_threads(4)
    directory = ROOT / "docs/model-quality/construction-regression-20261029"
    native = validate_head_params(json.loads((ROOT / "runs/native_small_head_20261029_retry1/head.json").read_text()))
    calibration = json.loads((ROOT / "runs/native_small_head_20261029_retry1/small-verifier-calibration.json").read_text())
    original_classifier = classify_proposals
    original_loader = app.load_verifier

    def classify(image, proposals, **kwargs):
        small, large = [], []
        for proposal in proposals:
            box = proposal.get("box", [])
            if len(box) == 4 and 8 <= min(box[2]-box[0], box[3]-box[1]) <= 40:
                small.append(proposal)
            else:
                large.append(proposal)
        regular = original_classifier(image, large, **kwargs)
        options = dict(kwargs)
        options["params"] = {**native, "min_side": 1, "small_head_context_rule": "maximum", "require_head_presence": True}
        options["context_expansions"] = [0, .12, .25, .4, .6]
        tiny = original_classifier(image, small, **options)
        for detection in tiny:
            detection["classification"]["candidateHead"] = "native-small-head"
        return regular + tiny

    def associate(**kwargs):
        # Match the trained candidate's calibrated validation threshold.
        kwargs["semantic_threshold"] = native["threshold"]
        return associate_with_baseline(**kwargs)

    class CandidateVerifier:
        def __init__(self, verifier):
            self.verifier = verifier

        def __getattr__(self, name):
            return getattr(self.verifier, name)

        def verify(self, image, detections):
            baseline = self.verifier.verify(image, detections)
            small, indices = [], []
            for i, detection in enumerate(detections):
                box = detection["box"]
                if detection["classId"] == 0 and 8 <= min(box[2]-box[0], box[3]-box[1]) <= 40:
                    small.append(detection)
                    indices.append(i)
            if small:
                verifier = copy.copy(self.verifier)
                verifier.min_side = 8
                verifier.min_positive_cosine = calibration["positiveFloor"]
                verifier.threshold = calibration["marginThreshold"]
                verifier.category_thresholds = calibration["categoryThresholds"]
                verified = verifier.verify(image, small)
                for index, result in zip(indices, verified):
                    result.setdefault("verification", {})["candidateProtocol"] = calibration["protocol"]
                    baseline[index] = result
            return baseline

    def loader(*args, **kwargs):
        return CandidateVerifier(original_loader(*args, **kwargs))

    source = json.loads((directory / "final-http-regression.json").read_text())
    report = {"scope": "development candidate only, not activated; not independent Test", "rows": []}
    with patch.object(app, "classify_proposals", classify), patch.object(app, "associate_with_baseline", associate), patch.object(app, "load_verifier", loader):
        for row in source["rows"]:
            path = ROOT / row["input"]
            response = app.infer(path.read_bytes(), row["model"], .35, "robust")
            report["rows"].append({"case": row["case"], "model": row["model"], "response": response})
            (directory / "native-head-candidate.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            image = Image.open(path).convert("RGB")
            drawing = ImageDraw.Draw(image)
            for i, detection in enumerate(response["detections"]):
                color = "lime" if detection["classId"] == 0 else "red"
                drawing.rectangle(detection["box"], outline=color, width=2)
                drawing.text(detection["box"][:2], f'{i}: {detection["classId"]} {detection["confidence"]:.2f}', fill=color)
            image.save(directory / f'native-candidate-{row["model"]}-{row["case"]}.png')
            print(row["model"], row["case"], response["counts"], flush=True)


if __name__ == "__main__":
    main()
