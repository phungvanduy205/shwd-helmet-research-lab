"""Compare fixed development crops; not a detector or independent Test score."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import torch
    from PIL import Image
    from backend.app import load_robust_resources
    from backend.supervised_head import predict_prob, sanitize_box, validate_head_params

    torch.set_num_threads(4)
    current, encoder, preprocess = load_robust_resources("cpu")
    native = validate_head_params(json.loads((ROOT / "runs/native_small_head_20261029_retry1/head.json").read_text()))
    directory = ROOT / "docs/model-quality/construction-regression-20261029"
    report = json.loads((directory / "final-http-regression.json").read_text())
    contexts = [0, .12, .25, .4, .6]
    rows = []
    for case in report["rows"]:
        if case["case"] not in ("two-white-hardhats", "distant-workers", "motorcycle"):
            continue
        image = Image.open(ROOT / case["input"]).convert("RGB")
        detections = case["response"]["detections"]
        crops = [image.crop(sanitize_box(d["box"], image.width, image.height, min_side=1, crop_expansion=c)) for d in detections for c in contexts]
        if not crops:
            continue
        with torch.inference_mode():
            features = encoder.encode_image(torch.stack([preprocess(c) for c in crops])).float()
            features /= features.norm(dim=-1, keepdim=True)
            before = predict_prob(features, current["coefficients"], current["bias"])
            after = predict_prob(features, native["coefficients"], native["bias"])
        for i, detection in enumerate(detections):
            row = {"case": case["case"], "model": case["model"], "box": detection["box"], "confidence": detection["confidence"], "rawClassId": detection.get("rawClassId"), "contexts": contexts, "current": before[i*len(contexts):(i+1)*len(contexts)], "native": after[i*len(contexts):(i+1)*len(contexts)]}
            rows.append(row)
            print(row["model"], row["case"], [round(v) for v in row["box"]], "current", [round(v, 2) for v in row["current"]], "native", [round(v, 2) for v in row["native"]], flush=True)
    (directory / "crop-head-comparison.json").write_text(json.dumps({"scope": "fixed development crops only", "nativeThreshold": native["threshold"], "rows": rows}, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
