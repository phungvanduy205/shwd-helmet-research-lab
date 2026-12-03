"""Read saved predictions and compare fixed crop contexts without tuning on Test."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import torch
    from PIL import Image
    from backend.app import load_robust_resources
    from backend.supervised_head import sanitize_box, predict_prob
    from backend.helmet_verifier import load_verifier
    torch.set_num_threads(4)
    _, encoder, preprocess = load_robust_resources("cpu")
    params = json.loads((ROOT / "runs/size_aware_head_20261029/head.json").read_text())
    directory = ROOT / "docs/model-quality/construction-regression-20261029"
    source = json.loads((directory / "size-aware-candidate.json").read_text())
    contexts = [0, .12, .25, .4, .6, .85]
    verifier = load_verifier(ROOT, config_path=ROOT / "backend/verifier/riding-candidate.json")
    rows = []
    for record in source["results"]:
        image = Image.open(directory / (record["image"] + ".png")).convert("RGB")
        for det in record["response"]["detections"]:
            crops = [image.crop(sanitize_box(det["box"], image.width, image.height, min_side=1, crop_expansion=exp)) for exp in contexts]
            with torch.inference_mode():
                features = encoder.encode_image(torch.stack([preprocess(c) for c in crops])).float()
                features = features / features.norm(dim=-1, keepdim=True)
                probabilities = predict_prob(features, params["coefficients"], params["bias"])
                positive = (features @ verifier._prototype.T).squeeze(-1)
                negative = features @ verifier._neg_prototypes.T
                margins = positive[:, None] - negative
            row = {"model": record["model"], "image": record["image"], "box": det["box"], "contexts": contexts, "probabilities": probabilities,
                   "positiveCosines": positive.tolist(), "negativeCategories": verifier.negative_categories, "categoryMargins": margins.tolist()}
            rows.append(row)
            print(record["model"], record["image"], [round(v) for v in det["box"]], [round(p, 3) for p in probabilities], flush=True)
    (directory / "small-head-context-scores.json").write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
