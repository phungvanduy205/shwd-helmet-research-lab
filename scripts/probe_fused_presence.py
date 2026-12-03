"""Frozen evidence fusion diagnostic on development images, never Test metrics."""
import argparse
import copy
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confidence", type=float, default=.35)
    args = parser.parse_args()
    os.environ["SHWD_INFERENCE_DEVICE"] = "cpu"
    import torch
    import backend.app as app
    from backend.head_presence import filter_head_regions
    from backend.learned_head_presence import filter_learned_regions, load_profile
    from scripts.score_reviewed_regions import score_case
    torch.set_num_threads(4)
    head_params, _, _ = app.load_robust_resources("cpu")
    profile = load_profile(ROOT / "runs/head_presence_gate_20261029/head-presence-balanced.json", head_params["encoder_sha256"])

    def fused_filter(image, proposals, encoder, preprocess, root, device="cpu"):
        legacy_kept, legacy_rejected = filter_head_regions(image, proposals, encoder, preprocess, root, device)
        learned_kept, learned_rejected = filter_learned_regions(image, proposals, encoder, preprocess, profile, device)
        legacy = {tuple(p["box"]): p for p in legacy_kept}
        legacy_all = {tuple(p["box"]): p for p in legacy_kept + legacy_rejected}
        learned = {tuple(p["box"]): p for p in learned_kept + learned_rejected}
        positive = {tuple(p["box"]) for p in learned_kept}
        accepted, rejected = [], []
        for p in proposals:
            key = tuple(p["box"])
            prompt_positive = key in legacy
            confirmed_hat = prompt_positive and p.get("classId") == 0 and p.get("classification", {}).get("pHardhat", 0) >= p.get("classification", {}).get("threshold", 1)
            evidence = legacy_all[key]["headPresence"]
            sims = evidence["similarities"]
            small = min(p["box"][2] - p["box"][0], p["box"][3] - p["box"][1]) <= 40
            background_only = sims["head"] > max(sims["vest"], sims["limb"])
            small_rescue = small and background_only and evidence.get("rejection") != "nested_fragment"
            keep = (key in positive and (prompt_positive or small_rescue)) or confirmed_hat
            item = copy.deepcopy(p)
            item["headPresence"] = {"method": "fused-frozen-head-evidence", **learned[key]["headPresence"], "promptPositive": prompt_positive, "industrialClassifierPositive": confirmed_hat}
            (accepted if keep else rejected).append(item)
        return accepted, rejected

    fixtures = ROOT / "docs/model-quality/construction-regression-20261029"
    cases = json.loads((fixtures / "reviewed-regions.json").read_text(encoding="utf-8"))["cases"]
    report = {"scope": "Frozen Train/Val fusion diagnostic on known development images; not independent Test", "rows": []}
    with patch("backend.head_presence.filter_head_regions", fused_filter):
        for name, case in cases.items():
            for model in ("yolov8", "yolo11"):
                response = app.infer((ROOT / case["image"]).read_bytes(), model, args.confidence, "robust")
                row = {"case": name, "model": model, "confidence": args.confidence, "response": response, "reviewedRegions": score_case(case, response["detections"])}
                report["rows"].append(row)
                args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
                print(name, model, response["counts"], row["reviewedRegions"], flush=True)


if __name__ == "__main__":
    main()
