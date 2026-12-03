"""Compare the frozen Train/Val head-presence profile on known regressions."""
import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app import load_robust_resources
from backend.head_cascade import _classification_box
from backend.learned_head_presence import filter_learned_regions, load_profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    params, encoder, preprocess = load_robust_resources("cpu")
    profile = load_profile(ROOT / "runs/head_presence_gate_20261029/head-presence-balanced.json", params["encoder_sha256"])
    source = json.loads(args.source.read_text(encoding="utf-8"))
    cases = json.loads((ROOT / "docs/model-quality/construction-regression-20261029/reviewed-regions.json").read_text(encoding="utf-8"))["cases"]
    report = {"scope": "Development diagnostic only; frozen Train/Val profile; no threshold fitting on these images", "profileSha256": profile["sha256"], "threshold": profile["threshold"], "rows": []}
    for row in source["rows"]:
        image = Image.open(ROOT / cases[row["case"]]["image"]).convert("RGB")
        proposals = row["response"]["detections"]
        for focus in (False, True):
            inputs = []
            for proposal in proposals:
                item = dict(proposal)
                if focus:
                    item["box"] = _classification_box(item["box"], image.width, image.height, {"crop_large_upper_body": True})
                inputs.append(item)
            kept, rejected = filter_learned_regions(image, inputs, encoder, preprocess, profile)
            result = {"case": row["case"], "model": row["model"], "confidence": row["confidence"], "focused": focus,
                      "kept": [{"box": d["box"], "label": d["label"], "pHead": d["headPresence"]["pHead"]} for d in kept],
                      "rejected": [{"box": d["box"], "label": d["label"], "pHead": d["headPresence"]["pHead"]} for d in rejected]}
            report["rows"].append(result)
            print(row["case"], row["model"], row["confidence"], "focused", focus, "kept", len(kept), "rejected", [(d["label"], [round(v) for v in d["box"]], round(d["headPresence"]["pHead"], 3)) for d in rejected], flush=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
