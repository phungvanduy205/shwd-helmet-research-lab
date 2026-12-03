"""Local ablation of native-small semantic threshold; never promotes artifacts."""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SHWD_INFERENCE_DEVICE", "cpu")

import backend.app as app
from scripts.score_reviewed_regions import score_case


def run(model: str, threshold: float) -> dict:
    fixture = ROOT / "docs/model-quality/construction-regression-20261029"
    annotations = json.loads((fixture / "reviewed-regions.json").read_text(encoding="utf-8"))
    case = annotations["cases"]["distant-workers"]
    raw = (ROOT / case["image"]).read_bytes()
    original = app.load_small_head_profile

    def patched(root, encoder_sha):
        profile = original(root, encoder_sha)
        if profile:
            profile = copy.deepcopy(profile)
            profile["head"]["threshold"] = threshold
            profile["calibration"]["classifierThreshold"] = threshold
        return profile

    with patch.object(app, "load_small_head_profile", patched):
        result = app.infer(raw, model, .20, pipeline="robust")
    return {"model": model, "threshold": threshold, "counts": result["counts"],
            "latencyMs": result["latencyMs"], "review": score_case(case, result["detections"]),
            "detections": result["detections"]}


def main() -> None:
    rows = [run(model, threshold) for model in ("yolov8", "yolo11") for threshold in (0.585, 0.345)]
    output = ROOT / "docs/reports/ablation-native-small-threshold-20261104.json"
    output.write_text(json.dumps({"scope": "Development regression only; no Test/VAL promotion",
                                  "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    for row in rows:
        review = row["review"]
        print(row["model"], row["threshold"], row["counts"], row["latencyMs"],
              review["locatedReviewedObjects"], review["correctlyClassifiedReviewedObjects"],
              review["negativeRegionHits"], flush=True)


if __name__ == "__main__":
    main()
