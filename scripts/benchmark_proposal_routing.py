"""Measure old forced-CPU versus resolved-device supplemental inference locally."""
from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from backend import app
from scripts.score_reviewed_regions import score_case


@contextlib.contextmanager
def old_cpu_routing(enabled):
    with contextlib.ExitStack() as stack:
        if enabled:
            original = app._call_propose_heads

            @functools.wraps(original)
            def proposals(model, image, confidence, device, **kwargs):
                return original(model, image, confidence, "cpu", **kwargs)

            stack.enter_context(patch.object(app, "_call_propose_heads", proposals))
            for name in ("add_mirrored_proposals", "refine_clipped_proposals", "rescue_small_heads"):
                original_fn = getattr(app, name)

                def build(fn):
                    @functools.wraps(fn)
                    def call(*args, **kwargs):
                        kwargs["device"] = "cpu"
                        return fn(*args, **kwargs)
                    return call

                stack.enter_context(patch.object(app, name, build(original_fn)))
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not torch.cuda.is_available() or app.inference_device() is not None:
        raise RuntimeError("Benchmark requires CUDA and automatic inference device")
    torch.set_num_threads(4)
    annotations = json.loads((ROOT / "docs/model-quality/construction-regression-20261029/reviewed-regions.json").read_text())
    case = annotations["cases"]["distant-workers"]
    raw = (ROOT / case["image"]).read_bytes()
    report = {"scope": "Known development image, local ablation; not HTTP/FPS/independent Test",
              "confidence": .20, "trainingUse": False,
              "inputSha256": hashlib.sha256(raw).hexdigest(),
              "sources": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in ("backend/app.py", "backend/head_cascade.py")}, "rows": []}
    for model in ("yolov8", "yolo11"):
        for forced_cpu in (True, False):
            with old_cpu_routing(forced_cpu):
                app.infer(raw, model, .20, "robust")
                durations, predictions = [], []
                for _ in range(2):
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    result = app.infer(raw, model, .20, "robust")
                    torch.cuda.synchronize()
                    durations.append((time.perf_counter()-started)*1000)
                    predictions.append(result)
            row = {"model": model, "routing": "old-forced-cpu" if forced_cpu else "resolved-device",
                   "warmWallMs": durations, "medianWallMs": statistics.median(durations),
                   "reviewedRegions": score_case(case, predictions[-1]["detections"]),
                   "responses": predictions}
            report["rows"].append(row)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            print(model, row["routing"], round(row["medianWallMs"], 1), predictions[-1]["counts"], flush=True)


if __name__ == "__main__":
    main()
