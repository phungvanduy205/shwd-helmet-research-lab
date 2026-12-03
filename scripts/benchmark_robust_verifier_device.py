"""Compare verifier placement with identical inputs and serving checkpoints."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from backend import app


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("This comparison requires an available CUDA device")
    output = ROOT / "docs/reports/robust-verifier-device-20261104.json"
    if output.exists():
        raise FileExistsError(output)
    fixture = ROOT / "docs/model-quality/construction-regression-20261029/distant-workers.png"
    raw = fixture.read_bytes()
    ensure_device = app._ensure_verifier_device
    report = {"scope": "local device ablation, not HTTP/camera or independent TEST",
              "trainingUse": False, "confidence": 0.20,
              "inputSha256": hashlib.sha256(raw).hexdigest(),
              "appSha256": hashlib.sha256((ROOT / "backend/app.py").read_bytes()).hexdigest(),
              "rows": []}
    for model in ("yolov8", "yolo11"):
        for placement in ("cpu", "cuda:0"):
            def place(verifier, _requested):
                result = ensure_device(verifier, placement)
                actual = str(getattr(result, "_device", ""))
                if actual != placement:
                    raise RuntimeError(f"Verifier device mismatch: {actual} != {placement}")
                return result

            with patch.object(app, "_ensure_verifier_device", side_effect=place):
                app.infer(raw, model, .20, pipeline="robust")
                torch.cuda.synchronize()
                started = time.perf_counter()
                result = app.infer(raw, model, .20, pipeline="robust")
                torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - started) * 1000
            row = {"model": model, "verifierDevice": placement,
                   "warmWallMs": elapsed_ms, "response": result}
            report["rows"].append(row)
            output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            print(json.dumps({"model": model, "device": placement,
                              "ms": round(elapsed_ms, 2), "counts": result.get("counts")}), flush=True)
    print(str(output), flush=True)


if __name__ == "__main__":
    main()
