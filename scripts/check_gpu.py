"""Verify both YOLO architectures execute on GPU, without claiming SHWD training."""
import json
from pathlib import Path


def main():
    import numpy as np
    import torch
    from ultralytics import YOLO
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check NVIDIA driver and CUDA PyTorch wheel.")
    report = {"torch": torch.__version__, "cuda": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(0), "shwdTrained": False, "architectures": []}
    for config in ("yolov8n.yaml", "yolo11n.yaml"):
        model = YOLO(config)
        model.predict(np.zeros((64, 64, 3), dtype=np.uint8), imgsz=64, device=0, verbose=False)
        report["architectures"].append({"config": config, "gpuExecution": True, "weights": "random, smoke test only"})
    target = Path(__file__).resolve().parents[1] / "docs/gpu-check.json"
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
