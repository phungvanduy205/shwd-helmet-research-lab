"""Register trusted, locally trained SHWD weights for the camera service."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from full_workflow import replace_with_retry

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    if not (run / "shwd-run.json").is_file() or not (run / "weights/best.pt").is_file():
        parser.error("Run must contain shwd-run.json and weights/best.pt from completed training")
    metadata = json.loads((run / "shwd-run.json").read_text(encoding="utf-8"))
    key = metadata["model"]
    if key not in ("yolov8", "yolo11") or metadata.get("dataset") != "SHWD" or not metadata.get("completed"):
        parser.error("Not an SHWD training run")
    source = run / "weights/best.pt"
    from ultralytics import YOLO
    model = YOLO(str(source))
    if model.names != {0: "hat", 1: "person"} or model.task != "detect":
        parser.error("Weights must be SHWD detect with 0=hat and 1=person")
    target = Path(os.getenv(f"SHWD_{key.upper()}_WEIGHTS", str(ROOT / "backend/models" / key / "best.pt")))
    destination = target.parent
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as staging:
        staged_weights = Path(staging) / "best.pt"
        staged_manifest = Path(staging) / "best.json"
        shutil.copy2(source, staged_weights)
        with staged_weights.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        staged_manifest.write_text(json.dumps({"dataset": "SHWD", "model": key, "classes": ["hat", "person"], "sha256": digest, "run": str(run), "epochsRequested": metadata["epochs"]}, indent=2), encoding="utf-8")
        # Each file is atomic; the short pair-swap interval fails closed on SHA mismatch.
        replace_with_retry(staged_weights, target)
        replace_with_retry(staged_manifest, target.with_suffix(".json"))
    print(f"Registered {key}: {target}")


if __name__ == "__main__":
    main()
