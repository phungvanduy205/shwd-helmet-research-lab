"""Train matching SHWD experiments; validation chooses best.pt, test is held out."""
import argparse
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from full_workflow import atomic_json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["yolov8", "yolo11"], required=True)
    parser.add_argument("--variant", choices=list("nsmlx"), default="n")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--name", required=True, help="Unique experiment folder name")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    data = ROOT / "datasets/shwd_yolo_v1/data.yaml"
    if not data.is_file():
        parser.error("Run scripts/prepare_dataset.py first")
    if args.epochs < 1 or args.batch < 1 or args.imgsz < 32:
        parser.error("epochs/batch must be positive; imgsz >= 32")
    output = ROOT / "runs" / args.name
    if Path(args.name).name != args.name:
        parser.error("name must be a single folder name")
    if output.exists() and not args.resume:
        parser.error("Run name exists. Choose a new name to preserve experiment history.")
    if args.resume and not (output / "weights/last.pt").is_file():
        parser.error("Resume requires weights/last.pt")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "backend/ultralytics-settings"))
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    import torch
    import ultralytics
    from ultralytics import YOLO
    model = YOLO(str(output / "weights/last.pt") if args.resume else f"{args.model}{args.variant}.pt")
    try:
        from scripts.epoch_telemetry import attach_epoch_telemetry
    except ImportError:
        from epoch_telemetry import attach_epoch_telemetry
    attach_epoch_telemetry(model)
    resume_events = []
    if args.resume:
        resume_path = output / "resume-events.json"
        if resume_path.is_file():
            resume_events = json.loads(resume_path.read_text(encoding="utf-8"))
        previous = json.loads((output / "status.json").read_text(encoding="utf-8")) if (output / "status.json").is_file() else {}
        resume_events.append({"resumedAt": datetime.now(timezone.utc).isoformat(),
                              "lastCompletedEpoch": int(model.ckpt["epoch"]) + 1,
                              "previousError": previous.get("error")})
        atomic_json(resume_path, resume_events)
    state = {"model": args.model, "name": args.name, "state": "starting", "epoch": 0,
             "epochs": args.epochs, "startedAt": datetime.now(timezone.utc).isoformat()}

    def progress(trainer=None, status="training", error=None):
        output.mkdir(parents=True, exist_ok=True)
        state.update(state=status, updatedAt=datetime.now(timezone.utc).isoformat())
        if trainer is not None:
            state.update(epoch=trainer.epoch + 1, epochs=trainer.epochs)
        if error:
            state["error"] = str(error)
        atomic_json(output / "status.json", state)

    model.add_callback("on_fit_epoch_end", progress)
    settings = dict(data=str(data), epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
                    device=args.device, workers=args.workers, seed=42, deterministic=True,
                    optimizer="AdamW", lr0=0.001, lrf=0.01, momentum=0.937, weight_decay=0.0005,
                    warmup_epochs=3.0, patience=25, project=str(ROOT / "runs"), name=args.name,
                    exist_ok=False, cache=False, save_period=-1, plots=True,
                    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=0.0, translate=0.1, scale=0.5,
                    shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.5, mosaic=1.0,
                    mixup=0.0, copy_paste=0.0, close_mosaic=10)
    try:
        if args.resume:
            state["epoch"] = resume_events[-1]["lastCompletedEpoch"]
            progress(status="resuming")
            model.train(resume=True, device=args.device, workers=args.workers)
        else:
            # Ultralytics creates the run directory itself; the callback records epoch progress.
            model.train(**settings)
    except BaseException as exc:
        progress(status="failed", error=exc)
        raise
    output = Path(model.trainer.save_dir)
    # Do not silently activate a short smoke-test model in the camera application.
    actual = vars(model.trainer.args)
    (output / "shwd-run.json").write_text(json.dumps({**vars(args), "seed": 42, "dataset": "SHWD", "split": "train", "weights": "weights/best.pt",
        "completed": True, "epochsCompleted": model.trainer.epoch + 1, "resumeEvents": resume_events,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "ultralytics": ultralytics.__version__, "cuda": torch.version.cuda,
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
        "trainingSettings": actual}, indent=2, default=str), encoding="utf-8")
    progress(model.trainer, "completed")
    print(f"Training complete. Review validation results in {output} before registering best.pt.")


if __name__ == "__main__":
    main()
