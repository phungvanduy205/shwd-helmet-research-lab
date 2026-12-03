"""Train matching SHWD experiments; validation chooses best.pt, test is held out."""
import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    from scripts.full_workflow import atomic_json
except ImportError:
    from full_workflow import atomic_json


def _selected_dataset(override: str | None = None) -> tuple[Path, str]:
    """Use the newest independently audited reviewed catalog selected by the backend."""
    if override:
        root = Path(override).resolve()
        data = root / "data.yaml"
        manifest = root / "manifest.json"
        if not data.is_file() or not manifest.is_file():
            raise FileNotFoundError(f"Explicit dataset is incomplete: {root}")
        return data, hashlib.sha256(manifest.read_bytes()).hexdigest().lower()
    from backend.dataset import get_dataset_root

    root = get_dataset_root().resolve()
    data = root / "data.yaml"
    manifest = root / "manifest.json"
    if not data.is_file() or not manifest.is_file():
        raise FileNotFoundError(f"Selected reviewed dataset is incomplete: {root}")
    return data, hashlib.sha256(manifest.read_bytes()).hexdigest().lower()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["yolov8", "yolo11"], required=True)
    parser.add_argument("--variant", choices=list("nsmlx"), default="n")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", default="0")
    parser.add_argument("--name", required=True, help="Unique experiment folder name")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-amp", action="store_true",
                        help="Disable automatic mixed precision when the GPU AMP check is unsupported.")
    parser.add_argument("--no-plots", action="store_true",
                        help="Skip training plots for short diagnostic runs.")
    parser.add_argument("--dataset-root", default=None,
                        help="Explicit immutable dataset root for an experiment; does not activate it in the backend.")
    parser.add_argument("--weights", default=None,
                        help="Existing in-workspace checkpoint for fine-tuning; required by recall-v14.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--profile",
        choices=("standard", "construction-small", "recall-v14"),
        default="standard",
        help="Training recipe; construction-small favors distant/small heads at 960px.",
    )
    args = parser.parse_args()
    try:
        data, dataset_manifest_sha = _selected_dataset(args.dataset_root)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    profile_defaults = {
        "standard": {"batch": 8, "imgsz": 640, "close_mosaic": 10, "scale": 0.5,
                     "translate": 0.1, "mosaic": 1.0, "copy_paste": 0.0, "patience": 25},
        "construction-small": {"batch": 4, "imgsz": 960, "close_mosaic": 15, "scale": 0.7,
                               "translate": 0.08, "mosaic": 1.0, "copy_paste": 0.15, "patience": 20},
        "recall-v14": {"batch": 1, "imgsz": 960, "close_mosaic": 10, "scale": 0.3,
                       "translate": 0.05, "mosaic": 0.5, "copy_paste": 0.0, "patience": 20},
    }
    defaults = profile_defaults[args.profile]
    # None means the caller did not set the value; explicit CLI values win.
    args.batch = defaults["batch"] if args.batch is None else args.batch
    args.imgsz = defaults["imgsz"] if args.imgsz is None else args.imgsz
    if args.epochs < 1 or args.batch < 1 or args.imgsz < 32:
        parser.error("epochs/batch must be positive; imgsz >= 32")
    source_checkpoint = None
    source_checkpoint_sha = None
    if args.weights:
        source_checkpoint = Path(args.weights).resolve()
        if not source_checkpoint.is_file() or not source_checkpoint.is_relative_to(ROOT):
            parser.error("--weights must be an existing checkpoint inside the project")
        source_checkpoint_sha = hashlib.sha256(source_checkpoint.read_bytes()).hexdigest()
    if args.profile == "recall-v14":
        if args.variant != "n":
            parser.error("recall-v14 is restricted to nano variants")
        if args.epochs < 50:
            parser.error("recall-v14 requires at least 50 epochs")
        if args.imgsz != 960:
            parser.error("recall-v14 requires imgsz=960")
        if source_checkpoint is None and not args.resume:
            parser.error("recall-v14 requires --weights for matched fine-tuning")
    if args.resume and source_checkpoint is not None:
        parser.error("--weights and --resume are mutually exclusive")
    output = ROOT / "runs" / args.name
    if Path(args.name).name != args.name:
        parser.error("name must be a single folder name")
    if output.exists() and not args.resume:
        parser.error("Run name exists. Choose a new name to preserve experiment history.")
    if args.resume and not (output / "weights/last.pt").is_file():
        parser.error("Resume requires weights/last.pt")
    # Persist a preflight record before importing torch or constructing the model;
    # startup failures must remain observable instead of leaving an empty run.
    output.mkdir(parents=True, exist_ok=True)
    preflight = {
        "model": args.model,
        "name": args.name,
        "state": "preflight",
        "epoch": 0,
        "epochs": args.epochs,
        "startedAt": datetime.now(timezone.utc).isoformat(),
        "profile": args.profile,
        "datasetRoot": str(data.parent),
        "datasetManifestSha256": dataset_manifest_sha,
        "sourceCheckpoint": str(source_checkpoint) if source_checkpoint else None,
        "sourceCheckpointSha256": source_checkpoint_sha,
    }
    atomic_json(output / "status.json", preflight)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "backend/ultralytics-settings"))
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    try:
        import torch
        import ultralytics
        from ultralytics import YOLO
        model = YOLO(str(output / "weights/last.pt") if args.resume else
                     str(source_checkpoint) if source_checkpoint else f"{args.model}{args.variant}.pt")
    except BaseException as exc:
        preflight.update(state="failed", error=str(exc), failedAt=datetime.now(timezone.utc).isoformat())
        atomic_json(output / "status.json", preflight)
        raise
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
             "epochs": args.epochs, "device": args.device, "batchIndex": None,
             "batchTotal": None, "batchPercent": None,
             "startedAt": datetime.now(timezone.utc).isoformat()}

    def progress(trainer=None, status="training", error=None):
        # Ultralytics may suffix a requested name when a prior run exists.
        # Mirror telemetry to the actual save directory so the UI does not
        # remain stuck on the preflight folder's last epoch.
        target_output = output
        if trainer is not None:
            save_dir = getattr(trainer, "save_dir", None)
            if save_dir:
                target_output = Path(save_dir)
        target_output.mkdir(parents=True, exist_ok=True)
        state.update(state=status, updatedAt=datetime.now(timezone.utc).isoformat())
        if trainer is not None:
            # Ultralytics can invoke the terminal callback after incrementing
            # trainer.epoch once more; clamp telemetry to the configured total.
            state.update(epoch=min(trainer.epoch + 1, trainer.epochs), epochs=trainer.epochs)
        if error:
            state["error"] = str(error)
        state["actualRunDir"] = str(target_output)
        atomic_json(target_output / "status.json", state)
        if target_output != output:
            atomic_json(output / "status.json", state)

    model.add_callback("on_fit_epoch_end", progress)
    _last_batch_write = {"batch": -1}

    def batch_progress(trainer=None):
        """Publish lightweight in-epoch progress for the web dashboard."""
        if trainer is None:
            return
        batch_index = getattr(trainer, "batch_i", None)
        if not isinstance(batch_index, int) or batch_index < 0:
            return
        # Limit filesystem writes while keeping the dashboard responsive.
        if batch_index != 0 and batch_index - _last_batch_write["batch"] < 10:
            return
        try:
            batch_total = len(getattr(trainer, "train_loader", []))
        except TypeError:
            batch_total = None
        state.update(
            state="training",
            phase="training",
            epoch=min(getattr(trainer, "epoch", 0) + 1, getattr(trainer, "epochs", args.epochs)),
            batchIndex=batch_index + 1,
            batchTotal=batch_total if batch_total and batch_total > 0 else None,
            batchPercent=(round((batch_index + 1) * 100.0 / batch_total, 1)
                          if batch_total and batch_total > 0 else None),
            updatedAt=datetime.now(timezone.utc).isoformat(),
        )
        target_output = Path(getattr(trainer, "save_dir", output) or output)
        target_output.mkdir(parents=True, exist_ok=True)
        state["actualRunDir"] = str(target_output)
        atomic_json(target_output / "status.json", state)
        if target_output != output:
            atomic_json(output / "status.json", state)
        _last_batch_write["batch"] = batch_index

    model.add_callback("on_train_batch_end", batch_progress)
    settings = dict(data=str(data), epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
                    device=args.device, workers=args.workers, seed=42, deterministic=True,
                    optimizer="AdamW", lr0=0.001, lrf=0.01, momentum=0.937, weight_decay=0.0005,
                    warmup_epochs=3.0, patience=defaults["patience"], project=str(ROOT / "runs"), name=args.name,
                    # The preflight status file reserves this exact directory;
                    # allow Ultralytics to reuse it instead of silently creating
                    # a suffixed ``-2`` run that separates telemetry from logs.
                    exist_ok=True, cache=False, save_period=1 if args.profile == "recall-v14" else -1,
                    plots=not args.no_plots,
                    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=0.0, translate=defaults["translate"], scale=defaults["scale"],
                    shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.5, mosaic=defaults["mosaic"],
                    mixup=0.0, copy_paste=defaults["copy_paste"], close_mosaic=defaults["close_mosaic"])
    if args.no_amp:
        settings["amp"] = False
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
    (output / "shwd-run.json").write_text(json.dumps({**vars(args), "profile": args.profile, "seed": 42, "dataset": "SHWD", "datasetRoot": str(data.parent),
        "datasetManifestSha256": dataset_manifest_sha, "split": "train", "weights": "weights/best.pt",
        "sourceCheckpoint": str(source_checkpoint) if source_checkpoint else None,
        "sourceCheckpointSha256": source_checkpoint_sha,
        "completed": True, "epochsCompleted": model.trainer.epoch + 1, "resumeEvents": resume_events,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "ultralytics": ultralytics.__version__, "cuda": torch.version.cuda,
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
        "trainingSettings": actual}, indent=2, default=str), encoding="utf-8")
    progress(model.trainer, "completed")
    print(f"Training complete. Review validation results in {output} before registering best.pt.")


if __name__ == "__main__":
    main()
