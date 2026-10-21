"""Resume the historical 70/100 YOLO11 baseline with preserved evidence."""
import csv
import ctypes
import hashlib
import json
import os
import shutil
import sys
import traceback
from pathlib import Path

from full_workflow import acquire_gpu_workflow, atomic_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/model-quality/yolo11_baseline_resume_20261021"
RUN = ROOT / "runs/yolo11n_shwd_full_20261019"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    lease = acquire_gpu_workflow()
    OUT.mkdir(parents=True, exist_ok=True)
    backup = OUT / "before-resume"
    if backup.exists():
        raise FileExistsError("Resume already launched; inspect its status before retrying.")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "backend/ultralytics-settings"))
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(2)
    torch.backends.cudnn.enabled = False
    checkpoint = RUN / "weights/last.pt"
    model = YOLO(str(checkpoint))
    if model.ckpt["epoch"] != 69 or model.ckpt.get("optimizer") is None:
        raise ValueError("Expected resumable checkpoint with exactly 70 completed epochs")
    if model.ckpt["train_args"]["epochs"] != 100:
        raise ValueError("Checkpoint must target 100 total epochs")
    with (RUN / "results.csv").open(newline="", encoding="utf-8-sig") as f:
        history = list(csv.DictReader(f))
    if len(history) != 70 or int(history[-1]["epoch"].strip()) != 70:
        raise ValueError("CSV and checkpoint epoch disagree")
    shutil.copytree(RUN, backup)
    for name in ("last.pt", "best.pt"):
        if sha(RUN / "weights" / name) != sha(backup / "weights" / name):
            raise ValueError("Checkpoint backup mismatch")
    atomic_json(OUT / "plan.json", {
        "resume_from_completed_epoch": 70, "target_epoch": 100,
        "source_sha256": sha(backup / "weights/last.pt"),
        "dataset": model.ckpt["train_args"]["data"], "resume": True,
        "runtime_changes": {"cudnn_enabled": False, "workers": 0, "threads": 2,
                            "patience": 0},
        "reason": "User requested all remaining30epochs; disable early stopping and avoid prior cuDNN failure.",
        "autoactivation": False,
    })

    def status(epoch, phase="training", **extra):
        atomic_json(OUT / "status.json", {
            "model": "yolo11", "phase": phase, "epoch": epoch, "total": 100, **extra})

    def started(trainer):
        if trainer.start_epoch != 70 or trainer.epochs != 100:
            raise ValueError("Trainer did not resume epoch71 through100")
        status(70)
        print("Verified resume: completed70, next71, target100", flush=True)

    model.add_callback("on_train_start", started)
    model.add_callback("on_fit_epoch_end", lambda trainer: status(trainer.epoch + 1))
    awake = os.name == "nt" and ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        status(70, "starting")
        atomic_json(ROOT / "backend/training-progress-source.json", {
            "experiment": OUT.name,
            "runs": {"yolov8n": "yolov8n_shwd_full_20261019", "yolo11n": RUN.name}})
        result = model.train(resume=True, device="0", workers=0, patience=0)
        completed = model.trainer.epoch + 1
        with (RUN / "results.csv").open(newline="", encoding="utf-8-sig") as f:
            final_history = list(csv.DictReader(f))
        if completed != 100 or len(final_history) != 100 or final_history[:70] != history:
            raise ValueError("Expected100epochs and original70CSVrows preserved")
        shutil.copy2(RUN / "results.csv", OUT / "epoch-history.csv")
        atomic_json(OUT / "result.json", {
            "completed_epochs": completed, "additional_epochs": completed - 70,
            "metrics": {k: float(v) for k, v in result.results_dict.items()},
            "best_sha256": sha(RUN / "weights/best.pt"),
            "original70rows_preserved": True, "autoactivated": False})
        (OUT / "report.md").write_text(
            "# YOLO11 baseline resume\n\nCompleted100/100epochs; resumed checkpoint70 for30additional epochs.\n"
            "Original70CSVrows and before-resume checkpoints preserved.\n"
            "Dataset: original SHWD v1, not the supplemental head-occlusion dataset.\n"
            "Validation metrics are in result.json; full history is epoch-history.csv.\n"
            "No new test evaluation or proof of head-covering error resolution. No serving activation.\n",
            encoding="utf-8")
        status(100, "completed")
    except BaseException as exc:
        status(getattr(model.trainer, "epoch", 69) + 1, "failed", error=str(exc))
        raise
    finally:
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        lease.close()


if __name__ == "__main__":
    main()
