"""Run a frozen-split, train-only balancing pilot without activating checkpoints."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def recipe(epochs: int, batch: int, imgsz: int, workers: int, device: str) -> dict:
    return dict(
        epochs=epochs, batch=batch, imgsz=imgsz, workers=workers, device=device,
        optimizer="AdamW", lr0=0.0001, lrf=0.1, cos_lr=True,
        momentum=0.937, weight_decay=0.0005, warmup_epochs=0.5,
        warmup_bias_lr=0.0001, seed=42, deterministic=True,
        amp=True, cache=False, patience=epochs, save_period=1,
        hsv_h=0.01, hsv_s=0.4, hsv_v=0.25, degrees=0.0,
        translate=0.05, scale=0.25, fliplr=0.5, flipud=0.0,
        mosaic=0.0, close_mosaic=0, mixup=0.0, copy_paste=0.0,
        shear=0.0, perspective=0.0, rect=False, max_det=300,
        plots=True, val=True, split="val",
    )


def training_configuration(train_path: Path, dataset_root: Path) -> dict:
    """Build a train/Val-only config so an experiment cannot infer on Test."""
    train_path, dataset_root = Path(train_path).resolve(), Path(dataset_root).resolve()
    if not train_path.is_file() or not dataset_root.is_dir():
        raise FileNotFoundError("Training list and dataset root are required")
    return {"train": train_path.as_posix(), "val": (dataset_root / "images/val").as_posix(),
            "names": {0: "hat", 1: "person"}, "nc": 2}


def clean_rates(trainer) -> dict:
    from scripts.epoch_telemetry import _extract_per_class_metrics

    rates = _extract_per_class_metrics(trainer)
    if not rates or any(rates.get(name) is None for name in ("hat", "person")):
        raise RuntimeError("Validation must report both SHWD classes")
    values = [rates[c][k] for c in ("hat", "person") for k in ("precision", "recall")]
    if any(v is None or not math.isfinite(v) for v in values):
        raise RuntimeError("Non-finite or missing validation P/R")
    return {"perClass": rates, "minPerClassPrecisionRecall": min(values)}


def verify_loaded_paths(trainer, expected_paths: list[str], dataset: Path | None = None) -> None:
    loaded = Counter(str(Path(p).resolve()).lower() for p in trainer.train_loader.dataset.im_files)
    expected = Counter(str(Path(p).resolve()).lower() for p in expected_paths)
    if loaded != expected:
        raise RuntimeError("Actual training loader does not match the frozen sampling plan")
    val_files = trainer.test_loader.dataset.im_files
    if len(val_files) != 1500 or len({str(Path(p).resolve()).lower() for p in val_files}) != 1500:
        raise RuntimeError("Actual validation loader must contain exactly 1500 unique images")
    val_dir = ((dataset or (ROOT / "datasets/shwd_reviewed_v11")) / "images/val").resolve()
    if any(Path(p).resolve().parent != val_dir for p in val_files):
        raise RuntimeError("Validation loader contains an image outside the frozen Val split")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=("yolov8", "yolo11"), default=["yolov8", "yolo11"])
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets/shwd_reviewed_v11",
                        help="Dataset directory; defaults to frozen datasets/shwd_reviewed_v11")
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="0")
    parser.add_argument("--sampling", choices=("balanced", "uniform"), default="balanced")
    parser.add_argument("--context-crops", type=Path, help="Verified train-only crops; requires uniform sampling")
    parser.add_argument("--reviewed-hard", type=Path, help="Fail-closed reviewed hard sampling JSON; requires uniform sampling")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,95}", args.name):
        parser.error("name must be a single safe experiment name")
    if min(args.epochs, args.batch) < 1 or args.imgsz < 32 or args.imgsz % 32 or args.workers < 0:
        parser.error("Invalid epochs, batch, imgsz or workers")
    if len(set(args.models)) != len(args.models):
        parser.error("Duplicate models")
    if args.context_crops and args.sampling != "uniform":
        parser.error("Context crops require uniform sampling for a controlled experiment")
    if args.reviewed_hard and args.sampling != "uniform":
        parser.error("Reviewed hard sampling requires uniform sampling for a controlled experiment")
    if args.reviewed_hard and args.context_crops:
        parser.error("Cannot combine --reviewed-hard with --context-crops")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    from scripts.balanced_training_plan import build_plan, sha256_file
    from scripts.full_workflow import acquire_gpu_workflow
    from scripts.train_expansion_v4 import atomic_json, windows_keepawake
    from scripts.training_dataset_revision import validate_training_dataset

    baseline_dataset = (ROOT / "datasets/shwd_reviewed_v11").resolve()
    dataset = Path(args.dataset).resolve()
    lineage = validate_training_dataset(dataset, baseline_dataset)
    active_path = ROOT / "backend/models/active.json"
    active_sha = sha256_file(active_path)
    active = json.loads(active_path.read_text(encoding="utf-8"))["models"]
    expected_source_hashes = {}
    for m in ("yolov8", "yolo11"):
        if m not in active or "weights" not in active[m] or "sha256" not in active[m]:
            raise ValueError(f"Active registry missing entry for {m}")
        m_weights = (ROOT / active[m]["weights"]).resolve()
        if not m_weights.is_relative_to(ROOT) or not m_weights.is_file():
            raise ValueError(f"Source weights for {m} do not exist or escape workspace")
        actual_bytes_sha = sha256_file(m_weights)
        if actual_bytes_sha != active[m]["sha256"]:
            raise ValueError(f"Active checkpoint bytes for {m} do not match registry declared hash")
        expected_source_hashes[m] = actual_bytes_sha
    plans = {}
    run_names = {model + "n": model + "n_" + args.name for model in args.models}
    settings = recipe(args.epochs, args.batch, args.imgsz, args.workers, args.device)
    for model in args.models:
        weights = (ROOT / active[model]["weights"]).resolve()
        if not weights.is_relative_to(ROOT):
            raise ValueError("Source weights escape the workspace")
        plan = build_plan(dataset, weights, model, source_dataset=baseline_dataset)
        if plan["sourceWeightsSha256"] != active[model]["sha256"]:
            raise ValueError("Active checkpoint SHA does not match")
        if (ROOT / "runs" / run_names[model + "n"]).exists():
            raise FileExistsError("Refusing to overwrite an existing experiment")
        plans[model] = plan
    context = None
    if args.context_crops:
        from scripts.context_crop_training import verify_context_crops
        context = verify_context_crops(args.context_crops, dataset, next(iter(plans.values())))
    reviewed = None
    if args.reviewed_hard:
        from scripts.reviewed_hard_sampling import build_reviewed_plan
        reviewed = build_reviewed_plan(args.reviewed_hard, dataset, next(iter(plans.values())), expected_source_hashes)
    augmentation_meta = None
    if context:
        augmentation_meta = {k: v for k, v in context.items() if k != "trainPaths"}
    elif reviewed:
        augmentation_meta = {k: v for k, v in reviewed.items() if k != "trainPaths"}
    brief = {
        "experiment": args.name, "sampling": args.sampling,
        "datasetLineage": lineage,
        "servingChanged": False, "trainingSettings": settings,
        "trainingAugmentation": augmentation_meta,
        "models": {
            k: {field: value for field, value in p.items() if field not in ("baseTrainPaths", "sampledTrainPaths")}
            for k, p in plans.items()
        },
    }
    if args.dry_run:
        print(json.dumps(brief, indent=2, ensure_ascii=True))
        return

    lease = acquire_gpu_workflow()
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "backend/ultralytics-settings"))
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    import torch
    import ultralytics
    import yaml
    from ultralytics import YOLO
    from scripts.epoch_telemetry import attach_epoch_telemetry, _is_final_eval_call

    torch.set_num_threads(4)
    if args.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no silent CPU fallback")
    summary_path = ROOT / "runs" / (args.name + "-workflow.json")
    workflow = {**brief, "state": "starting", "startedAt": datetime.now(timezone.utc).isoformat(), "results": {}}
    atomic_json(summary_path, workflow)
    atomic_json(ROOT / "backend/training-progress-source.json", {"experiment": args.name, "runs": run_names})
    with windows_keepawake():
        for model_key, plan in plans.items():
            output = ROOT / "runs" / run_names[model_key + "n"]
            output.mkdir(exist_ok=False)
            paths = plan["sampledTrainPaths"] if args.sampling == "balanced" else plan["baseTrainPaths"]
            if context:
                paths = context["trainPaths"]
            elif reviewed:
                paths = reviewed["trainPaths"]
            train_path = output / "train.txt"
            train_path.write_text("\n".join(paths) + "\n", encoding="utf-8")
            data_path = output / "data.yaml"
            data_path.write_text(yaml.safe_dump(training_configuration(train_path, dataset),
                                                allow_unicode=True, sort_keys=False), encoding="utf-8")
            metadata = {**brief["models"][model_key], "model": model_key, "variant": "n",
                        "datasetRoot": str(dataset), "datasetLineage": lineage, "split": "train", "completed": False,
                        "experiment": args.name, "sampling": args.sampling,
                        "trainingAugmentation": brief["trainingAugmentation"],
                        "trainingListSha256": sha256_file(train_path), "effectiveTrainRows": len(paths),
                        "startedAt": datetime.now(timezone.utc).isoformat(), "trainingSettings": settings,
                        "environment": {"torch": torch.__version__, "ultralytics": ultralytics.__version__},
                        "servingChanged": False, "selectionScope": "Validation surrogate, not runtime or Test"}
            atomic_json(output / "shwd-run.json", metadata)
            state = {"model": model_key, "name": output.name, "epochs": args.epochs, "epoch": 0,
                     "state": "starting", "startedAt": metadata["startedAt"], "servingChanged": False}
            last_status = [0.0]
            best_min_rate = [-1.0]

            def status(**changes):
                state.update(changes, updatedAt=datetime.now(timezone.utc).isoformat())
                atomic_json(output / "status.json", state)

            def batch_progress(trainer):
                if time.monotonic() - last_status[0] >= 10:
                    last_status[0] = time.monotonic()
                    status(state="training", epoch=trainer.epoch + 1)

            def epoch_progress(trainer):
                if _is_final_eval_call():
                    return
                detail = clean_rates(trainer)
                metrics = {k: float(v) for k, v in trainer.metrics.items()}
                if any(not math.isfinite(v) for v in metrics.values()):
                    raise RuntimeError("Non-finite validation metric")
                status(state="training", epoch=trainer.epoch + 1, metrics=metrics, **detail)

            def save_safety(trainer):
                detail = clean_rates(trainer)
                score = detail["minPerClassPrecisionRecall"]
                if score > best_min_rate[0]:
                    best_min_rate[0] = score
                    shutil.copy2(trainer.last, output / "weights/best-balanced.pt")
                    atomic_json(output / "balanced-selection.json", {
                        "epoch": trainer.epoch + 1, **detail,
                        "criterion": "Maximum minimum of four per-class P/R on Val; not fixed-conf acceptance",
                    })

            try:
                status(state="starting")
                yolo = YOLO(plan["sourceWeights"])
                if yolo.names != {0: "hat", 1: "person"}:
                    raise ValueError("Checkpoint ontology differs from the frozen dataset")
                attach_epoch_telemetry(yolo)
                yolo.add_callback("on_train_start", lambda trainer: verify_loaded_paths(trainer, paths, dataset=dataset))
                yolo.add_callback("on_train_batch_end", batch_progress)
                yolo.add_callback("on_fit_epoch_end", epoch_progress)
                yolo.add_callback("on_model_save", save_safety)
                yolo.train(data=str(data_path), project=str(ROOT / "runs"), name=output.name,
                           exist_ok=True, **settings)
                if Path(yolo.trainer.save_dir).resolve() != output.resolve():
                    raise RuntimeError("Unexpected training output directory")
                # Restore the same standalone validation protocol used by the clean baseline.
                status(state="evaluating", epoch=min(yolo.trainer.epoch + 1, args.epochs))
                import subprocess
                final_weights = output / "weights/best-balanced.pt"
                subprocess.run([
                    sys.executable, "-X", "utf8", str(ROOT / "scripts/evaluate_focus_checkpoint.py"),
                    "--weights", str(final_weights), "--data", str(dataset / "data.yaml"),
                    "--split", "val", "--imgsz", str(args.imgsz), "--device", args.device,
                    "--output", str(output / "clean-val"),
                ], cwd=ROOT, check=True)
                metadata.update(completed=True, epochsCompleted=min(yolo.trainer.epoch + 1, args.epochs),
                                trainingSettings=vars(yolo.trainer.args),
                                candidateWeightsSha256=sha256_file(final_weights))
                atomic_json(output / "shwd-run.json", metadata)
                status(state="completed")
                workflow["results"][model_key] = json.loads((output / "clean-val/summary.json").read_text(encoding="utf-8"))
                atomic_json(summary_path, workflow)
                del yolo
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except BaseException as exc:
                status(state="failed", error=str(exc))
                workflow.update(state="failed", error=str(exc), failedModel=model_key)
                atomic_json(summary_path, workflow)
                raise
    if sha256_file(active_path) != active_sha:
        raise RuntimeError("Serving registry changed during the experiment")
    workflow.update(state="completed", completedAt=datetime.now(timezone.utc).isoformat())
    atomic_json(summary_path, workflow)
    print(json.dumps({"state": "completed", "report": str(summary_path), "servingChanged": False}))


if __name__ == "__main__":
    main()
