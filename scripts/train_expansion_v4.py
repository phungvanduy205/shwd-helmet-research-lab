"""Paired finetune runner CLI for YOLOv8n and YOLO11n on expanded datasets."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

EXPECTED_CLASSES = {0: "hat", 1: "person"}


def atomic_json(path: Path, value: Any, attempts: int = 40) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(f".tmp.{os.getpid()}")
    temp_path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    for attempt in range(attempts):
        try:
            os.replace(temp_path, path)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.1)


@contextlib.contextmanager
def windows_keepawake():
    restore = None
    if os.name == "nt":
        try:
            import ctypes
            previous = ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
            if previous:
                restore = lambda: ctypes.windll.kernel32.SetThreadExecutionState(previous)
        except Exception:
            pass
    try:
        yield
    finally:
        if restore:
            restore()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def count_csv_epochs(results_csv: Path) -> int:
    if not results_csv.is_file():
        return 0
    lines = [line.strip() for line in results_csv.read_text(encoding="utf-8").splitlines() if line.strip()]
    return max(0, len(lines) - 1)


def validate_dataset(dataset_dir: Path) -> dict[str, Any]:
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    summary_path, manifest_path = dataset_dir / "summary.json", dataset_dir / "manifest.json"
    if not summary_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"Missing summary.json or manifest.json in {dataset_dir}")

    manifest_sha = sha256_file(manifest_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    shortfall = summary.get("shortfall")
    if type(shortfall) is not int or shortfall != 0 or summary.get("complete") is not True:
        raise ValueError(f"Dataset target shortfall must be 0, found {shortfall}")
    if not isinstance(manifest, list) or not manifest or summary.get("manifest_digest") != manifest_sha:
        raise ValueError('Manifest list or frozen digest invalid')
    if not (dataset_dir / 'data.yaml').is_file():
        raise FileNotFoundError('Missing data.yaml')
    splits = ('train', 'val', 'test')
    counts = {kind: dict.fromkeys(splits, 0) for kind in ('base', 'new', 'combined')}
    classes = {kind: {'0': 0, '1': 0} for kind in counts}
    new_classes = {s: {'0': 0, '1': 0} for s in splits}
    groups, paths = {}, set()
    root = dataset_dir.resolve()
    for item in manifest:
        if not isinstance(item, dict) or item.get('split') not in splits or type(item.get('is_new')) is not bool:
            raise ValueError('Malformed manifest record')
        split = item['split']
        kind = 'new' if item['is_new'] else 'base'
        for scope in (kind, 'combined'):
            counts[scope][split] += 1
        for key in ('0', '1'):
            value = item.get('class_counts', {}).get(key)
            if type(value) is not int or value < 0:
                raise ValueError('Invalid class count')
            classes[kind][key] += value
            classes['combined'][key] += value
            if kind == 'new':
                new_classes[split][key] += value
        if kind == 'new':
            group = item.get('group')
            if not isinstance(group, str) or not group or groups.setdefault(group, split) != split:
                raise ValueError('New scene group crosses splits or is missing')
        for key, hash_key in (('image', 'sha256'), ('label', 'label_sha256')):
            path = (root / item.get(key, '')).resolve()
            if not path.is_relative_to(root) or not path.is_file() or str(path).lower() in paths:
                raise ValueError(f'Missing, unsafe or repeated {key}: {path}')
            paths.add(str(path).lower())
            if not isinstance(item.get(hash_key), str) or sha256_file(path) != item[hash_key]:
                raise ValueError(f'Dataset file hash mismatch: {path}')
    if any(counts['new'][s] <= 0 or any(new_classes[s][c] <= 0 for c in ('0', '1')) for s in splits):
        raise ValueError('Every NEW split must contain images and both classes')
    if summary.get('splits') != counts or summary.get('class_boxes') != classes:
        raise ValueError('Summary counts differ from the frozen manifest')
    for table in ('splits', 'class_boxes'):
        if any(type(v) is not int for values in summary[table].values() for v in values.values()):
            raise ValueError('Summary counts must be strict integers')
    return {'manifest_sha': manifest_sha, 'split_counts': counts['combined'],
            'new_split_counts': counts['new'], 'class_counts': classes['combined']}


def validate_source_weights(v8_weights: Path, v11_weights: Path) -> dict[str, str]:
    if not v8_weights.is_file() or not v11_weights.is_file():
        raise FileNotFoundError(f"Source weights missing: v8={v8_weights.is_file()}, v11={v11_weights.is_file()}")
    return {"v8": sha256_file(v8_weights), "v11": sha256_file(v11_weights)}


def verify_ontology(model_names: Any, weights_path: Path) -> None:
    names_dict: dict[int, str] = {}
    if isinstance(model_names, (list, tuple)):
        names_dict = {i: str(v).strip().lower() for i, v in enumerate(model_names)}
    elif isinstance(model_names, dict):
        names_dict = {int(k): str(v).strip().lower() for k, v in model_names.items()}
    if names_dict != EXPECTED_CLASSES:
        raise ValueError(f"Model {weights_path} ontology mismatch: expected {EXPECTED_CLASSES}, got {names_dict}")


def get_training_settings(data_yaml: Path, epochs: int, batch: int, imgsz: int, device: str, workers: int, name: str, runs_dir: Path) -> dict[str, Any]:
    return dict(
        data=str(data_yaml), epochs=epochs, batch=batch, imgsz=imgsz, device=str(device), workers=workers,
        seed=42, deterministic=True, optimizer="AdamW", lr0=0.0002, lrf=0.1, weight_decay=0.0005,
        warmup_epochs=2, patience=10, close_mosaic=5, mosaic=0.3, mixup=0.0, copy_paste=0.0, fliplr=0.5,
        cache=False, amp=False, save_period=5, project=str(runs_dir), name=name, exist_ok=False, plots=True,
    )


def check_planned_paths(name: str, runs_dir: Path) -> tuple[Path, Path, Path]:
    v8_run, v11_run, status_path = runs_dir / f"yolov8n_{name}", runs_dir / f"yolo11n_{name}", runs_dir / f"{name}_status.json"
    for p in (v8_run, v11_run, status_path):
        if p.exists():
            raise FileExistsError(f"Refusing overwrite: output already exists: {p}")
    return v8_run, v11_run, status_path


def execute_dry_run(args: argparse.Namespace, runs_dir: Path) -> dict[str, Any]:
    ds_meta = validate_dataset(args.dataset)
    weights_hashes = validate_source_weights(args.v8_weights, args.v11_weights)
    v8_run, v11_run, status_path = check_planned_paths(args.name, runs_dir)

    v8_s = get_training_settings(args.dataset / "data.yaml", args.epochs, args.batch, args.imgsz, args.device, args.workers, v8_run.name, runs_dir)
    v11_s = get_training_settings(args.dataset / "data.yaml", args.epochs, args.batch, args.imgsz, args.device, args.workers, v11_run.name, runs_dir)

    plan = {
        "dataset": str(args.dataset), "datasetManifestSha": ds_meta["manifest_sha"],
        "splitCounts": ds_meta["split_counts"], "classCounts": ds_meta["class_counts"],
        "v8Weights": str(args.v8_weights), "v8WeightsSha": weights_hashes["v8"],
        "v11Weights": str(args.v11_weights), "v11WeightsSha": weights_hashes["v11"],
        "v8Run": v8_run.name, "v11Run": v11_run.name, "pairedStatusPath": str(status_path),
        "threads": args.threads, "v8Settings": v8_s, "v11Settings": v11_s,
    }
    print(f"[DRY-RUN] Planned paired finetune execution:\n"
          f"  Dataset: {args.dataset.as_posix()} (manifest SHA: {ds_meta['manifest_sha']})\n"
          f"  Split counts: {ds_meta['split_counts']}, Class counts: {ds_meta['class_counts']}\n"
          f"  YOLOv8 weights: {args.v8_weights.as_posix()} (SHA: {weights_hashes['v8']})\n"
          f"  YOLO11 weights: {args.v11_weights.as_posix()} (SHA: {weights_hashes['v11']})\n"
          f"  Planned runs: {v8_run.name}, {v11_run.name}\n"
          f"  Paired status: {status_path.as_posix()}\n"
          f"  Threads: {args.threads}, Workers: {args.workers}, Device: {args.device}, Imgsz: {args.imgsz}\n"
          f"  Training settings: {json.dumps(v8_s, indent=2)}")
    return plan


def train_paired(args: argparse.Namespace, runs_dir: Path) -> None:
    # Ultralytics needs Polars when saving checkpoints; fail before expensive training.
    import polars as pl
    if pl.read_csv(b'epoch,loss\n1,0.5\n').to_dict(as_series=False) != {'epoch':[1],'loss':[0.5]}:
        raise RuntimeError('Checkpoint CSV dependency preflight failed')
    ds_meta = validate_dataset(args.dataset)
    weights_hashes = validate_source_weights(args.v8_weights, args.v11_weights)
    init_manifest_sha = ds_meta["manifest_sha"]
    init_v8_sha, init_v11_sha = weights_hashes["v8"], weights_hashes["v11"]

    v8_run, v11_run, status_path = check_planned_paths(args.name, runs_dir)

    from full_workflow import acquire_gpu_workflow
    try:
        from scripts.epoch_telemetry import attach_epoch_telemetry
    except ImportError:
        from epoch_telemetry import attach_epoch_telemetry
    os.environ.update({"OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads)})
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "backend/ultralytics-settings"))

    lease = None
    paired_state: dict[str, Any] = {
        "name": args.name, "state": "running", "stage": "starting",
        "runs": [v8_run.name, v11_run.name], "completedRuns": [],
        "startedAt": datetime.now(timezone.utc).isoformat(),
        "updatedAt": datetime.now(timezone.utc).isoformat(),
    }

    def persist_state():
        atomic_json(status_path, paired_state)
        progress = {**paired_state, 'phase': paired_state['state'] if paired_state['state'] != 'running' else 'training',
                    'model': paired_state.get('currentModel'), 'name': paired_state.get('currentRun'),
                    'total': args.epochs, 'device': str(args.device), 'dataset': 'SHWD+GDUT-v4',
                    'datasetManifestSha': init_manifest_sha, 'splitCounts': ds_meta['split_counts']}
        atomic_json(ROOT / 'docs/model-quality' / args.name / 'status.json', progress)

    try:
        lease = acquire_gpu_workflow()
        check_planned_paths(args.name, runs_dir)
        with windows_keepawake():
            import torch
            torch.set_num_threads(args.threads)
            torch.backends.cudnn.enabled = False
            import ultralytics
            from ultralytics import YOLO

            persist_state()
            sequence = [("yolov8", args.v8_weights, init_v8_sha, v8_run),
                        ("yolo11", args.v11_weights, init_v11_sha, v11_run)]

            for model_key, weights_path, w_sha, run_dir in sequence:
                now_iso = datetime.now(timezone.utc).isoformat()
                print(f"[{now_iso}] Starting {model_key} training -> {run_dir.name}", flush=True)
                paired_state.update(stage=f"training:{model_key}", currentModel=model_key,
                                    currentRun=run_dir.name, epoch=0, metrics=None, updatedAt=now_iso)
                persist_state()

                model = YOLO(str(weights_path))
                verify_ontology(model.names, weights_path)
                attach_epoch_telemetry(model)

                def on_epoch_end(trainer: Any) -> None:
                    ep, tot = trainer.epoch + 1, trainer.epochs
                    raw_m = getattr(trainer, "metrics", {})
                    clean_m = {k: float(v) for k, v in raw_m.items()} if isinstance(raw_m, dict) else {}
                    run_dir.mkdir(parents=True, exist_ok=True)
                    atomic_json(run_dir / "status.json", {
                        "model": model_key, "name": run_dir.name, "state": "training",
                        "epoch": ep, "epochs": tot, "stage": f"training:{model_key}",
                        "metrics": clean_m, "updatedAt": datetime.now(timezone.utc).isoformat(),
                    })
                    paired_state.update(epoch=ep, totalEpochs=tot, stage=f"training:{model_key}",
                                        currentRun=run_dir.name, metrics=clean_m, updatedAt=datetime.now(timezone.utc).isoformat())
                    persist_state()

                model.add_callback("on_fit_epoch_end", on_epoch_end)
                settings = get_training_settings(args.dataset / "data.yaml", args.epochs, args.batch, args.imgsz, args.device, args.workers, run_dir.name, runs_dir)
                model.train(**settings)

                out_dir = Path(model.trainer.save_dir) if hasattr(model, "trainer") and hasattr(model.trainer, "save_dir") else run_dir
                actual_settings = vars(model.trainer.args) if hasattr(model, "trainer") and hasattr(model.trainer, "args") else settings
                epochs_done = count_csv_epochs(out_dir / "results.csv")
                if epochs_done < 1 or not (out_dir / 'weights/best.pt').is_file():
                    raise RuntimeError('Training ended without completed epochs and best checkpoint')

                run_metadata = {
                    "dataset": "SHWD+GDUT-v4", "model": model_key, "variant": "n", "name": out_dir.name,
                    "epochs": args.epochs, "batch": args.batch, "imgsz": args.imgsz, "device": str(args.device),
                    "workers": args.workers, "threads": args.threads, "seed": 42, "weights": "weights/best.pt",
                    "sourceWeights": str(weights_path), "sourceWeightsSha": w_sha, "sourceweights_sha": w_sha,
                    "datasetManifestSha": init_manifest_sha, "datasetmanifest_sha": init_manifest_sha,
                    "completed": True, "epochsCompleted": epochs_done, "epochHistoryPath": str(out_dir / "epoch-metrics.json"),
                    "stoppedEarly": epochs_done < args.epochs,
                    "environment": {"python": platform.python_version(), "torch": torch.__version__,
                                    "ultralytics": ultralytics.__version__, "cuda": getattr(torch.version, "cuda", None),
                                    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
                    "trainingSettings": actual_settings,
                }
                atomic_json(out_dir / "shwd-run.json", run_metadata)
                atomic_json(out_dir / "status.json", {
                    "model": model_key, "name": out_dir.name, "state": "completed",
                    "epoch": epochs_done, "epochs": args.epochs, "stage": f"completed:{model_key}",
                    "updatedAt": datetime.now(timezone.utc).isoformat(),
                })
                paired_state["completedRuns"].append(out_dir.name)
                paired_state.update(stage=f"completed:{model_key}", updatedAt=datetime.now(timezone.utc).isoformat())
                persist_state()
                atomic_json(ROOT / 'docs/model-quality' / args.name / 'result.json',
                            {'models': {n.split('_')[0]: {'trainingComplete': True} for n in paired_state['completedRuns']}})

            for p, expected_sha, desc in [
                (args.dataset / "manifest.json", init_manifest_sha, "Dataset manifest"),
                (args.v8_weights, init_v8_sha, "YOLOv8 source weights"),
                (args.v11_weights, init_v11_sha, "YOLO11 source weights"),
            ]:
                if sha256_file(p) != expected_sha:
                    raise RuntimeError(f"{desc} was modified during training run!")

            paired_state.update(
                state="completed", stage="completed", status="training complete",
                message="training complete", completedAt=datetime.now(timezone.utc).isoformat(),
                updatedAt=datetime.now(timezone.utc).isoformat(),
            )
            persist_state()
            print(f"[{datetime.now(timezone.utc).isoformat()}] Paired training complete for {args.name}.", flush=True)

    except BaseException as exc:
        paired_state.update(state="failed", error=str(exc), failedAt=datetime.now(timezone.utc).isoformat(), updatedAt=datetime.now(timezone.utc).isoformat())
        if lease is not None:
            with contextlib.suppress(Exception):
                persist_state()
        raise
    finally:
        if lease is not None:
            with contextlib.suppress(Exception):
                lease.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Paired finetuning runner for YOLOv8n and YOLO11n on expanded dataset.")
    for a, k in [
        ("--dataset", dict(type=Path, required=True)), ("--name", dict(type=str, required=True)),
        ("--epochs", dict(type=int, default=30)), ("--device", dict(default="0")),
        ("--batch", dict(type=int, default=8)), ("--workers", dict(type=int, default=0)),
        ("--threads", dict(type=int, default=4)), ("--imgsz", dict(type=int, default=640)),
        ("--v8-weights", dict(type=Path, required=True)), ("--v11-weights", dict(type=Path, required=True)),
        ("--dry-run", dict(action="store_true")), ("--runs-dir", dict(type=Path, default=ROOT / "runs", help=argparse.SUPPRESS)),
    ]:
        p.add_argument(a, **k)
    args = p.parse_args(argv)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.name):
        p.error("--name must be a single prefix folder name, not a path")
    if args.epochs < 1 or args.batch < 1 or args.threads < 1 or args.workers < 0 or args.imgsz < 32:
        p.error("epochs, batch, threads must be >= 1; workers >= 0; imgsz >= 32")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.dry_run:
        execute_dry_run(args, args.runs_dir)
    else:
        train_paired(args, args.runs_dir)


if __name__ == "__main__":
    main()
