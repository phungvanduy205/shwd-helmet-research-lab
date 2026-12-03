"""Offline paired head-localization research workflow with single_cls=True.

Trains YOLOv8 and YOLO11 head-localization detectors using generic COCO pretrained
weights (root/yolov8n.pt and root/yolo11n.pt) and Ultralytics YOLO training with
single_cls=True to map existing hat/person annotations into a unified head-region
class at runtime, WITHOUT altering underlying image or label bytes.

Existing bbox definitions differ (some helmet-only vs whole head), so this run
is explicitly designated an approximate proposal experiment requiring box
consistency review, not a proven perfect head dataset.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure repository root and scripts directory are in Python path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

try:
    from full_workflow import acquire_gpu_workflow, atomic_json
except ImportError:
    try:
        from scripts.full_workflow import acquire_gpu_workflow, atomic_json
    except ImportError:
        acquire_gpu_workflow = None

        def atomic_json(path: Path, value: Any, attempts: int = 40) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = path.with_suffix(f".tmp.{os.getpid()}")
            temp_path.write_text(
                json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
                encoding="utf-8",
            )
            for attempt in range(attempts):
                try:
                    os.replace(temp_path, path)
                    return
                except PermissionError:
                    if attempt == attempts - 1:
                        raise
                    time.sleep(0.1)


# Canonical dataset parameters for frozen SHWD 9000 v6
DEFAULT_DATASET = ROOT / "datasets" / "shwd_9000_v6"
FROZEN_MANIFEST_SHA256 = "57937a6198137ab9b6cc017bcb331612837429d184e736a3889ba0774e90f105"
FROZEN_SPLIT_CSV_SHA256 = "c4a959308f65f5f3fb53cb56351ce2b541e9d6b562a226b50008a589d59c05cd"
EXPECTED_SPLIT_COUNTS = {"train": 6300, "val": 1350, "test": 1350}
EXPECTED_TOTAL_ROWS = 9000

# Explicit warning acknowledging bbox semantic variability across annotators
APPROXIMATE_ANNOTATION_WARNING = (
    "Existing bbox definitions differ (some helmet-only vs whole head); "
    "this run is an approximate proposal experiment requiring box consistency review, "
    "not a proven perfect head dataset."
)

# Generic pretrained weights mapping (strictly generic COCO pretraining, never SHWD best.pt)
GENERIC_PRETRAINED_WEIGHTS = {
    "yolov8": ROOT / "yolov8n.pt",
    "yolo11": ROOT / "yolo11n.pt",
}


def sha256_file(path: Path) -> str:
    """Compute hex-encoded SHA-256 digest of a file in binary chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def check_output_dir(output_dir: Path) -> Path:
    """Ensure output experiment directory does not already exist."""
    out = output_dir.resolve()
    if out.exists():
        raise FileExistsError(
            f"Refusing overwrite: output directory already exists: {out}. "
            f"Specify a new experiment directory to preserve experiment history."
        )
    return out


def validate_source_weight(model_key: str, custom_path: Path | None = None) -> tuple[Path, str]:
    """Validate generic pretrained weights file and return resolved path and SHA256.

    Enforces that weights come from local generic pretraining, never initializing
    from SHWD-trained best.pt, and strictly disallows online downloads.
    """
    weights_path = (custom_path or GENERIC_PRETRAINED_WEIGHTS.get(model_key))
    if weights_path is None:
        raise ValueError(f"Unsupported model architecture: {model_key}. Expected 'yolov8' or 'yolo11'.")

    weights_path = weights_path.resolve()
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Required generic pretrained weights missing at {weights_path}. "
            f"Downloads are prohibited; ensure generic pretraining weights exist locally at repository root."
        )

    # Prohibit initializing from previously trained SHWD best.pt or intermediate runs
    if weights_path.name.lower() == "best.pt" or "runs" in weights_path.parts:
        raise ValueError(
            f"Prohibited source weight {weights_path}: cannot initialize head detector "
            f"from SHWD-trained best.pt or existing run weights. Must use generic COCO pretrained base."
        )

    weight_sha = sha256_file(weights_path)
    return weights_path, weight_sha


def validate_manifest(
    manifest_path: Path,
    dataset_root: Path,
    expected_sha: str | None = FROZEN_MANIFEST_SHA256,
    expected_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Validate frozen CSV manifest counts, image/label bounded paths, and unique imageIDs.

    Does not read all image contents into memory; performs local file existence
    and directory boundary checks at runtime.
    """
    if expected_counts is None:
        expected_counts = EXPECTED_SPLIT_COUNTS

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest CSV not found: {manifest_path}")

    actual_sha = sha256_file(manifest_path)
    if expected_sha and actual_sha.lower() != expected_sha.lower():
        raise ValueError(
            f"Manifest CSV SHA256 mismatch: expected {expected_sha}, got {actual_sha}"
        )

    split_counts: dict[str, int] = {k: 0 for k in expected_counts}
    seen_image_ids: set[str] = set()
    dataset_root_resolved = dataset_root.resolve()

    with open(manifest_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Empty or headerless CSV manifest: {manifest_path}")

        field_map = {name.lower().strip(): name for name in reader.fieldnames if name}

        # Resolve split column
        split_col = field_map.get("split") or field_map.get("subset") or field_map.get("set")
        if not split_col:
            raise ValueError(f"Manifest CSV missing 'split' column: headers={reader.fieldnames}")

        # Resolve image path column
        img_col = (
            field_map.get("output_image")
            or field_map.get("image")
            or field_map.get("image_path")
            or field_map.get("img_path")
            or field_map.get("filepath")
            or field_map.get("path")
        )
        if not img_col:
            raise ValueError(f"Manifest CSV missing image path column: headers={reader.fieldnames}")

        # Resolve optional label path and image ID columns
        lbl_col = (
            field_map.get("output_label")
            or field_map.get("label")
            or field_map.get("label_path")
            or field_map.get("lbl_path")
        )
        id_col = (
            field_map.get("image_id")
            or field_map.get("imageid")
            or field_map.get("id")
            or field_map.get("filename")
            or field_map.get("image_name")
        )

        row_count = 0
        for row_idx, row in enumerate(reader, start=1):
            row_count += 1
            raw_split = (row.get(split_col) or "").strip().lower()
            if raw_split not in expected_counts:
                raise ValueError(
                    f"Row {row_idx}: unknown or disallowed split '{raw_split}'. "
                    f"Expected one of: {list(expected_counts.keys())}"
                )
            split_counts[raw_split] += 1

            # Determine and validate image ID uniqueness
            raw_id = (row.get(id_col) if id_col else None)
            if not raw_id:
                img_path_str = (row.get(img_col) or "").strip()
                img_id = Path(img_path_str).name
            else:
                img_id = str(raw_id).strip()

            if not img_id:
                raise ValueError(f"Row {row_idx}: empty image ID")
            if img_id in seen_image_ids:
                raise ValueError(f"Row {row_idx}: duplicate imageID '{img_id}' encountered")
            seen_image_ids.add(img_id)

            # Validate image path: must be relative, bounded inside dataset root, and exist
            raw_img_rel = (row.get(img_col) or "").strip()
            if not raw_img_rel:
                raise ValueError(f"Row {row_idx}: missing image path")
            img_rel = Path(raw_img_rel)
            if img_rel.is_absolute():
                raise ValueError(f"Row {row_idx}: absolute image path disallowed: {raw_img_rel}")

            resolved_img = (dataset_root / img_rel).resolve()
            if not resolved_img.is_relative_to(dataset_root_resolved):
                raise ValueError(
                    f"Row {row_idx}: image path escapes dataset root: {raw_img_rel}"
                )
            if not resolved_img.is_file():
                raise FileNotFoundError(
                    f"Row {row_idx}: referenced image file missing: {resolved_img}"
                )

            # Validate label path: use explicit column or YOLO standard convention
            if lbl_col and (row.get(lbl_col) or "").strip():
                raw_lbl_rel = (row.get(lbl_col) or "").strip()
                lbl_rel = Path(raw_lbl_rel)
            else:
                # Derive label path by substituting 'images' with 'labels' and suffix with .txt
                parts = list(img_rel.parts)
                if "images" in parts:
                    idx = parts.index("images")
                    parts[idx] = "labels"
                lbl_rel = Path(*parts).with_suffix(".txt")

            if lbl_rel.is_absolute():
                raise ValueError(f"Row {row_idx}: absolute label path disallowed: {lbl_rel}")

            resolved_lbl = (dataset_root / lbl_rel).resolve()
            if not resolved_lbl.is_relative_to(dataset_root_resolved):
                raise ValueError(
                    f"Row {row_idx}: label path escapes dataset root: {lbl_rel}"
                )
            if not resolved_lbl.is_file():
                raise FileNotFoundError(
                    f"Row {row_idx}: referenced label file missing: {resolved_lbl}"
                )

    if split_counts != expected_counts:
        raise ValueError(
            f"Manifest split counts mismatch: expected {expected_counts}, got {split_counts}"
        )

    expected_total = sum(expected_counts.values())
    if row_count != expected_total:
        raise ValueError(
            f"Manifest total row count mismatch: expected {expected_total}, got {row_count}"
        )

    return {
        "manifest_path": manifest_path,
        "manifest_sha": actual_sha,
        "split_counts": split_counts,
        "total_rows": row_count,
        "unique_images": len(seen_image_ids),
    }


def validate_dataset(
    dataset_dir: Path,
    expected_manifest_sha: str | None = None,
    expected_split_counts: dict[str, int] | None = None,
    require_summary: bool = True,
) -> dict[str, Any]:
    """Validate dataset structure, data.yaml, manifest CSV digest, and summary JSON match."""
    dataset_root = dataset_dir.resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    data_yaml = dataset_root / "data.yaml"
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset missing data.yaml: {data_yaml}")

    manifest_csv = dataset_root / "reports" / "split_manifest.csv"
    if not manifest_csv.is_file():
        manifest_csv = dataset_root / "manifest.csv"
    if not manifest_csv.is_file():
        csv_files = list(dataset_root.glob("*.csv"))
        matched_csv = None
        if expected_manifest_sha:
            for candidate in csv_files:
                if sha256_file(candidate).lower() == expected_manifest_sha.lower():
                    matched_csv = candidate
                    break
        if matched_csv:
            manifest_csv = matched_csv
        elif len(csv_files) == 1:
            manifest_csv = csv_files[0]
        else:
            raise FileNotFoundError(f"Dataset missing manifest.csv in {dataset_dir}")

    source_manifest = dataset_root / "manifest.json"
    source_sha = sha256_file(source_manifest) if source_manifest.is_file() else None
    if source_sha:
        if source_sha != (expected_manifest_sha or FROZEN_MANIFEST_SHA256):
            raise ValueError("Frozen dataset manifest.json SHA256 mismatch")
        expected_csv_sha = FROZEN_SPLIT_CSV_SHA256
    else:
        expected_csv_sha = expected_manifest_sha

    manifest_meta = validate_manifest(
        manifest_csv,
        dataset_root=dataset_root,
        expected_sha=expected_csv_sha,
        expected_counts=expected_split_counts,
    )

    # Validate summary.json if present or required
    summary_path = dataset_root / "summary.json"
    summary_data = None
    if summary_path.is_file():
        summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
        summary_manifest_sha = (
            summary_data.get("manifest_digest")
            or summary_data.get("manifest_sha256")
            or summary_data.get("manifest_sha")
            or summary_data.get("csv_sha256")
            or summary_data.get("manifest_hash")
            or summary_data.get("sha256")
        )
        if summary_manifest_sha and summary_manifest_sha.lower() != (source_sha or manifest_meta["manifest_sha"]).lower():
            raise ValueError(
                f"Summary manifest digest mismatch: summary specifies {summary_manifest_sha}, "
                f"manifest actual is {manifest_meta['manifest_sha']}"
            )
        # Check split counts recorded in summary if available
        summary_splits = summary_data.get("splits") or summary_data.get("split_counts")
        if isinstance(summary_splits, dict):
            target_counts = summary_splits.get("combined", summary_splits)
            if isinstance(target_counts, dict):
                for split_key, expected_n in manifest_meta["split_counts"].items():
                    if split_key in target_counts and target_counts[split_key] != expected_n:
                        raise ValueError(
                            f"Summary split count for '{split_key}' ({target_counts[split_key]}) "
                            f"differs from manifest count ({expected_n})"
                        )
    elif require_summary:
        raise FileNotFoundError(f"Missing required summary.json in {dataset_dir}")

    return {
        "dataset_root": dataset_root,
        "data_yaml": data_yaml,
        "manifest_path": manifest_csv,
        "manifest_sha": manifest_meta["manifest_sha"],
        "dataset_manifest_sha": source_sha,
        "split_counts": manifest_meta["split_counts"],
        "total_rows": manifest_meta["total_rows"],
        "unique_images": manifest_meta["unique_images"],
        "summary_data": summary_data,
    }


def get_training_settings(
    data_yaml: Path,
    epochs: int,
    batch: int,
    imgsz: int,
    device: str,
    project_dir: Path,
    run_name: str,
) -> dict[str, Any]:
    """Assemble Ultralytics YOLO training settings for head detector experiment.

    Enforces:
    - single_cls=True to collapse hat/person classes into unified head class at runtime
    - workers=0, torch threads 4
    - optimizer=AdamW, lr0=0.001
    - patience=0 (early stopping disabled)
    - amp=False
    - save_period=1 (save checkpoint each epoch)
    - modest augmentations (mosaic=0.5, fliplr=0.5, no mixup or copy_paste)
    - val=True, seed=42, deterministic=True, plots=False
    - no test split evaluation
    """
    return dict(
        data=str(data_yaml),
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=str(device),
        workers=0,
        single_cls=True,
        optimizer="AdamW",
        lr0=0.001,
        patience=0,
        amp=False,
        save=True,
        save_period=1,
        val=True,
        seed=42,
        deterministic=True,
        plots=False,
        project=str(project_dir),
        name=run_name,
        exist_ok=False,
        cache=False,
        # Modest augmentations
        mosaic=0.5,
        mixup=0.0,
        copy_paste=0.0,
        degrees=0.0,
        translate=0.1,
        scale=0.2,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.4,
    )


def verify_trained_head_model(loaded_model: Any, checkpoint_path: Path) -> dict[int, str]:
    """Verify that a trained head detector has nc=1 (single class).

    Fails with RuntimeError if the model is not nc=1. Returns model names dict.
    """
    raw_names = getattr(loaded_model, "names", None)
    if raw_names is None and hasattr(loaded_model, "model"):
        raw_names = getattr(loaded_model.model, "names", None)

    names_dict: dict[int, str] = {}
    if isinstance(raw_names, (list, tuple)):
        names_dict = {i: str(v).strip() for i, v in enumerate(raw_names)}
    elif isinstance(raw_names, dict):
        names_dict = {int(k): str(v).strip() for k, v in raw_names.items()}

    nc = len(names_dict)
    if nc != 1:
        # Also check model.nc attribute if names dict is irregular
        inner_model = getattr(loaded_model, "model", None)
        inner_nc = getattr(inner_model, "nc", None) if inner_model else None
        raise RuntimeError(
            f"Trained model ontology check failed for {checkpoint_path}: "
            f"expected single_cls nc=1, but got nc={nc} (inner_nc={inner_nc}, names={names_dict})."
        )
    return names_dict


def execute_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    """Perform pure preflight validation without importing YOLO, loading GPU, or writing outputs."""
    check_output_dir(args.output)
    ds_meta = validate_dataset(args.dataset)

    weights_info: dict[str, dict[str, Any]] = {}
    planned_settings: dict[str, dict[str, Any]] = {}
    for m in args.models:
        w_path, w_sha = validate_source_weight(m)
        weights_info[m] = {"path": str(w_path), "sha256": w_sha}
        planned_settings[m] = get_training_settings(
            data_yaml=ds_meta["data_yaml"],
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            project_dir=args.output,
            run_name=m,
        )

    plan = {
        "status": "dry_run_success",
        "output": str(args.output.resolve()),
        "dataset": str(ds_meta["dataset_root"]),
        "dataYaml": str(ds_meta["data_yaml"]),
        "manifestPath": str(ds_meta["manifest_path"]),
        "manifestSha256": ds_meta["manifest_sha"],
        "splitCounts": ds_meta["split_counts"],
        "totalRows": ds_meta["total_rows"],
        "models": args.models,
        "sourceWeights": weights_info,
        "plannedSettings": planned_settings,
        "approximateAnnotationWarning": APPROXIMATE_ANNOTATION_WARNING,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }

    print("[DRY-RUN] Head Detector Experiment Plan:")
    print(f"  Output Directory : {plan['output']} (validated not exists)")
    print(f"  Dataset Root     : {plan['dataset']}")
    print(f"  Manifest SHA256  : {plan['manifestSha256']}")
    print(f"  Split Counts     : {plan['splitCounts']} (total: {plan['totalRows']})")
    print(f"  Models to Train  : {args.models}")
    for m in args.models:
        print(f"    - {m} generic base: {weights_info[m]['path']} (SHA: {weights_info[m]['sha256']})")
        print(f"      single_cls: {planned_settings[m]['single_cls']}, epochs: {planned_settings[m]['epochs']}, batch: {planned_settings[m]['batch']}")
    print(f"  Warning          : {APPROXIMATE_ANNOTATION_WARNING}")
    print("[DRY-RUN] Preflight validation passed successfully. No files written.")
    return plan


def train_head_detectors(args: argparse.Namespace) -> None:
    """Execute paired head-detector training workflow with full GPU lock and telemetry."""
    # Preflight check output directory and dataset BEFORE any output writes
    output_dir = check_output_dir(args.output)
    ds_meta = validate_dataset(args.dataset)
    manifest_sha = ds_meta["manifest_sha"]

    # Validate generic source weights for all requested models
    model_sources: dict[str, tuple[Path, str]] = {}
    for m in args.models:
        model_sources[m] = validate_source_weight(m)

    # Configure threading and configuration directory
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "backend" / "ultralytics-settings"))

    lease = None
    if acquire_gpu_workflow is not None:
        lease = acquire_gpu_workflow()
    else:
        print("Warning: acquire_gpu_workflow unavailable; proceeding without exclusive lock.", flush=True)

    try:
        import torch
        torch.set_num_threads(4)
        # Match the stable configuration used after this machine's cuDNN failures.
        torch.backends.cudnn.enabled = False
        from scripts.train_expansion_v4 import windows_keepawake
        from ultralytics import YOLO

        # Re-check output directory right before writing
        check_output_dir(output_dir)
        output_dir.mkdir(parents=True, exist_ok=False)

        # Initialize experiment progress.json
        first_model = args.models[0]
        progress_path = output_dir / "progress.json"
        experiment_summary_path = output_dir / "summary.json"
        initial_progress = {
            "state": "starting",
            "model": first_model,
            "epoch": 0,
            "total": args.epochs,
            "batchIndex": 0,
            "batchTotal": None,
            "updatedAt": datetime.now(timezone.utc).isoformat(),
            "manifestSHA": manifest_sha,
            "sourceManifestSha": manifest_sha,
            "sourceWeightSHA": model_sources[first_model][1],
            "sourceWeightsSha": model_sources[first_model][1],
            "dataset": str(ds_meta["dataset_root"]),
            "approximateAnnotationWarning": APPROXIMATE_ANNOTATION_WARNING,
        }
        atomic_json(progress_path, initial_progress)

        model_summaries: dict[str, Any] = {}

        for model_idx, model_key in enumerate(args.models):
            weights_path, weights_sha = model_sources[model_key]
            model_run_dir = output_dir / model_key
            now_iso = datetime.now(timezone.utc).isoformat()
            print(f"[{now_iso}] Starting head detector training for {model_key} -> {model_run_dir}", flush=True)

            atomic_json(progress_path, {
                "state": "training",
                "model": model_key,
                "epoch": 0,
                "total": args.epochs,
                "batchIndex": 0,
                "batchTotal": None,
                "updatedAt": now_iso,
                "manifestSHA": manifest_sha,
                "sourceManifestSha": manifest_sha,
                "sourceWeightSHA": weights_sha,
                "sourceWeightsSha": weights_sha,
            })

            # Load generic pretraining base
            model = YOLO(str(weights_path))
            batch_counter = [0]

            def on_train_epoch_start(trainer: Any) -> None:
                batch_counter[0] = 0

            # Batch telemetry callback
            def on_train_batch_end(trainer: Any) -> None:
                try:
                    curr_ep = int(getattr(trainer, "epoch", 0)) + 1
                    tot_ep = int(getattr(trainer, "epochs", args.epochs))
                    train_loader = getattr(trainer, "train_loader", None)
                    batch_tot = len(train_loader) if train_loader is not None else None
                    batch_counter[0] += 1
                    batch_idx_val = batch_counter[0]

                    atomic_json(progress_path, {
                        "state": "training",
                        "model": model_key,
                        "epoch": curr_ep,
                        "total": tot_ep,
                        "batchIndex": batch_idx_val,
                        "batchTotal": batch_tot,
                        "updatedAt": datetime.now(timezone.utc).isoformat(),
                        "manifestSHA": manifest_sha,
                        "sourceManifestSha": manifest_sha,
                        "sourceWeightSHA": weights_sha,
                        "sourceWeightsSha": weights_sha,
                    })
                except Exception:
                    pass

            # Epoch telemetry callback
            def on_fit_epoch_end(trainer: Any) -> None:
                try:
                    curr_ep = int(getattr(trainer, "epoch", 0)) + 1
                    tot_ep = int(getattr(trainer, "epochs", args.epochs))
                    train_loader = getattr(trainer, "train_loader", None)
                    batch_tot = len(train_loader) if train_loader is not None else None
                    raw_metrics = getattr(trainer, "metrics", {})
                    metrics_clean = {k: float(v) for k, v in raw_metrics.items()} if isinstance(raw_metrics, dict) else {}

                    atomic_json(progress_path, {
                        "state": "training",
                        "model": model_key,
                        "epoch": curr_ep,
                        "total": tot_ep,
                        "batchIndex": batch_tot,
                        "batchTotal": batch_tot,
                        "updatedAt": datetime.now(timezone.utc).isoformat(),
                        "manifestSHA": manifest_sha,
                        "sourceManifestSha": manifest_sha,
                        "sourceWeightSHA": weights_sha,
                        "sourceWeightsSha": weights_sha,
                        "metrics": metrics_clean,
                    })
                    model_run_dir.mkdir(parents=True, exist_ok=True)
                    atomic_json(model_run_dir / "status.json", {
                        "model": model_key,
                        "state": "training",
                        "epoch": curr_ep,
                        "epochs": tot_ep,
                        "metrics": metrics_clean,
                        "updatedAt": datetime.now(timezone.utc).isoformat(),
                    })
                except Exception:
                    pass

            model.add_callback("on_train_epoch_start", on_train_epoch_start)
            model.add_callback("on_train_batch_end", on_train_batch_end)
            model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

            settings = get_training_settings(
                data_yaml=ds_meta["data_yaml"],
                epochs=args.epochs,
                batch=args.batch,
                imgsz=args.imgsz,
                device=args.device,
                project_dir=output_dir,
                run_name=model_key,
            )

            # Train model with single_cls=True
            with windows_keepawake():
                model.train(**settings)

            # Resolve actual save directory
            save_dir = Path(model.trainer.save_dir) if hasattr(model, "trainer") and hasattr(model.trainer, "save_dir") else model_run_dir
            best_pt = save_dir / "weights" / "best.pt"
            last_pt = save_dir / "weights" / "last.pt"

            if not best_pt.is_file() or not last_pt.is_file():
                raise RuntimeError(
                    f"Training for {model_key} completed without producing expected checkpoints: "
                    f"best={best_pt.is_file()}, last={last_pt.is_file()}"
                )

            # Post-training check: Load trained model and fail if nc != 1
            trained_eval_model = YOLO(str(best_pt))
            model_names = verify_trained_head_model(trained_eval_model, best_pt)

            best_sha = sha256_file(best_pt)
            last_sha = sha256_file(last_pt)
            epochs_completed = int(model.trainer.epoch + 1) if hasattr(model, "trainer") else args.epochs

            # Integrity check on source weights and manifest
            if sha256_file(weights_path) != weights_sha:
                raise RuntimeError(f"Source generic weight was modified during training: {weights_path}")
            if sha256_file(ds_meta["manifest_path"]) != manifest_sha:
                raise RuntimeError(f"Dataset manifest was modified during training: {ds_meta['manifest_path']}")

            actual_trainer_args = vars(model.trainer.args) if hasattr(model, "trainer") and hasattr(model.trainer, "args") else settings

            per_model_summary = {
                "model": model_key,
                "nc": len(model_names),
                "modelNames": model_names,
                "bestWeights": str(best_pt.resolve()),
                "bestWeightsSha256": best_sha,
                "lastWeights": str(last_pt.resolve()),
                "lastWeightsSha256": last_sha,
                "sourceWeights": str(weights_path.resolve()),
                "sourceWeightsSha256": weights_sha,
                "dataset": str(ds_meta["dataset_root"]),
                "datasetManifestSha256": manifest_sha,
                "approximateAnnotationWarning": APPROXIMATE_ANNOTATION_WARNING,
                "epochsCompleted": epochs_completed,
                "totalEpochs": args.epochs,
                "exactArgs": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "trainingSettings": actual_trainer_args,
                "environment": {
                    "python": platform.python_version(),
                    "torch": torch.__version__,
                    "ultralytics": getattr(sys.modules.get("ultralytics"), "__version__", None),
                    "cuda": getattr(torch.version, "cuda", None),
                    "cudnnEnabled": torch.backends.cudnn.enabled,
                    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                },
                "completedAt": datetime.now(timezone.utc).isoformat(),
            }

            atomic_json(save_dir / "summary.json", per_model_summary)
            atomic_json(model_run_dir / "status.json", {
                "model": model_key,
                "state": "completed",
                "epoch": epochs_completed,
                "epochs": args.epochs,
                "updatedAt": datetime.now(timezone.utc).isoformat(),
            })

            model_summaries[model_key] = per_model_summary

        # Final experiment-level summary and progress status
        overall_summary = {
            "experiment": output_dir.name,
            "outputDir": str(output_dir.resolve()),
            "dataset": str(ds_meta["dataset_root"]),
            "datasetManifestSha256": manifest_sha,
            "approximateAnnotationWarning": APPROXIMATE_ANNOTATION_WARNING,
            "models": model_summaries,
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "completed": True,
            "completedAt": datetime.now(timezone.utc).isoformat(),
        }
        atomic_json(experiment_summary_path, overall_summary)

        atomic_json(progress_path, {
            "state": "completed",
            "model": args.models[-1],
            "epoch": args.epochs,
            "total": args.epochs,
            "batchIndex": None,
            "batchTotal": None,
            "updatedAt": datetime.now(timezone.utc).isoformat(),
            "manifestSHA": manifest_sha,
            "sourceManifestSha": manifest_sha,
            "sourceWeightSHA": model_sources[args.models[-1]][1],
            "sourceWeightsSha": model_sources[args.models[-1]][1],
            "completed": True,
        })
        print(f"[{datetime.now(timezone.utc).isoformat()}] Head detector paired workflow complete at {output_dir}", flush=True)

    except BaseException as exc:
        with contextlib.suppress(Exception):
            atomic_json(output_dir / "progress.json", {
                "state": "failed",
                "error": str(exc),
                "updatedAt": datetime.now(timezone.utc).isoformat(),
            })
        raise
    finally:
        if lease is not None:
            with contextlib.suppress(Exception):
                lease.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and validate CLI arguments for head detector training workflow."""
    parser = argparse.ArgumentParser(
        description="Offline paired head-localization research workflow using Ultralytics YOLO with single_cls=True."
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New experiment output directory (must NOT exist).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help=f"Dataset root directory containing data.yaml, manifest.csv, summary.json (default: {DEFAULT_DATASET}).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=12,
        help="Number of training epochs (default: 12).",
    )
    parser.add_argument(
        "--device",
        default="0",
        help="CUDA device index or 'cpu' (default: 0).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=8,
        help="Batch size (default: 8).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Image input resolution (default: 640).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["yolov8", "yolo11"],
        help="Model architectures to train (choices: yolov8, yolo11; default: both).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate plans, paths, and manifests without importing YOLO, loading GPU, or executing training.",
    )

    args = parser.parse_args(argv)

    # Normalize models list (accept comma-separated or space-separated items)
    normalized_models: list[str] = []
    for item in args.models:
        for piece in str(item).split(","):
            p = piece.strip().lower()
            if p:
                if p not in ("yolov8", "yolo11"):
                    parser.error(f"Invalid model choice '{p}'. Allowed choices: yolov8, yolo11.")
                if p not in normalized_models:
                    normalized_models.append(p)

    if not normalized_models:
        parser.error("At least one model must be specified in --models.")
    args.models = normalized_models

    if args.epochs < 1:
        parser.error("--epochs must be >= 1")
    if args.batch < 1:
        parser.error("--batch must be >= 1")
    if args.imgsz < 32:
        parser.error("--imgsz must be >= 32")

    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.dry_run:
        execute_dry_run(args)
    else:
        train_head_detectors(args)


if __name__ == "__main__":
    main()
