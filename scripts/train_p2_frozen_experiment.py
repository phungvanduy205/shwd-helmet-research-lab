"""Train an inactive P2 candidate; never infer on Test or activate a checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def output_path(root: Path, name: str) -> Path:
    if not name or Path(name).name != name or any(char in name for char in ("/", "\\", " ")):
        raise ValueError("run name must be a single path-safe folder")
    destination = (root / "runs" / name).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    return destination


def validate_catalog(rows: list[dict], root: Path, verify_files: bool = True) -> dict:
    if not isinstance(rows, list) or not rows:
        raise ValueError("manifest rows are required")
    seen_ids, hash_splits = set(), {}
    counts = {split: 0 for split in ("train", "val", "test")}
    for row in rows:
        split = row.get("split")
        if split not in counts:
            raise ValueError("invalid split")
        item_id = row.get("id")
        if not item_id or item_id in seen_ids:
            raise ValueError("duplicate or missing id")
        seen_ids.add(item_id)
        image = (root / row["image"]).resolve()
        label = (root / row["label"]).resolve()
        if not image.is_relative_to(root.resolve()) or not label.is_relative_to(root.resolve()):
            raise ValueError("manifest path escapes dataset")
        if not image.is_relative_to((root / "images" / split).resolve()) or not label.is_relative_to((root / "labels" / split).resolve()):
            raise ValueError("manifest file crosses its declared split directory")
        if split != "test" and verify_files:
            if not image.is_file() or not label.is_file():
                raise FileNotFoundError("train/val image or label missing")
            if sha(image) != row.get("sha256") or sha(label) != row.get("label_sha256"):
                raise ValueError("train/val bytes differ from manifest")
        image_hash = row.get("sha256")
        if image_hash in hash_splits and hash_splits[image_hash] != split:
            raise ValueError("cross-split image hash overlap")
        hash_splits[image_hash] = split
        counts[split] += 1
    if not all(counts.values()):
        raise ValueError("train, val and test are all required")
    return {"splitCounts": counts, "manifestRows": len(rows)}


def training_options(data_path: Path, output: Path, epochs: int = 30) -> dict:
    if epochs < 1 or epochs > 100:
        raise ValueError("epochs must be in 1..100")
    return {"data": str(data_path), "project": str(output.parent), "name": output.name,
            "epochs": epochs, "batch": 4, "imgsz": 640, "device": "0", "workers": 0,
            "optimizer": "AdamW", "lr0": 0.001, "lrf": .1, "cos_lr": True, "mosaic": 0.0,
            "copy_paste": 0.0, "mixup": 0.0, "close_mosaic": 0, "max_det": 400,
            "split": "val", "resume": False, "exist_ok": True, "save": True,
            "save_period": 5, "cache": False, "seed": 42, "deterministic": True,
            "patience": 10, "plots": False, "scale": .3, "translate": .05,
            "warmup_epochs": 2.0, "warmup_bias_lr": .01, "verbose": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    dataset = args.dataset.resolve()
    manifest_path = dataset / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    rows = json.loads(manifest_path.read_text(encoding="utf-8"))
    output = output_path(ROOT, args.name)
    catalog = validate_catalog(rows, dataset)
    frozen_dataset = ROOT / "datasets/shwd_reviewed_v11"
    original_rows = json.loads((frozen_dataset / "manifest.json").read_text(encoding="utf-8"))
    signatures = lambda items: {row["id"]: (row["split"], row["sha256"], row["label_sha256"])
                               for row in items if row["split"] in ("val", "test")}
    if signatures(rows) != signatures(original_rows):
        raise ValueError("candidate Val/Test must match the original frozen catalogue")
    options = training_options(output / "data.yaml", output, args.epochs)
    metadata = {"candidate": True, "architecture": "yolov8-p2", "dataset": {"root": str(dataset),
                "manifestSha256": sha(manifest_path), **catalog}, "training": options,
                "servingChanged": False}
    if args.dry_run:
        print(json.dumps(metadata, indent=2))
        return
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "backend/ultralytics-settings"))
    import torch
    torch.set_num_threads(4)
    from ultralytics import YOLO
    import ultralytics
    output.mkdir(parents=True)
    import yaml
    # Generate a train/val-only configuration instead of trusting a caller's
    # YAML to map validation to an unintended split. Test has no runtime path.
    (output / "data.yaml").write_text(yaml.safe_dump({"path": str(dataset),
        "train": "images/train", "val": "images/val", "names": {0: "hat", 1: "person"}, "nc": 2}, sort_keys=False), encoding="utf-8")
    active_path = ROOT / "backend/models/active.json"
    model_yaml = Path(ultralytics.__file__).resolve().parent / "cfg/models/v8/yolov8-p2.yaml"
    protected = {str(path): sha(path) for path in (manifest_path, active_path,
                  frozen_dataset / "manifest.json", ROOT / "yolov8n.pt", model_yaml, output / "data.yaml")}
    metadata.update(status="starting", createdAt=datetime.now(timezone.utc).isoformat(),
                    sourceHashes=protected, testEvaluated=False, accepted=False)
    def save():
        (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    save()
    model = YOLO(str(model_yaml))
    model.load(str(ROOT / "yolov8n.pt"))
    def progress(trainer):
        metadata.update(status="training", epoch=trainer.epoch + 1,
                        updatedAt=datetime.now(timezone.utc).isoformat())
        save()
        print(json.dumps({"epoch": trainer.epoch + 1, "epochs": args.epochs,
                          "metrics": {k: float(v) for k, v in trainer.metrics.items()}}), flush=True)
    model.add_callback("on_fit_epoch_end", progress)
    try:
        model.train(**options)
        best = output / "weights/best.pt"
        for path, digest in protected.items():
            if sha(Path(path)) != digest:
                raise ValueError(f"protected input changed: {path}")
        metadata.update(status="completed", completed=True, weights=str(best), weightsSha256=sha(best),
                        completedAt=datetime.now(timezone.utc).isoformat())
    except BaseException as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
