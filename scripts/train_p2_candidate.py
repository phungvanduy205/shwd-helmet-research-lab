"""Train an isolated YOLOv8-P2 small-head candidate without serving activation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_MANIFEST = "e0e113339f073afc66d30fed2564217ef0bd9754ade65d0c2c0a6caae49833df"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets/shwd_reviewed_v13_corrected_candidate")
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.name or Path(args.name).name != args.name or any(c in args.name for c in "\\/ "):
        parser.error("name must be a single path-safe folder name")
    if args.epochs < 1 or args.batch < 1 or args.imgsz < 32 or args.imgsz % 32:
        parser.error("epochs/batch must be positive and imgsz must be a multiple of 32")
    if args.workers < 0:
        parser.error("workers cannot be negative")
    return args


def validate_dataset(dataset: Path) -> dict:
    dataset = dataset.resolve()
    manifest = dataset / "manifest.json"
    data_yaml = dataset / "data.yaml"
    if not manifest.is_file() or not data_yaml.is_file():
        raise FileNotFoundError(f"Incomplete dataset: {dataset}")
    manifest_sha = sha256_file(manifest)
    if manifest_sha != EXPECTED_MANIFEST:
        raise ValueError(f"Unexpected dataset manifest SHA256: {manifest_sha}")
    required = []
    for split in ("train", "val", "test"):
        image_dir = dataset / "images" / split
        label_dir = dataset / "labels" / split
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(f"Missing {split} image/label directory")
        images = sorted([*image_dir.glob("*.jpg"), *image_dir.glob("*.jpeg"), *image_dir.glob("*.png")])
        labels = {p.stem for p in label_dir.glob("*.txt")}
        if not images or any(p.stem not in labels for p in images):
            raise ValueError(f"Unpaired or empty {split} split")
        required.append((split, len(images)))
    return {"root": str(dataset), "manifestSha256": manifest_sha, "splitCounts": dict(required)}


def build_metadata(args: argparse.Namespace, dataset_info: dict, output: Path) -> dict:
    return {
        "candidate": True,
        "architecture": "yolov8-p2",
        "sourceWeights": "yolov8n.pt",
        "dataset": dataset_info,
        "training": {
            "epochs": args.epochs,
            "batch": args.batch,
            "imgsz": args.imgsz,
            "device": args.device,
            "workers": args.workers,
            "seed": 42,
            "splitPolicy": "train-only fitting; val monitoring; test held out until explicit evaluation",
            "maxDet": 400,
            "cache": False,
        },
        "runDir": str(output),
        "servingChanged": False,
        "createdAt": datetime.now(timezone.utc).isoformat(),
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    dataset_info = validate_dataset(args.dataset)
    output = (ROOT / "runs" / args.name).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {output}")
    metadata = build_metadata(args, dataset_info, output)
    if args.dry_run:
        print(json.dumps(metadata, indent=2, ensure_ascii=False))
        return

    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "backend/ultralytics-settings"))
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    import yaml
    from ultralytics import YOLO
    import ultralytics

    output.mkdir(parents=True)
    data_path = output / "data.yaml"
    data_path.write_text(yaml.safe_dump({
        "path": str(args.dataset.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "hat", 1: "person"},
        "nc": 2,
    }, sort_keys=False), encoding="utf-8")
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    model_yaml = Path(ultralytics.__file__).resolve().parent / "cfg" / "models" / "v8" / "yolov8-p2.yaml"
    if not model_yaml.is_file():
        raise FileNotFoundError(f"Installed YOLOv8-P2 configuration not found: {model_yaml}")
    model = YOLO(str(model_yaml))
    model.load(str(ROOT / "yolov8n.pt"))
    model.train(
        data=str(data_path), epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
        device=args.device, workers=args.workers, seed=42, deterministic=True,
        optimizer="AdamW", lr0=0.0001, lrf=0.1, cos_lr=True, patience=args.epochs,
        cache=False, project=str(ROOT / "runs"), name=args.name, exist_ok=True,
        save=True, save_period=1, plots=True, val=True, split="val", max_det=400,
        mosaic=0.0, copy_paste=0.0, mixup=0.0, close_mosaic=0,
    )
    evaluation = {}
    for split in ("val", "test"):
        metrics = model.val(
            data=str(data_path), split=split, imgsz=args.imgsz, batch=args.batch,
            device=args.device, workers=args.workers, conf=0.001, iou=0.7,
            max_det=400, plots=True, project=str(output / "evaluation"),
            name=split, exist_ok=False,
        )
        per_class = {}
        for position, class_index in enumerate(metrics.box.ap_class_index):
            precision, recall, map50, map5095 = metrics.box.class_result(position)
            per_class[("hat", "person")[int(class_index)]] = {
                "precision": float(precision), "recall": float(recall),
                "map50": float(map50), "map5095": float(map5095),
            }
        evaluation[split] = {
            "perClass": per_class, "map50": float(metrics.box.map50),
            "map5095": float(metrics.box.map),
            "speedMs": {key: float(value) for key, value in metrics.speed.items()},
        }
    metadata.update({
        "completed": True,
        "completedAt": datetime.now(timezone.utc).isoformat(),
        "weights": str(output / "weights" / "best.pt"),
        "weightsSha256": sha256_file(output / "weights" / "best.pt"),
        "evaluation": evaluation,
    })
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
