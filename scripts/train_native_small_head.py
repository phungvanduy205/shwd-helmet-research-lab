"""Offline CLI to train a separate supervised CLIP-feature binary head on native small bounding boxes.

Combines:
1. Original train cached features (runs/supervised_head_v6_20261022)
2. Prior train-resolution features (runs/size_aware_head_20261029)
3. Newly encoded native small train crops (shorter side in [5, 40] image px)

Validation:
Threshold selected strictly on original VAL plus native-small VAL.
Native VAL serves as a diagnostic, not an independent Test.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.helmet_verifier import stream_sha256
from backend.supervised_head import (
    FEATURE_DIM,
    TARGET_CLASSES,
    compute_binary_metrics,
    load_clip_encoder,
    predict_prob,
    sanitize_box,
    validate_head_params,
    yolo_to_xyxy,
)
from scripts.train_supervised_head import (
    atomic_json,
    gpu_lease,
    normalize_device,
    resolve_bounded_path,
    train_logistic_head,
)


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file using streaming."""
    return stream_sha256(path)


def load_manifest_records(
    manifest_path: Path,
    dataset_root: Path,
) -> tuple[dict[str, list[dict[str, str]]], str]:
    """Parse ONLY train and val rows from split manifest CSV, strictly verifying split boundaries."""
    manifest_path = manifest_path.resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    manifest_sha = sha256_file(manifest_path)
    by_split: dict[str, list[dict[str, str]]] = {"train": [], "val": []}
    seen_ids: set[str] = set()
    seen_images: set[str] = set()

    with manifest_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"id", "split", "output_image", "output_label"}
        fieldnames = set(reader.fieldnames or [])
        if not required.issubset(fieldnames):
            raise ValueError(f"Manifest missing required columns: {required - fieldnames}")

        for row_idx, row in enumerate(reader, start=1):
            split = row.get("split", "").strip().lower()
            if split not in ("train", "val"):
                # Parse ONLY train/val labels from dataset (never Test)
                continue

            item_id = row.get("id", "").strip()
            if not item_id:
                raise ValueError(f"Manifest row {row_idx} has empty id")
            if item_id in seen_ids:
                raise ValueError(f"Duplicate ID in manifest: '{item_id}' (row {row_idx})")
            seen_ids.add(item_id)

            out_img = row.get("output_image", "").strip()
            out_lbl = row.get("output_label", "").strip()
            if not out_img or not out_lbl:
                raise ValueError(f"Empty image/label in manifest row {row_idx}")

            if out_img in seen_images:
                raise ValueError(f"Duplicate source image in manifest: '{out_img}' (row {row_idx})")
            seen_images.add(out_img)

            # Prevent split directory boundary crossing
            other_splits = {"train", "val", "test"} - {split}
            img_parts = Path(out_img).parent.parts
            lbl_parts = Path(out_lbl).parent.parts
            for part in img_parts:
                if part.lower() in other_splits:
                    raise ValueError(
                        f"Path crosses split directory: image '{out_img}' belongs to '{part}' "
                        f"directory but row split is '{split}'"
                    )
            for part in lbl_parts:
                if part.lower() in other_splits:
                    raise ValueError(
                        f"Path crosses split directory: label '{out_lbl}' belongs to '{part}' "
                        f"directory but row split is '{split}'"
                    )

            # Resolve bounded paths and verify file existence
            img_path = resolve_bounded_path(dataset_root, out_img)
            lbl_path = resolve_bounded_path(dataset_root, out_lbl)
            if not img_path.is_file():
                raise FileNotFoundError(f"Source image not found: {img_path}")
            if not lbl_path.is_file():
                raise FileNotFoundError(f"Source label not found: {lbl_path}")

            by_split[split].append({
                "id": item_id,
                "split": split,
                "output_image": out_img,
                "output_label": out_lbl,
            })

    return by_split, manifest_sha


def extract_native_small_crops(
    by_split: dict[str, list[dict[str, str]]],
    dataset_root: Path,
    seed: int = 42,
    train_per_class: int = 800,
    val_per_class: int = 300,
    min_side_px: float = 5.0,
    max_side_px: float = 40.0,
    crop_expansion: float = 0.12,
) -> dict[str, list[dict[str, Any]]]:
    """Parse train/val labels, filter boxes with shorter side in [5, 40] px, and sample balanced crops."""
    selected_by_split: dict[str, list[dict[str, Any]]] = {}

    for split in ("train", "val"):
        items = sorted(by_split.get(split, []), key=lambda x: x["id"])
        pool: dict[int, list[dict[str, Any]]] = {0: [], 1: []}

        for item in items:
            img_path = resolve_bounded_path(dataset_root, item["output_image"])
            lbl_path = resolve_bounded_path(dataset_root, item["output_label"])

            # Verify no cross-split path traversal
            other_splits = {"train", "val", "test"} - {split}
            if any(part.lower() in other_splits for part in img_path.parts):
                raise ValueError(f"Split path traversal detected in image: {img_path}")
            if any(part.lower() in other_splits for part in lbl_path.parts):
                raise ValueError(f"Split path traversal detected in label: {lbl_path}")

            with Image.open(img_path) as im:
                img_w, img_h = im.size

            lines = [l.strip() for l in lbl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            candidates_by_class: dict[int, list[dict[str, Any]]] = {0: [], 1: []}

            for line_idx, line in enumerate(lines):
                parts = line.split()
                if len(parts) < 5:
                    continue

                # Hard binary integer labels only
                if parts[0] not in ("0", "1"):
                    continue
                cid = int(parts[0])

                try:
                    xc = float(parts[1])
                    yc = float(parts[2])
                    bw = float(parts[3])
                    bh = float(parts[4])
                except ValueError:
                    continue

                if not (math.isfinite(xc) and math.isfinite(yc) and math.isfinite(bw) and math.isfinite(bh)):
                    continue

                # Bounded normalized coords [0, 1]
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                    continue

                norm_x1 = xc - bw / 2.0
                norm_y1 = yc - bh / 2.0
                norm_x2 = xc + bw / 2.0
                norm_y2 = yc + bh / 2.0

                # Bounded within [0, 1] allowing slight numerical tolerance
                if norm_x1 < -1e-4 or norm_y1 < -1e-4 or norm_x2 > 1.0 + 1e-4 or norm_y2 > 1.0 + 1e-4:
                    continue

                box = yolo_to_xyxy(xc, yc, bw, bh, img_w, img_h)
                if box is None:
                    continue

                x1, y1, x2, y2 = box
                raw_w = x2 - x1
                raw_h = y2 - y1
                if raw_w <= 0.0 or raw_h <= 0.0:
                    continue

                shorter_side = min(raw_w, raw_h)
                # Valid bbox shorter side in [5, 40] image px
                if not (min_side_px <= shorter_side <= max_side_px):
                    continue

                # Encode image crop sanitize_box min_side1 expansion.12
                crop_box = sanitize_box(
                    box, img_w, img_h, min_side=1, crop_expansion=crop_expansion
                )
                if crop_box is None:
                    continue

                candidates_by_class[cid].append({
                    "box": box,
                    "crop_box": crop_box,
                    "class_id": cid,
                    "line_idx": line_idx,
                    "shorter_side": shorter_side,
                    "area": raw_w * raw_h,
                })

            # Pick deterministic max2 crops per image/class (smallest and largest eligible)
            for cid in (0, 1):
                cands = candidates_by_class[cid]
                if not cands:
                    continue
                if len(cands) == 1:
                    chosen = [cands[0]]
                elif len(cands) == 2:
                    chosen = sorted(cands, key=lambda c: (c["shorter_side"], c["area"], c["line_idx"]))
                else:
                    sorted_by_size = sorted(
                        cands, key=lambda c: (c["shorter_side"], c["area"], c["line_idx"])
                    )
                    smallest = sorted_by_size[0]
                    largest = sorted_by_size[-1]
                    if smallest["line_idx"] == largest["line_idx"]:
                        chosen = [smallest]
                    else:
                        chosen = [smallest, largest]

                # Keep provenance in deterministic line_idx order
                chosen.sort(key=lambda c: c["line_idx"])

                for c in chosen:
                    pool[cid].append({
                        "crop_id": f"{item['id']}_l{c['line_idx']}_c{cid}",
                        "image_id": item["id"],
                        "split": split,
                        "source_image": item["output_image"],
                        "source_label": item["output_label"],
                        "line_idx": c["line_idx"],
                        "box": [round(float(v), 2) for v in c["box"]],
                        "crop_box": list(c["crop_box"]),
                        "class_id": cid,
                        "class_name": TARGET_CLASSES[cid],
                        "shorter_side": round(float(c["shorter_side"]), 2),
                    })

        target_per_class = train_per_class if split == "train" else val_per_class
        n0 = len(pool[0])
        n1 = len(pool[1])
        if n0 < target_per_class:
            raise ValueError(
                f"Split '{split}' has insufficient eligible hardhat crops: {n0} < {target_per_class}"
            )
        if n1 < target_per_class:
            raise ValueError(
                f"Split '{split}' has insufficient eligible nonhardhat crops: {n1} < {target_per_class}"
            )

        # Deterministic sorting prior to balanced sampling
        pool[0].sort(key=lambda x: (x["image_id"], x["line_idx"]))
        pool[1].sort(key=lambda x: (x["image_id"], x["line_idx"]))

        rng = random.Random(seed + (0 if split == "train" else 1))
        sel0 = rng.sample(pool[0], target_per_class) if n0 > target_per_class else list(pool[0])
        sel1 = rng.sample(pool[1], target_per_class) if n1 > target_per_class else list(pool[1])

        sel0.sort(key=lambda x: (x["image_id"], x["line_idx"]))
        sel1.sort(key=lambda x: (x["image_id"], x["line_idx"]))

        combined = sel0 + sel1
        combined.sort(key=lambda x: (x["image_id"], x["line_idx"], x["class_id"]))
        selected_by_split[split] = combined

    return selected_by_split


def encode_crops_batch(
    crops: list[dict[str, Any]],
    dataset_root: Path,
    model: Any,
    preprocess: Any,
    device: str,
    batch_size: int = 16,
    split_name: str = "train",
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Encode crops in batches with progress logging per batch."""
    torch.set_num_threads(4)
    t0 = time.perf_counter()

    all_feats: list[torch.Tensor] = []
    all_labels: list[int] = []
    total_crops = len(crops)
    total_batches = (total_crops + batch_size - 1) // batch_size

    current_img_path: Path | None = None
    current_rgb_img: Image.Image | None = None

    try:
        with torch.inference_mode():
            for batch_idx, start_idx in enumerate(range(0, total_crops, batch_size), start=1):
                batch_crops = crops[start_idx : start_idx + batch_size]
                batch_tensors: list[torch.Tensor] = []
                batch_labels: list[int] = []

                for c in batch_crops:
                    img_path = resolve_bounded_path(dataset_root, c["source_image"])
                    if not img_path.is_file():
                        raise FileNotFoundError(f"Missing crop source image: {img_path}")

                    if img_path != current_img_path:
                        if current_rgb_img is not None:
                            current_rgb_img.close()
                        current_img_path = img_path
                        with Image.open(img_path) as raw_im:
                            current_rgb_img = raw_im.convert("RGB")

                    cx1, cy1, cx2, cy2 = c["crop_box"]
                    crop = current_rgb_img.crop((cx1, cy1, cx2, cy2))
                    tensor = preprocess(crop)
                    batch_tensors.append(tensor)
                    batch_labels.append(c["class_id"])

                if not batch_tensors:
                    continue

                batch_input = torch.stack(batch_tensors).to(device)
                del batch_tensors

                feats = model.encode_image(batch_input).float()
                norms = feats.norm(dim=-1, keepdim=True)
                if torch.any(norms == 0) or not torch.all(torch.isfinite(norms)):
                    raise RuntimeError("CLIP image feature norm is zero or non-finite")
                norm_feats = (feats / norms).cpu()

                all_feats.append(norm_feats)
                all_labels.extend(batch_labels)

                processed = min(start_idx + len(batch_crops), total_crops)
                print(
                    f"[{split_name}] Batch {batch_idx}/{total_batches} ({processed}/{total_crops} crops encoded)",
                    flush=True,
                )
    finally:
        if current_rgb_img is not None:
            current_rgb_img.close()

    if all_feats:
        features_tensor = torch.cat(all_feats, dim=0)
    else:
        features_tensor = torch.empty((0, FEATURE_DIM), dtype=torch.float32)

    labels_tensor = torch.tensor(all_labels, dtype=torch.long)

    # Verification of feature shape, finiteness, and normalization
    if features_tensor.shape != (len(crops), FEATURE_DIM):
        raise ValueError(
            f"Encoded features shape mismatch: expected ({len(crops)}, {FEATURE_DIM}), got {features_tensor.shape}"
        )
    if not torch.isfinite(features_tensor).all():
        raise ValueError("Encoded features contain non-finite values")

    feat_norms = features_tensor.norm(dim=-1)
    if not torch.allclose(feat_norms, torch.ones_like(feat_norms), atol=1e-3):
        raise ValueError("Encoded features are not properly L2 normalized")

    elapsed = time.perf_counter() - t0
    return features_tensor, labels_tensor, elapsed


def verify_source_artifacts(
    source_dir: Path,
    dataset_root: Path,
    manifest_path: Path,
    supplement_path: Path,
    device: str,
) -> tuple[
    dict[str, Any],
    Any,
    Any,
    str,
    dict[str, tuple[torch.Tensor, torch.Tensor]],
    tuple[torch.Tensor, torch.Tensor],
    dict[str, str],
]:
    """Verify source artifacts, SHA digests, manifest order, labels, and normalized feature shapes."""
    source_dir = source_dir.resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Original source directory not found: {source_dir}")

    head_path = source_dir / "head.json"
    if not head_path.is_file():
        raise FileNotFoundError(f"Source head.json not found: {head_path}")

    source_head = json.loads(head_path.read_text(encoding="utf-8"))
    source_head_sha = sha256_file(head_path)

    crop_manifest_path = source_dir / "crop-manifest.jsonl"
    if not crop_manifest_path.is_file():
        raise FileNotFoundError(f"Source crop-manifest.jsonl not found: {crop_manifest_path}")

    source_crop_manifest_sha = sha256_file(crop_manifest_path)
    manifest_rows = [
        json.loads(line)
        for line in crop_manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # 1. Load CLIP encoder and verify encoder SHA
    encoder, preprocess, encoder_sha, _ = load_clip_encoder(ROOT, device=device)
    expected_encoder_sha = source_head.get("encoder_sha256", "")
    if encoder_sha.lower() != expected_encoder_sha.lower():
        raise ValueError(
            f"Encoder checksum mismatch: expected {expected_encoder_sha}, got {encoder_sha}"
        )

    # 2. Verify dataset manifest SHA if present
    dataset_manifest_path = dataset_root / "manifest.json"
    dataset_manifest_sha = ""
    if dataset_manifest_path.is_file():
        dataset_manifest_sha = sha256_file(dataset_manifest_path)
        expected_dm_sha = source_head.get("dataset_manifest_sha256")
        if expected_dm_sha and dataset_manifest_sha.lower() != expected_dm_sha.lower():
            raise ValueError(
                f"Dataset manifest SHA mismatch: expected {expected_dm_sha}, got {dataset_manifest_sha}"
            )

    # 3. Verify split manifest CSV SHA if present
    split_manifest_sha = ""
    if manifest_path.is_file():
        split_manifest_sha = sha256_file(manifest_path)
        expected_sm_sha = source_head.get("source_manifest_sha256")
        if expected_sm_sha and split_manifest_sha.lower() != expected_sm_sha.lower():
            raise ValueError(
                f"Source split manifest SHA mismatch: expected {expected_sm_sha}, got {split_manifest_sha}"
            )

    # 4. Verify original feature caches for train and val
    cache_tensors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for split in ("train", "val"):
        f_path = source_dir / "cache" / f"features_{split}.pt"
        l_path = source_dir / "cache" / f"labels_{split}.pt"
        if not f_path.is_file():
            raise FileNotFoundError(f"Source cache features file not found: {f_path}")
        if not l_path.is_file():
            raise FileNotFoundError(f"Source cache labels file not found: {l_path}")

        split_rows = [r for r in manifest_rows if r.get("split") == split]
        orig_x = torch.load(f_path, weights_only=True)
        orig_y = torch.load(l_path, weights_only=True)

        if len(orig_y) != len(split_rows):
            raise ValueError(
                f"Feature cache length mismatch for {split}: {len(orig_y)} labels vs {len(split_rows)} manifest rows"
            )
        if orig_y.tolist() != [r["class_id"] for r in split_rows]:
            raise ValueError(f"Source feature labels do not match source manifest order for {split}")

        if orig_x.ndim != 2 or orig_x.shape != (len(split_rows), FEATURE_DIM):
            raise ValueError(
                f"Invalid source feature shape for {split}: expected ({len(split_rows)}, {FEATURE_DIM}), got {orig_x.shape}"
            )
        if not torch.isfinite(orig_x).all():
            raise ValueError(f"Non-finite features in source cache for {split}")

        norms = orig_x.norm(dim=-1)
        if not torch.allclose(norms, torch.ones_like(norms), atol=1e-3):
            raise ValueError(f"Source features for {split} are not L2 normalized")

        cache_tensors[split] = (orig_x.float(), orig_y.long())

    # 5. Verify supplement source train-resolution-features.pt
    supplement_path = supplement_path.resolve()
    if supplement_path.is_dir():
        supplement_path = supplement_path / "train-resolution-features.pt"
    if not supplement_path.is_file():
        raise FileNotFoundError(
            f"Supplement train-resolution-features.pt not found: {supplement_path}"
        )

    supp_sha = sha256_file(supplement_path)
    supp_data = torch.load(supplement_path, weights_only=True)
    if not isinstance(supp_data, dict) or "x" not in supp_data or "y" not in supp_data:
        raise ValueError(f"Supplement data must be dict with 'x' and 'y', got: {type(supp_data)}")

    supp_x = supp_data["x"].float()
    supp_y = supp_data["y"].long()

    if supp_x.ndim != 2 or supp_x.shape[1] != FEATURE_DIM:
        raise ValueError(
            f"Supplement feature shape invalid: expected (_, {FEATURE_DIM}), got {supp_x.shape}"
        )
    if len(supp_x) != len(supp_y):
        raise ValueError(
            f"Supplement length mismatch: {len(supp_x)} features vs {len(supp_y)} labels"
        )
    if not torch.isfinite(supp_x).all():
        raise ValueError("Supplement features contain non-finite values")

    supp_norms = supp_x.norm(dim=-1)
    if not torch.allclose(supp_norms, torch.ones_like(supp_norms), atol=1e-3):
        raise ValueError("Supplement features are not L2 normalized")

    if any(lbl not in (0, 1) for lbl in supp_y.tolist()):
        raise ValueError("Supplement labels contain non-binary values")

    provenance_hashes = {
        "source_head_sha256": source_head_sha,
        "source_crop_manifest_sha256": source_crop_manifest_sha,
        "supplement_train_resolution_features_sha256": supp_sha,
        "dataset_manifest_sha256": dataset_manifest_sha,
        "source_manifest_sha256": split_manifest_sha,
    }

    return (
        source_head,
        encoder,
        preprocess,
        encoder_sha,
        cache_tensors,
        (supp_x, supp_y),
        provenance_hashes,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Train separate supervised binary head on native small bounding boxes"
    )
    parser.add_argument("--output", required=True, help="Output directory within runs (must not exist)")
    parser.add_argument("--dataset", default="datasets/shwd_9000_v6", help="Dataset directory")
    parser.add_argument("--manifest", default="reports/split_manifest.csv", help="Split manifest CSV")
    parser.add_argument("--source", default="runs/supervised_head_v6_20261022", help="Original source run")
    parser.add_argument(
        "--supplement",
        default="runs/size_aware_head_20261029",
        help="Supplement run directory or path to train-resolution-features.pt",
    )
    parser.add_argument("--device", default="cpu", help="Device string ('cpu' or 'cuda:0' / GPU index)")
    parser.add_argument("--train-per-class", type=int, default=800, help="Train crops per class")
    parser.add_argument("--val-per-class", type=int, default=300, help="Val crops per class")
    parser.add_argument("--batch", type=int, default=16, help="Batch size for feature extraction")
    parser.add_argument("--steps", type=int, default=1600, help="Logistic head training steps")
    parser.add_argument("--lr", type=float, default=0.01, help="Logistic head learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    return parser


def main() -> None:
    """Execute offline native small head training pipeline."""
    args = build_parser().parse_args()
    torch.set_num_threads(4)

    # 1. Validate scalar arguments
    if args.batch <= 0:
        raise ValueError(f"batch must be > 0, got {args.batch}")
    if args.steps <= 0:
        raise ValueError(f"steps must be > 0, got {args.steps}")
    if args.train_per_class < 4:
        raise ValueError(f"train-per-class must be >= 4, got {args.train_per_class}")
    if args.val_per_class < 4:
        raise ValueError(f"val-per-class must be >= 4, got {args.val_per_class}")
    if args.lr <= 0.0 or not math.isfinite(args.lr):
        raise ValueError(f"lr must be finite positive float, got {args.lr}")

    device = normalize_device(args.device)

    # 2. Output directory validation: required within runs, reject if exists
    output_raw = Path(args.output)
    output_dir = (ROOT / output_raw).resolve() if not output_raw.is_absolute() else output_raw.resolve()

    runs_dir = (ROOT / "runs").resolve()
    try:
        output_dir.relative_to(runs_dir)
    except ValueError:
        raise ValueError(f"--output must be within runs directory: {output_dir}")

    if output_dir == runs_dir:
        raise ValueError(f"--output must be a subdirectory within runs, not runs itself: {output_dir}")

    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    # 3. Resolve dataset root and manifest paths
    dataset_raw = Path(args.dataset)
    dataset_root = (ROOT / dataset_raw).resolve() if not dataset_raw.is_absolute() else dataset_raw.resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root directory not found: {dataset_root}")

    manifest_raw = Path(args.manifest)
    if manifest_raw.is_absolute():
        manifest_path = manifest_raw.resolve()
    else:
        manifest_path = (dataset_root / manifest_raw).resolve()
        if not manifest_path.is_file():
            manifest_path = (ROOT / manifest_raw).resolve()

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    # 4. Resolve source and supplement paths
    source_raw = Path(args.source)
    source_dir = (ROOT / source_raw).resolve() if not source_raw.is_absolute() else source_raw.resolve()

    supplement_raw = Path(args.supplement)
    supplement_path = (ROOT / supplement_raw).resolve() if not supplement_raw.is_absolute() else supplement_raw.resolve()

    # 5. Execute pipeline under GPU lease if CUDA selected
    with gpu_lease(device):
        # Verify source artifacts, encoder SHA, manifest SHA, and source feature caches
        (
            source_head,
            encoder,
            preprocess,
            encoder_sha,
            cache_tensors,
            (supp_train_x, supp_train_y),
            provenance_hashes,
        ) = verify_source_artifacts(
            source_dir,
            dataset_root,
            manifest_path,
            supplement_path,
            device,
        )

        # Parse ONLY train and val rows from dataset manifest (never Test)
        by_split, split_manifest_sha = load_manifest_records(manifest_path, dataset_root)
        if not provenance_hashes["source_manifest_sha256"]:
            provenance_hashes["source_manifest_sha256"] = split_manifest_sha

        # Extract native small crops: shorter side in [5, 40] px, sanitize_box min_side=1, expansion=0.12
        selected_crops = extract_native_small_crops(
            by_split,
            dataset_root,
            seed=args.seed,
            train_per_class=args.train_per_class,
            val_per_class=args.val_per_class,
            min_side_px=5.0,
            max_side_px=40.0,
            crop_expansion=0.12,
        )

        # ALL PREREQUISITES VERIFIED: Now create output directory
        output_dir.mkdir(parents=True, exist_ok=False)
        cache_dir = output_dir / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

        # Save selected crops and compute digest
        selected_crops_file = output_dir / "selected-crops.json"
        atomic_json(selected_crops_file, selected_crops)
        selected_crops_sha = sha256_file(selected_crops_file)
        provenance_hashes["selected_crops_sha256"] = selected_crops_sha

        # Encode native small crops for train and val
        encoded_tensors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for split in ("train", "val"):
            feats, lbls, elapsed = encode_crops_batch(
                selected_crops[split],
                dataset_root,
                encoder,
                preprocess,
                device=device,
                batch_size=args.batch,
                split_name=split,
            )
            # Save split feature caches
            torch.save(feats, cache_dir / f"features_{split}.pt")
            torch.save(lbls, cache_dir / f"labels_{split}.pt")
            torch.save({"x": feats, "y": lbls}, output_dir / f"{split}-native-small-features.pt")
            encoded_tensors[split] = (feats, lbls)

        orig_train_x, orig_train_y = cache_tensors["train"]
        orig_val_x, orig_val_y = cache_tensors["val"]

        new_train_x, new_train_y = encoded_tensors["train"]
        new_val_x, new_val_y = encoded_tensors["val"]

        # Train combined: original train + prior train-resolution + newly encoded native small train
        # NO val used for gradient
        combined_train_x = torch.cat([orig_train_x, supp_train_x, new_train_x], dim=0)
        combined_train_y = torch.cat([orig_train_y, supp_train_y, new_train_y], dim=0)

        print(
            f"Training logistic head on {len(combined_train_y)} combined features "
            f"(orig: {len(orig_train_y)}, prior_res: {len(supp_train_y)}, native_small: {len(new_train_y)})...",
            flush=True,
        )
        weights, bias, train_time = train_logistic_head(
            combined_train_x,
            combined_train_y,
            steps=args.steps,
            lr=args.lr,
            seed=args.seed,
        )

        # Select threshold strictly on original VAL plus native-small VAL
        combined_val_x = torch.cat([orig_val_x, new_val_x], dim=0)
        combined_val_y = torch.cat([orig_val_y, new_val_y], dim=0)

        val_probs = predict_prob(combined_val_x, weights, bias)

        # Search grid for threshold: prioritizing hardhat recall >= 0.94, then min nonhardhat FAR, max F1
        trials: list[tuple[float, dict[str, Any]]] = []
        for t_int in range(100, 905, 5):
            t = round(t_int / 1000.0, 4)
            preds = [0 if p >= t else 1 for p in val_probs]
            m = compute_binary_metrics(combined_val_y.tolist(), preds)
            trials.append((t, m))

        feasible = [
            (t, m)
            for t, m in trials
            if m["hardhat_recall"] is not None and m["hardhat_recall"] >= 0.94
        ]

        if feasible:
            best_t, best_metrics = min(
                feasible,
                key=lambda tm: (
                    tm[1]["nonhardhat_far"] if tm[1]["nonhardhat_far"] is not None else 1.0,
                    -tm[1]["f1"] if tm[1]["f1"] is not None else 0.0,
                    tm[0],
                ),
            )
            gate = "met"
            feasible_flag = True
        else:
            best_t, best_metrics = max(
                trials,
                key=lambda tm: (
                    tm[1]["f1"] if tm[1]["f1"] is not None else -1.0,
                    tm[1]["hardhat_recall"] if tm[1]["hardhat_recall"] is not None else 0.0,
                ),
            )
            gate = "unmet"
            feasible_flag = False

        # Evaluate before and candidate metrics on: original_val, native_small_val, combined_val
        eval_splits = [
            ("original_val", orig_val_x, orig_val_y),
            ("native_small_val", new_val_x, new_val_y),
            ("combined_val", combined_val_x, combined_val_y),
        ]

        metrics_data: dict[str, Any] = {
            "purpose": "validation crop diagnostic; not detector mAP or independent test",
            "diagnostic_note": "Native VAL is a diagnostic, not independent Test",
            "threshold": best_t,
            "threshold_gate": gate,
            "threshold_feasible": feasible_flag,
            "selection": "recall >= .94 then minimum false hardhat rate; fallback maximum F1",
            "counts": {
                "train_original": len(orig_train_y),
                "train_prior_resolution": len(supp_train_y),
                "train_native_small": len(new_train_y),
                "train_combined_total": len(combined_train_y),
                "val_original": len(orig_val_y),
                "val_native_small": len(new_val_y),
                "val_combined_total": len(combined_val_y),
            },
            "training_seconds": round(train_time, 3),
            "encoder_sha256": encoder_sha,
            "dataset_manifest_sha256": provenance_hashes.get("dataset_manifest_sha256"),
            "source_manifest_sha256": provenance_hashes.get("source_manifest_sha256"),
            "source_head_sha256": provenance_hashes["source_head_sha256"],
            "source_crop_manifest_sha256": provenance_hashes["source_crop_manifest_sha256"],
            "supplement_train_resolution_features_sha256": provenance_hashes[
                "supplement_train_resolution_features_sha256"
            ],
            "combined_val": best_metrics,
        }

        for split_label, x_t, y_t in eval_splits:
            y_list = y_t.tolist()
            # Before metrics using source head params
            p_before = predict_prob(x_t, source_head["coefficients"], source_head["bias"])
            preds_before = [0 if p >= source_head["threshold"] else 1 for p in p_before]
            metrics_data[f"before_{split_label}"] = compute_binary_metrics(y_list, preds_before)

            # Candidate metrics using trained weights and best_t
            p_cand = predict_prob(x_t, weights, bias)
            preds_cand = [0 if p >= best_t else 1 for p in p_cand]
            metrics_data[f"candidate_{split_label}"] = compute_binary_metrics(y_list, preds_cand)

        # Export metrics.json (allow_nan=False, null for missing)
        atomic_json(output_dir / "metrics.json", metrics_data)

        # Assemble candidate head.json
        candidate_head: dict[str, Any] = {
            **source_head,
            "coefficients": weights,
            "bias": bias,
            "threshold": best_t,
            "threshold_gate": gate,
            "threshold_feasible": feasible_flag,
            "method": "supervised_head_native_small_resolution",
            "min_side": 1,
            "min_side1": 1,
            "crop_expansion": 0.12,
            "encoder_sha256": encoder_sha,
            "source_head_sha256": provenance_hashes["source_head_sha256"],
            "original_crop_manifest_sha256": provenance_hashes["source_crop_manifest_sha256"],
            "supplement_train_resolution_features_sha256": provenance_hashes[
                "supplement_train_resolution_features_sha256"
            ],
            "selected_crops_sha256": selected_crops_sha,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        if provenance_hashes.get("source_manifest_sha256"):
            candidate_head["source_manifest_sha256"] = provenance_hashes["source_manifest_sha256"]
        if provenance_hashes.get("dataset_manifest_sha256"):
            candidate_head["dataset_manifest_sha256"] = provenance_hashes["dataset_manifest_sha256"]

        # Validate standard parameters with validate_head_params (preserves compatible keys)
        _ = validate_head_params(candidate_head)

        # Export head.json
        atomic_json(output_dir / "head.json", candidate_head)

        print("Native small head training completed successfully.")
        print(json.dumps(metrics_data, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
