"""Offline supervised binary head-crop classifier experiment using frozen CLIP ViT-B/32 encoder.

Trained balanced logistic head replacing zero-shot text scores.
0 = construction hardhat worn on head, 1 = head without construction hardhat.
This classifier cannot recover missing head proposals from YOLO detection stages.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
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
import torch.nn as nn
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.helmet_verifier import stream_sha256
from backend.supervised_head import (
    DEFAULT_CROP_EXPANSION,
    DEFAULT_MIN_SIDE,
    FEATURE_DIM,
    TARGET_CLASSES,
    compute_binary_metrics,
    load_clip_encoder,
    predict_prob,
    sample_image_crops,
    select_val_threshold,
    validate_head_params,
    yolo_to_xyxy,
)


def atomic_json(path: Path, value: Any, attempts: int = 40) -> None:
    """Safely write JSON file with atomic rename and Windows retry."""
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


def normalize_device(device_str: str) -> str:
    """Normalize and validate device string: '0' -> 'cuda:0', 'cpu' -> 'cpu', etc."""
    dev = str(device_str).strip().lower()
    if dev == "cpu":
        return "cpu"
    if dev == "0":
        return "cuda:0"
    if dev.isdigit():
        return f"cuda:{dev}"
    if dev == "cuda":
        return "cuda:0"
    if dev.startswith("cuda:"):
        idx = dev.split(":", 1)[1]
        if idx.isdigit():
            return dev
    raise ValueError(
        f"Invalid device '{device_str}': must be 'cpu', integer GPU index (e.g. '0'), or 'cuda[:index]'"
    )


@contextlib.contextmanager
def gpu_lease(device: str):
    """Hold acquire_gpu_workflow lease during GPU execution, release on completion."""
    if device.startswith("cuda"):
        from scripts.full_workflow import acquire_gpu_workflow

        handle = acquire_gpu_workflow()
        try:
            yield handle
        finally:
            try:
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            finally:
                handle.close()
    else:
        yield None


def resolve_bounded_path(base: Path, rel: str | Path) -> Path:
    """Resolve a relative path inside base, rejecting absolute/anchored paths and path traversal."""
    if not isinstance(rel, (str, Path)):
        raise TypeError(f"rel must be str or Path, got {type(rel)!r}")
    rel_str = str(rel).strip()
    if not rel_str:
        raise ValueError("Empty relative path rejected")
    if rel_str.startswith("/") or rel_str.startswith("\\"):
        raise ValueError(f"Anchored path rejected: {rel_str}")
    p = Path(rel_str)
    if p.is_absolute() or bool(p.drive) or bool(p.root):
        raise ValueError(f"Absolute path rejected: {rel_str}")
    if any(part == ".." for part in p.parts):
        raise ValueError(f"Path traversal detected: {rel_str}")
    b = base.resolve()
    target = (b / p).resolve()
    try:
        target.relative_to(b)
    except ValueError:
        raise ValueError(f"Path traversal detected: {rel_str} escapes {base}")
    return target


def parse_manifest(manifest_csv: Path, dataset_root: Path) -> tuple[dict[str, list[dict[str, str]]], str]:
    """Parse split manifest CSV and verify boundaries, splits, duplicate uniqueness, and file existence."""
    manifest_csv = manifest_csv.resolve()
    if not manifest_csv.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_csv}")

    manifest_sha = stream_sha256(manifest_csv)
    by_split: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}
    seen_ids: set[str] = set()
    seen_images: set[str] = set()

    with manifest_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"id", "split", "output_image", "output_label"}
        fieldnames = set(reader.fieldnames or [])
        if not required.issubset(fieldnames):
            raise ValueError(f"Manifest missing required columns: {required - fieldnames}")
        for row_idx, row in enumerate(reader, start=1):
            item_id = row.get("id", "").strip()
            if not item_id:
                raise ValueError(f"Manifest row {row_idx} has empty id")
            if item_id in seen_ids:
                raise ValueError(f"Duplicate ID in manifest: '{item_id}' (row {row_idx})")
            seen_ids.add(item_id)

            split = row.get("split", "").strip().lower()
            if split not in ("train", "val", "test"):
                raise ValueError(f"Unknown split '{split}' for ID '{item_id}' (row {row_idx})")

            out_img = row.get("output_image", "").strip()
            out_lbl = row.get("output_label", "").strip()
            if not out_img:
                raise ValueError(f"Empty output_image for ID '{item_id}' (row {row_idx})")
            if not out_lbl:
                raise ValueError(f"Empty output_label for ID '{item_id}' (row {row_idx})")

            if out_img in seen_images:
                raise ValueError(f"Duplicate source image in manifest: '{out_img}' (row {row_idx})")
            seen_images.add(out_img)

            # Split directory boundary check: paths must not cross into another split directory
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

            # Check bounded existence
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


def select_balanced_crops(
    manifest_by_split: dict[str, list[dict[str, str]]],
    root: Path,
    seed: int = 42,
    train_limit: int = 6000,
    eval_limit: int = 1500,
    min_side: int = DEFAULT_MIN_SIDE,
    crop_expansion: float = DEFAULT_CROP_EXPANSION,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, int]]]:
    """Deterministically select class-balanced crops inheriting source image splits."""
    selected_by_split: dict[str, list[dict[str, Any]]] = {}
    class_counts: dict[str, dict[str, int]] = {}

    for split in ("train", "val", "test"):
        items = sorted(manifest_by_split.get(split, []), key=lambda x: x["id"])
        pool: dict[int, list[dict[str, Any]]] = {0: [], 1: []}

        for item in items:
            img_path = resolve_bounded_path(root, item["output_image"])
            lbl_path = resolve_bounded_path(root, item["output_label"])
            if not img_path.is_file() or not lbl_path.is_file():
                continue

            with Image.open(img_path) as im:
                w, h = im.size

            lines = [l.strip() for l in lbl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            candidates: list[dict[str, Any]] = []
            for line_idx, line in enumerate(lines):
                parts = line.split()
                if len(parts) < 5:
                    continue
                try:
                    cid = int(parts[0])
                    xc, yc, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
                except ValueError:
                    continue
                if cid not in (0, 1):
                    continue
                box = yolo_to_xyxy(xc, yc, bw, bh, w, h)
                if box is None:
                    continue
                candidates.append({"box": box, "class_id": cid, "line_idx": line_idx})

            img_crops = sample_image_crops(
                candidates, w, h, max_per_class=2, min_side=min_side, crop_expansion=crop_expansion
            )
            for c in img_crops:
                pool[c["class_id"]].append(
                    {
                        "crop_id": f"{item['id']}_l{c['line_idx']}_c{c['class_id']}",
                        "image_id": item["id"],
                        "split": split,
                        "source_image": item["output_image"],
                        "source_label": item["output_label"],
                        "line_idx": c["line_idx"],
                        "box": [round(v, 2) for v in c["box"]],
                        "crop_box": list(c["crop_box"]),
                        "class_id": c["class_id"],
                        "class_name": TARGET_CLASSES[c["class_id"]],
                    }
                )

        n0, n1 = len(pool[0]), len(pool[1])
        if n0 == 0 or n1 == 0:
            raise ValueError(
                f"Split '{split}' has classless/too-small split: {n0} hardhat, {n1} nonhardhat"
            )

        limit = train_limit if split == "train" else eval_limit
        target_per_class = min(n0, n1, limit // 2)
        if target_per_class <= 0:
            raise ValueError(f"Split '{split}' yielded 0 target crops under limit={limit}")

        rng = random.Random(seed + (0 if split == "train" else 1 if split == "val" else 2))
        sel0 = sorted(
            rng.sample(pool[0], target_per_class) if target_per_class < n0 else pool[0],
            key=lambda x: (x["image_id"], x["line_idx"]),
        )
        sel1 = sorted(
            rng.sample(pool[1], target_per_class) if target_per_class < n1 else pool[1],
            key=lambda x: (x["image_id"], x["line_idx"]),
        )

        combined = sel0 + sel1
        combined.sort(key=lambda x: (x["image_id"], x["line_idx"], x["class_id"]))
        selected_by_split[split] = combined
        class_counts[split] = {"0": len(sel0), "1": len(sel1)}

    return selected_by_split, class_counts


def encode_split_crops(
    crops: list[dict[str, Any]],
    root: Path,
    model: Any,
    preprocess: Any,
    device: str,
    batch_size: int = 64,
    progress_file: Path | None = None,
    split_name: str = "train",
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Stream and encode crops in batches with at most batch_size tensors resident, preserving exact crop order."""
    torch.set_num_threads(4)
    t0 = time.perf_counter()

    all_feats: list[torch.Tensor] = []
    all_labels: list[int] = []
    total_crops = len(crops)
    processed = 0

    current_img_path: Path | None = None
    current_rgb_img: Image.Image | None = None

    try:
        with torch.inference_mode():
            for start_idx in range(0, total_crops, batch_size):
                batch_crops = crops[start_idx : start_idx + batch_size]
                batch_tensors: list[torch.Tensor] = []
                batch_labels: list[int] = []

                for c in batch_crops:
                    src_rel = c["source_image"]
                    img_path = resolve_bounded_path(root, src_rel)
                    if img_path != current_img_path:
                        if current_rgb_img is not None:
                            current_rgb_img.close()
                        current_img_path = img_path
                        with Image.open(img_path) as raw_img:
                            current_rgb_img = raw_img.convert("RGB")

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
                processed += len(batch_crops)

                if progress_file is not None:
                    atomic_json(
                        progress_file,
                        {
                            "phase": "encoding",
                            "split": split_name,
                            "processed": processed,
                            "total": total_crops,
                            "updated_at": datetime.now(timezone.utc).isoformat(),
                        },
                    )
    finally:
        if current_rgb_img is not None:
            current_rgb_img.close()

    if all_feats:
        features_tensor = torch.cat(all_feats, dim=0)
    else:
        features_tensor = torch.empty((0, FEATURE_DIM), dtype=torch.float32)
    labels_tensor = torch.tensor(all_labels, dtype=torch.long)
    elapsed = time.perf_counter() - t0
    return features_tensor, labels_tensor, elapsed


def train_logistic_head(
    features: torch.Tensor,
    labels: torch.Tensor,
    steps: int = 400,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    progress_file: Path | None = None,
) -> tuple[list[float], float, float]:
    """Train L2-regularized binary logistic head with Adam on balanced features."""
    torch.manual_seed(seed)
    torch.set_num_threads(4)

    t0 = time.perf_counter()
    head = nn.Linear(FEATURE_DIM, 1, bias=True)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)

    # Class 0 (hardhat) -> 1.0; Class 1 (nonhardhat) -> 0.0
    targets = (labels == 0).float().unsqueeze(1)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    x = features.float()
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        logits = head(x)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        if progress_file is not None and (step % 50 == 0 or step == steps):
            atomic_json(
                progress_file,
                {
                    "phase": "training",
                    "step": step,
                    "total_steps": steps,
                    "loss": round(float(loss.item()), 6),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                },
            )

    elapsed = time.perf_counter() - t0
    weights = head.weight.squeeze().detach().cpu().tolist()
    bias = float(head.bias.item())
    return weights, bias, elapsed


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser."""
    parser = argparse.ArgumentParser(description="Train supervised head-crop classifier")
    parser.add_argument("--dataset", default=None, help="Optional dataset directory")
    parser.add_argument("--manifest", default="reports/split_manifest.csv", help="Split manifest CSV")
    parser.add_argument("--output", required=True, help="Durable output directory (must not exist)")
    parser.add_argument("--device", default="cpu", help="Device string ('cpu' or 'cuda' or GPU index)")
    parser.add_argument("--train-limit", type=int, default=6000, help="Max train crops")
    parser.add_argument("--eval-limit", type=int, default=1500, help="Max eval crops per split")
    parser.add_argument("--batch", type=int, default=64, help="Batch size")
    parser.add_argument("--steps", type=int, default=400, help="Training steps")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed")
    return parser


def main() -> None:
    """Main execution workflow."""
    args = build_parser().parse_args()

    # 1. Validate scalar arguments
    if args.batch <= 0:
        raise ValueError(f"batch must be > 0, got {args.batch}")
    if args.steps <= 0:
        raise ValueError(f"steps must be > 0, got {args.steps}")
    if args.train_limit < 4:
        raise ValueError(f"train-limit must be >= 4, got {args.train_limit}")
    if args.eval_limit < 4:
        raise ValueError(f"eval-limit must be >= 4, got {args.eval_limit}")
    device = normalize_device(args.device)

    # 2. Resolve dataset root and manifest
    if args.dataset:
        d_path = Path(args.dataset)
        dataset_root = (ROOT / d_path).resolve() if not d_path.is_absolute() else d_path.resolve()
    else:
        dataset_root = (ROOT / "datasets" / "shwd_9000_v6").resolve()

    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root directory not found: {dataset_root}")

    m_path = Path(args.manifest)
    if m_path.is_absolute():
        manifest_path = m_path.resolve()
    else:
        manifest_path = (dataset_root / m_path).resolve()

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    # 3. Output directory checks (validate BEFORE any output writes)
    out_path = Path(args.output)
    output_dir = (ROOT / out_path).resolve() if not out_path.is_absolute() else out_path.resolve()
    try:
        output_dir.relative_to(ROOT.resolve())
    except ValueError:
        raise ValueError(f"Output directory escapes project root: {output_dir}")

    try:
        output_dir.relative_to(dataset_root.resolve())
        raise ValueError(f"Output directory cannot be inside dataset directory: {output_dir}")
    except ValueError as exc:
        if "cannot be inside dataset" in str(exc):
            raise

    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")

    # 4. Parse manifest and validate dataset/splits
    manifest_by_split, manifest_sha = parse_manifest(manifest_path, dataset_root)

    # Enforce strict core counts if default v6 chosen
    is_default_v6 = (
        (args.dataset is None or dataset_root == (ROOT / "datasets" / "shwd_9000_v6").resolve())
        and args.manifest == "reports/split_manifest.csv"
    )
    if is_default_v6:
        expected_counts = {"train": 6300, "val": 1350, "test": 1350}
        for s, exp in expected_counts.items():
            actual = len(manifest_by_split.get(s, []))
            if actual != exp:
                raise ValueError(
                    f"Default SHWD v6 core count mismatch for {s}: expected {exp}, got {actual}"
                )

    # Check dataset manifest.json separately if present
    dataset_manifest_path = dataset_root / "manifest.json"
    dataset_manifest_sha = (
        stream_sha256(dataset_manifest_path) if dataset_manifest_path.is_file() else None
    )
    if is_default_v6 and (
        dataset_manifest_sha != "57937a6198137ab9b6cc017bcb331612837429d184e736a3889ba0774e90f105"
        or manifest_sha != "c4a959308f65f5f3fb53cb56351ce2b541e9d6b562a226b50008a589d59c05cd"
    ):
        raise ValueError("Frozen v6 source manifest or split CSV changed")

    # 5. Select balanced crops and validate both classes usable across all splits BEFORE output writes
    selected_crops, class_counts = select_balanced_crops(
        manifest_by_split,
        dataset_root,
        seed=args.seed,
        train_limit=args.train_limit,
        eval_limit=args.eval_limit,
        min_side=DEFAULT_MIN_SIDE,
        crop_expansion=DEFAULT_CROP_EXPANSION,
    )

    for s in ("train", "val", "test"):
        if s not in selected_crops or len(selected_crops[s]) < 4:
            raise ValueError(f"Split '{s}' has fewer than 4 usable crops selected")
        if class_counts[s].get("0", 0) <= 0 or class_counts[s].get("1", 0) <= 0:
            raise ValueError(
                f"Split '{s}' must have both classes present, got: {class_counts[s]}"
            )

    # 6. ALL PREREQUISITES VALIDATED: Now write output directory
    output_dir.mkdir(parents=True, exist_ok=False)
    cache_dir = output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    progress_file = output_dir / "progress.json"

    atomic_json(
        progress_file,
        {"phase": "sampling_completed", "updated_at": datetime.now(timezone.utc).isoformat()},
    )

    crop_manifest_path = output_dir / "crop-manifest.jsonl"
    with crop_manifest_path.open("w", encoding="utf-8") as f:
        for s in ("train", "val", "test"):
            for c in selected_crops[s]:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # 7. Model loading and execution under GPU lease
    with gpu_lease(device):
        # Load official CLIP ViT-B/32 encoder from ROOT
        model, preprocess, encoder_sha, _ = load_clip_encoder(ROOT, device=device)

        # Feature extraction
        extraction_times: dict[str, float] = {}
        tensors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        for s in ("train", "val", "test"):
            feats, lbls, elapsed = encode_split_crops(
                selected_crops[s],
                dataset_root,
                model,
                preprocess,
                device=device,
                batch_size=args.batch,
                progress_file=progress_file,
                split_name=s,
            )
            torch.save(feats, cache_dir / f"features_{s}.pt")
            torch.save(lbls, cache_dir / f"labels_{s}.pt")
            extraction_times[s] = round(elapsed, 3)
            tensors[s] = (feats, lbls)

        # Train binary logistic head
        train_feats, train_lbls = tensors["train"]
        weights, bias, train_time = train_logistic_head(
            train_feats,
            train_lbls,
            steps=args.steps,
            seed=args.seed,
            progress_file=progress_file,
        )
        extraction_times["training"] = round(train_time, 3)

        # Select threshold strictly on VAL
        val_feats, val_lbls = tensors["val"]
        val_probs = predict_prob(val_feats, weights, bias)
        val_res = select_val_threshold(val_probs, val_lbls.tolist(), target_recall=0.95)
        selected_threshold = val_res["threshold"]
        gate = val_res["gate"]
        feasible = val_res["feasible"]

        # Evaluate test crops ONCE with frozen parameters
        test_feats, test_lbls = tensors["test"]
        test_probs = predict_prob(test_feats, weights, bias)
        test_preds = [0 if p >= selected_threshold else 1 for p in test_probs]
        test_metrics = compute_binary_metrics(test_lbls.tolist(), test_preds)

        # Assemble head.json
        head_data = {
            "coefficients": weights,
            "bias": bias,
            "threshold": selected_threshold,
            "threshold_gate": gate,
            "threshold_feasible": feasible,
            "crop_expansion": DEFAULT_CROP_EXPANSION,
            "encoder_sha256": encoder_sha,
            "architecture": "CLIP-ViT-B/32 + L2-Logistic",
            "feature_dim": FEATURE_DIM,
            "source_manifest_sha256": manifest_sha,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if dataset_manifest_sha is not None:
            head_data["dataset_manifest_sha256"] = dataset_manifest_sha
        validated_head = validate_head_params(head_data)
        atomic_json(output_dir / "head.json", validated_head)

        # Assemble metrics.json
        finite_check = (
            all(math.isfinite(w) for w in weights)
            and math.isfinite(bias)
            and math.isfinite(selected_threshold)
            and all(
                math.isfinite(v)
                for v in val_res["metrics"].values()
                if isinstance(v, (int, float))
            )
            and all(
                math.isfinite(v)
                for v in test_metrics.values()
                if isinstance(v, (int, float))
            )
        )

        metrics_data = {
            "val_metrics": val_res["metrics"],
            "test_metrics": test_metrics,
            "class_counts": class_counts,
            "threshold_gate": gate,
            "threshold_feasible": feasible,
            "val_selection_details": {
                "target_recall": 0.95,
                "selected_threshold": selected_threshold,
                "reason": val_res.get(
                    "reason",
                    "Threshold satisfying target recall minimized nonhardhat FAR",
                ),
            },
            "mislabeled_annotation_risk": (
                "Ground-truth annotations may occasionally conflate non-standard headgear "
                "(e.g., cloth caps, motorcycle helmets, turbans) with hardhats, or miss occluded hardhats."
            ),
            "subtype_coverage_unproven": (
                "Specific non-hardhat headwear subtypes have unequal representation across SHWD splits; "
                "fine-grained headwear discrimination is not provably exhaustive."
            ),
            "disclaimer": (
                "Sampled crop experiment only; not detector mAP. "
                "This classifier cannot recover missing head proposals."
            ),
            "no_baseline_comparison": "No baseline comparison computed in this run.",
            "finite_values": finite_check,
            "actual_extraction_times": extraction_times,
            "manifest_sha256": manifest_sha,
            "source_manifest_sha256": manifest_sha,
        }
        if dataset_manifest_sha is not None:
            metrics_data["dataset_manifest_sha256"] = dataset_manifest_sha
        atomic_json(output_dir / "metrics.json", metrics_data)

        # Completed progress
        atomic_json(
            progress_file,
            {
                "phase": "completed",
                "gate": gate,
                "threshold": selected_threshold,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            },
        )


if __name__ == "__main__":
    main()
