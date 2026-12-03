"""Offline size-stratified CLIP binary crop learner for current dataset split.

Trains balanced binary logistic head (class 0 = hardhat, class 1 = nonhardhat)
on current dataset Train crops and selects decision threshold strictly on Val crops.
Never reads or evaluates Test image or label bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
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
    DEFAULT_CROP_EXPANSION,
    FEATURE_DIM,
    TARGET_CLASSES,
    load_clip_encoder,
    predict_prob,
    sanitize_box,
    validate_head_params,
    yolo_to_xyxy,
)
from scripts.train_supervised_head import (
    atomic_json,
    encode_split_crops,
    gpu_lease,
    normalize_device,
    train_logistic_head,
)

SIZE_BINS = ["[5,16)", "[16,40)", "[40,inf)"]
DEFAULT_SPLIT_COUNTS = {"train": 7000, "val": 1500, "test": 1500}


def classify_size_bin(shorter_side: float) -> str | None:
    """Classify crop shorter side into size bins, filtering out short sides < 5."""
    if shorter_side < 5.0:
        return None
    if shorter_side < 16.0:
        return "[5,16)"
    if shorter_side < 40.0:
        return "[16,40)"
    return "[40,inf)"


def validate_manifest(
    dataset: Path | str,
    expected_sha: str,
    expected_counts: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Validate manifest file, hash, structure, cross-split boundaries, and Train/Val files.

    Test rows only have metadata validated and their paths are never opened.
    """
    dataset_path = Path(dataset).resolve()
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_path}")

    if (
        isinstance(expected_sha, bool)
        or not isinstance(expected_sha, str)
        or len(expected_sha) != 64
        or not all(c in "0123456789abcdef" for c in expected_sha)
    ):
        raise ValueError(
            f"expected_sha must be a 64-character lowercase hex string without normalization, got {expected_sha!r}"
        )
    expected_sha_clean = expected_sha

    manifest_file = dataset_path / "manifest.json"
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_file}")

    actual_sha = stream_sha256(manifest_file).lower()
    if actual_sha != expected_sha_clean:
        raise ValueError(
            f"Manifest SHA256 mismatch: expected {expected_sha_clean}, got {actual_sha}"
        )

    try:
        content = json.loads(manifest_file.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse manifest JSON: {exc}") from exc

    if not isinstance(content, list):
        raise ValueError(f"Manifest root must be a JSON list, got {type(content).__name__}")

    exp_counts = dict(DEFAULT_SPLIT_COUNTS if expected_counts is None else expected_counts)
    actual_counts = {"train": 0, "val": 0, "test": 0}

    seen_ids: set[str] = set()
    seen_images: set[str] = set()
    seen_hashes: dict[str, str] = {}
    seen_rgb: dict[str, str] = {}
    seen_groups: dict[str, str] = {}

    for idx, row in enumerate(content):
        if not isinstance(row, dict):
            raise ValueError(f"Manifest row {idx} is not an object")

        for req in ("id", "split", "image", "label", "sha256", "label_sha256", "width", "height"):
            if req not in row:
                raise ValueError(f"Manifest row {idx} missing required key '{req}'")

        rid = row["id"]
        if isinstance(rid, bool) or not isinstance(rid, str) or not rid.strip():
            raise ValueError(f"Manifest row id must be a non-empty string, got {rid!r}")
        if rid in seen_ids:
            raise ValueError(f"Duplicate row ID in manifest: {rid!r}")
        seen_ids.add(rid)

        split = row["split"]
        if split not in actual_counts:
            raise ValueError(f"Invalid split in row {rid}: {split!r}")
        actual_counts[split] += 1

        w = row["width"]
        h = row["height"]
        if isinstance(w, bool) or not isinstance(w, int) or w <= 0:
            raise ValueError(f"Manifest row width must be a positive integer, got {w!r}")
        if isinstance(h, bool) or not isinstance(h, int) or h <= 0:
            raise ValueError(f"Manifest row height must be a positive integer, got {h!r}")

        img_sha = row["sha256"]
        if (
            isinstance(img_sha, bool)
            or not isinstance(img_sha, str)
            or len(img_sha) != 64
            or not all(c in "0123456789abcdef" for c in img_sha)
        ):
            raise ValueError(f"Row {rid} sha256 must be a 64-character lowercase hex string, got {img_sha!r}")

        lbl_sha = row["label_sha256"]
        if (
            isinstance(lbl_sha, bool)
            or not isinstance(lbl_sha, str)
            or len(lbl_sha) != 64
            or not all(c in "0123456789abcdef" for c in lbl_sha)
        ):
            raise ValueError(f"Row {rid} label_sha256 must be a 64-character lowercase hex string, got {lbl_sha!r}")

        img_rel = row["image"]
        lbl_rel = row["label"]
        if not isinstance(img_rel, str) or not isinstance(lbl_rel, str):
            raise ValueError(f"Image and label paths must be strings in row {rid}")

        if "\\" in img_rel or "\\" in lbl_rel:
            raise ValueError(f"Backslashes disallowed in paths for row {rid}")
        if img_rel.startswith("/") or lbl_rel.startswith("/"):
            raise ValueError(f"Anchored/absolute paths disallowed for row {rid}")

        p_img = Path(img_rel)
        p_lbl = Path(lbl_rel)
        if any(part == ".." for part in p_img.parts) or any(part == ".." for part in p_lbl.parts):
            raise ValueError(f"Path traversal detected in row {rid}")

        exp_img_prefix = f"images/{split}/"
        exp_lbl_prefix = f"labels/{split}/"
        if not img_rel.startswith(exp_img_prefix):
            raise ValueError(f"Image path for row {rid} must start with {exp_img_prefix!r}, got {img_rel!r}")
        if not lbl_rel.startswith(exp_lbl_prefix):
            raise ValueError(f"Label path for row {rid} must start with {exp_lbl_prefix!r}, got {lbl_rel!r}")

        resolved_img = (dataset_path / p_img).resolve()
        resolved_lbl = (dataset_path / p_lbl).resolve()
        try:
            resolved_img.relative_to(dataset_path)
        except ValueError:
            raise ValueError(f"Resolved image path escapes dataset root for row {rid}: {resolved_img}")
        try:
            resolved_lbl.relative_to(dataset_path)
        except ValueError:
            raise ValueError(f"Resolved label path escapes dataset root for row {rid}: {resolved_lbl}")

        img_key = img_rel.lower()
        if img_key in seen_images:
            raise ValueError(f"Duplicate image path across rows: {img_rel}")
        seen_images.add(img_key)

        # Cross-split hash and group checks
        if img_sha in seen_hashes and seen_hashes[img_sha] != split:
            raise ValueError(f"Image hash {img_sha} crosses split boundary ({seen_hashes[img_sha]} vs {split})")
        seen_hashes[img_sha] = split

        rgb_h = row.get("rgb_hash")
        if isinstance(rgb_h, str) and rgb_h.strip():
            rh = rgb_h.strip().lower()
            if rh in seen_rgb and seen_rgb[rh] != split:
                raise ValueError(f"RGB hash {rh} crosses split boundary ({seen_rgb[rh]} vs {split})")
            seen_rgb[rh] = split

        grp = row.get("source_group", row.get("group"))
        if isinstance(grp, str) and grp.strip():
            g = grp.strip()
            if g in seen_groups and seen_groups[g] != split:
                raise ValueError(f"Source group '{g}' crosses split boundary ({seen_groups[g]} vs {split})")
            seen_groups[g] = split

        # Test rows: only validate metadata, never open paths
        if split == "test":
            continue

        # Train and Val rows: verify actual image and label SHA and dimensions on disk
        img_file = resolved_img
        lbl_file = resolved_lbl
        if not img_file.is_file():
            raise FileNotFoundError(f"Image file not found: {img_file}")
        if not lbl_file.is_file():
            raise FileNotFoundError(f"Label file not found: {lbl_file}")

        actual_img_sha = stream_sha256(img_file).lower()
        if actual_img_sha != img_sha:
            raise ValueError(
                f"Image SHA mismatch for row {rid}: expected {img_sha}, got {actual_img_sha}"
            )

        actual_lbl_sha = stream_sha256(lbl_file).lower()
        if actual_lbl_sha != lbl_sha:
            raise ValueError(
                f"Label SHA mismatch for row {rid}: expected {lbl_sha}, got {actual_lbl_sha}"
            )

        with Image.open(img_file) as im:
            im_w, im_h = im.size
        if (im_w, im_h) != (w, h):
            raise ValueError(
                f"Dimensions mismatch for row {rid}: manifest={w}x{h}, actual={im_w}x{im_h}"
            )

        # Verify YOLO label content
        lbl_text = lbl_file.read_text(encoding="utf-8")
        for line_num, line in enumerate(lbl_text.splitlines(), start=1):
            line_str = line.strip()
            if not line_str:
                continue
            parts = line_str.split()
            if len(parts) != 5:
                raise ValueError(
                    f"Invalid label at {lbl_file}:{line_num}: expected 5 tokens, got {len(parts)} in {line!r}"
                )
            try:
                cls_float = float(parts[0])
                xc = float(parts[1])
                yc = float(parts[2])
                bw = float(parts[3])
                bh = float(parts[4])
            except ValueError as exc:
                raise ValueError(f"Non-numeric label token at {lbl_file}:{line_num}: {line!r}") from exc

            if not (math.isfinite(cls_float) and math.isfinite(xc) and math.isfinite(yc) and math.isfinite(bw) and math.isfinite(bh)):
                raise ValueError(f"Non-finite label coordinate at {lbl_file}:{line_num}: {line!r}")

            if cls_float not in (0.0, 1.0) or not cls_float.is_integer():
                raise ValueError(f"Invalid class ID {parts[0]!r} at {lbl_file}:{line_num}: must be 0 or 1")

            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0):
                raise ValueError(f"xc, yc out of [0, 1] bounds at {lbl_file}:{line_num}: xc={xc}, yc={yc}")
            if not (0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                raise ValueError(f"bw, bh out of (0, 1] bounds at {lbl_file}:{line_num}: bw={bw}, bh={bh}")

            x1 = xc - bw / 2.0
            y1 = yc - bh / 2.0
            x2 = xc + bw / 2.0
            y2 = yc + bh / 2.0
            if x1 < -1e-4 or y1 < -1e-4 or x2 > 1.0 + 1e-4 or y2 > 1.0 + 1e-4:
                raise ValueError(
                    f"Box coordinates exceed normalized image bounds at {lbl_file}:{line_num}: [{x1:.6f}, {y1:.6f}, {x2:.6f}, {y2:.6f}]"
                )

    if actual_counts != exp_counts:
        raise ValueError(
            f"Split counts mismatch: expected {exp_counts}, got {actual_counts}"
        )

    return content


def select_crops(
    rows: list[dict[str, Any]],
    dataset: Path | str,
    train_per_class: int = 4000,
    val_per_class: int = 1000,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministically select size-stratified, class-balanced crops inheriting splits."""
    dataset_path = Path(dataset).resolve()
    limits = {"train": train_per_class, "val": val_per_class}

    split_pools: dict[str, dict[int, dict[str, list[dict[str, Any]]]]] = {
        "train": {0: {b: [] for b in SIZE_BINS}, 1: {b: [] for b in SIZE_BINS}},
        "val": {0: {b: [] for b in SIZE_BINS}, 1: {b: [] for b in SIZE_BINS}},
    }

    for row in rows:
        split = row["split"]
        if split not in split_pools:
            continue

        lbl_file = dataset_path / row["label"]
        w, h = int(row["width"]), int(row["height"])
        lbl_text = lbl_file.read_text(encoding="utf-8")

        image_cands: dict[tuple[int, str], list[dict[str, Any]]] = {}

        for line_idx, line in enumerate(lbl_text.splitlines()):
            line_str = line.strip()
            if not line_str:
                continue
            parts = line_str.split()
            if len(parts) != 5:
                continue
            try:
                cid = int(float(parts[0]))
                xc, yc, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            except ValueError:
                continue
            if cid not in (0, 1):
                continue

            box = yolo_to_xyxy(xc, yc, bw, bh, w, h)
            if box is None:
                continue

            x1, y1, x2, y2 = box
            shorter_side = min(x2 - x1, y2 - y1)
            size_bin = classify_size_bin(shorter_side)
            if size_bin is None:
                continue

            crop_box = sanitize_box(box, w, h, min_side=1, crop_expansion=0.12)
            if crop_box is None:
                continue

            cand = {
                "crop_id": f"{row['id']}_l{line_idx}_c{cid}",
                "image_id": row["id"],
                "split": split,
                "source_image": row["image"],
                "source_label": row["label"],
                "manifest_image": row["image"],
                "manifest_label": row["label"],
                "line_idx": line_idx,
                "box": [round(float(v), 2) for v in box],
                "crop_box": list(crop_box),
                "class_id": cid,
                "size_bin": size_bin,
                "shorter_side": shorter_side,
                "hashes": {
                    "image_sha256": str(row["sha256"]).lower(),
                    "label_sha256": str(row["label_sha256"]).lower(),
                },
            }
            image_cands.setdefault((cid, size_bin), []).append(cand)

        # Per image/class/bin retain ONE deterministic median by (shorter_side, line_idx)
        for (cid, size_bin), cands in image_cands.items():
            cands.sort(key=lambda c: (c["shorter_side"], c["line_idx"]))
            median_cand = cands[len(cands) // 2]
            split_pools[split][cid][size_bin].append(median_cand)

    selected_by_split: dict[str, list[dict[str, Any]]] = {}

    for split in ("train", "val"):
        req = limits[split]
        c0_pool = split_pools[split][0]
        c1_pool = split_pools[split][1]

        total_c0 = sum(len(c0_pool[b]) for b in SIZE_BINS)
        total_c1 = sum(len(c1_pool[b]) for b in SIZE_BINS)

        target = min(req, total_c0, total_c1)
        if target < 4:
            raise ValueError(
                f"Split '{split}' has fewer than 4 crops per class: class0={total_c0}, class1={total_c1}, target={target}"
            )

        split_selected_classes: dict[int, list[dict[str, Any]]] = {0: [], 1: []}

        for cid in (0, 1):
            class_pool = split_pools[split][cid]
            rng = random.Random(seed + (0 if split == "train" else 1000) + cid * 10)

            q = target // 3
            rem = target % 3
            quotas = {
                "[5,16)": q + (1 if rem > 0 else 0),
                "[16,40)": q + (1 if rem > 1 else 0),
                "[40,inf)": q,
            }

            selected: list[dict[str, Any]] = []
            surplus: list[dict[str, Any]] = []
            deficit = 0

            for b in SIZE_BINS:
                b_items = list(class_pool[b])
                b_items.sort(key=lambda x: (str(x["image_id"]), x["line_idx"]))
                q_b = quotas[b]
                if len(b_items) <= q_b:
                    selected.extend(b_items)
                    deficit += (q_b - len(b_items))
                else:
                    sampled = rng.sample(b_items, q_b)
                    selected.extend(sampled)
                    sampled_set = {x["crop_id"] for x in sampled}
                    surplus.extend([x for x in b_items if x["crop_id"] not in sampled_set])

            if deficit > 0:
                if len(surplus) < deficit:
                    raise ValueError(
                        f"Split '{split}' class {cid} cannot fulfill deficit {deficit} from surplus {len(surplus)}"
                    )
                surplus.sort(key=lambda x: (str(x["image_id"]), x["line_idx"]))
                additional = rng.sample(surplus, deficit)
                selected.extend(additional)

            selected.sort(key=lambda x: (str(x["image_id"]), x["line_idx"]))
            split_selected_classes[cid] = selected

        combined = split_selected_classes[0] + split_selected_classes[1]
        combined.sort(key=lambda x: (str(x["image_id"]), x["line_idx"], x["class_id"]))
        selected_by_split[split] = combined

    return selected_by_split


def select_balanced_threshold(
    probs: Sequence[float],
    labels: Sequence[int],
) -> dict[str, Any]:
    """Select decision threshold strictly on Val set maximizing the minimum of 4 rates.

    4 rates: Class 0 Precision & Recall, Class 1 Precision & Recall.
    Tie-breaking: max macro-F1, then closest to 0.5, then lower threshold.
    """
    if not isinstance(probs, (list, tuple)):
        probs = list(probs)
    if not isinstance(labels, (list, tuple)):
        labels = list(labels)

    if len(probs) != len(labels):
        raise ValueError(f"Length mismatch: len(probs)={len(probs)} vs len(labels)={len(labels)}")
    if not labels:
        raise ValueError("Cannot select threshold on empty predictions/labels")

    has_0 = False
    has_1 = False
    for idx, (p, lbl) in enumerate(zip(probs, labels)):
        if (
            isinstance(p, bool)
            or not isinstance(p, (int, float))
            or not math.isfinite(p)
            or not (0.0 <= float(p) <= 1.0)
        ):
            raise ValueError(f"Invalid probability at index {idx}: {p!r} (must be finite float in [0.0, 1.0])")
        if isinstance(lbl, bool) or lbl not in (0, 1):
            raise ValueError(f"Malformed label at index {idx}: {lbl!r} (must be int 0 or 1)")
        if lbl == 0:
            has_0 = True
        if lbl == 1:
            has_1 = True

    if not (has_0 and has_1):
        raise ValueError(
            f"select_balanced_threshold requires validation set containing both classes (0 and 1), "
            f"got counts: 0={labels.count(0)}, 1={labels.count(1)}"
        )

    grid = [round(0.005 * k, 6) for k in range(1, 200)]
    obs = [float(p) for p in probs if 0.0 < float(p) < 1.0]
    candidates = sorted(set(grid + [0.5] + obs))

    p_tensor = torch.tensor(probs, dtype=torch.float64)
    l_tensor = torch.tensor(labels, dtype=torch.int64)
    t_tensor = torch.tensor(candidates, dtype=torch.float64).unsqueeze(1)

    pred0 = (p_tensor.unsqueeze(0) >= t_tensor)
    is_c0 = (l_tensor == 0).unsqueeze(0)
    is_c1 = (l_tensor == 1).unsqueeze(0)

    tp_all = (pred0 & is_c0).sum(dim=1)
    fp_all = (pred0 & is_c1).sum(dim=1)
    tn_all = ((~pred0) & is_c1).sum(dim=1)
    fn_all = ((~pred0) & is_c0).sum(dim=1)

    evaluated_candidates: list[dict[str, Any]] = []

    for idx, t in enumerate(candidates):
        tp = int(tp_all[idx].item())
        fp = int(fp_all[idx].item())
        tn = int(tn_all[idx].item())
        fn = int(fn_all[idx].item())

        p0 = float(tp / (tp + fp)) if (tp + fp) > 0 else None
        r0 = float(tp / (tp + fn)) if (tp + fn) > 0 else None
        p1 = float(tn / (tn + fn)) if (tn + fn) > 0 else None
        r1 = float(tn / (tn + fp)) if (tn + fp) > 0 else None

        if p0 is None or r0 is None or p1 is None or r1 is None:
            feasible = False
            min4 = -1.0
            macro_f1 = 0.0
            f1_0 = 0.0
            f1_1 = 0.0
        else:
            feasible = True
            min4 = min(p0, r0, p1, r1)
            f1_0 = float((2.0 * p0 * r0) / (p0 + r0)) if (p0 + r0) > 0.0 else 0.0
            f1_1 = float((2.0 * p1 * r1) / (p1 + r1)) if (p1 + r1) > 0.0 else 0.0
            macro_f1 = float((f1_0 + f1_1) / 2.0)

        evaluated_candidates.append({
            "threshold": float(t),
            "feasible": feasible,
            "min4": float(min4),
            "macro_f1": float(macro_f1),
            "p0": p0,
            "r0": r0,
            "p1": p1,
            "r1": r1,
            "f1_0": f1_0,
            "f1_1": f1_1,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "sort_key": (
                1 if feasible else 0,
                min4,
                macro_f1,
                -abs(float(t) - 0.5),
                -float(t),
            ),
        })

    evaluated_candidates.sort(key=lambda x: x["sort_key"], reverse=True)
    best = evaluated_candidates[0]

    gate = "met" if (best["feasible"] and best["min4"] >= 0.93) else "unmet"

    return {
        "threshold": best["threshold"],
        "feasible": best["feasible"],
        "gate": gate,
        "min4": best["min4"] if best["feasible"] else None,
        "macro_f1": best["macro_f1"] if best["feasible"] else None,
        "class0_precision": best["p0"],
        "class0_recall": best["r0"],
        "class1_precision": best["p1"],
        "class1_recall": best["r1"],
        "class0_f1": best["f1_0"] if best["feasible"] else None,
        "class1_f1": best["f1_1"] if best["feasible"] else None,
        "confusion": {
            "tp": best["tp"],
            "fp": best["fp"],
            "tn": best["tn"],
            "fn": best["fn"],
        },
    }


def evaluate_subgroups(
    probs: Sequence[float],
    labels: Sequence[int],
    crops: Sequence[dict[str, Any]],
    threshold: float,
) -> dict[str, dict[str, Any]]:
    """Evaluate performance across size bins using the same selected threshold."""
    subgroups: dict[str, dict[str, Any]] = {}
    for sb in SIZE_BINS:
        sb_indices = [idx for idx, c in enumerate(crops) if c.get("size_bin") == sb]
        if not sb_indices:
            continue
        sb_probs = [probs[i] for i in sb_indices]
        sb_labels = [labels[i] for i in sb_indices]

        tp = sum(1 for p, y in zip(sb_probs, sb_labels) if y == 0 and p >= threshold)
        fp = sum(1 for p, y in zip(sb_probs, sb_labels) if y == 1 and p >= threshold)
        tn = sum(1 for p, y in zip(sb_probs, sb_labels) if y == 1 and p < threshold)
        fn = sum(1 for p, y in zip(sb_probs, sb_labels) if y == 0 and p < threshold)

        p0 = float(tp / (tp + fp)) if (tp + fp) > 0 else None
        r0 = float(tp / (tp + fn)) if (tp + fn) > 0 else None
        p1 = float(tn / (tn + fn)) if (tn + fn) > 0 else None
        r1 = float(tn / (tn + fp)) if (tn + fp) > 0 else None

        valid_rates = [v for v in (p0, r0, p1, r1) if v is not None]
        min4 = min(valid_rates) if len(valid_rates) == 4 else None

        subgroups[sb] = {
            "total_crops": len(sb_indices),
            "class0_count": sum(1 for y in sb_labels if y == 0),
            "class1_count": sum(1 for y in sb_labels if y == 1),
            "class0_precision": p0,
            "class0_recall": r0,
            "class1_precision": p1,
            "class1_recall": r1,
            "min4": min4,
            "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        }
    return subgroups


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Path to dataset directory")
    parser.add_argument(
        "--expected-manifest-sha256",
        type=str,
        required=True,
        help="Expected 64-hex SHA-256 of dataset manifest.json",
    )
    parser.add_argument("--output", type=Path, required=True, help="New output subdir under runs/")
    parser.add_argument("--device", default="cpu", help="Device string ('cpu' or 'cuda' or GPU index)")
    parser.add_argument("--train-per-class", type=int, default=4000, help="Train crops per class")
    parser.add_argument("--val-per-class", type=int, default=1000, help="Val crops per class")
    parser.add_argument("--batch", type=int, default=32, help="Encoding batch size")
    parser.add_argument("--steps", type=int, default=1600, help="Training optimization steps")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.train_per_class <= 0 or args.val_per_class <= 0 or args.batch <= 0 or args.steps <= 0:
        parser.error("train-per-class, val-per-class, batch, and steps must be positive integers")

    raw_expected = args.expected_manifest_sha256
    if (
        isinstance(raw_expected, bool)
        or not isinstance(raw_expected, str)
        or len(raw_expected) != 64
        or not all(c in "0123456789abcdef" for c in raw_expected)
    ):
        parser.error("--expected-manifest-sha256 must be a 64-character lowercase hex string")
    expected_sha = raw_expected

    dataset_path = args.dataset.resolve()
    try:
        dataset_path.relative_to(ROOT.resolve())
    except ValueError:
        parser.error(f"Dataset path must be inside the project: {dataset_path}")
    if not dataset_path.is_dir():
        parser.error(f"Dataset directory not found: {dataset_path}")

    out_dir = args.output.resolve()
    runs_dir = (ROOT / "runs").resolve()
    try:
        out_dir.relative_to(runs_dir)
    except ValueError:
        parser.error(f"Output must be a subdirectory under runs/: {out_dir}")
    if out_dir == runs_dir:
        parser.error("Output cannot be the runs/ directory itself")
    if out_dir.exists():
        parser.error(f"Output directory already exists: {out_dir}")

    device = normalize_device(args.device)

    print(f"Validating dataset manifest at {dataset_path}...")
    rows = validate_manifest(dataset_path, expected_sha)
    manifest_file = dataset_path / "manifest.json"
    actual_manifest_sha = stream_sha256(manifest_file).lower()

    print(f"Selecting stratified crops (train={args.train_per_class}, val={args.val_per_class})...")
    crops_by_split = select_crops(
        rows,
        dataset_path,
        train_per_class=args.train_per_class,
        val_per_class=args.val_per_class,
        seed=args.seed,
    )

    out_dir.mkdir(parents=True, exist_ok=False)

    jsonl_path = out_dir / "selected-crops.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for split in ("train", "val"):
            for crop in crops_by_split.get(split, []):
                f.write(json.dumps(crop, ensure_ascii=False) + "\n")

    actual_counts = {
        split: {
            "0": sum(1 for c in crops_by_split.get(split, []) if c["class_id"] == 0),
            "1": sum(1 for c in crops_by_split.get(split, []) if c["class_id"] == 1),
            "bins": {
                b: sum(1 for c in crops_by_split.get(split, []) if c["size_bin"] == b)
                for b in SIZE_BINS
            },
        }
        for split in ("train", "val")
    }

    progress_file = out_dir / "progress.json"

    print(f"Loading CLIP ViT-B/32 encoder on {device}...")
    with gpu_lease(device):
        model, preprocess, encoder_sha, _ = load_clip_encoder(ROOT, device=device)

        print("Encoding train crops...")
        train_feats, train_labels, train_enc_sec = encode_split_crops(
            crops_by_split["train"],
            dataset_path,
            model,
            preprocess,
            device,
            batch_size=args.batch,
            progress_file=progress_file,
            split_name="train",
        )

        print("Encoding val crops...")
        val_feats, val_labels, val_enc_sec = encode_split_crops(
            crops_by_split["val"],
            dataset_path,
            model,
            preprocess,
            device,
            batch_size=args.batch,
            progress_file=progress_file,
            split_name="val",
        )

    torch.save({"features": train_feats, "labels": train_labels}, out_dir / "train-features.pt")
    torch.save({"features": val_feats, "labels": val_labels}, out_dir / "val-features.pt")

    print(f"Training logistic head (steps={args.steps})...")
    weights, bias, train_sec = train_logistic_head(
        train_feats,
        train_labels,
        steps=args.steps,
        lr=0.003,
        weight_decay=0.0001,
        seed=args.seed,
        progress_file=progress_file,
    )

    print("Evaluating probabilities on Val crops...")
    val_probs = predict_prob(val_feats, weights, bias)
    val_results = select_balanced_threshold(val_probs, val_labels.tolist())

    best_t = val_results["threshold"]
    gate = val_results["gate"]
    subgroups = evaluate_subgroups(val_probs, val_labels.tolist(), crops_by_split["val"], best_t)

    head_dict = {
        "coefficients": weights,
        "bias": float(bias),
        "threshold": float(best_t),
        "crop_expansion": 0.12,
        "encoder_sha256": encoder_sha.lower(),
        "feature_dim": FEATURE_DIM,
        "architecture": "CLIP-ViT-B/32 + L2-Logistic",
        "dataset_manifest_sha256": expected_sha.lower(),
        "source_manifest_sha256": actual_manifest_sha.lower(),
        "method": "size-stratified-current-split",
        "min_side": 1,
        "threshold_gate": gate,
        "threshold_feasible": val_results["feasible"],
    }
    validated_head = validate_head_params(head_dict)
    validated_head["method"] = "size-stratified-current-split"
    validated_head["min_side"] = 1
    atomic_json(out_dir / "head.json", validated_head)

    experiment_meta = {
        "experiment": "stratified_head_training",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "candidate_inactive",
        "active_deployed": False,
        "selection_scope": "Classification-only Val sampled; no independent Test evaluated; not web accepted",
        "seed": args.seed,
        "controls": {
            "train_per_class": args.train_per_class,
            "val_per_class": args.val_per_class,
            "batch_size": args.batch,
            "steps": args.steps,
            "lr": 0.003,
            "weight_decay": 0.0001,
            "crop_expansion": 0.12,
            "min_source_short_side": 5,
            "device": device,
        },
        "digests": {
            "expected_manifest_sha256": expected_sha.lower(),
            "source_manifest_sha256": actual_manifest_sha.lower(),
            "clip_encoder_sha256": encoder_sha.lower(),
            "selected_crops_sha256": stream_sha256(jsonl_path),
            "train_features_sha256": stream_sha256(out_dir / "train-features.pt"),
            "val_features_sha256": stream_sha256(out_dir / "val-features.pt"),
            "head_sha256": stream_sha256(out_dir / "head.json"),
        },
        "dataset_root": str(dataset_path),
        "output_dir": str(out_dir),
        "metrics": {
            "val_threshold": best_t,
            "val_gate": gate,
            "val_rates": val_results,
            "val_subgroups": subgroups,
        },
        "actual_crop_counts": actual_counts,
        "timings": {
            "train_encoding_seconds": round(train_enc_sec, 2),
            "val_encoding_seconds": round(val_enc_sec, 2),
            "training_seconds": round(train_sec, 2),
        },
        "warnings": [
            "Classification-only Val sampled; no independent Test evaluated.",
            "Candidate is inactive; no changes made to active model registry.",
        ],
    }
    atomic_json(out_dir / "experiment.json", experiment_meta)
    atomic_json(progress_file, {
        "phase": "completed",
        "status": "candidate_inactive",
        "steps": args.steps,
        "val_gate": gate,
        "min4": val_results.get("min4"),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    })

    print(f"Training completed successfully. Artifacts written to {out_dir}")
    print(f"Val gate status: {gate} (threshold={best_t:.4f}, min4={val_results.get('min4')})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
