"""Offline learned head-vs-background crop learner on current dataset split.

Trains balanced binary logistic head (label 0 = head, label 1 = background)
using frozen CLIP ViT-B/32 encoder on current dataset Train crops and selects
decision threshold strictly on Val crops.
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
    FEATURE_DIM,
    load_clip_encoder,
    predict_prob,
    sanitize_box,
    yolo_to_xyxy,
)
from scripts.train_stratified_head import (
    SIZE_BINS,
    classify_size_bin,
    validate_manifest,
)
from scripts.train_supervised_head import (
    atomic_json,
    encode_split_crops,
    gpu_lease,
    normalize_device,
    train_logistic_head,
)


def intersects_box(a: Sequence[float], b: Sequence[float], padding: float = 4.0) -> bool:
    """Check if box a intersects box b expanded by padding on all sides."""
    return (
        min(a[2], b[2] + padding) > max(a[0], b[0] - padding)
        and min(a[3], b[3] + padding) > max(a[1], b[1] - padding)
    )


def select_head_presence_crops(
    rows: list[dict[str, Any]],
    dataset: Path | str,
    train_per_class: int = 3000,
    val_per_class: int = 750,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Sample balanced head (positive) and background (negative) crops strictly from Train/Val."""
    dataset_path = Path(dataset).resolve()
    limits = {"train": train_per_class, "val": val_per_class}

    split_rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    for r in rows:
        sp = r.get("split")
        if sp in split_rows:
            split_rows[sp].append(r)

    selected_by_split: dict[str, list[dict[str, Any]]] = {}

    for split in ("train", "val"):
        limit = limits[split]
        cur_rows = split_rows[split]

        # 1. Collect all eligible GT heads (Positives, label 0)
        pos_by_bin: dict[str, list[dict[str, Any]]] = {b: [] for b in SIZE_BINS}
        neg_by_bin: dict[str, list[dict[str, Any]]] = {b: [] for b in SIZE_BINS}

        rng_split = random.Random(seed + (111 if split == "train" else 222))

        for row in cur_rows:
            lbl_file = dataset_path / row["label"]
            w, h = int(row["width"]), int(row["height"])
            lbl_text = lbl_file.read_text(encoding="utf-8")

            all_image_heads: list[dict[str, Any]] = []
            all_gt_boxes: list[list[float]] = []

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

                all_gt_boxes.append(list(box))

                x1, y1, x2, y2 = box
                shorter_side = min(x2 - x1, y2 - y1)
                if not (5.0 <= shorter_side <= 160.0):
                    continue

                size_bin = classify_size_bin(shorter_side)
                if size_bin is None:
                    continue

                crop_box = sanitize_box(box, w, h, min_side=1, crop_expansion=0.0)
                if crop_box is None:
                    continue

                actual_head_side = min(crop_box[2] - crop_box[0], crop_box[3] - crop_box[1])
                if not (5 <= actual_head_side <= 160):
                    continue

                size_bin = classify_size_bin(float(actual_head_side))
                if size_bin is None:
                    continue

                all_image_heads.append({
                    "crop_id": f"{row['id']}_head_l{line_idx}",
                    "image_id": row["id"],
                    "split": split,
                    "source_image": row["image"],
                    "source_label": row["label"],
                    "manifest_image": row["image"],
                    "manifest_label": row["label"],
                    "line_idx": line_idx,
                    "box": [round(float(v), 2) for v in box],
                    "crop_box": list(crop_box),
                    "class_id": 0,
                    "label": 0,
                    "gt_class": cid,
                    "source": "annotated_head",
                    "size_bin": size_bin,
                    "shorter_side": float(actual_head_side),
                    "hashes": {
                        "image_sha256": str(row["sha256"]).lower(),
                        "label_sha256": str(row["label_sha256"]).lower(),
                    },
                })

            # Sample at most 4 distinct GT heads per source image
            if len(all_image_heads) <= 4:
                selected_img_heads = all_image_heads
            else:
                all_image_heads.sort(key=lambda c: (c["shorter_side"], c["line_idx"]))
                # Deterministic selection across sizes
                step = len(all_image_heads) / 4.0
                selected_img_heads = [all_image_heads[int(i * step)] for i in range(4)]

            for hd in selected_img_heads:
                pos_by_bin[hd["size_bin"]].append(hd)

            # 2. Sample Negatives (label 1: background / body)
            # Up to 3 negatives per source-image, bounded trials
            img_neg_cands: list[list[float]] = []

            # A: Matched-size body boxes below heads
            for gt_b in all_gt_boxes[:4]:
                gx1, gy1, gx2, gy2 = gt_b
                gw = gx2 - gx1
                gh = gy2 - gy1
                img_neg_cands.extend([
                    [gx1 - 0.25 * gw, gy2 + 4.0, gx2 + 0.25 * gw, gy2 + 4.0 + 1.5 * gh],
                    [gx1, gy2 + 4.0 + 1.5 * gh, gx2, gy2 + 4.0 + 3.0 * gh],
                    [gx1 - 0.5 * gw, gy2 + 4.0, gx1 - 4.0, gy2 + 4.0 + 2.0 * gh],
                    [gx2 + 4.0, gy2 + 4.0, gx2 + 0.5 * gw, gy2 + 4.0 + 2.0 * gh],
                ])

            # B: Random background patches matching size regimes
            img_seed = int(hashlib.sha256(f"{seed}_{row['id']}".encode("utf-8")).hexdigest()[:8], 16)
            rng_img = random.Random(img_seed)

            for b_spec in ((5.0, 15.9), (16.0, 39.9), (40.0, min(160.0, float(w), float(h)))):
                min_s, max_s = b_spec
                if min_s > max_s or min_s >= min(w, h):
                    continue
                for _ in range(6):
                    bw_s = rng_img.uniform(min_s, max_s)
                    bh_s = rng_img.uniform(min_s, max_s)
                    if bw_s > w or bh_s > h:
                        continue
                    l_pos = rng_img.uniform(0, max(0.0, w - bw_s))
                    t_pos = rng_img.uniform(0, max(0.0, h - bh_s))
                    img_neg_cands.append([l_pos, t_pos, l_pos + bw_s, t_pos + bh_s])

            rng_img.shuffle(img_neg_cands)

            accepted_img_negs: list[dict[str, Any]] = []
            seen_crop_boxes: set[tuple[int, int, int, int]] = set()

            for n_idx, cand in enumerate(img_neg_cands):
                if len(accepted_img_negs) >= 3:
                    break

                cx1 = max(0.0, cand[0])
                cy1 = max(0.0, cand[1])
                cx2 = min(float(w), cand[2])
                cy2 = min(float(h), cand[3])
                c_side = min(cx2 - cx1, cy2 - cy1)
                if c_side < 5.0:
                    continue

                # Initial float clearance check
                cand_box = [cx1, cy1, cx2, cy2]
                if any(intersects_box(cand_box, gt, padding=4.0) for gt in all_gt_boxes):
                    continue

                # Integer rounded crop_box
                crop_box_int = (int(round(cx1)), int(round(cy1)), int(round(cx2)), int(round(cy2)))
                ix1, iy1, ix2, iy2 = crop_box_int
                if ix1 < 0 or iy1 < 0 or ix2 > w or iy2 > h or ix2 <= ix1 or iy2 <= iy1:
                    continue

                # Actual integer shorter side
                actual_side = min(ix2 - ix1, iy2 - iy1)
                if actual_side < 5:
                    continue

                # Recheck integer-rounded crop_box against ALL GT boxes expanded 4px!
                int_cand_box = [float(ix1), float(iy1), float(ix2), float(iy2)]
                if any(intersects_box(int_cand_box, gt, padding=4.0) for gt in all_gt_boxes):
                    continue

                if crop_box_int in seen_crop_boxes:
                    continue
                seen_crop_boxes.add(crop_box_int)

                size_bin = classify_size_bin(float(actual_side))
                if size_bin is None:
                    continue

                neg_rec = {
                    "crop_id": f"{row['id']}_neg_{len(accepted_img_negs)}",
                    "image_id": row["id"],
                    "split": split,
                    "source_image": row["image"],
                    "source_label": row["label"],
                    "manifest_image": row["image"],
                    "manifest_label": row["label"],
                    "line_idx": -1,
                    "box": [round(float(v), 2) for v in int_cand_box],
                    "crop_box": list(crop_box_int),
                    "class_id": 1,
                    "label": 1,
                    "gt_class": None,
                    "source": "head_excluded_background",
                    "size_bin": size_bin,
                    "shorter_side": float(actual_side),
                    "hashes": {
                        "image_sha256": str(row["sha256"]).lower(),
                        "label_sha256": str(row["label_sha256"]).lower(),
                    },
                }
                accepted_img_negs.append(neg_rec)
                neg_by_bin[size_bin].append(neg_rec)

        # 3. Quota sampling for positives (class 0)
        total_pos = sum(len(pos_by_bin[b]) for b in SIZE_BINS)
        total_neg = sum(len(neg_by_bin[b]) for b in SIZE_BINS)

        if total_pos < limit:
            raise ValueError(
                f"Split '{split}' has insufficient positive heads: found {total_pos}, requested {limit}"
            )
        if total_neg < limit:
            raise ValueError(
                f"Split '{split}' has insufficient negative background crops: found {total_neg}, requested {limit}"
            )

        q = limit // 3
        rem = limit % 3
        quotas = {
            "[5,16)": q + (1 if rem > 0 else 0),
            "[16,40)": q + (1 if rem > 1 else 0),
            "[40,inf)": q,
        }

        # Select positives
        rng_pos = random.Random(seed + (333 if split == "train" else 444))
        sel_pos: list[dict[str, Any]] = []
        pos_surplus: list[dict[str, Any]] = []
        pos_deficit = 0

        for b in SIZE_BINS:
            items = list(pos_by_bin[b])
            items.sort(key=lambda x: (str(x["image_id"]), x["line_idx"]))
            qb = quotas[b]
            if len(items) <= qb:
                sel_pos.extend(items)
                pos_deficit += (qb - len(items))
            else:
                sampled = rng_pos.sample(items, qb)
                sel_pos.extend(sampled)
                s_ids = {x["crop_id"] for x in sampled}
                pos_surplus.extend([x for x in items if x["crop_id"] not in s_ids])

        if pos_deficit > 0:
            pos_surplus.sort(key=lambda x: (str(x["image_id"]), x["line_idx"]))
            sel_pos.extend(rng_pos.sample(pos_surplus, pos_deficit))

        # Select negatives
        rng_neg = random.Random(seed + (555 if split == "train" else 666))
        sel_neg: list[dict[str, Any]] = []
        neg_surplus: list[dict[str, Any]] = []
        neg_deficit = 0

        for b in SIZE_BINS:
            items = list(neg_by_bin[b])
            items.sort(key=lambda x: (str(x["image_id"]), x["crop_id"]))
            qb = quotas[b]
            if len(items) <= qb:
                sel_neg.extend(items)
                neg_deficit += (qb - len(items))
            else:
                sampled = rng_neg.sample(items, qb)
                sel_neg.extend(sampled)
                s_ids = {x["crop_id"] for x in sampled}
                neg_surplus.extend([x for x in items if x["crop_id"] not in s_ids])

        if neg_deficit > 0:
            neg_surplus.sort(key=lambda x: (str(x["image_id"]), x["crop_id"]))
            sel_neg.extend(rng_neg.sample(neg_surplus, neg_deficit))

        combined = sel_pos + sel_neg
        combined.sort(key=lambda x: (str(x["image_id"]), x["crop_id"]))
        selected_by_split[split] = combined

    return selected_by_split


def select_head_presence_threshold(
    probs: Sequence[float],
    labels: Sequence[int],
) -> dict[str, Any]:
    """Select decision threshold on Val set.

    Primary objective: maximize backgroundRejection subject to headRecall >= 0.98
    and both-class P/R >= 0.93. Tie-breaking: min4, macro-F1, closest to 0.5, lower threshold.
    If no candidate is feasible, returns diagnostic best-min4 threshold with eligible=False.
    """
    if not isinstance(probs, (list, tuple)):
        probs = list(probs)
    if not isinstance(labels, (list, tuple)):
        labels = list(labels)

    if len(probs) != len(labels):
        raise ValueError(f"Length mismatch: len(probs)={len(probs)} vs len(labels)={len(labels)}")
    if not labels:
        raise ValueError("Cannot select threshold on empty validation data")

    has_0 = False
    has_1 = False
    for idx, (p, lbl) in enumerate(zip(probs, labels)):
        if (
            isinstance(p, bool)
            or not isinstance(p, (int, float))
            or not math.isfinite(p)
            or not (0.0 <= float(p) <= 1.0)
        ):
            raise ValueError(f"Invalid probability at index {idx}: {p!r}")
        if isinstance(lbl, bool) or lbl not in (0, 1):
            raise ValueError(f"Malformed label at index {idx}: {lbl!r}")
        if lbl == 0:
            has_0 = True
        if lbl == 1:
            has_1 = True

    if not (has_0 and has_1):
        raise ValueError("Validation set must contain both head (0) and background (1) classes")

    # Fine grid + observed distinct probabilities + nextafter neighbors
    grid = [round(0.005 * k, 6) for k in range(1, 200)]
    obs_vals: list[float] = []
    for p in probs:
        fp = float(p)
        if 0.0 < fp < 1.0:
            obs_vals.append(fp)
            up = math.nextafter(fp, 1.0)
            dn = math.nextafter(fp, 0.0)
            if 0.0 < up < 1.0:
                obs_vals.append(up)
            if 0.0 < dn < 1.0:
                obs_vals.append(dn)

    candidates = sorted(set(grid + [0.5] + obs_vals))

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

    all_evals: list[dict[str, Any]] = []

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
            min4 = -1.0
            macro_f1 = 0.0
            f1_0 = 0.0
            f1_1 = 0.0
            feasible = False
        else:
            min4 = min(p0, r0, p1, r1)
            f1_0 = float((2.0 * p0 * r0) / (p0 + r0)) if (p0 + r0) > 0.0 else 0.0
            f1_1 = float((2.0 * p1 * r1) / (p1 + r1)) if (p1 + r1) > 0.0 else 0.0
            macro_f1 = float((f1_0 + f1_1) / 2.0)
            feasible = bool(r0 >= 0.98 and min4 >= 0.93)

        all_evals.append({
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
            "headRecall": r0 if r0 is not None else 0.0,
            "backgroundRejection": r1 if r1 is not None else 0.0,
        })

    feasible_evals = [e for e in all_evals if e["feasible"]]

    if feasible_evals:
        # Maximize backgroundRejection, then min4, macro-F1, proximity to 0.5, lower threshold
        feasible_evals.sort(
            key=lambda e: (
                e["backgroundRejection"],
                e["min4"],
                e["macro_f1"],
                -abs(e["threshold"] - 0.5),
                -e["threshold"],
            ),
            reverse=True,
        )
        best = feasible_evals[0]
        eligible = True
    else:
        # Diagnostic best-min4 threshold when infeasible
        all_evals.sort(
            key=lambda e: (
                e["min4"],
                e["macro_f1"],
                -abs(e["threshold"] - 0.5),
                -e["threshold"],
            ),
            reverse=True,
        )
        best = all_evals[0]
        eligible = False

    return {
        "threshold": float(best["threshold"]),
        "eligible": eligible,
        "feasible": eligible,
        "headRecall": best["r0"],
        "backgroundRejection": best["r1"],
        "min4": best["min4"] if best["min4"] >= 0.0 else None,
        "macro_f1": best["macro_f1"] if best["min4"] >= 0.0 else None,
        "class0_precision": best["p0"],
        "class0_recall": best["r0"],
        "class0_f1": best["f1_0"] if best["min4"] >= 0.0 else None,
        "class1_precision": best["p1"],
        "class1_recall": best["r1"],
        "class1_f1": best["f1_1"] if best["min4"] >= 0.0 else None,
        "confusion": {
            "tp": best["tp"],
            "fp": best["fp"],
            "tn": best["tn"],
            "fn": best["fn"],
            "heads": best["tp"] + best["fn"],
            "background": best["tn"] + best["fp"],
            "missedHeads": best["fn"],
            "falseHeads": best["fp"],
        },
    }


def evaluate_presence_subgroups(
    probs: Sequence[float],
    labels: Sequence[int],
    crops: Sequence[dict[str, Any]],
    threshold: float,
) -> dict[str, dict[str, Any]]:
    """Evaluate subgroup performance by size bin on validation crops using the chosen threshold."""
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
            "heads_count": sum(1 for y in sb_labels if y == 0),
            "background_count": sum(1 for y in sb_labels if y == 1),
            "head_recall": r0,
            "background_rejection": r1,
            "head_precision": p0,
            "background_precision": p1,
            "min4": min4,
            "confusion": {
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "missedHeads": fn,
                "falseHeads": fp,
            },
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
    parser.add_argument("--train-per-class", type=int, default=3000, help="Train crops per class")
    parser.add_argument("--val-per-class", type=int, default=750, help="Val crops per class")
    parser.add_argument("--batch", type=int, default=32, help="Encoding batch size")
    parser.add_argument("--steps", type=int, default=1200, help="Training optimization steps")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    parser.add_argument(
        "--selection-only",
        action="store_true",
        help="Run manifest validation and crop selection audit only, then exit before encoder loading",
    )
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
    torch.set_num_threads(4)
    start_time = time.perf_counter()

    print(f"Validating dataset manifest at {dataset_path}...")
    rows = validate_manifest(dataset_path, expected_sha)
    manifest_file = dataset_path / "manifest.json"
    actual_manifest_sha = stream_sha256(manifest_file).lower()

    print(f"Sampling head and background crops (train={args.train_per_class}, val={args.val_per_class})...")
    crops_by_split = select_head_presence_crops(
        rows,
        dataset_path,
        train_per_class=args.train_per_class,
        val_per_class=args.val_per_class,
        seed=args.seed,
    )

    # Output directory created only after sources are sampled and validated
    out_dir.mkdir(parents=True, exist_ok=False)

    jsonl_path = out_dir / "selected-crops.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for split in ("train", "val"):
            for crop in crops_by_split.get(split, []):
                f.write(json.dumps(crop, ensure_ascii=False) + "\n")

    crop_sha = stream_sha256(jsonl_path).lower()

    actual_counts = {
        split: {
            "heads": sum(1 for c in crops_by_split.get(split, []) if c["class_id"] == 0),
            "background": sum(1 for c in crops_by_split.get(split, []) if c["class_id"] == 1),
            "bins": {
                b: sum(1 for c in crops_by_split.get(split, []) if c["size_bin"] == b)
                for b in SIZE_BINS
            },
        }
        for split in ("train", "val")
    }

    progress_file = out_dir / "progress.json"

    if args.selection_only:
        selection_meta = {
            "experiment": "current_head_presence_selection_audit",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "selection_only": True,
            "seed": args.seed,
            "controls": {
                "train_per_class": args.train_per_class,
                "val_per_class": args.val_per_class,
                "min_source_head_side": 5.0,
                "max_source_head_side": 160.0,
                "negative_gt_padding": 4.0,
                "negative_min_side": 5.0,
            },
            "digests": {
                "expected_manifest_sha256": expected_sha.lower(),
                "source_manifest_sha256": actual_manifest_sha.lower(),
                "crop_manifest_sha256": crop_sha.lower(),
            },
            "dataset_root": str(dataset_path),
            "output_dir": str(out_dir),
            "actual_crop_counts": actual_counts,
            "warnings": [
                "Negatives are inferred from nonoverlap with source labels; incomplete source labels can introduce label noise.",
                "Review negative contact sheets and audit hashes before accepting downstream training.",
            ],
        }
        atomic_json(out_dir / "selection.json", selection_meta)
        atomic_json(
            progress_file,
            {
                "phase": "selection_complete",
                "crop_manifest_sha256": crop_sha,
                "counts": actual_counts,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        print(f"Selection audit complete. Artifacts written to {out_dir}")
        return 0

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

    train_feat_path = out_dir / "train-features.pt"
    val_feat_path = out_dir / "val-features.pt"
    torch.save({"features": train_feats, "labels": train_labels}, train_feat_path)
    torch.save({"features": val_feats, "labels": val_labels}, val_feat_path)

    train_feats_sha = stream_sha256(train_feat_path).lower()
    val_feats_sha = stream_sha256(val_feat_path).lower()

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
    val_results = select_head_presence_threshold(val_probs, val_labels.tolist())

    best_t = val_results["threshold"]
    eligible = val_results["eligible"]
    subgroups = evaluate_presence_subgroups(val_probs, val_labels.tolist(), crops_by_split["val"], best_t)
    total_elapsed = time.perf_counter() - start_time

    profile = {
        "protocol": "head-presence-logistic-clip-v1",
        "scope": "Train/Val candidate only; not independent Test",
        "encoderSha256": encoder_sha.lower(),
        "manifestSha256": actual_manifest_sha.lower(),
        "cropManifestSha256": crop_sha.lower(),
        "coefficients": weights,
        "bias": float(bias),
        "threshold": float(best_t),
        "eligible": eligible,
        "selection": "maximum background rejection subject to Val head recall >= 0.98 and both-class P/R >= 0.93",
        "candidateVal": val_results,
        "subgroups": subgroups,
        "counts": actual_counts,
        "trainingSeconds": round(train_sec, 2),
        "elapsedSeconds": round(total_elapsed, 2),
        "negativeAnnotationLimit": "Negatives are inferred from nonoverlap with source labels; incomplete source labels can introduce label noise.",
        "calibrationScope": "Train/Val crops; not independent Test",
    }
    profile_path = out_dir / "head-presence.json"
    atomic_json(profile_path, profile)
    head_presence_sha = stream_sha256(profile_path).lower()

    experiment_meta = {
        "experiment": "current_head_presence_training",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "candidate_inactive",
        "active_deployed": False,
        "selection_scope": "Train/Val crops; not independent Test; not web accepted",
        "seed": args.seed,
        "controls": {
            "train_per_class": args.train_per_class,
            "val_per_class": args.val_per_class,
            "batch_size": args.batch,
            "steps": args.steps,
            "lr": 0.003,
            "weight_decay": 0.0001,
            "device": device,
        },
        "digests": {
            "expected_manifest_sha256": expected_sha.lower(),
            "source_manifest_sha256": actual_manifest_sha.lower(),
            "clip_encoder_sha256": encoder_sha.lower(),
            "crop_manifest_sha256": crop_sha.lower(),
            "train_features_sha256": train_feats_sha,
            "val_features_sha256": val_feats_sha,
            "head_presence_sha256": head_presence_sha,
        },
        "dataset_root": str(dataset_path),
        "output_dir": str(out_dir),
        "metrics": {
            "threshold": best_t,
            "eligible": eligible,
            "val_results": val_results,
            "subgroups": subgroups,
        },
        "actual_crop_counts": actual_counts,
        "timings": {
            "train_encoding_seconds": round(train_enc_sec, 2),
            "val_encoding_seconds": round(val_enc_sec, 2),
            "training_seconds": round(train_sec, 2),
            "total_elapsed_seconds": round(total_elapsed, 2),
        },
        "warnings": [
            "Classification-only Val sampled; no independent Test evaluated.",
            "Candidate is inactive; no changes made to active model registry.",
        ],
    }
    atomic_json(out_dir / "experiment.json", experiment_meta)

    atomic_json(
        progress_file,
        {
            "phase": "complete",
            "eligible": eligible,
            "threshold": best_t,
            "headRecall": val_results.get("headRecall"),
            "backgroundRejection": val_results.get("backgroundRejection"),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        },
    )

    print(f"Presence training complete. Artifacts saved to {out_dir}")
    print(
        f"Threshold: {best_t:.4f}, Eligible: {eligible}, "
        f"HeadRecall: {val_results.get('headRecall')}, "
        f"BackgroundRejection: {val_results.get('backgroundRejection')}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
