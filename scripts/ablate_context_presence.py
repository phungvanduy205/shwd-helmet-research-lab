"""Controlled offline comparison of frozen-CLIP head/background representations.

Compares:
  (A) tight-crop logistic (512 -> 1)
  (B) paired logistic (1024 -> 1)
  (C) paired MLP (1024 -> 64 -> ReLU -> Dropout(0.2) -> 1)

Key invariants:
- Consumes validated prior selection run cache and current dataset Train/Val splits.
- Never reads or evaluates Test image or label bytes.
- Internal model selection uses strictly an 80/20 train-fit / train-stopping split by image_id.
- External Val is used only for post-training threshold calibration and admission evaluation.
- All models output pHead = P(label == 0 | crop).
"""
from __future__ import annotations

import argparse
import copy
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
import torch.nn as nn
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
)
from scripts.train_current_head_presence import (
    evaluate_presence_subgroups,
    select_head_presence_threshold,
)
from scripts.train_stratified_head import SIZE_BINS, validate_manifest
from scripts.train_supervised_head import (
    atomic_json,
    gpu_lease,
    normalize_device,
    resolve_bounded_path,
)

MAX_CACHE_FILE_BYTES = 128 * 1024 * 1024  # 128 MiB


def validate_path_safety(
    selection_run: Path,
    dataset: Path,
    output: Path,
) -> tuple[Path, Path, Path]:
    """Validate path containment, existence, and prevent ancestry conflicts or overwrites."""
    project_root = ROOT.resolve()

    dataset_path = dataset.resolve()
    try:
        dataset_path.relative_to(project_root)
    except ValueError:
        raise ValueError(f"Dataset path must be inside the project: {dataset_path}")
    if not dataset_path.is_dir():
        raise ValueError(f"Dataset directory not found: {dataset_path}")

    run_path = selection_run.resolve()
    try:
        run_path.relative_to(project_root)
    except ValueError:
        raise ValueError(f"Selection run must be inside the project: {run_path}")
    if not run_path.is_dir():
        raise ValueError(f"Selection run directory not found: {run_path}")

    runs_dir = (ROOT / "runs").resolve()
    out_dir = output.resolve()
    try:
        out_dir.relative_to(runs_dir)
    except ValueError:
        raise ValueError(f"Output must be a subdirectory under runs/: {out_dir}")
    if out_dir == runs_dir:
        raise ValueError("Output cannot be the runs/ directory itself")
    if out_dir.exists():
        raise ValueError(f"Output directory already exists: {out_dir}")

    # Bidirectional ancestry checks using is_relative_to (or relative_to check)
    def _is_ancestor_or_same(a: Path, b: Path) -> bool:
        try:
            a.relative_to(b)
            return True
        except ValueError:
            return False

    if _is_ancestor_or_same(out_dir, dataset_path):
        raise ValueError(f"Output directory cannot be inside dataset directory: {out_dir}")
    if _is_ancestor_or_same(dataset_path, out_dir):
        raise ValueError(f"Dataset directory cannot be inside output directory: {dataset_path}")
    if _is_ancestor_or_same(out_dir, run_path):
        raise ValueError(f"Output directory cannot be inside selection run directory: {out_dir}")
    if _is_ancestor_or_same(run_path, out_dir):
        raise ValueError(f"Selection run directory cannot be inside output directory: {run_path}")

    return run_path, dataset_path, out_dir


def _check_file_bounded(path: Path, max_bytes: int = MAX_CACHE_FILE_BYTES) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    st_size = path.stat().st_size
    if st_size > max_bytes:
        raise ValueError(f"File {path.name} exceeds {max_bytes} bytes (size={st_size})")


def load_and_validate_selection_cache(
    selection_run: Path,
    dataset_path: Path,
    expected_manifest_sha: str,
) -> dict[str, Any]:
    """Load prior selection run crops and features, strictly validating hashes, order, and labels BEFORE tensor loading."""
    exp_file = selection_run / "experiment.json"
    crops_file = selection_run / "selected-crops.jsonl"
    train_feat_file = selection_run / "train-features.pt"
    val_feat_file = selection_run / "val-features.pt"

    # Enforce size bounds and existence
    for f in (exp_file, crops_file, train_feat_file, val_feat_file):
        _check_file_bounded(f)

    # 1. Read selection_run/experiment.json and validate digests BEFORE tensor load
    try:
        exp_meta = json.loads(exp_file.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Malformed experiment.json in {selection_run}: {exc}") from exc

    if not isinstance(exp_meta, dict):
        raise ValueError(f"experiment.json in {selection_run} must be a JSON object")

    digests = exp_meta.get("digests")
    if not isinstance(digests, dict):
        digests = exp_meta

    exact_digest_keys = (
        "source_manifest_sha256",
        "expected_manifest_sha256",
        "crop_manifest_sha256",
        "train_features_sha256",
        "val_features_sha256",
        "clip_encoder_sha256",
    )
    for k in exact_digest_keys:
        v = digests.get(k)
        if (
            isinstance(v, bool)
            or not isinstance(v, str)
            or len(v) != 64
            or not all(c in "0123456789abcdef" for c in v.lower())
        ):
            raise ValueError(f"experiment.json missing valid 64-hex digest key '{k}'")

    if digests["expected_manifest_sha256"].lower() != expected_manifest_sha.lower():
        raise ValueError(
            f"Expected manifest SHA mismatch: metadata has {digests['expected_manifest_sha256']}, CLI requested {expected_manifest_sha}"
        )

    # Verify actual SHAs of manifest and cache files against experiment.json digests
    actual_crops_sha = stream_sha256(crops_file).lower()
    if actual_crops_sha != digests["crop_manifest_sha256"].lower():
        raise ValueError(
            f"Crops file SHA mismatch: actual {actual_crops_sha} != expected {digests['crop_manifest_sha256']}"
        )

    actual_train_feat_sha = stream_sha256(train_feat_file).lower()
    if actual_train_feat_sha != digests["train_features_sha256"].lower():
        raise ValueError(
            f"Train features SHA mismatch: actual {actual_train_feat_sha} != expected {digests['train_features_sha256']}"
        )

    actual_val_feat_sha = stream_sha256(val_feat_file).lower()
    if actual_val_feat_sha != digests["val_features_sha256"].lower():
        raise ValueError(
            f"Val features SHA mismatch: actual {actual_val_feat_sha} != expected {digests['val_features_sha256']}"
        )

    # Validate dataset manifest against expected SHA-256
    manifest_rows = validate_manifest(dataset_path, expected_manifest_sha)
    manifest_file = dataset_path / "manifest.json"
    actual_manifest_sha = stream_sha256(manifest_file).lower()
    if actual_manifest_sha != digests["source_manifest_sha256"].lower():
        raise ValueError(
            f"Dataset manifest SHA mismatch: actual {actual_manifest_sha} != metadata {digests['source_manifest_sha256']}"
        )

    manifest_by_img: dict[str, dict[str, Any]] = {r["image"]: r for r in manifest_rows}

    # 2. Parse and validate crops in detail
    train_crops: list[dict[str, Any]] = []
    val_crops: list[dict[str, Any]] = []
    seen_crop_ids: set[str] = set()

    with crops_file.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line_str = line.strip()
            if not line_str:
                continue
            try:
                rec = json.loads(line_str)
            except Exception as exc:
                raise ValueError(f"Malformed JSON in {crops_file}:{line_idx}: {exc}") from exc

            if not isinstance(rec, dict):
                raise ValueError(f"Crop record at line {line_idx} is not a dict")

            crop_id = rec.get("crop_id")
            if not isinstance(crop_id, str) or not crop_id.strip():
                raise ValueError(f"Empty crop_id at line {line_idx}")
            if crop_id in seen_crop_ids:
                raise ValueError(f"Duplicate crop_id '{crop_id}' in {crops_file}")
            seen_crop_ids.add(crop_id)

            split = rec.get("split")
            if split == "test":
                raise ValueError("Test crops detected in selected-crops.jsonl; Test evaluation is prohibited")
            if split not in ("train", "val"):
                raise ValueError(f"Unknown split '{split}' in crop {crop_id}")

            cid = rec.get("class_id")
            if isinstance(cid, bool) or not isinstance(cid, int) or cid not in (0, 1):
                raise ValueError(f"Invalid class_id {cid!r} in crop {crop_id}; must be int 0 or 1")

            # source_image MUST exist in validated manifest
            src_img = rec.get("source_image")
            if not isinstance(src_img, str) or not src_img.strip():
                raise ValueError(f"Missing source_image in crop {crop_id}")

            if src_img not in manifest_by_img:
                raise ValueError(f"source_image '{src_img}' in crop {crop_id} not found in validated manifest")

            m_row = manifest_by_img[src_img]
            if m_row["split"] != split:
                raise ValueError(
                    f"Split mismatch for image {src_img}: manifest has {m_row['split']}, crop has {split}"
                )
            if str(rec.get("image_id")) != str(m_row["id"]):
                raise ValueError(
                    f"image_id mismatch for crop {crop_id}: crop has {rec.get('image_id')}, manifest has {m_row['id']}"
                )
            if str(rec.get("source_label")) != str(m_row["label"]):
                raise ValueError(
                    f"source_label mismatch for crop {crop_id}: crop has {rec.get('source_label')}, manifest has {m_row['label']}"
                )

            crop_hashes = rec.get("hashes")
            if not isinstance(crop_hashes, dict):
                raise ValueError(f"Missing hashes dict in crop {crop_id}")
            if str(crop_hashes.get("image_sha256")).lower() != str(m_row["sha256"]).lower():
                raise ValueError(f"image_sha256 mismatch for crop {crop_id}")
            if str(crop_hashes.get("label_sha256")).lower() != str(m_row["label_sha256"]).lower():
                raise ValueError(f"label_sha256 mismatch for crop {crop_id}")

            # Validate crop_box integer geometry
            cb = rec.get("crop_box")
            if not isinstance(cb, (list, tuple)) or len(cb) != 4:
                raise ValueError(f"crop_box must be 4 elements in crop {crop_id}")
            for v in cb:
                if isinstance(v, bool) or not isinstance(v, int):
                    raise ValueError(f"crop_box coordinates must be integers in crop {crop_id}")
            cx1, cy1, cx2, cy2 = cb
            img_w, img_h = int(m_row["width"]), int(m_row["height"])
            if not (0 <= cx1 < cx2 <= img_w and 0 <= cy1 < cy2 <= img_h):
                raise ValueError(
                    f"crop_box [{cx1}, {cy1}, {cx2}, {cy2}] out of image bounds [{img_w}, {img_h}] in crop {crop_id}"
                )

            if split == "train":
                train_crops.append(rec)
            else:
                val_crops.append(rec)

    if not train_crops or not val_crops:
        raise ValueError(f"Insufficient crops: {len(train_crops)} train, {len(val_crops)} val")

    # 3. Load cached features safely using weights_only=True
    try:
        train_cache = torch.load(train_feat_file, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Failed to load {train_feat_file}: {exc}") from exc

    try:
        val_cache = torch.load(val_feat_file, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Failed to load {val_feat_file}: {exc}") from exc

    def _validate_feat_dict(d: Any, name: str, expected_len: int, expected_crops: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(d, dict) or "features" not in d or "labels" not in d:
            raise ValueError(f"{name} must be a dict containing 'features' and 'labels'")
        feats = d["features"]
        labels = d["labels"]
        if not isinstance(feats, torch.Tensor) or not isinstance(labels, torch.Tensor):
            raise ValueError(f"{name} features and labels must be torch.Tensor")
        if labels.dtype not in (torch.int64, torch.int32):
            raise ValueError(f"{name} labels must be int64 or int32 tensor, got {labels.dtype}")
        if feats.dtype not in (torch.float32, torch.float64):
            raise ValueError(f"{name} features must be float tensor, got {feats.dtype}")
        if feats.ndim != 2 or feats.shape[1] != FEATURE_DIM:
            raise ValueError(f"{name} features must have shape (N, {FEATURE_DIM}), got {feats.shape}")
        if labels.ndim != 1:
            raise ValueError(f"{name} labels must have shape (N,), got {labels.shape}")
        if feats.shape[0] != expected_len or labels.shape[0] != expected_len:
            raise ValueError(
                f"{name} length mismatch: features={feats.shape[0]}, labels={labels.shape[0]}, expected={expected_len}"
            )
        if not torch.all(torch.isfinite(feats)):
            raise ValueError(f"{name} contains non-finite feature values")
        # Validate unit L2 norm
        norms = feats.norm(dim=-1)
        if not torch.all(torch.isclose(norms, torch.ones_like(norms), atol=1e-3)):
            raise ValueError(f"{name} features are not unit-normalized")

        # Validate label equality and exact order
        exp_labels = torch.tensor([c["class_id"] for c in expected_crops], dtype=labels.dtype)
        if not torch.equal(labels, exp_labels):
            raise ValueError(f"{name} labels do not match crop manifest exact order and classes")

        # Check presence of both classes
        if not (labels == 0).any() or not (labels == 1).any():
            raise ValueError(f"{name} must contain both head (0) and background (1) classes")

        return feats.float(), labels.long()

    train_feats, train_labels = _validate_feat_dict(train_cache, "train-features.pt", len(train_crops), train_crops)
    val_feats, val_labels = _validate_feat_dict(val_cache, "val-features.pt", len(val_crops), val_crops)

    return {
        "train_crops": train_crops,
        "val_crops": val_crops,
        "train_features": train_feats,
        "train_labels": train_labels,
        "val_features": val_feats,
        "val_labels": val_labels,
        "expected_encoder_sha256": digests["clip_encoder_sha256"].lower(),
        "crop_manifest_sha256": actual_crops_sha,
        "train_feat_sha256": actual_train_feat_sha,
        "val_feat_sha256": actual_val_feat_sha,
        "source_manifest_sha256": actual_manifest_sha,
    }


def split_train_fit_stopping(
    train_crops: list[dict[str, Any]],
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    seed: int = 42,
    fit_ratio: float = 0.80,
) -> dict[str, Any]:
    """Deterministically partition TRAIN crops by source image_id into 80% fit / 20% internal stopping.

    Guarantees no image_id overlap between fit and stopping sets.
    Checks that both classes are present in both fit and stopping splits.
    """
    unique_images = sorted(list({str(c["image_id"]) for c in train_crops}))
    if len(unique_images) < 5:
        raise ValueError(f"Too few unique images ({len(unique_images)}) for disjoint 80/20 train split")

    # Deterministic hash ordering for disjoint partition
    hashed_images = [
        (hashlib.sha256(f"{seed}:{img_id}".encode("utf-8")).hexdigest(), img_id)
        for img_id in unique_images
    ]
    hashed_images.sort()

    n_fit_imgs = max(1, int(round(len(hashed_images) * fit_ratio)))
    fit_image_set = {img_id for _, img_id in hashed_images[:n_fit_imgs]}
    stop_image_set = {img_id for _, img_id in hashed_images[n_fit_imgs:]}

    if not fit_image_set or not stop_image_set:
        raise ValueError("Train fit/stopping image partition resulted in an empty split")

    fit_indices: list[int] = []
    stop_indices: list[int] = []

    for idx, c in enumerate(train_crops):
        img_id = str(c["image_id"])
        if img_id in fit_image_set:
            fit_indices.append(idx)
        else:
            stop_indices.append(idx)

    fit_idx_t = torch.tensor(fit_indices, dtype=torch.long)
    stop_idx_t = torch.tensor(stop_indices, dtype=torch.long)

    y_fit = train_labels[fit_idx_t]
    y_stop = train_labels[stop_idx_t]

    if not (y_fit == 0).any() or not (y_fit == 1).any():
        raise ValueError("Train fit split does not contain both head (0) and background (1) classes")
    if not (y_stop == 0).any() or not (y_stop == 1).any():
        raise ValueError("Train internal stopping split does not contain both head (0) and background (1) classes")

    return {
        "fit_indices": fit_idx_t,
        "stop_indices": stop_idx_t,
        "fit_image_count": len(fit_image_set),
        "stop_image_count": len(stop_image_set),
        "fit_crop_count": len(fit_indices),
        "stop_crop_count": len(stop_indices),
    }


def expand_crop_box_context(
    crop_box: Sequence[int],
    img_w: int,
    img_h: int,
    crop_expansion: float = 0.50,
) -> tuple[int, int, int, int]:
    """Expand canonical integer crop_box coordinates strictly within image boundaries.

    Fails closed with ValueError if coordinates are invalid or degenerate; no silent fallback.
    """
    if len(crop_box) != 4:
        raise ValueError(f"crop_box must have 4 elements, got {crop_box!r}")
    cx1, cy1, cx2, cy2 = int(crop_box[0]), int(crop_box[1]), int(crop_box[2]), int(crop_box[3])
    if not (0 <= cx1 < cx2 <= img_w and 0 <= cy1 < cy2 <= img_h):
        raise ValueError(f"Invalid crop_box coordinates [{cx1}, {cy1}, {cx2}, {cy2}] for ({img_w}, {img_h})")

    orig_w = cx2 - cx1
    orig_h = cy2 - cy1
    exp_w = int(math.ceil(crop_expansion * orig_w))
    exp_h = int(math.ceil(crop_expansion * orig_h))

    x1 = max(0, cx1 - exp_w)
    y1 = max(0, cy1 - exp_h)
    x2 = min(img_w, cx2 + exp_w)
    y2 = min(img_h, cy2 + exp_h)

    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Degenerate expanded box [{x1}, {y1}, {x2}, {y2}]")
    return (x1, y1, x2, y2)


def encode_contextual_view_crops(
    crops: list[dict[str, Any]],
    dataset_path: Path,
    model: Any,
    preprocess: Any,
    device: str,
    batch_size: int = 32,
    crop_expansion: float = 0.50,
    progress_file: Path | None = None,
    split_name: str = "train",
) -> torch.Tensor:
    """Encode the contextual view (crop_expansion=0.50) of the exact same crops in identical order.

    Returns unit L2-normalized (N, 512) tensor on CPU.
    """
    total = len(crops)
    all_feats: list[torch.Tensor] = []

    current_img_path: Path | None = None
    current_rgb_img: Image.Image | None = None

    try:
        with torch.inference_mode():
            for start_idx in range(0, total, batch_size):
                batch_crops = crops[start_idx : start_idx + batch_size]
                batch_tensors: list[torch.Tensor] = []

                for c in batch_crops:
                    src_rel = c["source_image"]
                    img_path = resolve_bounded_path(dataset_path, src_rel)
                    if img_path != current_img_path:
                        if current_rgb_img is not None:
                            current_rgb_img.close()
                        current_img_path = img_path
                        with Image.open(img_path) as raw_img:
                            current_rgb_img = raw_img.convert("RGB")

                    img_w, img_h = current_rgb_img.width, current_rgb_img.height
                    ctx_box = expand_crop_box_context(
                        c["crop_box"],
                        img_w,
                        img_h,
                        crop_expansion=crop_expansion,
                    )

                    crop_img = current_rgb_img.crop(ctx_box)
                    batch_tensors.append(preprocess(crop_img))

                if not batch_tensors:
                    continue

                batch_input = torch.stack(batch_tensors).to(device)
                feats = model.encode_image(batch_input).float()
                norms = feats.norm(dim=-1, keepdim=True)
                if torch.any(norms <= 0) or not torch.all(torch.isfinite(norms)):
                    raise RuntimeError("CLIP contextual image feature norm is zero or non-finite")
                norm_feats = (feats / norms).cpu()
                all_feats.append(norm_feats)

                if progress_file is not None:
                    atomic_json(progress_file, {
                        "phase": f"encoding_context_{split_name}",
                        "encoded_crops": min(total, start_idx + batch_size),
                        "total_crops": total,
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    })

        if not all_feats:
            raise RuntimeError("No contextual features were encoded")

        res = torch.cat(all_feats, dim=0)
        if res.shape[0] != total or res.shape[1] != FEATURE_DIM:
            raise RuntimeError(f"Unexpected contextual feature shape: {res.shape}, expected ({total}, {FEATURE_DIM})")
        return res
    finally:
        if current_rgb_img is not None:
            current_rgb_img.close()


class TightLogistic(nn.Module):
    """Configuration A: tight-crop logistic regression (512 -> 1)."""

    def __init__(self, in_features: int = 512) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)


class PairedLogistic(nn.Module):
    """Configuration B: paired tight + context logistic regression (1024 -> 1)."""

    def __init__(self, in_features: int = 1024) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)


class PairedMLP(nn.Module):
    """Configuration C: paired tight + context MLP (1024 -> 64 -> ReLU -> Dropout(0.2) -> 1)."""

    def __init__(self, in_features: int = 1024, hidden_dim: int = 64, dropout_p: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _reset_linear_parameters(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        module.reset_parameters()


def train_and_select_model(
    model: nn.Module,
    x_fit: torch.Tensor,
    y_fit: torch.Tensor,
    x_stop: torch.Tensor,
    y_stop: torch.Tensor,
    steps: int = 600,
    lr: float = 0.001,
    weight_decay: float = 0.01,
    seed: int = 42,
    progress_file: Path | None = None,
    config_name: str = "",
) -> tuple[nn.Module, dict[str, Any]]:
    """Train model using full-batch AdamW and select best checkpoint strictly by internal stopping loss.

    External Val set cannot be passed and is never accessed during training or stopping selection.
    Target: positive is head (label == 0), so target = (y == 0).float().
    Re-initializes linear parameters deterministically after torch.manual_seed.
    """
    torch.manual_seed(seed)
    random.seed(seed)
    model.apply(_reset_linear_parameters)

    target_fit = (y_fit == 0).float()
    target_stop = (y_stop == 0).float()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    history: list[dict[str, Any]] = []
    best_loss = float("inf")
    best_step = -1
    best_state: dict[str, torch.Tensor] | None = None

    t0 = time.perf_counter()

    for step in range(steps):
        model.train()
        optimizer.zero_grad()
        logits_fit = model(x_fit)
        loss_fit = criterion(logits_fit, target_fit)
        loss_fit.backward()
        optimizer.step()

        # Evaluate internal stopping in eval mode without gradients
        model.eval()
        with torch.no_grad():
            logits_stop = model(x_stop)
            loss_stop = criterion(logits_stop, target_stop).item()

        fit_loss_val = float(loss_fit.item())
        history.append({
            "step": step,
            "fit_loss": fit_loss_val,
            "stopping_loss": float(loss_stop),
        })

        if loss_stop < best_loss:
            best_loss = loss_stop
            best_step = step
            best_state = copy.deepcopy(model.state_dict())

        if progress_file is not None and (step % 100 == 0 or step == steps - 1):
            atomic_json(progress_file, {
                "phase": f"training_{config_name}",
                "step": step + 1,
                "total_steps": steps,
                "fit_loss": fit_loss_val,
                "stopping_loss": float(loss_stop),
                "best_stopping_loss": float(best_loss),
                "updated_at": datetime.now(timezone.utc).isoformat(),
            })

    train_elapsed = time.perf_counter() - t0

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    info = {
        "best_step": best_step,
        "best_stopping_loss": float(best_loss),
        "final_fit_loss": history[-1]["fit_loss"],
        "training_time_sec": round(train_elapsed, 3),
        "steps_run": steps,
        "history": history,
    }
    return model, info


def evaluate_val_and_calibrate(
    model: nn.Module,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    val_crops: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute validation pHead probabilities with full precision and run strict threshold calibration."""
    model.eval()
    with torch.no_grad():
        logits_val = model(x_val)
        probs_val = torch.sigmoid(logits_val).cpu().tolist()

    val_labels_list = y_val.cpu().tolist()
    threshold_results = select_head_presence_threshold(probs_val, val_labels_list)
    chosen_threshold = float(threshold_results["threshold"])

    subgroups = evaluate_presence_subgroups(
        probs_val,
        val_labels_list,
        val_crops,
        chosen_threshold,
    )

    # Preserve full floating precision for reproducible threshold and confusion calculations
    pred_rows = [
        {
            "crop_id": c["crop_id"],
            "image_id": c["image_id"],
            "class_id": c["class_id"],
            "label_name": "head" if c["class_id"] == 0 else "background",
            "pHead": float(p),
            "size_bin": c.get("size_bin"),
        }
        for c, p in zip(val_crops, probs_val)
    ]

    return {
        "threshold_calibration": threshold_results,
        "subgroups": subgroups,
        "prediction_rows": pred_rows,
        "probabilities": probs_val,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selection-run",
        type=Path,
        required=True,
        help="Path to prior head-presence run containing selected-crops.jsonl and features",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to dataset directory",
    )
    parser.add_argument(
        "--expected-manifest-sha256",
        type=str,
        required=True,
        help="Expected 64-hex SHA-256 of dataset manifest.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New output directory under runs/",
    )
    parser.add_argument("--device", default="cpu", help="Device string ('cpu', 'cuda', etc.)")
    parser.add_argument("--batch", type=int, default=32, help="Context encoding batch size")
    parser.add_argument("--steps", type=int, default=600, help="Optimization steps (default 600)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default 42)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.batch <= 0 or args.steps <= 0:
        parser.error("batch and steps must be positive integers")

    raw_expected = args.expected_manifest_sha256
    if (
        isinstance(raw_expected, bool)
        or not isinstance(raw_expected, str)
        or len(raw_expected) != 64
        or not all(c in "0123456789abcdef" for c in raw_expected.lower())
    ):
        parser.error("--expected-manifest-sha256 must be a 64-character lowercase hex string")
    expected_sha = raw_expected.lower()

    sel_run, dataset_path, out_dir = validate_path_safety(
        args.selection_run,
        args.dataset,
        args.output,
    )

    device = normalize_device(args.device)
    torch.set_num_threads(4)
    start_time = time.perf_counter()

    print(f"Loading and validating selection run cache at {sel_run}...")
    cache_data = load_and_validate_selection_cache(sel_run, dataset_path, expected_sha)

    train_crops = cache_data["train_crops"]
    val_crops = cache_data["val_crops"]
    tight_train_feats = cache_data["train_features"]
    train_labels = cache_data["train_labels"]
    tight_val_feats = cache_data["val_features"]
    val_labels = cache_data["val_labels"]
    expected_encoder_sha = cache_data["expected_encoder_sha256"]

    print("Partitioning Train set into 80% fit and 20% internal stopping by image_id...")
    split_info = split_train_fit_stopping(train_crops, tight_train_feats, train_labels, seed=args.seed)
    fit_idx = split_info["fit_indices"]
    stop_idx = split_info["stop_indices"]

    print(f"Loading CLIP encoder to compute contextual view on {device}...")
    with gpu_lease(device):
        clip_model, clip_preprocess, encoder_sha, _ = load_clip_encoder(ROOT, device=device)
        if encoder_sha.lower() != expected_encoder_sha.lower():
            raise ValueError(
                f"Loaded CLIP encoder SHA {encoder_sha} does not match selection run expected encoder {expected_encoder_sha}"
            )

        # Preflight verification and encoder identity complete: output directory created now
        out_dir.mkdir(parents=True, exist_ok=False)
        progress_file = out_dir / "progress.json"
        atomic_json(progress_file, {
            "phase": "preflight_complete",
            "status": "running",
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })

        print("Encoding contextual view (crop_expansion=0.50) for Train crops...")
        ctx_train_feats = encode_contextual_view_crops(
            train_crops,
            dataset_path,
            clip_model,
            clip_preprocess,
            device=device,
            batch_size=args.batch,
            crop_expansion=0.50,
            progress_file=progress_file,
            split_name="train",
        )

        print("Encoding contextual view (crop_expansion=0.50) for Val crops...")
        ctx_val_feats = encode_contextual_view_crops(
            val_crops,
            dataset_path,
            clip_model,
            clip_preprocess,
            device=device,
            batch_size=args.batch,
            crop_expansion=0.50,
            progress_file=progress_file,
            split_name="val",
        )

    # Form paired representations: (N, 1024)
    # Feature policy: [tight, context], where each is unit L2-norm, resulting in paired vector L2-norm sqrt(2)
    paired_train_feats = torch.cat([tight_train_feats, ctx_train_feats], dim=-1)
    paired_val_feats = torch.cat([tight_val_feats, ctx_val_feats], dim=-1)

    paired_train_path = out_dir / "paired-train-features.pt"
    paired_val_path = out_dir / "paired-val-features.pt"
    torch.save({"context_features": ctx_train_feats, "paired_features": paired_train_feats}, paired_train_path)
    torch.save({"context_features": ctx_val_feats, "paired_features": paired_val_feats}, paired_val_path)

    paired_train_sha = stream_sha256(paired_train_path).lower()
    paired_val_sha = stream_sha256(paired_val_path).lower()

    configs = [
        {
            "id": "config_a_tight_logistic",
            "name": "Tight-Crop Logistic (512D)",
            "model_cls": TightLogistic,
            "x_train": tight_train_feats,
            "x_val": tight_val_feats,
            "feature_dim": 512,
        },
        {
            "id": "config_b_paired_logistic",
            "name": "Paired Tight+Context Logistic (1024D)",
            "model_cls": PairedLogistic,
            "x_train": paired_train_feats,
            "x_val": paired_val_feats,
            "feature_dim": 1024,
        },
        {
            "id": "config_c_paired_mlp",
            "name": "Paired Tight+Context MLP (1024->64->1)",
            "model_cls": PairedMLP,
            "x_train": paired_train_feats,
            "x_val": paired_val_feats,
            "feature_dim": 1024,
        },
    ]

    experiment_results: dict[str, Any] = {
        "experiment": "context_presence_representation_ablation",
        "scope": "inactive_crop_only_ablation",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "no_test_execution": True,
        "source_annotation_noise_warning": "Negatives are inferred from nonoverlap with source labels; incomplete source labels can introduce label noise.",
        "feature_policy": {
            "name": "paired_normalized_concat_sqrt2_norm",
            "tight_dim": 512,
            "context_dim": 512,
            "paired_dim": 1024,
            "tight_norm": 1.0,
            "context_norm": 1.0,
            "paired_norm": math.sqrt(2.0),
            "crop_expansion_context": 0.50,
        },
        "controls": {
            "steps": args.steps,
            "learning_rate": 0.001,
            "weight_decay": 0.01,
            "optimizer": "AdamW",
        },
        "paths": {
            "dataset_root": str(dataset_path),
            "selection_run": str(sel_run),
            "output_dir": str(out_dir),
        },
        "digests": {
            "expected_manifest_sha256": expected_sha,
            "source_manifest_sha256": cache_data["source_manifest_sha256"],
            "crop_manifest_sha256": cache_data["crop_manifest_sha256"],
            "tight_train_feat_sha256": cache_data["train_feat_sha256"],
            "tight_val_feat_sha256": cache_data["val_feat_sha256"],
            "paired_train_feat_sha256": paired_train_sha,
            "paired_val_feat_sha256": paired_val_sha,
            "clip_encoder_sha256": encoder_sha,
        },
        "train_split": {
            "fit_crop_count": split_info["fit_crop_count"],
            "stop_crop_count": split_info["stop_crop_count"],
            "fit_image_count": split_info["fit_image_count"],
            "stop_image_count": split_info["stop_image_count"],
        },
        "configurations": {},
    }

    for cfg in configs:
        cfg_id = cfg["id"]
        print(f"\n--- Training {cfg['name']} (steps={args.steps}) ---")
        x_tr = cfg["x_train"]
        x_v = cfg["x_val"]

        x_fit = x_tr[fit_idx]
        y_fit = train_labels[fit_idx]
        x_stop = x_tr[stop_idx]
        y_stop = train_labels[stop_idx]

        torch.manual_seed(args.seed)
        random.seed(args.seed)
        model = cfg["model_cls"](cfg["feature_dim"])

        trained_model, train_info = train_and_select_model(
            model,
            x_fit,
            y_fit,
            x_stop,
            y_stop,
            steps=args.steps,
            lr=0.001,
            weight_decay=0.01,
            seed=args.seed,
            progress_file=progress_file,
            config_name=cfg_id,
        )

        print(f"Selected step {train_info['best_step']} (min stopping loss: {train_info['best_stopping_loss']:.4f})")

        val_eval = evaluate_val_and_calibrate(
            trained_model,
            x_v,
            val_labels,
            val_crops,
        )

        tc = val_eval["threshold_calibration"]
        print(
            f"Val calibration: threshold={tc['threshold']:.6f}, eligible={tc['eligible']}, "
            f"headRecall={tc['headRecall']:.4f}, backgroundRejection={tc['backgroundRejection']:.4f}, "
            f"min4={tc['min4']}"
        )

        # Save model weights
        cfg_out_dir = out_dir / cfg_id
        cfg_out_dir.mkdir(parents=True, exist_ok=True)
        model_state_path = cfg_out_dir / "model_state.pt"
        torch.save(trained_model.state_dict(), model_state_path)
        model_state_sha = stream_sha256(model_state_path).lower()

        # Save probability rows
        val_pred_path = cfg_out_dir / "val_predictions.json"
        atomic_json(val_pred_path, val_eval["prediction_rows"])
        val_pred_sha = stream_sha256(val_pred_path).lower()

        # Save training history
        history_path = cfg_out_dir / "training_history.json"
        atomic_json(history_path, train_info["history"])
        history_sha = stream_sha256(history_path).lower()

        # If logistic, export coefficients in learned profile format
        profile_sha = None
        if hasattr(trained_model, "linear"):
            weights_list = trained_model.linear.weight.squeeze().tolist()
            bias_val = float(trained_model.linear.bias.item())
            profile_export = {
                "protocol": f"head-presence-logistic-clip-v1-{cfg_id}",
                "encoderSha256": encoder_sha,
                "coefficients": weights_list,
                "bias": bias_val,
                "threshold": tc["threshold"],
                "eligible": tc["eligible"],
                "calibrationScope": "Train/Val crops; not independent Test",
            }
            prof_path = cfg_out_dir / "profile.json"
            atomic_json(prof_path, profile_export)
            profile_sha = stream_sha256(prof_path).lower()

        experiment_results["configurations"][cfg_id] = {
            "name": cfg["name"],
            "feature_dim": cfg["feature_dim"],
            "best_step": train_info["best_step"],
            "best_stopping_loss": train_info["best_stopping_loss"],
            "training_time_sec": train_info["training_time_sec"],
            "threshold_calibration": tc,
            "subgroups": val_eval["subgroups"],
            "digests": {
                "model_state_sha256": model_state_sha,
                "val_predictions_sha256": val_pred_sha,
                "training_history_sha256": history_sha,
                **({"profile_sha256": profile_sha} if profile_sha else {}),
            },
        }

    total_time = round(time.perf_counter() - start_time, 2)
    experiment_results["total_elapsed_sec"] = total_time
    atomic_json(out_dir / "ablation_summary.json", experiment_results)
    atomic_json(progress_file, {
        "phase": "completed",
        "status": "success",
        "total_elapsed_sec": total_time,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    })

    print(f"\nAblation complete in {total_time}s. Summary written to {out_dir / 'ablation_summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
