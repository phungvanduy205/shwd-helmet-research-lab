"""CLI for refining a supervised logistic head using reviewed hard negative training samples."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import torch
import torch.nn as nn

# CPU-only execution with 4 threads
torch.set_num_threads(4)

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.supervised_head import (
    compute_binary_metrics,
    predict_prob,
    select_val_threshold,
    validate_head_params,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refine supervised logistic head with hard negatives.")
    parser.add_argument("--source", type=str, required=True, help="Path to source experiment directory")
    parser.add_argument("--review", type=str, required=True, help="Path to review JSON file")
    parser.add_argument("--output", type=str, required=True, help="Path to output directory")
    parser.add_argument("--augmentation", help="Optional TRAIN-only photometric crop feature directory")
    return parser.parse_args()


def validate_raw_binary_labels(raw_labels: torch.Tensor, name: str) -> torch.Tensor:
    if raw_labels.ndim != 1:
        raise ValueError(f"{name} labels must be a 1D tensor, got shape {tuple(raw_labels.shape)}")
    if not torch.isfinite(raw_labels).all():
        raise ValueError(f"{name} labels contain non-finite values")
    # Strict 0/1: each value must be exact 0 or 1 without float truncation hiding bad labels
    is_zero = (raw_labels == 0)
    is_one = (raw_labels == 1)
    if not (is_zero | is_one).all():
        raise ValueError(f"{name} labels contain values other than strict 0 and 1")
    return raw_labels.long()


def load_and_validate_caches(cache_dir: Path) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    splits: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for split in ("train", "val", "test"):
        feat_path = cache_dir / f"features_{split}.pt"
        lbl_path = cache_dir / f"labels_{split}.pt"
        if not feat_path.is_file() or not lbl_path.is_file():
            raise FileNotFoundError(f"Missing cache tensor file for split '{split}' in {cache_dir}")

        features = torch.load(feat_path, weights_only=True, map_location="cpu").float()
        raw_labels = torch.load(lbl_path, weights_only=True, map_location="cpu")
        labels = validate_raw_binary_labels(raw_labels, f"Split '{split}'")

        if features.ndim != 2 or features.shape[1] != 512:
            raise ValueError(f"Features for {split} must have shape (N, 512), got {features.shape}")
        if not torch.isfinite(features).all():
            raise ValueError(f"Features for {split} contain non-finite values")
        if labels.shape[0] != features.shape[0]:
            raise ValueError(f"Label count ({labels.shape[0]}) != feature count ({features.shape[0]}) for {split}")

        classes = set(labels.tolist())
        if classes != {0, 1}:
            raise ValueError(f"Split '{split}' must contain both classes 0 and 1, got {classes}")

        splits[split] = (features, labels)
    return splits


def validate_review_and_manifest(
    manifest_path: Path, review_path: Path, labels_train: torch.Tensor
) -> tuple[list[int], str, list[dict[str, Any]]]:
    if not review_path.is_file():
        raise FileNotFoundError(f"Review file not found: {review_path}")
    with open(review_path, "r", encoding="utf-8") as f:
        review_data = json.load(f)

    if not isinstance(review_data, dict):
        raise ValueError("Review JSON must be a dictionary")

    approved = review_data.get("approved_train_indices")
    if not isinstance(approved, list) or len(approved) == 0:
        raise ValueError("Review JSON 'approved_train_indices' must be a non-empty list")
    for i, idx in enumerate(approved):
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise TypeError(f"approved_train_indices[{i}] must be an integer, got {idx!r}")
    if len(approved) != len(set(approved)):
        raise ValueError("Review JSON 'approved_train_indices' must contain unique indices")

    method = review_data.get("annotation_method")
    if not isinstance(method, str) or not method.strip():
        raise ValueError("Review JSON missing non-empty 'annotation_method'")

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Crop manifest not found: {manifest_path}")

    manifest_rows: list[dict[str, Any]] = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                manifest_rows.append(json.loads(line))

    train_manifest = [r for r in manifest_rows if r.get("split") == "train"]
    if not train_manifest:
        raise ValueError("No train split rows found in manifest (refusing implicit fallback)")

    n_train = labels_train.shape[0]
    if len(train_manifest) != n_train:
        raise ValueError(
            f"Train manifest count ({len(train_manifest)}) does not match features_train count ({n_train})"
        )

    # Full source TRAIN labels must equal manifest classes
    for i, row in enumerate(train_manifest):
        row_class = row.get("class_id") if "class_id" in row else row.get("class")
        if isinstance(row_class, bool) or not isinstance(row_class, int) or row_class not in (0, 1):
            raise ValueError(f"Train manifest row {i} class must be exact integer 0 or 1, got {row_class!r}")
        if int(labels_train[i].item()) != row_class:
            raise ValueError(
                f"Train manifest class mismatch at index {i}: manifest has {row_class}, labels_train has {labels_train[i].item()}"
            )

    for idx in approved:
        if idx < 0 or idx >= n_train:
            raise ValueError(f"Reviewed index {idx} out of bounds [0, {n_train - 1}]")
        row = train_manifest[idx]
        if row.get("split") != "train":
            raise ValueError(f"Reviewed index {idx} does not have split == 'train'")
        if int(labels_train[idx].item()) != 1:
            raise ValueError(f"Reviewed index {idx} must be class 1 (negative), got {labels_train[idx].item()}")

    return approved, method, train_manifest


def train_candidate_head(
    features_train: torch.Tensor,
    labels_train: torch.Tensor,
    approved_indices: list[int],
    weight: float,
    lr: float,
    steps: int = 1000,
    seed: int = 42,
) -> tuple[list[float], float]:
    torch.manual_seed(seed)
    model = nn.Linear(512, 1, bias=True)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)

    # Class 0 (hardhat) -> target 1.0; Class 1 (nonhardhat) -> target 0.0
    targets = (labels_train == 0).float().unsqueeze(1)

    loss_weights = torch.ones(len(labels_train), 1, dtype=torch.float32)
    for idx in approved_indices:
        loss_weights[idx] = float(weight)

    criterion = nn.BCEWithLogitsLoss(reduction="none")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    for _ in range(steps):
        optimizer.zero_grad()
        logits = model(features_train)
        loss = (criterion(logits, targets) * loss_weights).mean()
        loss.backward()
        optimizer.step()

    coeffs = model.weight.detach().squeeze().tolist()
    bias = float(model.bias.detach().item())
    return coeffs, bias


def main() -> None:
    args = parse_args()
    source_path = Path(args.source).resolve()
    review_path = Path(args.review).resolve()
    output_path = Path(args.output).resolve()

    if not source_path.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {source_path}")

    # Refuse if output directory exists or is inside source directory
    if output_path.exists():
        raise FileExistsError(f"Refusing to proceed: output directory already exists: {output_path}")
    if output_path == source_path or source_path in output_path.parents:
        raise ValueError(f"Refusing to proceed: output directory cannot be inside source: {output_path}")

    # Validate source head.json
    head_path = source_path / "head.json"
    if not head_path.is_file():
        raise FileNotFoundError(f"head.json not found in source: {head_path}")
    with open(head_path, "rb") as f:
        head_bytes = f.read()
    source_head_sha256 = hashlib.sha256(head_bytes).hexdigest()
    raw_head_json = json.loads(head_bytes.decode("utf-8"))
    validated_head = validate_head_params(raw_head_json)

    # Load cached tensors & validate
    cache_dir = source_path / "cache"
    splits = load_and_validate_caches(cache_dir)
    features_train, labels_train = splits["train"]
    features_val, labels_val = splits["val"]
    features_test, labels_test = splits["test"]

    # Validate review against train manifest & train labels
    manifest_path = source_path / "crop-manifest.jsonl"
    source_manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    source_review_sha256 = hashlib.sha256(review_path.read_bytes()).hexdigest()

    approved_indices, annotation_method, train_manifest = validate_review_and_manifest(
        manifest_path, review_path, labels_train
    )
    original_review_count = len(approved_indices)
    augmentation_metadata = None
    augmentation_provenance: dict[str, Any] | None = None
    if args.augmentation:
        aug_root = Path(args.augmentation).resolve()
        if not aug_root.is_dir():
            raise FileNotFoundError(f"Augmentation directory not found: {aug_root}")

        meta_p = aug_root / "metadata.json"
        feat_p = aug_root / "features.pt"
        lbl_p = aug_root / "labels.pt"
        man_p = aug_root / "manifest.jsonl"
        for p, desc in ((meta_p, "metadata.json"), (feat_p, "features.pt"), (lbl_p, "labels.pt"), (man_p, "manifest.jsonl")):
            if not p.is_file():
                raise FileNotFoundError(f"Missing augmentation {desc} in {aug_root}")

        augmentation_metadata = json.loads(meta_p.read_text(encoding="utf-8"))
        if not isinstance(augmentation_metadata, dict):
            raise ValueError("Augmentation metadata.json must be a JSON dictionary")

        if augmentation_metadata.get("train_only") is not True:
            raise ValueError("Augmentation metadata 'train_only' must be True")
        if augmentation_metadata.get("synthetic") is not True:
            raise ValueError("Augmentation metadata 'synthetic' must be True")

        # dataset_manifest_sha256 and encoder_sha256 equal source head
        head_ds_sha = validated_head.get("dataset_manifest_sha256") or raw_head_json.get("dataset_manifest_sha256")
        if not head_ds_sha or augmentation_metadata.get("dataset_manifest_sha256") != head_ds_sha:
            raise ValueError(
                f"Augmentation dataset_manifest_sha256 ({augmentation_metadata.get('dataset_manifest_sha256')}) "
                f"does not match source head ({head_ds_sha})"
            )

        head_enc_sha = validated_head.get("encoder_sha256") or raw_head_json.get("encoder_sha256")
        if not head_enc_sha or augmentation_metadata.get("encoder_sha256") != head_enc_sha:
            raise ValueError(
                f"Augmentation encoder_sha256 ({augmentation_metadata.get('encoder_sha256')}) "
                f"does not match source head ({head_enc_sha})"
            )

        # source_manifest_sha256 actual source crop-manifest sha
        if augmentation_metadata.get("source_manifest_sha256") != source_manifest_sha256:
            raise ValueError(
                f"Augmentation source_manifest_sha256 ({augmentation_metadata.get('source_manifest_sha256')}) "
                f"does not match actual source crop-manifest sha ({source_manifest_sha256})"
            )

        # source_head_sha256 exact original head
        if augmentation_metadata.get("source_head_sha256") != source_head_sha256:
            raise ValueError(
                f"Augmentation source_head_sha256 ({augmentation_metadata.get('source_head_sha256')}) "
                f"does not match source head sha ({source_head_sha256})"
            )

        # source_review_sha256 exact reviewSHA
        if augmentation_metadata.get("source_review_sha256") != source_review_sha256:
            raise ValueError(
                f"Augmentation source_review_sha256 ({augmentation_metadata.get('source_review_sha256')}) "
                f"does not match source review sha ({source_review_sha256})"
            )

        raw_aug_y = torch.load(lbl_p, weights_only=True, map_location="cpu")
        aug_y = validate_raw_binary_labels(raw_aug_y, "Augmentation")
        aug_x = torch.load(feat_p, weights_only=True, map_location="cpu").float()

        if aug_x.ndim != 2 or aug_x.shape[1] != 512:
            raise ValueError(f"Augmentation features must have shape (N, 512), got {aug_x.shape}")
        if len(aug_x) != len(aug_y):
            raise ValueError(f"Augmentation feature count ({len(aug_x)}) != label count ({len(aug_y)})")
        if len(aug_x) > 10000:
            raise ValueError(f"Augmentation sample count exceeds maximum 10000: got {len(aug_x)}")
        if not torch.isfinite(aug_x).all():
            raise ValueError("Augmentation features contain non-finite values")
        aug_norms = aug_x.norm(p=2, dim=-1)
        if (aug_norms <= 1e-12).any():
            raise ValueError("Augmentation features contain zero-norm vectors")

        aug_rows = [json.loads(line) for line in man_p.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(aug_rows) != len(aug_y):
            raise ValueError(f"Augmentation manifest rows ({len(aug_rows)}) != label count ({len(aug_y)})")

        approved_set = set(approved_indices)
        for i, (r, y_lbl) in enumerate(zip(aug_rows, aug_y.tolist())):
            if r.get("split") != "train":
                raise ValueError(f"Augmentation row {i} split must be 'train', got {r.get('split')!r}")
            r_cid = r.get("class_id") if "class_id" in r else r.get("class")
            if r_cid != y_lbl:
                raise ValueError(f"Augmentation row {i} class ({r_cid}) != label ({y_lbl})")

            m_idx = r.get("manifest_index")
            if isinstance(m_idx, bool) or not isinstance(m_idx, int) or not (0 <= m_idx < len(train_manifest)):
                raise ValueError(f"Augmentation row {i} manifest_index {m_idx!r} out of source train range [0, {len(train_manifest) - 1}]")

            src_rec = train_manifest[m_idx]
            src_cid = src_rec.get("class_id") if "class_id" in src_rec else src_rec.get("class")
            if r_cid != src_cid:
                raise ValueError(f"Augmentation row {i} class {r_cid} does not match source train class {src_cid}")

            src_img = src_rec.get("source_image") or src_rec.get("image_path")
            aug_img = r.get("source_image") or r.get("image_path")
            if src_img and aug_img and src_img != aug_img:
                raise ValueError(f"Augmentation row {i} source_image mismatch: {aug_img} != {src_img}")

            if "image_id" in src_rec and "image_id" in r and src_rec["image_id"] != r["image_id"]:
                raise ValueError(f"Augmentation row {i} image_id mismatch: {r['image_id']} != {src_rec['image_id']}")

            if "crop_id" in src_rec and "crop_id" in r and src_rec["crop_id"] != r["crop_id"]:
                raise ValueError(f"Augmentation row {i} crop_id mismatch: {r['crop_id']} != {src_rec['crop_id']}")

            if r_cid == 1 and m_idx not in approved_set:
                raise ValueError(f"Augmented negative at row {i} (manifest_index {m_idx}) not in approved set")

        augmentation_provenance = {
            "source_head_sha256": augmentation_metadata.get("source_head_sha256"),
            "source_manifest_sha256": augmentation_metadata.get("source_manifest_sha256"),
            "source_review_sha256": augmentation_metadata.get("source_review_sha256"),
            "dataset_manifest_sha256": augmentation_metadata.get("dataset_manifest_sha256"),
            "encoder_sha256": augmentation_metadata.get("encoder_sha256"),
            "features_sha256": hashlib.sha256(feat_p.read_bytes()).hexdigest(),
            "labels_sha256": hashlib.sha256(lbl_p.read_bytes()).hexdigest(),
            "manifest_sha256": hashlib.sha256(man_p.read_bytes()).hexdigest(),
            "metadata_sha256": hashlib.sha256(meta_p.read_bytes()).hexdigest(),
            "total_samples": len(aug_y),
            "class_counts": {"0": int((aug_y == 0).sum().item()), "1": int((aug_y == 1).sum().item())},
        }

        offset = len(labels_train)
        aug_approved = [offset + i for i, label in enumerate(aug_y.tolist()) if label == 1]
        approved_indices = list(approved_indices) + aug_approved
        features_train = torch.cat([features_train, aug_x])
        labels_train = torch.cat([labels_train, aug_y])

    # Grid search over 6 configurations
    configs = [(w, lr) for w in [5, 20, 80] for lr in [0.003, 0.02]]
    candidates_info: list[dict[str, Any]] = []
    eligible_candidates: list[tuple[int, int, float, dict[str, Any]]] = []

    val_labels_list = [int(x) for x in labels_val.tolist()]

    for weight, lr in configs:
        coeffs, bias = train_candidate_head(
            features_train, labels_train, approved_indices, weight=weight, lr=lr, steps=1000, seed=42
        )
        val_probs = predict_prob(features_val, coeffs, bias)
        val_res = select_val_threshold(val_probs, val_labels_list, target_recall=0.95)
        chosen_t = float(val_res["threshold"])
        val_metrics = val_res["metrics"]

        # Count reviewed train negatives still falsely accepted at chosen threshold (pred == 0)
        train_probs = predict_prob(features_train, coeffs, bias)
        train_neg_fa = sum(1 for idx in approved_indices if train_probs[idx] >= chosen_t)

        val_recall = float(val_metrics.get("hardhat_recall", 0.0))
        val_far = float(val_metrics.get("nonhardhat_far", 1.0))
        val_fp = int(val_metrics.get("fp", 999999))

        is_eligible = bool(val_res.get("feasible", False) and val_recall >= 0.95 and val_far <= 0.03)

        cand_data = {
            "weight": weight,
            "lr": lr,
            "threshold": chosen_t,
            "train_hardnegative_false_acceptances": train_neg_fa,
            "val_metrics": val_metrics,
            "eligible": is_eligible,
            "coefficients": coeffs,
            "bias": bias,
        }
        candidates_info.append(cand_data)
        if is_eligible:
            eligible_candidates.append((train_neg_fa, val_fp, -val_recall, cand_data))

    output_path.mkdir(parents=True, exist_ok=False)

    # If none eligible, write state rejected and candidates.json ONLY
    if not eligible_candidates:
        clean_candidates = [
            {
                "weight": c["weight"],
                "lr": c["lr"],
                "threshold": c["threshold"],
                "train_hardnegative_false_acceptances": c["train_hardnegative_false_acceptances"],
                "val_metrics": c["val_metrics"],
                "eligible": c["eligible"],
                "selected": False,
            }
            for c in candidates_info
        ]
        candidates_payload = {
            "state": "rejected",
            "eligible_count": 0,
            "candidates": clean_candidates,
        }
        with open(output_path / "candidates.json", "w", encoding="utf-8") as f:
            json.dump(candidates_payload, f, indent=2)
        return

    # Select best candidate based on selection rule
    eligible_candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    best_candidate = eligible_candidates[0][3]

    # Save candidates.json with val/train-only scores
    clean_candidates = [
        {
            "weight": c["weight"],
            "lr": c["lr"],
            "threshold": c["threshold"],
            "train_hardnegative_false_acceptances": c["train_hardnegative_false_acceptances"],
            "val_metrics": c["val_metrics"],
            "eligible": c["eligible"],
            "selected": (c is best_candidate),
        }
        for c in candidates_info
    ]
    candidates_payload = {
        "state": "accepted",
        "eligible_count": len(eligible_candidates),
        "candidates": clean_candidates,
    }
    with open(output_path / "candidates.json", "w", encoding="utf-8") as f:
        json.dump(candidates_payload, f, indent=2)

    # Evaluate TEST set once on chosen candidate
    test_probs = predict_prob(features_test, best_candidate["coefficients"], best_candidate["bias"])
    test_labels_list = [int(x) for x in labels_test.tolist()]
    test_preds = [0 if p >= best_candidate["threshold"] else 1 for p in test_probs]
    test_metrics = compute_binary_metrics(test_labels_list, test_preds)

    # Save head.json retaining encoder SHA, crop expansion, provenance, manifest SHAs
    new_head: dict[str, Any] = {
        "coefficients": best_candidate["coefficients"],
        "bias": best_candidate["bias"],
        "threshold": best_candidate["threshold"],
        "crop_expansion": validated_head["crop_expansion"],
        "encoder_sha256": validated_head["encoder_sha256"],
        "target_classes": validated_head.get("target_classes", {"0": "hardhat", "1": "no_hardhat"}),
        "threshold_gate": "met",
        "threshold_feasible": True,
        "architecture": raw_head_json.get("architecture", "LogisticRegression"),
        "feature_dim": 512,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "refiner_provenance": {
            "source_head_sha256": source_head_sha256,
            "source_manifest_sha256": source_manifest_sha256,
            "source_review_sha256": source_review_sha256,
            "annotation_method": annotation_method,
            "hardnegative_training_count": original_review_count,
            "synthetic_augmentation": augmentation_metadata,
            "synthetic_augmentation_provenance": augmentation_provenance,
            "selected_config": {
                "weight": best_candidate["weight"],
                "lr": best_candidate["lr"],
                "steps": 1000,
                "weight_decay": 1e-4,
                "seed": 42,
            },
            "selection_rule": "minimal train-hardnegative false acceptances, minimal valFP, higher valhardhatrecall",
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        },
    }
    for key in ("source_manifest_sha256", "dataset_manifest_sha256", "source_csv_sha256"):
        if key in raw_head_json and raw_head_json[key] is not None:
            new_head[key] = raw_head_json[key]
        elif key in validated_head and validated_head[key] is not None:
            new_head[key] = validated_head[key]

    validate_head_params(new_head)
    with open(output_path / "head.json", "w", encoding="utf-8") as f:
        json.dump(new_head, f, indent=2)

    # Save metrics.json
    metrics_payload = {
        "val_metrics": best_candidate["val_metrics"],
        "test_metrics": test_metrics,
        "selected_config": {
            "weight": best_candidate["weight"],
            "lr": best_candidate["lr"],
            "steps": 1000,
            "weight_decay": 1e-4,
            "seed": 42,
        },
        "hardnegative_training_count": original_review_count,
        "synthetic_augmentation": augmentation_metadata,
        "synthetic_augmentation_provenance": augmentation_provenance,
        "selection_rule": "minimal train-hardnegative false acceptances, minimal valFP, higher valhardhatrecall",
        "annotation_method": annotation_method,
        "source_head_sha256": source_head_sha256,
        "source_manifest_sha256": source_manifest_sha256,
        "source_review_sha256": source_review_sha256,
        "disclaimers": [
            "subtype coverage unproven",
            "repeated test cohort comparison not camera mAP",
        ],
    }
    with open(output_path / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)


if __name__ == "__main__":
    main()
