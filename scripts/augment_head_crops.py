#!/usr/bin/env python3
"""Synthetic photometric crop augmentation of verified cap crops to reduce color shortcut."""
from __future__ import annotations
import argparse, datetime, hashlib, json, random, sys
from pathlib import Path
from typing import Any
from PIL import Image
import torch
import torchvision.transforms as T

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.supervised_head import load_clip_encoder

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def check_record(ds_dir: Path, rec: dict[str, Any]) -> tuple[Path, tuple[int, int, int, int]]:
    rel_str = rec.get("source_image") or rec.get("image_path")
    if not rel_str:
        raise ValueError(f"Record missing source_image / image_path: {rec}")
    rel = Path(rel_str)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Invalid source image path: {rel}")
    if len(rel.parts) < 2 or rel.parts[0] != "images" or rel.parts[1] != "train":
        raise ValueError(f"Source image relative path must start with images/train, got: {rel}")
    img = (ds_dir / rel).resolve()
    if not (img.is_file() and ds_dir in img.parents):
        raise ValueError(f"Invalid or missing source image: {rel}")
    raw_box = rec.get("crop_box") or rec.get("bbox")
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        raise ValueError(f"Invalid crop box format: {raw_box}")
    b = [int(round(float(v))) for v in raw_box]
    if not (0 <= b[0] < b[2] and 0 <= b[1] < b[3]):
        raise ValueError(f"Invalid crop box coordinates: {b}")
    return img, (b[0], b[1], b[2], b[3])

def get_strict_class_id(rec: dict[str, Any]) -> int:
    val = rec.get("class_id") if "class_id" in rec else rec.get("class")
    if isinstance(val, bool) or not isinstance(val, int) or val not in (0, 1):
        raise ValueError(f"class must be exact int 0 or 1 (no float coercion), got {val!r}")
    return val

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Synthetic crop photometric augmentation.")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--review", type=Path, required=True)
    p.add_argument("--dataset", type=Path, default=Path("datasets/shwd_9000_v6"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", type=str, default="cpu", choices=["cpu"], help="Compute device (CPU only)")
    p.add_argument("--negative-repeats", type=int, default=32)
    p.add_argument("--positive-count", type=int, default=128)
    p.add_argument("--positive-repeats", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()

def main() -> None:
    args = parse_args()
    if args.positive_count < 1:
        raise ValueError(f"positive-count must be >= 1, got {args.positive_count}")
    if args.negative_repeats < 0:
        raise ValueError(f"negative-repeats must be >= 0, got {args.negative_repeats}")
    if args.positive_repeats < 0:
        raise ValueError(f"positive-repeats must be >= 0, got {args.positive_repeats}")

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    out_dir = args.output.resolve()
    ds_dir = args.dataset.resolve()
    src_dir = args.source.resolve()

    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out_dir}")
    if out_dir in (ds_dir, src_dir) or ds_dir in out_dir.parents or src_dir in out_dir.parents:
        raise ValueError("Output directory cannot be inside dataset or source directory")
    if not ds_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {ds_dir}")
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src_dir}")

    # Dataset manifest MUST be manifest.json and have valid hash bytes
    ds_manifest_p = ds_dir / "manifest.json"
    if not ds_manifest_p.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {ds_manifest_p}")
    ds_sha = sha256_file(ds_manifest_p)
    if not ds_sha:
        raise ValueError("Dataset manifest SHA256 could not be computed")

    # Source head.json is required
    src_head_p = src_dir / "head.json"
    if not src_head_p.is_file():
        raise FileNotFoundError(f"Source head.json not found: {src_head_p}")
    src_head_sha = sha256_file(src_head_p)
    src_head_data = json.loads(src_head_p.read_text(encoding="utf-8"))

    expected_ds_sha = src_head_data.get("dataset_manifest_sha256")
    if not expected_ds_sha or expected_ds_sha != ds_sha:
        raise ValueError(f"dataset_manifest_sha256 mismatch: source head has {expected_ds_sha}, dataset has {ds_sha}")

    # Source crop manifest MUST be crop-manifest.jsonl
    manifest_p = src_dir / "crop-manifest.jsonl"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Source crop-manifest.jsonl not found: {manifest_p}")
    manifest_sha = sha256_file(manifest_p)

    all_rows = []
    with manifest_p.open("r", encoding="utf-8") as f:
        for file_line_idx, line in enumerate(f):
            line_s = line.strip()
            if line_s:
                rec = json.loads(line_s)
                rec["_file_line_idx"] = file_line_idx
                all_rows.append(rec)

    # Refuse source manifest image split train inconsistencies
    for r in all_rows:
        rel_p = Path(r.get("source_image") or r.get("image_path", ""))
        is_img_train = (len(rel_p.parts) >= 2 and rel_p.parts[0] == "images" and rel_p.parts[1] == "train")
        is_split_train = (r.get("split") == "train")
        if is_split_train and not is_img_train:
            raise ValueError(f"Train split row has non-train image path: {rel_p}")
        if is_img_train and not is_split_train:
            raise ValueError(f"images/train image has non-train split '{r.get('split')}': {rel_p}")

    train_rows = [r for r in all_rows if r.get("split") == "train"]
    for m_idx, r in enumerate(train_rows):
        r["_manifest_index"] = m_idx

    # Review file validation: exact integer, nonempty, unique, range
    if not args.review.is_file():
        raise FileNotFoundError(f"Review file not found: {args.review}")
    review_sha = sha256_file(args.review.resolve())
    rev_data = json.loads(args.review.read_text(encoding="utf-8"))
    if isinstance(rev_data, dict):
        approved = rev_data.get("approved_train_indices")
    elif isinstance(rev_data, list):
        approved = rev_data
    else:
        raise ValueError("Review JSON must be a dict or list")

    if not isinstance(approved, list) or len(approved) == 0:
        raise ValueError("approved_train_indices must be a non-empty list")
    for i, idx in enumerate(approved):
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise TypeError(f"approved index at position {i} must be exact integer, got {idx!r}")
        if not (0 <= idx < len(train_rows)):
            raise IndexError(f"Approved index {idx} out of range [0, {len(train_rows) - 1}]")
    if len(approved) != len(set(approved)):
        raise ValueError("approved_train_indices contains duplicates")

    neg_records = []
    for idx in approved:
        rec = train_rows[idx]
        cid = get_strict_class_id(rec)
        if cid != 1:
            raise ValueError(f"Approved record at index {idx} must be class 1, got {cid}")
        check_record(ds_dir, rec)
        neg_records.append(rec)

    pos_records, seen_pos = [], set()
    for rec in train_rows:
        cid = get_strict_class_id(rec)
        if cid == 0:
            b = rec.get("crop_box") or rec.get("bbox", [])
            if len(b) == 4 and min(b[2] - b[0], b[3] - b[1]) >= 16:
                img_k = rec.get("source_image") or rec.get("image_path")
                if img_k not in seen_pos:
                    check_record(ds_dir, rec)
                    seen_pos.add(img_k)
                    pos_records.append(rec)
                    if len(pos_records) >= args.positive_count:
                        break

    # Load CLIP encoder (CPU only)
    model, preprocess, encoder_sha, _ = load_clip_encoder(PROJECT_ROOT, args.device)
    model.to(args.device).eval().requires_grad_(False)

    expected_enc_sha = src_head_data.get("encoder_sha256")
    if not expected_enc_sha or expected_enc_sha != encoder_sha:
        raise ValueError(f"encoder_sha256 mismatch: source head has {expected_enc_sha}, loaded model has {encoder_sha}")

    aug_tf = T.Compose([
        T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.5, hue=0.5),
        T.RandomGrayscale(p=0.2),
        T.RandomHorizontalFlip(p=0.5),
    ])
    batch_tensors, all_feats, all_labels, out_manifest = [], [], [], []

    def flush_batch() -> None:
        if not batch_tensors:
            return
        feats = model.encode_image(torch.stack(batch_tensors).to(args.device)).float()
        norms = feats.norm(p=2, dim=-1, keepdim=True)
        if (norms <= 1e-12).any() or not torch.isfinite(feats).all():
            raise RuntimeError("Zero-norm or non-finite CLIP features detected")
        all_feats.append((feats / norms).cpu())
        batch_tensors.clear()

    with torch.inference_mode():
        for records, cid, reps in ((neg_records, 1, args.negative_repeats), (pos_records, 0, args.positive_repeats)):
            for rec in records:
                img_p, box = check_record(ds_dir, rec)
                with Image.open(img_p) as im:
                    img_w, img_h = im.size
                    if box[0] < 0 or box[1] < 0 or box[2] > img_w or box[3] > img_h:
                        raise ValueError(f"Crop box {box} exceeds image bounds ({img_w}, {img_h}) for {img_p}")
                    base_crop = im.convert("RGB").crop(box)

                orig_line_idx = rec["line_idx"] if ("line_idx" in rec and isinstance(rec["line_idx"], int) and not isinstance(rec["line_idx"], bool)) else rec["_file_line_idx"]
                m_idx = rec["_manifest_index"]
                source_img_rel = Path(rec.get("source_image") or rec["image_path"]).as_posix()
                image_id = rec.get("image_id") if rec.get("image_id") is not None else Path(source_img_rel).stem
                crop_id = rec.get("crop_id") if rec.get("crop_id") is not None else (rec.get("id") if rec.get("id") is not None else f"{orig_line_idx}")
                source_id = f"{image_id}/{crop_id}"

                for rep in range(reps + 1):
                    batch_tensors.append(preprocess(base_crop if rep == 0 else aug_tf(base_crop)))
                    all_labels.append(cid)
                    out_manifest.append({
                        "source_id": source_id,
                        "crop_id": crop_id,
                        "crop_box": [box[0], box[1], box[2], box[3]],
                        "class_id": cid,
                        "image_id": image_id,
                        "manifest_index": m_idx,
                        "line_idx": orig_line_idx,
                        "source_image": source_img_rel,
                        "split": "train",
                        "augmentation_index": rep,
                        "recipe": "untouched" if rep == 0 else "photometric_stochastic",
                        "dataset_manifest_sha256": ds_sha,
                    })
                    if len(batch_tensors) == 32:
                        flush_batch()
        flush_batch()

    out_dir.mkdir(parents=True, exist_ok=False)
    final_feats = torch.cat(all_feats, dim=0) if all_feats else torch.empty((0, 512), dtype=torch.float32)
    final_lbls = torch.tensor(all_labels, dtype=torch.long)
    torch.save(final_feats, out_dir / "features.pt")
    torch.save(final_lbls, out_dir / "labels.pt")
    with (out_dir / "manifest.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(item) + "\n" for item in out_manifest)

    meta: dict[str, Any] = {
        "description": "Synthetic photometric crop augmentation of verified ordinary cap crops to reduce color shortcut. TRAIN-ONLY synthetic augmentations, not new real images. Core9000 image counts unchanged. No quality or test claims.",
        "train_only": True,
        "synthetic": True,
        "source_exp_dir": str(src_dir),
        "source_head_sha256": src_head_sha,
        "source_manifest_sha256": manifest_sha,
        "source_review_sha256": review_sha,
        "dataset_manifest_sha256": ds_sha,
        "encoder_sha256": encoder_sha,
        "class_counts": {"0": int((final_lbls == 0).sum().item()), "1": int((final_lbls == 1).sum().item())},
        "total_samples": len(final_lbls),
        "negative_repeats": args.negative_repeats,
        "positive_repeats": args.positive_repeats,
        "positive_selected": len(pos_records),
        "negative_selected": len(neg_records),
        "seed": args.seed,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    if "source_csv_sha256" in src_head_data and src_head_data["source_csv_sha256"]:
        meta["source_csv_sha256"] = str(src_head_data["source_csv_sha256"])

    # Require all metadata hashes; no silent fallback
    for k in ("source_head_sha256", "source_manifest_sha256", "source_review_sha256", "dataset_manifest_sha256", "encoder_sha256"):
        if not meta.get(k):
            raise ValueError(f"Metadata requirement failed: '{k}' is missing or empty")

    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()

