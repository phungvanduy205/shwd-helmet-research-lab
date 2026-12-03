"""Dataset lineage audit helper to detect training image overlap in evaluation splits."""
from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path


def audit_overlap(evaluation_dataset: Path, ancestor_datasets: list[Path]) -> dict:
    """Audit evaluation dataset val/test splits for exact byte overlap with ancestor train images."""
    eval_path = Path(evaluation_dataset)
    if not isinstance(ancestor_datasets, (list, tuple)):
        raise ValueError("ancestor_datasets must be a list of Path objects")
    if not ancestor_datasets:
        raise ValueError("ancestor_datasets cannot be empty")
    ancestor_paths = [Path(p) for p in ancestor_datasets]

    if not eval_path.is_dir():
        raise FileNotFoundError(f"Evaluation dataset directory not found: {eval_path}")
    for anc in ancestor_paths:
        if not anc.is_dir():
            raise FileNotFoundError(f"Ancestor dataset directory not found: {anc}")

    def load_manifest(dataset_dir: Path) -> tuple[str, list[dict[str, str]]]:
        manifest_path = dataset_dir / "reports" / "split_manifest.csv"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")

        manifest_bytes = manifest_path.read_bytes()
        manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()

        text = manifest_bytes.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        required_cols = {"id", "split", "output_image", "output_label"}
        if not reader.fieldnames or not required_cols.issubset({c.strip() for c in reader.fieldnames if c}):
            raise ValueError(f"Manifest at {manifest_path} must contain {required_cols}")

        seen_images: set[str] = set()
        records: list[dict[str, str]] = []
        for row_idx, row in enumerate(reader, start=1):
            cleaned_row = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items() if k}
            row_id = cleaned_row.get("id")
            split = cleaned_row.get("split")
            out_img = cleaned_row.get("output_image")
            out_lbl = cleaned_row.get("output_label")

            if not row_id or not split or not out_img or out_lbl is None:
                raise ValueError(f"Missing required field in manifest row {row_idx}")
            if split not in ("train", "val", "test"):
                raise ValueError(f"Invalid split '{split}' in manifest row {row_idx}")

            norm_img = out_img.replace("\\", "/")
            parts = norm_img.split("/")
            if len(parts) != 3 or parts[0] != "images" or parts[1] != split or not parts[2]:
                raise ValueError(
                    f"Invalid output_image '{out_img}' in manifest row {row_idx}. Must be images/{split}/<filename>"
                )
            filename = parts[2]
            if filename in (".", "..") or "/" in filename or "\\" in filename:
                raise ValueError(f"Invalid filename in output_image '{out_img}' in manifest row {row_idx}")

            full_img_path = (dataset_dir / norm_img).resolve()
            if not full_img_path.is_relative_to(dataset_dir.resolve()):
                raise ValueError(f"Image path escapes dataset root: {out_img}")

            if norm_img in seen_images:
                raise ValueError(f"Duplicate image path in manifest: {norm_img}")
            seen_images.add(norm_img)

            records.append({
                "id": row_id,
                "split": split,
                "output_image": norm_img,
                "output_label": out_lbl,
            })
        return manifest_sha256, records

    # 1. Read ancestor datasets - ONLY read and hash train images. Never read val/test images.
    ancestor_manifest_shas: dict[str, str] = {}
    ancestor_train_hashes: dict[str, str] = {}  # sha256 -> ancestor output_image
    for anc_dir in ancestor_paths:
        anc_sha, anc_records = load_manifest(anc_dir)
        if not any(rec["split"] == "train" for rec in anc_records):
            raise ValueError(f"Ancestor manifest has no train images: {anc_dir}")
        ancestor_manifest_shas[str(anc_dir)] = anc_sha
        for rec in anc_records:
            if rec["split"] == "train":
                img_path = anc_dir / rec["output_image"]
                if not img_path.is_file():
                    raise FileNotFoundError(f"Ancestor train image not found: {img_path}")
                with open(img_path, "rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
                if digest not in ancestor_train_hashes:
                    ancestor_train_hashes[digest] = rec["output_image"]
            # Ancestor val and test images are explicitly not accessed or read.

    # 2. Read evaluation dataset - ONLY read and hash val and test images. Never read train images.
    eval_sha, eval_records = load_manifest(eval_path)
    if not any(rec["split"] in ("val", "test") for rec in eval_records):
        raise ValueError("Evaluation manifest has no val/test images")
    val_overlaps = 0
    test_overlaps = 0
    overlap_records: list[dict[str, str]] = []

    for rec in eval_records:
        split = rec["split"]
        if split in ("val", "test"):
            img_path = eval_path / rec["output_image"]
            if not img_path.is_file():
                raise FileNotFoundError(f"Evaluation {split} image not found: {img_path}")
            with open(img_path, "rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()

            if digest in ancestor_train_hashes:
                if split == "val":
                    val_overlaps += 1
                elif split == "test":
                    test_overlaps += 1
                overlap_records.append({
                    "split": split,
                    "image": rec["output_image"],
                    "ancestorImage": ancestor_train_hashes[digest],
                    "sha256": digest,
                })
        # Evaluation train images are explicitly not accessed or read.

    status = "failed" if overlap_records else "passed"
    return {
        "status": status,
        "protocol": "exact-image-sha256-ancestor-train-v1",
        "scope": "exact-byte-only",
        "overlapCounts": {
            "val": val_overlaps,
            "test": test_overlaps,
        },
        "overlaps": overlap_records,
        "records": overlap_records,
        "manifests": {
            str(eval_path): eval_sha,
            **ancestor_manifest_shas,
        },
        "evaluationManifestSha256": eval_sha,
        "ancestorManifestSha256": list(ancestor_manifest_shas.values()),
    }
