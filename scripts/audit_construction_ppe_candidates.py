#!/usr/bin/env python3
"""audit_construction_ppe_candidates.py - Conservative source audit for Ultralytics Construction-PPE dataset.

Intake audit tool producing candidate catalog for visual review. Never merges or accepts images automatically.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image
import yaml

BOX_EDGE_TOL: float = 1e-5
IMAGE_EXTS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class UniqueKeyLoader(yaml.SafeLoader):
    """Reject duplicate YAML keys before a later value can hide a mapping error."""

    def construct_mapping(self, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in result:
                raise ValueError(f"duplicate YAML key: {key!r}")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def compute_hashes(img_bytes: bytes) -> Tuple[str, str, int, int]:
    """Compute exact byte SHA-256 and decoded canonical RGB pixel hash."""
    f_sha = hashlib.sha256(img_bytes).hexdigest()
    with Image.open(io.BytesIO(img_bytes)) as pil_img:
        w, h = pil_img.size
        rgb = pil_img.convert("RGB")
        hasher = hashlib.sha256(f"{w}x{h}_RGB:".encode("ascii"))
        hasher.update(rgb.tobytes())
        return f_sha, hasher.hexdigest(), w, h


def load_yaml_classes(yaml_path: Path) -> Dict[int, str]:
    """Inspect data.yaml for class ID to name mappings.

    Safely parses YAML and verifies that class IDs are unique non-negative integers
    derived strictly from the 'names' mapping, with class 0 exactly 'helmet' and
    class 7 exactly 'no_helmet'. Fails closed on any parse or verification error.
    """
    if not yaml_path.is_file():
        raise FileNotFoundError(f"data.yaml file missing: {yaml_path}")

    try:
        content = yaml_path.read_text(encoding="utf-8")
    except Exception as err:
        raise ValueError(f"failed to read {yaml_path}: {err}") from err

    try:
        data = yaml.load(content, Loader=UniqueKeyLoader)
    except Exception as err:
        raise ValueError(f"YAML parse error in {yaml_path}: {err}") from err

    if not isinstance(data, dict):
        raise ValueError(f"{yaml_path} must contain a YAML mapping (got {type(data).__name__})")

    if "names" not in data:
        raise ValueError(f"'names' key missing in {yaml_path}")

    raw_names = data["names"]
    class_map: Dict[int, str] = {}

    if isinstance(raw_names, dict):
        for k, v in raw_names.items():
            if isinstance(k, bool):
                raise ValueError(f"boolean class ID '{k}' is invalid")
            if not isinstance(k, (int, str)) or not re.fullmatch(r"[0-9]+", str(k)):
                raise ValueError(f"non-integer class ID '{k}' in data.yaml names")
            cls_id = int(k)
            if cls_id < 0:
                raise ValueError(f"negative class ID {cls_id} in data.yaml names")
            if cls_id in class_map:
                raise ValueError(f"duplicate class ID {cls_id} in data.yaml names")
            if not isinstance(v, str):
                raise ValueError(f"class name for ID {cls_id} must be a string, got {type(v).__name__}")
            class_map[cls_id] = v.strip()
    elif isinstance(raw_names, list):
        for cls_id, v in enumerate(raw_names):
            if not isinstance(v, str):
                raise ValueError(f"class name at index {cls_id} must be a string, got {type(v).__name__}")
            class_map[cls_id] = v.strip()
    else:
        raise ValueError(f"'names' in {yaml_path} must be a dict or list (got {type(raw_names).__name__})")

    if class_map.get(0) != "helmet":
        raise ValueError(
            f"verified names mapping required: class 0 must be exactly 'helmet', got {class_map.get(0)!r}"
        )
    if class_map.get(7) != "no_helmet":
        raise ValueError(
            f"verified names mapping required: class 7 must be exactly 'no_helmet', got {class_map.get(7)!r}"
        )

    return class_map


def validate_and_map_label(
    label_path: Path, valid_classes: Set[int]
) -> Tuple[bool, Optional[str], List[Dict[str, Any]], Dict[str, int], int, int]:
    """Validate YOLO label format and map: class 0 -> hat (0), class 7 -> person (1)."""
    try:
        text = label_path.read_text(encoding="utf-8")
    except Exception as err:
        return False, f"label_read_error_{err}", [], {}, 0, 0

    src_counts: Dict[str, int] = defaultdict(int)
    mapped_boxes: List[Dict[str, Any]] = []
    hat_count, person_count, tol = 0, 0, BOX_EDGE_TOL

    for line_idx, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        tokens = line.split()
        if len(tokens) != 5:
            return False, f"line_{line_idx}_expected_5_tokens_got_{len(tokens)}", [], {}, 0, 0
        try:
            cls_id, xc, yc, w, h = int(tokens[0]), float(tokens[1]), float(tokens[2]), float(tokens[3]), float(tokens[4])
        except ValueError:
            return False, f"line_{line_idx}_non_numeric_token", [], {}, 0, 0
        if cls_id not in valid_classes:
            return False, f"line_{line_idx}_class_{cls_id}_outside_yaml", [], {}, 0, 0
        if not (math.isfinite(xc) and math.isfinite(yc) and math.isfinite(w) and math.isfinite(h)):
            return False, f"line_{line_idx}_non_finite_coordinate", [], {}, 0, 0
        if w <= 0.0 or h <= 0.0:
            return False, f"line_{line_idx}_non_positive_dimension", [], {}, 0, 0
        xmin, xmax, ymin, ymax = xc - (w / 2.0), xc + (w / 2.0), yc - (h / 2.0), yc + (h / 2.0)
        if any(v < -tol or v > 1.0 + tol for v in (xmin, xmax, ymin, ymax, xc, yc, w, h)):
            return False, f"line_{line_idx}_coordinates_out_of_bounds", [], {}, 0, 0

        src_counts[str(cls_id)] += 1
        if cls_id == 0:
            mapped_boxes.append({"class_id": 0, "name": "hat", "bbox": [xc, yc, w, h]})
            hat_count += 1
        elif cls_id == 7:
            mapped_boxes.append({"class_id": 1, "name": "person", "bbox": [xc, yc, w, h]})
            person_count += 1

    if hat_count + person_count == 0:
        return False, "no_helmet_or_no_helmet_boxes", [], dict(src_counts), 0, 0
    return True, None, mapped_boxes, dict(src_counts), hat_count, person_count


def load_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
    """Load records array from existing manifest JSON."""
    if not manifest_path.is_file():
        sys.stderr.write(f"Error: existing manifest file missing: {manifest_path}\n")
        sys.exit(1)
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as err:
        sys.stderr.write(f"Error: failed to parse manifest: {err}\n")
        sys.exit(1)
    if isinstance(data, list):
        return data
    for k in ("records", "images"):
        if isinstance(data, dict) and isinstance(data.get(k), list):
            return data[k]
    sys.stderr.write("Error: manifest must be an array or contain 'records'/'images' list\n")
    sys.exit(1)


def resolve_existing_image(raw_p: str, manifest_dir: Path) -> Path:
    """Resolve manifest image path, failing closed if missing."""
    p = Path(raw_p.strip())
    if p.is_file():
        return p
    for base in (manifest_dir, Path.cwd()):
        if (cand := (base / p).resolve()).is_file():
            return cand
    sys.stderr.write(f"Error: existing manifest image missing (fail-closed): {raw_p}\n")
    sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Ultralytics Construction-PPE dataset candidates.")
    parser.add_argument("--source", required=True, type=Path, help="Dataset root containing images/ and labels/.")
    parser.add_argument("--existing-manifest", required=True, type=Path, help="Frozen dataset manifest JSON.")
    parser.add_argument("--output", required=True, type=Path, help="Output directory (must not exist).")
    args = parser.parse_args()

    # Preflight checks
    output_dir = args.output.resolve()
    if output_dir.exists():
        sys.stderr.write(f"Error: output directory already exists: {output_dir}\n")
        sys.exit(1)

    source_dir = args.source.resolve()
    images_root, labels_root = source_dir / "images", source_dir / "labels"
    if not (source_dir.is_dir() and images_root.is_dir() and labels_root.is_dir()):
        sys.stderr.write(f"Error: invalid source dataset root (needs images/ and labels/): {source_dir}\n")
        sys.exit(1)

    manifest_path = args.existing_manifest.resolve()
    manifest_records = load_manifest(manifest_path)

    yaml_candidates = [source_dir / "data.yaml", source_dir.parent / "data.yaml"]
    yaml_p = next((p for p in yaml_candidates if p.is_file()), None)
    if yaml_p is None:
        sys.stderr.write(f"Error: source data.yaml missing in {source_dir} or {source_dir.parent} (fail-closed)\n")
        sys.exit(1)

    try:
        class_map = load_yaml_classes(yaml_p)
    except Exception as err:
        sys.stderr.write(f"Error: invalid data.yaml ({yaml_p}): {err}\n")
        sys.exit(1)

    valid_classes = set(class_map.keys())

    download_meta = {}
    for dl_p in (source_dir / "download.json", source_dir.parent / "download.json"):
        if dl_p.is_file():
            try:
                download_meta = json.loads(dl_p.read_text(encoding="utf-8"))
                break
            except Exception:
                pass

    # Read existing manifest images and compute hashes (fail-closed)
    existing_file_hashes, existing_pixel_hashes = set(), set()
    for rec in manifest_records:
        if not isinstance(rec, dict) or not (raw_img := rec.get("image") or rec.get("image_path") or rec.get("file_path") or rec.get("path")):
            sys.stderr.write("Error: existing manifest record missing image path\n")
            sys.exit(1)
        img_p = resolve_existing_image(str(raw_img), manifest_path.parent)
        try:
            f_sha, p_sha, _, _ = compute_hashes(img_p.read_bytes())
        except Exception as err:
            sys.stderr.write(f"Error: failed to decode existing image {img_p}: {err}\n")
            sys.exit(1)
        existing_file_hashes.add(f_sha)
        existing_pixel_hashes.add(p_sha)

    # Process all three source splits
    splits = ["train", "val", "test"]
    candidates, rejected = [], []
    cand_file_hashes: Set[str] = set()
    cand_pixel_hashes: Set[str] = set()
    dup_counts: Dict[str, int] = defaultdict(int)

    for split in splits:
        s_img_dir, s_lbl_dir = images_root / split, labels_root / split
        if not s_img_dir.is_dir() or not s_lbl_dir.is_dir():
            sys.stderr.write(f"Error: missing split directory for {split}\n")
            sys.exit(1)

        img_map: Dict[str, Path] = {}
        seen_img_stems: Dict[str, Path] = {}
        for f in sorted(s_img_dir.iterdir()):
            if not f.is_file() or f.suffix.lower() not in IMAGE_EXTS:
                continue
            folded = f.stem.casefold()
            if folded in seen_img_stems:
                sys.stderr.write(
                    f"Error: ambiguous image stem in split '{split}': "
                    f"'{f.name}' conflicts with '{seen_img_stems[folded].name}' (stem '{f.stem}')\n"
                )
                sys.exit(1)
            seen_img_stems[folded] = f
            img_map[f.stem] = f

        lbl_map: Dict[str, Path] = {}
        seen_lbl_stems: Dict[str, Path] = {}
        for f in sorted(s_lbl_dir.iterdir()):
            if not f.is_file() or f.suffix.lower() != ".txt":
                continue
            folded = f.stem.casefold()
            if folded in seen_lbl_stems:
                sys.stderr.write(
                    f"Error: ambiguous label stem in split '{split}': "
                    f"'{f.name}' conflicts with '{seen_lbl_stems[folded].name}' (stem '{f.stem}')\n"
                )
                sys.exit(1)
            seen_lbl_stems[folded] = f
            lbl_map[f.stem] = f

        for stem in sorted(lbl_map.keys() - img_map.keys()):
            rejected.append({"id": f"construction_ppe_{split}_{stem}", "source_split": split, "image_path": None, "label_path": str(lbl_map[stem]), "reasons": ["label_without_image"]})
        for stem in sorted(img_map.keys() - lbl_map.keys()):
            rejected.append({"id": f"construction_ppe_{split}_{stem}", "source_split": split, "image_path": str(img_map[stem]), "label_path": None, "reasons": ["image_without_label"]})

        for stem in sorted(img_map.keys() & lbl_map.keys()):
            img_p, lbl_p = img_map[stem], lbl_map[stem]
            cand_id = f"construction_ppe_{split}_{stem}"
            ok, err, boxes, src_cnt, hat_c, person_c = validate_and_map_label(lbl_p, valid_classes)
            if not ok:
                rejected.append({"id": cand_id, "source_split": split, "image_path": str(img_p), "label_path": str(lbl_p), "reasons": [err], "source_class_counts": src_cnt})
                continue
            try:
                f_sha, p_sha, w, h = compute_hashes(img_p.read_bytes())
            except Exception as err_dec:
                rejected.append({"id": cand_id, "source_split": split, "image_path": str(img_p), "label_path": str(lbl_p), "reasons": [f"image_decode_failed_{err_dec}"], "source_class_counts": src_cnt})
                continue

            dup_flags = [
                (f_sha in existing_file_hashes, "duplicate_file_sha256_existing"),
                (p_sha in existing_pixel_hashes, "duplicate_pixel_sha256_existing"),
                (f_sha in cand_file_hashes, "duplicate_file_sha256_candidate"),
                (p_sha in cand_pixel_hashes, "duplicate_pixel_sha256_candidate"),
            ]
            reasons = [code for cond, code in dup_flags if cond]
            for r in reasons:
                dup_counts[r] += 1

            if reasons:
                rejected.append({"id": cand_id, "source_split": split, "image_path": str(img_p), "label_path": str(lbl_p), "reasons": reasons, "source_class_counts": src_cnt})
            else:
                cand_file_hashes.add(f_sha)
                cand_pixel_hashes.add(p_sha)
                candidates.append({
                    "id": cand_id, "original_id": stem, "source_split": split,
                    "image_path": str(img_p), "label_path": str(lbl_p), "width": w, "height": h,
                    "file_sha256": f_sha, "pixel_sha256": p_sha,
                    "source_class_counts": src_cnt, "mapped_class_counts": {"0": hat_c, "1": person_c},
                    "hat_count": hat_c, "person_count": person_c, "total_mapped_boxes": hat_c + person_c, "mapped_boxes": boxes,
                    "source_url": download_meta.get("url", ""), "source_page": download_meta.get("source", ""),
                    "license_evidence": download_meta.get("license_documentation", ""), "license": None,
                    "rights_review_pending": True,
                    "rights_review_note": "Upstream AGPL-3.0 documentation does not automatically establish every image's copyright; individual image licenses remain unasserted pending rights review.",
                    "status": "pending_visual_review", "pending_visual_review": True, "project_split": None,
                })

    # Summary object
    split_cand = {s: sum(1 for c in candidates if c["source_split"] == s) for s in splits}
    split_rej = {s: sum(1 for r in rejected if r["source_split"] == s) for s in splits}
    tot_hat, tot_person = sum(c["hat_count"] for c in candidates), sum(c["person_count"] for c in candidates)

    summary = {
        "status": "NOT_READY_FOR_TRAINING",
        "project_split": None,
        "counts": {"total_evaluated": len(candidates) + len(rejected), "candidates": len(candidates), "rejected": len(rejected)},
        "source_counts": {"Ultralytics_Construction_PPE": len(candidates)},
        "split_counts": {"candidates": split_cand, "rejected": split_rej},
        "exact_duplicates": {
            "file_sha256_existing": dup_counts["file_sha256_existing"],
            "pixel_sha256_existing": dup_counts["pixel_sha256_existing"],
            "file_sha256_candidate": dup_counts["file_sha256_candidate"],
            "pixel_sha256_candidate": dup_counts["pixel_sha256_candidate"],
            "total_duplicate_flags": sum(dup_counts.values()),
        },
        "mapped_object_counts": {"hat": tot_hat, "person": tot_person, "total": tot_hat + tot_person},
        "rights_review_pending": True,
        "rights_documentation": download_meta.get("license_documentation", ""),
        "caveats": [
            "NOT_READY_FOR_TRAINING: intake tool produces candidate catalog for review only; never automatically merges or accepts images.",
            "Technical validation is not semantic annotation proof; bounding box format and hash checks do not verify ground truth.",
            "Visual construction context and headwear distinctions remain pending visual review.",
            "Upstream AGPL-3.0 documentation does not automatically establish every image's copyright; licenses unasserted pending rights review.",
            "No project train/val/test splits assigned; frozen 9000 dataset remains untouched.",
        ],
    }

    # Write output files only after full preflight
    output_dir.mkdir(parents=True, exist_ok=False)
    for fname, payload in (("candidates.json", candidates), ("rejected.json", rejected), ("summary.json", summary)):
        with open(output_dir / fname, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)


if __name__ == "__main__":
    main()
