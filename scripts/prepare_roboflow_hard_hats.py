#!/usr/bin/env python3
"""prepare_roboflow_hard_hats.py - Conservative intake tool for COCO Roboflow Hard Hats v2 mirror.

Intakes downloaded COCO Hard Hats dataset from Roboflow Universe (v2 mirror on Hugging Face)
into candidate review staging, validating archive integrity, license provenance, COCO schema,
bounding box geometries, Pillow image bytes, and deduplicating exact file and RGB hashes against
the frozen dataset.

All images remain NOT_READY_FOR_TRAINING, accepted=false, imported=false, project_split=null,
with scene, semantic, and annotation review PENDING.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Dict, List, Optional, Set, Tuple
import uuid
from zipfile import ZipFile, ZipInfo

from PIL import Image

ROBOFLOW_SOURCE_PAGE: str = (
    "https://universe.roboflow.com/roboflow-universe-projects/hard-hats-fhbh5/dataset/2"
)
HF_MIRROR_PAGE: str = "https://huggingface.co/datasets/keremberke/hard-hat-detection"

SOURCE_SPLITS: Tuple[str, ...] = ("train", "valid", "test")
REQUIRED_PROVENANCE_FILES: Tuple[str, ...] = (
    "pinned-README.md",
    "pinned-README.roboflow.txt",
    "download-provenance.json",
)
REQUIRED_ARCHIVES: Tuple[str, ...] = (
    "train.zip",
    "valid.zip",
    "test.zip",
)

MAX_MEMBER_UNCOMPRESSED_BYTES: int = 30 * 1024 * 1024  # 30 MiB
MAX_TOTAL_UNCOMPRESSED_BYTES: int = 4 * 1024 * 1024 * 1024  # 4 GiB
BOX_EDGE_TOLERANCE: float = 1e-5

SAFE_REC_ID_REGEX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,119}$")
WINDOWS_DEVICE_NAMES: Set[str] = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}
ALLOWED_IMAGE_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CATEGORY_NAME_MAP: Dict[str, Tuple[int, str]] = {
    "hardhat": (0, "hat"),
    "no-hardhat": (1, "person"),
    "no_hardhat": (1, "person"),
    "no hardhat": (1, "person"),
}


def is_valid_record_id(raw_id: Any) -> bool:
    """Validate that record ID is a non-empty, safe ASCII basename and not a Windows device name."""
    if not isinstance(raw_id, str) or not raw_id:
        return False
    if raw_id in (".", "..") or raw_id.endswith((".", " ")) or any(c in raw_id for c in (":", "/", "\\")):
        return False
    if not SAFE_REC_ID_REGEX.fullmatch(raw_id):
        return False
    return raw_id.split(".")[0].upper() not in WINDOWS_DEVICE_NAMES


def compute_hashes(img_bytes: bytes) -> Tuple[str, str, int, int]:
    """Compute exact byte SHA-256 and decoded canonical RGB pixel hash (dimension + raw RGB)."""
    file_sha256 = hashlib.sha256(img_bytes).hexdigest()
    with Image.open(io.BytesIO(img_bytes)) as pil_img:
        width, height = pil_img.size
        rgb_img = pil_img.convert("RGB")
        hasher = hashlib.sha256()
        hasher.update(f"{width}x{height}_RGB:".encode("ascii"))
        hasher.update(rgb_img.tobytes())
        pixel_sha256 = hasher.hexdigest()
    return file_sha256, pixel_sha256, width, height


def verify_license_text(readme_path: Path) -> Tuple[str, str]:
    """Verify pinned-README.md exists and explicitly declares CC BY 4.0."""
    if not readme_path.is_file():
        raise FileNotFoundError(f"Missing required license documentation: {readme_path}")
    raw_bytes = readme_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as err:
        raise ValueError(f"License file {readme_path.name} is not valid UTF-8: {err}") from err

    if not re.search(r"\bCC[- ]BY[- ]4\.0\b", text, re.IGNORECASE):
        raise ValueError(f"Declared license text 'CC BY 4.0' not found in {readme_path.name}")
    return text, sha256


def extract_archive_sha256_from_provenance(prov: Dict[str, Any], archive_name: str) -> Optional[str]:
    """Extract expected SHA-256 hash for an archive from download-provenance.json."""
    stem = Path(archive_name).stem
    candidates_keys = (archive_name, stem)

    for section_name in ("archives", "files", "checksums", "archive_sha256", "sha256"):
        sub = prov.get(section_name)
        if isinstance(sub, list):
            matches = [entry for entry in sub if isinstance(entry, dict)
                       and entry.get("file") == archive_name]
            if len(matches) > 1:
                raise ValueError(f"Duplicate archive provenance: {archive_name}")
            if matches:
                h = matches[0].get("sha256")
                if isinstance(h, str) and re.fullmatch(r"[0-9a-fA-F]{64}", h.strip()):
                    return h.strip().lower()
        if isinstance(sub, dict):
            for k in candidates_keys:
                val = sub.get(k)
                if isinstance(val, str) and len(val.strip()) == 64:
                    return val.strip().lower()
                if isinstance(val, dict):
                    h = val.get("sha256") or val.get("hash") or val.get("checksum")
                    if isinstance(h, str) and len(h.strip()) == 64:
                        return h.strip().lower()

    for k in candidates_keys:
        val = prov.get(k)
        if isinstance(val, str) and len(val.strip()) == 64:
            return val.strip().lower()
        if isinstance(val, dict):
            h = val.get("sha256") or val.get("hash") or val.get("checksum")
            if isinstance(h, str) and len(h.strip()) == 64:
                return h.strip().lower()

    return None


def extract_mirror_revision(prov: Dict[str, Any]) -> str:
    """Extract mirror commit/revision string from download-provenance.json."""
    for key in ("mirror_revision", "revision", "commit", "git_commit", "mirror_commit", "version", "tag"):
        val = prov.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return "unknown"


def inspect_and_validate_archive(zip_path: Path) -> Tuple[ZipFile, Dict[str, ZipInfo]]:
    """Verify archive integrity, member safety, size bounds, and absence of traversal."""
    if not zip_path.is_file():
        raise FileNotFoundError(f"Archive missing: {zip_path}")

    try:
        zf = ZipFile(zip_path, "r")
    except Exception as err:
        raise ValueError(f"Failed to open zip archive {zip_path.name}: {err}") from err

    members = zf.infolist()
    total_uncompressed = 0
    seen_names: Set[str] = set()
    member_map: Dict[str, ZipInfo] = {}
    has_coco = False

    for info in members:
        fname = info.filename
        fname_casefolded = fname.casefold()
        if fname_casefolded in seen_names:
            zf.close()
            raise ValueError(f"Duplicate member '{fname}' detected in archive {zip_path.name}")
        seen_names.add(fname_casefolded)

        # Check symlink member: (external_attr >> 16) & 0o170000 == 0o120000
        if ((info.external_attr >> 16) & 0o170000) == 0o120000:
            zf.close()
            raise ValueError(f"Symlink member '{fname}' prohibited in archive {zip_path.name}")

        # Path traversal, absolute path, backslash, Windows drive colons
        if ".." in fname or fname.startswith(("/", "\\")) or "\\" in fname or ":" in fname:
            zf.close()
            raise ValueError(f"Traversal or illegal path in member '{fname}' in {zip_path.name}")

        # Root members only: basename files only, no nested directories
        if "/" in fname.rstrip("/"):
            zf.close()
            raise ValueError(f"Non-root member '{fname}' prohibited in archive {zip_path.name}")

        # Bounded individual uncompressed size
        if info.file_size > MAX_MEMBER_UNCOMPRESSED_BYTES:
            zf.close()
            raise ValueError(
                f"Member '{fname}' uncompressed size ({info.file_size} bytes) exceeds limit "
                f"({MAX_MEMBER_UNCOMPRESSED_BYTES} bytes) in {zip_path.name}"
            )

        total_uncompressed += info.file_size
        if total_uncompressed > MAX_TOTAL_UNCOMPRESSED_BYTES:
            zf.close()
            raise ValueError(
                f"Total uncompressed archive size in {zip_path.name} exceeds {MAX_TOTAL_UNCOMPRESSED_BYTES} bytes"
            )

        if fname == "_annotations.coco.json":
            has_coco = True
        else:
            suffix = Path(fname).suffix.lower()
            if suffix not in ALLOWED_IMAGE_EXTENSIONS:
                zf.close()
                raise ValueError(
                    f"Unexpected member '{fname}' in archive {zip_path.name} "
                    f"(only image files and '_annotations.coco.json' allowed)"
                )

        member_map[fname] = info

    if not has_coco:
        zf.close()
        raise ValueError(f"Missing '_annotations.coco.json' in archive {zip_path.name}")

    return zf, member_map


def parse_and_validate_coco_categories(
    categories: Any, split_name: str
) -> Dict[int, Tuple[int, str]]:
    """Validate COCO categories schema and build category_id -> (class_id, class_name) mapping.

    Verifies by names; does not assume IDs.
    Exact mapping:
      'hardhat' -> hat (class 0)
      'no-hardhat' -> person (class 1)
    Fails closed on undeclared or missing categories. Never maps whole-person to heads.
    """
    if not isinstance(categories, list) or not categories:
        raise ValueError(f"COCO 'categories' must be a non-empty list in split '{split_name}'")

    cat_map: Dict[int, Tuple[int, str]] = {}
    seen_names: Set[str] = set()

    for idx, cat in enumerate(categories):
        if not isinstance(cat, dict):
            raise ValueError(f"Category at index {idx} in split '{split_name}' is not an object")
        raw_id = cat.get("id")
        raw_name = cat.get("name")
        if isinstance(raw_id, bool) or not isinstance(raw_id, int):
            raise ValueError(f"Category at index {idx} in split '{split_name}' has non-integer ID: {raw_id!r}")
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"Category at index {idx} in split '{split_name}' has invalid name: {raw_name!r}")

        norm_name = raw_name.strip().lower()
        if norm_name not in CATEGORY_NAME_MAP:
            raise ValueError(
                f"Undeclared category '{raw_name}' in split '{split_name}' schema "
                f"(expected 'hardhat' or 'no-hardhat'; never map whole-person class names to heads)"
            )
        if raw_id in cat_map:
            raise ValueError(f"Duplicate category ID {raw_id} in split '{split_name}'")

        mapped_cls_id, mapped_cls_name = CATEGORY_NAME_MAP[norm_name]
        cat_map[raw_id] = (mapped_cls_id, mapped_cls_name)
        seen_names.add(norm_name)

    if "hardhat" not in seen_names:
        raise ValueError(f"Required category 'hardhat' missing from categories in split '{split_name}'")
    if not (seen_names & {"no-hardhat", "no_hardhat", "no hardhat"}):
        raise ValueError(f"Required category 'no-hardhat' missing from categories in split '{split_name}'")

    return cat_map


def validate_and_convert_bbox(
    bbox: Any, img_width: int, img_height: int
) -> Tuple[bool, Optional[str], Optional[Tuple[float, float, float, float]]]:
    """Validate COCO [x, y, w, h] pixel bbox and convert to normalized cxcywh [0, 1]."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return False, "bbox_not_4_elements", None

    try:
        x, y, w, h = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    except (ValueError, TypeError):
        return False, "bbox_non_numeric", None

    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(w) and math.isfinite(h)):
        return False, "bbox_non_finite", None

    if w <= 0.0 or h <= 0.0:
        return False, "bbox_non_positive_dimension", None

    if img_width <= 0 or img_height <= 0:
        return False, "invalid_image_dimensions", None

    tol = BOX_EDGE_TOLERANCE
    norm_x = x / float(img_width)
    norm_y = y / float(img_height)
    norm_w = w / float(img_width)
    norm_h = h / float(img_height)
    norm_cx = (x + w / 2.0) / float(img_width)
    norm_cy = (y + h / 2.0) / float(img_height)
    norm_xmax = norm_x + norm_w
    norm_ymax = norm_y + norm_h

    if (
        norm_x < -tol
        or norm_y < -tol
        or norm_xmax > 1.0 + tol
        or norm_ymax > 1.0 + tol
        or norm_cx < -tol
        or norm_cx > 1.0 + tol
        or norm_cy < -tol
        or norm_cy > 1.0 + tol
        or norm_w > 1.0 + tol
        or norm_h > 1.0 + tol
    ):
        return False, "bbox_coordinates_out_of_bounds", None

    clamped_cx = max(0.0, min(1.0, norm_cx))
    clamped_cy = max(0.0, min(1.0, norm_cy))
    clamped_w = max(0.0, min(1.0, norm_w))
    clamped_h = max(0.0, min(1.0, norm_h))

    return True, None, (clamped_cx, clamped_cy, clamped_w, clamped_h)


def load_existing_dataset(
    manifest_path: Path, existing_root: Path
) -> Tuple[Set[str], Set[str], str]:
    """Verify frozen manifest, resolve images, and build SHA/RGB fingerprint sets.

    Metadata SHA/RGB fingerprints are leveraged when present; canonical pixel hashes
    are recomputed when pixel_sha256 is absent (incompatible rgb_hash conventions are never compared).
    """
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Existing manifest not found: {manifest_path}")
    if not existing_root.is_dir():
        raise FileNotFoundError(f"Existing root directory not found: {existing_root}")

    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()

    try:
        data = json.loads(manifest_bytes.decode("utf-8"))
    except Exception as err:
        raise ValueError(f"Failed to parse existing manifest JSON: {err}") from err

    if isinstance(data, list):
        records = data
    elif isinstance(data, dict) and isinstance(data.get("records"), list):
        records = data["records"]
    elif isinstance(data, dict) and isinstance(data.get("images"), list):
        records = data["images"]
    else:
        raise ValueError("Existing manifest must be a list or contain 'records'/'images' list")

    file_hashes: Set[str] = set()
    pixel_hashes: Set[str] = set()

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(f"Manifest record at index {idx} is not an object")
        raw_p = rec.get("image") or rec.get("image_path") or rec.get("file_path") or rec.get("path")
        if not isinstance(raw_p, str) or not raw_p.strip():
            raise ValueError(f"Manifest record at index {idx} has missing image path")
        p = Path(raw_p.strip())
        img_p = p.resolve() if p.is_absolute() else (existing_root / p).resolve()
        if not img_p.is_file():
            raise FileNotFoundError(f"Existing image file missing: {img_p}")

        rec_f_sha = rec.get("file_sha256") or rec.get("sha256")
        rec_p_sha = rec.get("pixel_sha256")

        need_recompute = False
        if not (isinstance(rec_f_sha, str) and len(rec_f_sha.strip()) == 64):
            need_recompute = True
        if not (isinstance(rec_p_sha, str) and len(rec_p_sha.strip()) == 64):
            need_recompute = True

        if need_recompute:
            img_bytes = img_p.read_bytes()
            computed_f, computed_p, _, _ = compute_hashes(img_bytes)
            file_hashes.add(computed_f)
            pixel_hashes.add(computed_p)
        else:
            file_hashes.add(rec_f_sha.strip().lower())
            pixel_hashes.add(rec_p_sha.strip().lower())

    return file_hashes, pixel_hashes, manifest_sha


def check_paths_overlap(
    output_dir: Path, source_root: Path, existing_root: Path, existing_manifest: Path
) -> None:
    """Refuse executions where output directory collides or overlaps with source or existing data."""
    resolved_out = output_dir.resolve()
    resolved_src = source_root.resolve()
    resolved_ext = existing_root.resolve()
    resolved_man = existing_manifest.resolve()

    if resolved_out == resolved_src or resolved_out in resolved_src.parents or resolved_src in resolved_out.parents:
        raise ValueError(f"Output directory {resolved_out} overlaps with source root {resolved_src}")
    if resolved_out == resolved_ext or resolved_out in resolved_ext.parents or resolved_ext in resolved_out.parents:
        raise ValueError(f"Output directory {resolved_out} overlaps with existing root {resolved_ext}")
    if resolved_out == resolved_man or resolved_out in resolved_man.parents:
        raise ValueError(f"Output directory {resolved_out} overlaps with existing manifest {resolved_man}")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Conservative candidate intake for COCO Roboflow Hard Hats v2 mirror."
    )
    parser.add_argument("--source-root", required=True, type=Path, help="Path to Roboflow mirror download root.")
    parser.add_argument("--existing-manifest", required=True, type=Path, help="Path to frozen dataset manifest JSON.")
    parser.add_argument("--existing-root", required=True, type=Path, help="Path to frozen dataset images root.")
    parser.add_argument("--output", required=True, type=Path, help="Path to output staging directory (must not exist).")
    return parser.parse_args(argv)


def run_intake(
    source_root: Path,
    existing_manifest_path: Path,
    existing_root: Path,
    output_dir: Path,
) -> int:
    """Core intake processing function. Returns process exit code (0 on success, 1 on error)."""
    # 1. Output directory must not exist
    if output_dir.exists():
        sys.stderr.write(f"Error: output directory already exists: {output_dir}\n")
        return 1

    # 2. Check for path overlap
    try:
        check_paths_overlap(output_dir, source_root, existing_root, existing_manifest_path)
    except Exception as err:
        sys.stderr.write(f"Error: path collision check failed: {err}\n")
        return 1

    # 3. Verify source root and required files
    if not source_root.is_dir():
        sys.stderr.write(f"Error: source root is not a directory: {source_root}\n")
        return 1

    readme_md_path = source_root / "pinned-README.md"
    readme_txt_path = source_root / "pinned-README.roboflow.txt"
    prov_path = source_root / "download-provenance.json"

    for req_f in (readme_md_path, readme_txt_path, prov_path):
        if not req_f.is_file():
            sys.stderr.write(f"Error: required provenance file missing: {req_f}\n")
            return 1

    for archive_name in REQUIRED_ARCHIVES:
        if not (source_root / archive_name).is_file():
            sys.stderr.write(f"Error: required archive missing: {source_root / archive_name}\n")
            return 1

    # 4. Verify license in pinned-README.md
    try:
        _, readme_md_sha256 = verify_license_text(readme_md_path)
    except Exception as err:
        sys.stderr.write(f"Error: license verification failed: {err}\n")
        return 1

    readme_txt_bytes = readme_txt_path.read_bytes()
    readme_txt_sha256 = hashlib.sha256(readme_txt_bytes).hexdigest()

    prov_bytes = prov_path.read_bytes()
    prov_sha256 = hashlib.sha256(prov_bytes).hexdigest()
    try:
        prov_data = json.loads(prov_bytes.decode("utf-8"))
    except Exception as err:
        sys.stderr.write(f"Error: failed to parse download-provenance.json: {err}\n")
        return 1
    if not isinstance(prov_data, dict):
        sys.stderr.write("Error: download-provenance.json must be a JSON object\n")
        return 1

    mirror_revision = extract_mirror_revision(prov_data)

    # 5. Verify archive SHA-256 hashes against provenance
    source_hash_evidence: Dict[str, Any] = {
        "pinned-README.md": {
            "path": str(readme_md_path.resolve()),
            "sha256": readme_md_sha256,
            "declared_license": "CC BY 4.0",
        },
        "pinned-README.roboflow.txt": {
            "path": str(readme_txt_path.resolve()),
            "sha256": readme_txt_sha256,
        },
        "download-provenance.json": {
            "path": str(prov_path.resolve()),
            "sha256": prov_sha256,
            "mirror_revision": mirror_revision,
        },
    }

    archive_handles: Dict[str, Tuple[ZipFile, Dict[str, ZipInfo]]] = {}
    for archive_name in REQUIRED_ARCHIVES:
        archive_path = source_root / archive_name
        expected_sha = extract_archive_sha256_from_provenance(prov_data, archive_name)
        if expected_sha is None:
            sys.stderr.write(f"Error: missing expected SHA-256 in provenance for archive: {archive_name}\n")
            return 1

        actual_sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
        if actual_sha.lower() != expected_sha.lower():
            sys.stderr.write(
                f"Error: SHA-256 hash mismatch for {archive_name}: expected {expected_sha}, got {actual_sha}\n"
            )
            return 1

        source_hash_evidence[archive_name] = {
            "path": str(archive_path.resolve()),
            "sha256": actual_sha,
            "provenance_sha256": expected_sha,
            "verified": True,
        }

        # Validate zip structure and member safety
        try:
            zf, member_map = inspect_and_validate_archive(archive_path)
            archive_handles[archive_name] = (zf, member_map)
        except Exception as err:
            sys.stderr.write(f"Error: archive validation failed for {archive_name}: {err}\n")
            # Close any already opened zips
            for opened_zf, _ in archive_handles.values():
                opened_zf.close()
            return 1

    # 6. Load existing dataset and build fingerprint sets
    try:
        existing_file_hashes, existing_pixel_hashes, manifest_sha_before = load_existing_dataset(
            existing_manifest_path, existing_root
        )
    except Exception as err:
        sys.stderr.write(f"Error: failed to load existing dataset manifest/images: {err}\n")
        for opened_zf, _ in archive_handles.values():
            opened_zf.close()
        return 1

    # 7. Prepare temporary staging directory
    parent_dir = output_dir.parent
    tmp_dir = parent_dir / f".tmp_{output_dir.name}_{uuid.uuid4().hex}"
    tmp_images_dir = tmp_dir / "images"
    tmp_labels_dir = tmp_dir / "labels"

    try:
        tmp_images_dir.mkdir(parents=True, exist_ok=False)
        tmp_labels_dir.mkdir(parents=True, exist_ok=False)
    except Exception as err:
        sys.stderr.write(f"Error: failed to create temporary staging directory {tmp_dir}: {err}\n")
        for opened_zf, _ in archive_handles.values():
            opened_zf.close()
        return 1

    staged_file_hashes: Set[str] = set()
    staged_pixel_hashes: Set[str] = set()

    candidates: List[Dict[str, Any]] = []
    rejections: List[Dict[str, Any]] = []

    split_source_counts: Dict[str, int] = defaultdict(int)
    rejection_reasons_counter: Dict[str, int] = defaultdict(int)
    dup_counts: Dict[str, int] = defaultdict(int)

    total_hat_count = 0
    total_person_count = 0
    background_candidate_count = 0

    try:
        for split in SOURCE_SPLITS:
            archive_name = f"{split}.zip"
            zf, member_map = archive_handles[archive_name]

            # Parse COCO JSON
            try:
                coco_bytes = zf.read("_annotations.coco.json")
                coco_data = json.loads(coco_bytes.decode("utf-8"))
            except Exception as err:
                raise ValueError(f"Failed to parse '_annotations.coco.json' in {archive_name}: {err}") from err

            if not isinstance(coco_data, dict):
                raise ValueError(f"'_annotations.coco.json' in {archive_name} must be a JSON object")

            raw_categories = coco_data.get("categories")
            raw_images = coco_data.get("images")
            raw_annotations = coco_data.get("annotations")

            if not isinstance(raw_images, list) or not isinstance(raw_annotations, list):
                raise ValueError(f"COCO 'images' and 'annotations' must be lists in {archive_name}")

            # Categories schema validation (fails closed on undeclared/missing)
            cat_map = parse_and_validate_coco_categories(raw_categories, split)

            # Map image ID -> image object
            image_map: Dict[int, Dict[str, Any]] = {}
            seen_image_ids: Set[int] = set()
            for idx, img_obj in enumerate(raw_images):
                if not isinstance(img_obj, dict):
                    raise ValueError(f"Image entry at index {idx} in {archive_name} is not an object")
                img_id = img_obj.get("id")
                if isinstance(img_id, bool) or not isinstance(img_id, int) or img_id < 0:
                    raise ValueError(f"Image at index {idx} in {archive_name} has invalid id: {img_id!r}")
                if img_id in seen_image_ids:
                    raise ValueError(f"Duplicate image id {img_id} in {archive_name}")
                seen_image_ids.add(img_id)
                image_map[img_id] = img_obj

            split_source_counts[split] = len(image_map)

            # Group annotations by image_id
            annotations_by_image: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
            for ann_idx, ann in enumerate(raw_annotations):
                if not isinstance(ann, dict):
                    raise ValueError(f"Annotation at index {ann_idx} in {archive_name} is not an object")
                ann_img_id = ann.get("image_id")
                if isinstance(ann_img_id, bool) or not isinstance(ann_img_id, int):
                    raise ValueError(f"Annotation at index {ann_idx} has invalid image_id: {ann_img_id!r}")
                annotations_by_image[ann_img_id].append(ann)

            # Process candidates in stable sorted image ID order
            for img_id in sorted(image_map.keys()):
                img_obj = image_map[img_id]
                cand_id = f"roboflow_hardhats_v2_{split}_{img_id}"

                if not is_valid_record_id(cand_id):
                    rejections.append({
                        "id": cand_id,
                        "source_split": split,
                        "source_image_id": img_id,
                        "source_filename": str(img_obj.get("file_name")),
                        "reasons": ["invalid_candidate_id_format"],
                    })
                    rejection_reasons_counter["invalid_candidate_id_format"] += 1
                    continue

                raw_filename = img_obj.get("file_name")
                if not isinstance(raw_filename, str) or not raw_filename.strip():
                    rejections.append({
                        "id": cand_id,
                        "source_split": split,
                        "source_image_id": img_id,
                        "source_filename": raw_filename,
                        "reasons": ["missing_or_invalid_filename_in_coco"],
                    })
                    rejection_reasons_counter["missing_or_invalid_filename_in_coco"] += 1
                    continue

                filename = raw_filename.strip()
                coco_w = img_obj.get("width")
                coco_h = img_obj.get("height")

                if (
                    isinstance(coco_w, bool)
                    or not isinstance(coco_w, int)
                    or isinstance(coco_h, bool)
                    or not isinstance(coco_h, int)
                    or coco_w <= 0
                    or coco_h <= 0
                ):
                    rejections.append({
                        "id": cand_id,
                        "source_split": split,
                        "source_image_id": img_id,
                        "source_filename": filename,
                        "reasons": ["invalid_coco_image_dimensions"],
                    })
                    rejection_reasons_counter["invalid_coco_image_dimensions"] += 1
                    continue

                # Check image existence in zip member map
                if filename not in member_map:
                    rejections.append({
                        "id": cand_id,
                        "source_split": split,
                        "source_image_id": img_id,
                        "source_filename": filename,
                        "reasons": ["image_not_found_in_archive"],
                    })
                    rejection_reasons_counter["image_not_found_in_archive"] += 1
                    continue

                # Validate annotations associated with this image
                ann_list = annotations_by_image.get(img_id, [])
                ann_errors: List[str] = []
                mapped_boxes: List[Dict[str, Any]] = []
                img_hat_count = 0
                img_person_count = 0

                for ann in ann_list:
                    cat_id = ann.get("category_id")
                    if cat_id not in cat_map:
                        ann_errors.append(f"undeclared_annotation_category_{cat_id}")
                        continue

                    bbox = ann.get("bbox")
                    bbox_ok, bbox_err, norm_coords = validate_and_convert_bbox(bbox, coco_w, coco_h)
                    if not bbox_ok:
                        ann_errors.append(f"bad_annotation_{bbox_err}")
                        continue

                    assert norm_coords is not None
                    cls_id, cls_name = cat_map[cat_id]
                    mapped_boxes.append({
                        "class_id": cls_id,
                        "name": cls_name,
                        "bbox": list(norm_coords),
                    })
                    if cls_id == 0:
                        img_hat_count += 1
                    else:
                        img_person_count += 1

                # If ANY associated annotation is bad, reject entire image
                if ann_errors:
                    rejections.append({
                        "id": cand_id,
                        "source_split": split,
                        "source_image_id": img_id,
                        "source_filename": filename,
                        "reasons": ann_errors,
                    })
                    for r in ann_errors:
                        rejection_reasons_counter[r] += 1
                    continue

                # Validate image bytes with Pillow
                try:
                    img_bytes = zf.read(filename)
                except Exception as err:
                    rejections.append({
                        "id": cand_id,
                        "source_split": split,
                        "source_image_id": img_id,
                        "source_filename": filename,
                        "reasons": [f"archive_read_error_{err}"],
                    })
                    rejection_reasons_counter["archive_read_error"] += 1
                    continue

                try:
                    f_sha, p_sha, pil_w, pil_h = compute_hashes(img_bytes)
                except Exception as err:
                    rejections.append({
                        "id": cand_id,
                        "source_split": split,
                        "source_image_id": img_id,
                        "source_filename": filename,
                        "reasons": [f"image_decode_failed_{err}"],
                    })
                    rejection_reasons_counter["image_decode_failed"] += 1
                    continue

                if pil_w != coco_w or pil_h != coco_h:
                    rejections.append({
                        "id": cand_id,
                        "source_split": split,
                        "source_image_id": img_id,
                        "source_filename": filename,
                        "reasons": [f"dimension_mismatch_coco_{coco_w}x{coco_h}_vs_pillow_{pil_w}x{pil_h}"],
                    })
                    rejection_reasons_counter["dimension_mismatch_coco_vs_pillow"] += 1
                    continue

                # Deduplication checks against existing and staged candidates
                dup_flags: List[Tuple[bool, str]] = [
                    (f_sha in existing_file_hashes, "duplicate_file_sha256_existing"),
                    (p_sha in existing_pixel_hashes, "duplicate_pixel_sha256_existing"),
                    (f_sha in staged_file_hashes, "duplicate_file_sha256_candidate"),
                    (p_sha in staged_pixel_hashes, "duplicate_pixel_sha256_candidate"),
                ]
                dup_reasons = [code for cond, code in dup_flags if cond]

                if dup_reasons:
                    for r in dup_reasons:
                        dup_counts[r] += 1
                        rejection_reasons_counter[r] += 1
                    rejections.append({
                        "id": cand_id,
                        "source_split": split,
                        "source_image_id": img_id,
                        "source_filename": filename,
                        "reasons": dup_reasons,
                    })
                    continue

                # Empty labels: allowed as background candidate with explicit warning
                warnings: List[str] = []
                is_background = False
                if len(mapped_boxes) == 0:
                    warnings.append("empty_label_background_candidate_not_validated_negative")
                    is_background = True
                    background_candidate_count += 1

                # Staging candidate
                staged_file_hashes.add(f_sha)
                staged_pixel_hashes.add(p_sha)

                # Write YOLO format label
                label_lines = [
                    f"{b['class_id']} {b['bbox'][0]:.6f} {b['bbox'][1]:.6f} {b['bbox'][2]:.6f} {b['bbox'][3]:.6f}\n"
                    for b in mapped_boxes
                ]
                label_text = "".join(label_lines)
                label_sha256 = hashlib.sha256(label_text.encode("utf-8")).hexdigest()

                ext = Path(filename).suffix.lower() or ".jpg"
                staged_img_filename = f"{cand_id}{ext}"
                staged_lbl_filename = f"{cand_id}.txt"

                (tmp_images_dir / staged_img_filename).write_bytes(img_bytes)
                # Hash and persist identical LF bytes on Windows as well as Unix.
                (tmp_labels_dir / staged_lbl_filename).write_bytes(label_text.encode("utf-8"))

                final_img_path = (output_dir / "images" / staged_img_filename).resolve()
                final_lbl_path = (output_dir / "labels" / staged_lbl_filename).resolve()

                source_group = f"roboflow_hardhats_v2_{split}_{Path(filename).stem}"

                candidate_rec: Dict[str, Any] = {
                    "id": cand_id,
                    "source_split": split,
                    "project_split": None,
                    "source_image_id": img_id,
                    "source_filename": filename,
                    "source_group": source_group,
                    "source_group_asserts_scene_independence": False,
                    "image": str(final_img_path),
                    "image_path": str(final_img_path),
                    "label": str(final_lbl_path),
                    "label_path": str(final_lbl_path),
                    "file_sha256": f_sha,
                    "pixel_sha256": p_sha,
                    "label_sha256": label_sha256,
                    "width": pil_w,
                    "height": pil_h,
                    "class_counts": {"0": img_hat_count, "1": img_person_count},
                    "hat_count": img_hat_count,
                    "person_count": img_person_count,
                    "box_count": len(mapped_boxes),
                    "mapped_boxes": mapped_boxes,
                    "license": "CC BY 4.0",
                    "license_evidence": {
                        "path": str(readme_md_path.resolve()),
                        "sha256": readme_md_sha256,
                    },
                    "mirror_revision": mirror_revision,
                    "source_url": ROBOFLOW_SOURCE_PAGE,
                    "source_page": ROBOFLOW_SOURCE_PAGE,
                    "mirror_page": HF_MIRROR_PAGE,
                    "status": "NOT_READY_FOR_TRAINING",
                    "accepted": False,
                    "imported": False,
                    "pending_visual_review": True,
                    "annotation_review_status": "PENDING",
                    "semantic_review_status": "PENDING",
                    "scene_review_status": "PENDING",
                    "gates": {
                        "visual_review": "pending",
                        "semantic_review": "pending",
                        "scene_review": "pending",
                        "near_duplicate": "pending",
                    },
                    "is_background": is_background,
                    "warnings": warnings,
                }
                candidates.append(candidate_rec)
                total_hat_count += img_hat_count
                total_person_count += img_person_count

    except Exception as err:
        sys.stderr.write(f"Error during candidate processing: {err}\n")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        for opened_zf, _ in archive_handles.values():
            opened_zf.close()
        return 1
    finally:
        for opened_zf, _ in archive_handles.values():
            try:
                opened_zf.close()
            except Exception:
                pass

    # 8. Verify frozen manifest was untouched during run
    manifest_bytes_after = existing_manifest_path.read_bytes()
    manifest_sha_after = hashlib.sha256(manifest_bytes_after).hexdigest()
    if manifest_sha_before != manifest_sha_after:
        sys.stderr.write("Fatal error: frozen manifest modified during processing (invariant violation)\n")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return 1

    # 9. Build summary object
    per_split_summary = {}
    for s in SOURCE_SPLITS:
        s_cands = [c for c in candidates if c["source_split"] == s]
        s_rejs = [r for r in rejections if r.get("source_split") == s]
        per_split_summary[s] = {
            "source_images": split_source_counts[s],
            "staged_candidates": len(s_cands),
            "rejected_records": len(s_rejs),
            "hat_count": sum(c["hat_count"] for c in s_cands),
            "person_count": sum(c["person_count"] for c in s_cands),
        }

    summary: Dict[str, Any] = {
        "status": "NOT_READY_FOR_TRAINING",
        "accepted": False,
        "imported": False,
        "project_split": None,
        "splits_assigned": False,
        "dataset_name": "COCO Roboflow Hard Hats v2 (mirror)",
        "source_page": ROBOFLOW_SOURCE_PAGE,
        "mirror_page": HF_MIRROR_PAGE,
        "mirror_revision": mirror_revision,
        "counts": {
            "total_source_images": sum(split_source_counts.values()),
            "staged_candidates": len(candidates),
            "rejected_images": len(rejections),
            "background_candidates": background_candidate_count,
        },
        "duplicate_counts": {
            "file_sha256_existing": dup_counts["duplicate_file_sha256_existing"],
            "pixel_sha256_existing": dup_counts["duplicate_pixel_sha256_existing"],
            "file_sha256_candidate": dup_counts["duplicate_file_sha256_candidate"],
            "pixel_sha256_candidate": dup_counts["duplicate_pixel_sha256_candidate"],
        },
        "rejection_reasons": dict(sorted(rejection_reasons_counter.items())),
        "per_source_split_counts": per_split_summary,
        "class_counts": {
            "hat": total_hat_count,
            "person": total_person_count,
            "total_boxes": total_hat_count + total_person_count,
        },
        "source_hash_evidence": source_hash_evidence,
        "frozen_manifest_hash": {
            "path": str(existing_manifest_path.resolve()),
            "sha256_before": manifest_sha_before,
            "sha256_after": manifest_sha_after,
            "verified_unchanged": manifest_sha_before == manifest_sha_after,
        },
        "review_status": {
            "visual_review": "PENDING",
            "semantic_review": "PENDING",
            "scene_review": "PENDING",
            "annotation_review": "PENDING",
        },
        "limitations_and_caveats": [
            "NOT_READY_FOR_TRAINING: intake tool stages candidates for review only; never automatically merges or trains.",
            "accepted=false, imported=false, project_split=null: no splits assigned, existing dataset untouched.",
            "Scene independence NOT asserted: source_group is derived from split and filename, does not prove independent physical scenes.",
            "Semantic validity NOT certified: source annotations (hardhat, no-hardhat) are pending human visual confirmation.",
            "Empty labels are staged as background candidates with warning, NOT certified hard negatives.",
        ],
    }

    # 10. Write deterministic output JSON artifacts
    try:
        (tmp_dir / "candidates.json").write_text(
            json.dumps(candidates, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (tmp_dir / "rejections.json").write_text(
            json.dumps(rejections, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (tmp_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except Exception as err:
        sys.stderr.write(f"Error writing artifact JSONs: {err}\n")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return 1

    # 11. Atomic rename from staging to final output directory
    try:
        os.replace(str(tmp_dir), str(output_dir))
    except Exception as err:
        sys.stderr.write(f"Error atomically finalizing output directory: {err}\n")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return 1

    return 0


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    code = run_intake(
        source_root=args.source_root,
        existing_manifest_path=args.existing_manifest,
        existing_root=args.existing_root,
        output_dir=args.output,
    )
    sys.exit(code)


if __name__ == "__main__":
    main()

