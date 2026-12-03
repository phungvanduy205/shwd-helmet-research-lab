#!/usr/bin/env python3
"""review_scene_neighbors.py - Conservative scene neighbour contact card generator.

Audits candidate records against a frozen dataset manifest and supplementary catalogs
by computing Hamming distances between stored 63-bit DCT pHash values (normal & horizontal mirror).
Generates contact cards (4 columns) comparing each selected candidate with its nearest
frozen and supplementary neighbours to support visual scene independence review.

This tool NEVER accepts, rejects, or assigns project splits to candidates.
All candidates remain strictly SCENE_REVIEW_PENDING with accepted: 0 and splits_assigned: 0.
Stored-hash similarity is retrieval only, NEVER proof of scene independence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image, ImageDraw, ImageFont, ImageOps

SAFE_ID_REGEX = re.compile(r"^[A-Za-z0-9_\-]+$")
WINDOWS_RESERVED_NAMES = frozenset({
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
})

IMAGE_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_safe_id(cid: Any) -> bool:
    """Validate safe ASCII identifier with Windows device and traversal protections."""
    if not isinstance(cid, str):
        return False
    if not cid or len(cid) > 128:
        return False
    if not SAFE_ID_REGEX.match(cid):
        return False
    base = cid.split(".")[0].lower()
    if base in WINDOWS_RESERVED_NAMES:
        return False
    if ".." in cid or "/" in cid or "\\" in cid:
        return False
    return True


def sha256_file(path: Path) -> str:
    """Calculate SHA-256 checksum of a file in 64KB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def to_int_hash(val: Any) -> int:
    """Convert int, hex string, or decimal string to integer hash representation."""
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    if isinstance(val, str):
        v = val.strip()
        if v.startswith(("0x", "0X")):
            return int(v, 16)
        try:
            return int(v, 10)
        except ValueError:
            return int(v, 16)
    raise ValueError(f"Invalid integer hash value: {val!r}")


def min_phash_distance(p1: int, p1_m: int, p2: int, p2_m: int) -> int:
    """Compute the minimum Hamming distance across normal and mirror pHash combinations."""
    return min(
        (p1 ^ p2).bit_count(),
        (p1_m ^ p2).bit_count(),
        (p1 ^ p2_m).bit_count(),
        (p1_m ^ p2_m).bit_count(),
    )


def resolve_candidate_image_path(rec: Dict[str, Any], parent_dir: Path) -> Path:
    """Resolve image path from candidate dictionary against parent directory fail-closed."""
    raw_img = (
        rec.get("resolved_image_path")
        or rec.get("image_path")
        or rec.get("image")
        or rec.get("source_image")
        or rec.get("file_path")
    )
    if not raw_img or not isinstance(raw_img, str) or not raw_img.strip():
        cid = rec.get("id", "UNKNOWN")
        raise ValueError(
            f"Record '{cid}' missing image path "
            f"(checked resolved_image_path, image_path, image, source_image, file_path)"
        )

    img_p = Path(raw_img.strip())
    if not img_p.is_absolute():
        img_p = (parent_dir / img_p).resolve()
    else:
        img_p = img_p.resolve()

    return img_p


def verify_image_file_sha256(image_path: Path, expected_sha: str, item_id: str) -> None:
    """Verify that an image file exists, is not a symlink, and matches its recorded SHA-256."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found for item '{item_id}': {image_path}")
    if image_path.is_symlink():
        raise ValueError(f"Image file must not be a symlink (fail-closed): {image_path}")
    actual_sha = sha256_file(image_path)
    if actual_sha.lower() != expected_sha.lower():
        raise ValueError(
            f"Image SHA-256 mismatch for item '{item_id}': "
            f"recorded={expected_sha.lower()}, actual={actual_sha.lower()} ({image_path})"
        )


def load_queue(queue_path: Path) -> Dict[str, Dict[str, Any]]:
    """Load and validate review queue JSON array fail-closed."""
    if not queue_path.is_file():
        raise FileNotFoundError(f"Queue file not found: {queue_path}")
    if queue_path.is_symlink():
        raise ValueError(f"Queue file must not be a symlink: {queue_path}")

    try:
        raw_queue = json.loads(queue_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse queue JSON from {queue_path}: {exc}") from exc

    if not isinstance(raw_queue, list):
        raise ValueError(f"Queue must be a JSON array, got {type(raw_queue).__name__}")
    if len(raw_queue) == 0:
        raise ValueError(f"Queue file is empty: {queue_path}")

    queue_by_id: Dict[str, Dict[str, Any]] = {}
    seen_ids: Set[str] = set()

    for idx, item in enumerate(raw_queue):
        if not isinstance(item, dict):
            raise ValueError(f"Queue item {idx} is not a dictionary: {item!r}")

        cid = item.get("id")
        if not is_safe_id(cid):
            raise ValueError(f"Queue item {idx} has invalid or unsafe candidate ID: {cid!r}")
        if cid in seen_ids:
            raise ValueError(f"Duplicate candidate ID in queue: {cid}")
        seen_ids.add(cid)

        sha = item.get("file_sha256") or item.get("sha256")
        if not sha or not isinstance(sha, str) or not sha.strip():
            raise ValueError(f"Queue item '{cid}' missing file_sha256")

        if "phash" not in item or "phash_mirror" not in item or item["phash"] is None or item["phash_mirror"] is None:
            raise ValueError(f"Queue item '{cid}' missing phash or phash_mirror")

        phash = to_int_hash(item["phash"])
        phash_m = to_int_hash(item["phash_mirror"])
        img_p = resolve_candidate_image_path(item, queue_path.parent)

        queue_by_id[cid] = {
            "id": cid,
            "file_sha256": sha.strip().lower(),
            "phash": phash,
            "phash_mirror": phash_m,
            "image_path": img_p,
            "raw_record": item,
        }

    return queue_by_id


def load_selected(selected_path: Path, queue_records: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Load selected candidates JSON array and bind each candidate strictly to the queue."""
    if not selected_path.is_file():
        raise FileNotFoundError(f"Selected candidates file not found: {selected_path}")
    if selected_path.is_symlink():
        raise ValueError(f"Selected candidates file must not be a symlink: {selected_path}")

    try:
        raw_selected = json.loads(selected_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse selected JSON from {selected_path}: {exc}") from exc

    if not isinstance(raw_selected, list):
        raise ValueError(f"Selected candidates must be a JSON array, got {type(raw_selected).__name__}")
    if len(raw_selected) == 0:
        raise ValueError(f"Selected candidates file is empty: {selected_path}")

    selected_list: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()

    for idx, item in enumerate(raw_selected):
        if not isinstance(item, dict):
            raise ValueError(f"Selected item {idx} is not a dictionary: {item!r}")

        cid = item.get("id")
        if not is_safe_id(cid):
            raise ValueError(f"Selected item {idx} has invalid or unsafe candidate ID: {cid!r}")
        if cid in seen_ids:
            raise ValueError(f"Duplicate candidate ID in selected file: {cid}")
        seen_ids.add(cid)

        if cid not in queue_records:
            raise ValueError(f"Selected candidate ID '{cid}' not found in candidate queue")

        q_item = queue_records[cid]

        sel_sha = item.get("file_sha256")
        if not sel_sha or not isinstance(sel_sha, str) or not sel_sha.strip():
            raise ValueError(f"Selected item '{cid}' missing file_sha256")

        if sel_sha.strip().lower() != q_item["file_sha256"]:
            raise ValueError(
                f"Selected record '{cid}' SHA-256 mismatch with queue: "
                f"selected={sel_sha.strip().lower()}, queue={q_item['file_sha256']}"
            )

        selected_entry = dict(item)
        selected_entry.update({
            "id": cid,
            "file_sha256": q_item["file_sha256"],
            "phash": q_item["phash"],
            "phash_mirror": q_item["phash_mirror"],
            "image_path": q_item["image_path"],
        })
        selected_list.append(selected_entry)

    return selected_list


def load_frozen_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
    """Load frozen dataset manifest JSON array fail-closed."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frozen manifest file not found: {manifest_path}")
    if manifest_path.is_symlink():
        raise ValueError(f"Frozen manifest must not be a symlink: {manifest_path}")

    try:
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse frozen manifest JSON from {manifest_path}: {exc}") from exc

    if not isinstance(raw_manifest, list):
        raise ValueError(f"Frozen manifest must be a JSON array, got {type(raw_manifest).__name__}")
    if len(raw_manifest) == 0:
        raise ValueError(f"Frozen manifest is empty: {manifest_path}")

    manifest_records: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()

    for idx, item in enumerate(raw_manifest):
        if not isinstance(item, dict):
            raise ValueError(f"Frozen manifest item {idx} is not a dictionary: {item!r}")

        cid = item.get("id")
        if not is_safe_id(cid):
            raise ValueError(f"Frozen manifest item {idx} has invalid or unsafe ID: {cid!r}")
        if cid in seen_ids:
            raise ValueError(f"Duplicate candidate ID in frozen manifest: {cid}")
        seen_ids.add(cid)

        sha = item.get("sha256") or item.get("file_sha256")
        if not sha or not isinstance(sha, str) or not sha.strip():
            raise ValueError(f"Frozen manifest item '{cid}' missing sha256")

        if "phash" not in item or "phash_mirror" not in item or item["phash"] is None or item["phash_mirror"] is None:
            raise ValueError(f"Frozen manifest item '{cid}' missing phash or phash_mirror")

        phash = to_int_hash(item["phash"])
        phash_m = to_int_hash(item["phash_mirror"])
        split = item.get("split")
        img_p = resolve_candidate_image_path(item, manifest_path.parent)

        manifest_records.append({
            "id": cid,
            "sha256": sha.strip().lower(),
            "phash": phash,
            "phash_mirror": phash_m,
            "split": str(split) if split is not None else None,
            "image_path": img_p,
        })

    return manifest_records


def load_catalogs(catalog_paths: List[Path]) -> List[Dict[str, Any]]:
    """Load supplementary candidate catalog JSON arrays fail-closed."""
    if not catalog_paths:
        raise ValueError("At least one --catalog argument is required")

    all_catalog_records: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()

    for cat_path in catalog_paths:
        cat_p = cat_path.resolve()
        if not cat_p.is_file():
            raise FileNotFoundError(f"Catalog file not found: {cat_p}")
        if cat_p.is_symlink():
            raise ValueError(f"Catalog file must not be a symlink: {cat_p}")

        try:
            raw_catalog = json.loads(cat_p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Failed to parse catalog JSON from {cat_p}: {exc}") from exc

        if not isinstance(raw_catalog, list):
            raise ValueError(f"Catalog {cat_p.name} must be a JSON array, got {type(raw_catalog).__name__}")

        for idx, item in enumerate(raw_catalog):
            if not isinstance(item, dict):
                raise ValueError(f"Catalog {cat_p.name} item {idx} is not a dictionary: {item!r}")

            cid = item.get("id")
            if not is_safe_id(cid):
                raise ValueError(f"Catalog {cat_p.name} item {idx} has invalid or unsafe ID: {cid!r}")
            if cid in seen_ids:
                raise ValueError(f"Duplicate candidate ID across supplementary catalogs: '{cid}'")
            seen_ids.add(cid)

            sha = item.get("file_sha256") or item.get("sha256")
            if not sha or not isinstance(sha, str) or not sha.strip():
                raise ValueError(f"Catalog {cat_p.name} item '{cid}' missing file_sha256")

            if "phash" not in item or "phash_mirror" not in item or item["phash"] is None or item["phash_mirror"] is None:
                raise ValueError(
                    f"Catalog '{cat_p.name}' record '{cid}' lacks pHash/phash_mirror; "
                    f"use catalogs with precomputed hashes (e.g. combined-v2 queue.json and held.json)"
                )

            phash = to_int_hash(item["phash"])
            phash_m = to_int_hash(item["phash_mirror"])
            img_p = resolve_candidate_image_path(item, cat_p.parent)

            all_catalog_records.append({
                "id": cid,
                "sha256": sha.strip().lower(),
                "phash": phash,
                "phash_mirror": phash_m,
                "image_path": img_p,
                "source_catalog": cat_p.name,
            })

    return all_catalog_records


def compute_target_neighbors(
    target: Dict[str, Any],
    frozen_candidates: List[Dict[str, Any]],
    supplementary_candidates: List[Dict[str, Any]],
    top_k: int,
) -> Dict[str, Any]:
    """Compute top K frozen and top K supplementary neighbours from stored pHash values.

    Excludes the target itself and exact same image SHA from supplementary neighbour ranking,
    surfacing exact matches in a separate exact_matches list.
    """
    target_id = target["id"]
    target_sha = target["file_sha256"]
    target_p = target["phash"]
    target_pm = target["phash_mirror"]

    exact_matches: List[Dict[str, Any]] = []
    frozen_ranked: List[Dict[str, Any]] = []
    supp_ranked: List[Dict[str, Any]] = []

    # 1. Compare against frozen manifest
    for fc in frozen_candidates:
        fc_id = fc["id"]
        fc_sha = fc["sha256"]
        if fc_sha == target_sha:
            exact_matches.append({
                "id": fc_id,
                "pool": "frozen",
                "split": fc.get("split"),
                "distance": 0,
                "image_path": str(fc["image_path"]),
                "sha256": fc_sha,
            })
        else:
            d = min_phash_distance(target_p, target_pm, fc["phash"], fc["phash_mirror"])
            frozen_ranked.append({
                "id": fc_id,
                "pool": "frozen",
                "split": fc.get("split"),
                "distance": d,
                "image_path": str(fc["image_path"]),
                "sha256": fc_sha,
            })

    # 2. Compare against supplementary candidates
    for sc in supplementary_candidates:
        sc_id = sc["id"]
        sc_sha = sc["sha256"]
        if sc_id == target_id:
            if sc_sha != target_sha:
                raise ValueError(f"Supplementary target '{target_id}' has conflicting SHA-256")
            # Exclude the target itself from ranking
            continue
        elif sc_sha == target_sha:
            # Exclude exact same image SHA from supplementary neighbour results,
            # but surface in exact_matches list
            exact_matches.append({
                "id": sc_id,
                "pool": "supplementary",
                "split": None,
                "distance": 0,
                "image_path": str(sc["image_path"]),
                "sha256": sc_sha,
            })
        else:
            d = min_phash_distance(target_p, target_pm, sc["phash"], sc["phash_mirror"])
            supp_ranked.append({
                "id": sc_id,
                "pool": "supplementary",
                "split": None,
                "distance": d,
                "image_path": str(sc["image_path"]),
                "sha256": sc_sha,
            })

    # Sort deterministically by Hamming distance ascending, then candidate id ascending
    frozen_ranked.sort(key=lambda x: (x["distance"], x["id"]))
    supp_ranked.sort(key=lambda x: (x["distance"], x["id"]))
    exact_matches.sort(key=lambda x: (x["pool"], x["distance"], x["id"]))

    top_frozen = frozen_ranked[:top_k]
    top_supp = supp_ranked[:top_k]

    return {
        "exact_matches": exact_matches,
        "frozen_neighbors": top_frozen,
        "supplementary_neighbors": top_supp,
    }


def render_contact_card(
    target: Dict[str, Any],
    exact_matches: List[Dict[str, Any]],
    frozen_neighbors: List[Dict[str, Any]],
    supplementary_neighbors: List[Dict[str, Any]],
    top_k: int,
    card_output_path: Path,
) -> None:
    """Render 4-column contact card JPEG with target + neighbours titled 'VISUAL REVIEW REQUIRED'."""
    cell_w, cell_h = 360, 320
    cols = 4
    header_h = 80

    # Build sequence of cards to display in 4-column grid
    items_to_render: List[Dict[str, Any]] = []

    # Item 1: Target candidate
    items_to_render.append({
        "id": target["id"],
        "role_badge": "[TARGET CANDIDATE]",
        "pool": "target",
        "split": None,
        "distance": 0,
        "image_path": Path(target["image_path"]),
        "sha256": target["file_sha256"],
        "banner_color": (160, 120, 20),
        "border_color": (255, 215, 0),
    })

    # Item 2..: Exact matches (if any)
    for idx, em in enumerate(exact_matches, 1):
        items_to_render.append({
            "id": em["id"],
            "role_badge": f"[EXACT SHA MATCH #{idx}]",
            "pool": em["pool"],
            "split": em.get("split"),
            "distance": 0,
            "image_path": Path(em["image_path"]),
            "sha256": em["sha256"],
            "banner_color": (160, 30, 30),
            "border_color": (255, 60, 60),
        })

    # Item 3..: Frozen neighbours
    for idx, fn in enumerate(frozen_neighbors, 1):
        items_to_render.append({
            "id": fn["id"],
            "role_badge": f"[FROZEN #{idx} - dist: {fn['distance']}]",
            "pool": "frozen",
            "split": fn.get("split"),
            "distance": fn["distance"],
            "image_path": Path(fn["image_path"]),
            "sha256": fn["sha256"],
            "banner_color": (25, 75, 150),
            "border_color": (60, 150, 255),
        })

    # Item 4..: Supplementary neighbours
    for idx, sn in enumerate(supplementary_neighbors, 1):
        items_to_render.append({
            "id": sn["id"],
            "role_badge": f"[SUPPLEMENTARY #{idx} - dist: {sn['distance']}]",
            "pool": "supplementary",
            "split": None,
            "distance": sn["distance"],
            "image_path": Path(sn["image_path"]),
            "sha256": sn["sha256"],
            "banner_color": (30, 110, 50),
            "border_color": (70, 210, 90),
        })

    total_cells = len(items_to_render)
    rows = (total_cells + cols - 1) // cols
    total_slots = rows * cols

    sheet_w = cols * cell_w
    sheet_h = header_h + rows * cell_h

    sheet_img = Image.new("RGB", (sheet_w, sheet_h), color=(14, 14, 18))
    draw_sheet = ImageDraw.Draw(sheet_img)

    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    # Card Top Header
    title_text = f"VISUAL REVIEW REQUIRED -- TARGET CANDIDATE: {target['id']}"
    draw_sheet.text((20, 12), title_text, fill=(255, 255, 255), font=font)

    status_line = (
        "STATUS: SCENE_REVIEW_PENDING | accepted: 0 | splits_assigned: 0 | "
        "Stored pHash similarity is retrieval only, NEVER proof of scene independence."
    )
    draw_sheet.text((20, 32), status_line, fill=(240, 200, 80), font=font)

    counts_line = (
        f"Top-K: {top_k} | Top Frozen Neighbours: {len(frozen_neighbors)} | "
        f"Top Supplementary Neighbours: {len(supplementary_neighbors)} | "
        f"Exact Matches: {len(exact_matches)}"
    )
    draw_sheet.text((20, 52), counts_line, fill=(180, 220, 200), font=font)

    # Header horizontal divider
    draw_sheet.line([(0, header_h - 1), (sheet_w, header_h - 1)], fill=(50, 50, 65), width=2)

    # Render each cell
    for slot_idx in range(total_slots):
        r = slot_idx // cols
        c = slot_idx % cols
        cx = c * cell_w
        cy = header_h + r * cell_h

        if slot_idx < total_cells:
            item = items_to_render[slot_idx]
            cell_img = Image.new("RGB", (cell_w, cell_h), color=(18, 18, 22))
            draw_cell = ImageDraw.Draw(cell_img)

            # Role banner at top of cell: height 24
            banner_bg = item["banner_color"]
            draw_cell.rectangle([0, 0, cell_w - 1, 23], fill=banner_bg)
            draw_cell.text((8, 6), item["role_badge"], fill=(255, 255, 255), font=font)

            # Thumbnail area: width 352, height 212 (margin 4)
            thumb_max_w, thumb_max_h = 352, 212
            thumb_box_y = 26

            img_p = item["image_path"]
            try:
                with Image.open(img_p) as src_im:
                    src_im = ImageOps.exif_transpose(src_im)
                    rgb_im = src_im.convert("RGB")
                    im_w, im_h = rgb_im.size
                    scale = min(thumb_max_w / im_w, thumb_max_h / im_h)
                    new_w = max(1, int(round(im_w * scale)))
                    new_h = max(1, int(round(im_h * scale)))
                    resized = rgb_im.resize((new_w, new_h), Image.Resampling.BILINEAR)

                    off_x = (cell_w - new_w) // 2
                    off_y = thumb_box_y + (thumb_max_h - new_h) // 2
                    cell_img.paste(resized, (off_x, off_y))

                    # Border around thumbnail
                    draw_cell.rectangle(
                        [off_x - 1, off_y - 1, off_x + new_w, off_y + new_h],
                        outline=item["border_color"],
                        width=2,
                    )
            except Exception as exc:
                raise ValueError(f"Cannot render verified image '{item['id']}': {exc}") from exc

            # Info bar area at bottom of cell: height 78
            info_y = 242
            draw_cell.rectangle([0, info_y, cell_w - 1, cell_h - 1], fill=(26, 26, 32))
            draw_cell.line([(0, info_y), (cell_w - 1, info_y)], fill=(50, 50, 60), width=1)

            cid_disp = item["id"]
            if len(cid_disp) > 38:
                cid_disp = cid_disp[:35] + "..."

            split_disp = item["split"] if item["split"] is not None else "null"
            dist_disp = str(item["distance"]) if item["pool"] != "target" else "0 (target)"

            draw_cell.text((8, info_y + 4), f"ID: {cid_disp}", fill=(240, 240, 240), font=font)
            draw_cell.text(
                (8, info_y + 20),
                f"Pool: {item['pool']} | Split: {split_disp}",
                fill=(180, 220, 240),
                font=font,
            )
            draw_cell.text(
                (8, info_y + 36),
                f"Hamming distance: {dist_disp}",
                fill=(240, 220, 100),
                font=font,
            )
            sha_disp = item["sha256"][:18] + "..." if len(item["sha256"]) > 18 else item["sha256"]
            draw_cell.text((8, info_y + 52), f"SHA: {sha_disp}", fill=(160, 160, 170), font=font)

            sheet_img.paste(cell_img, (cx, cy))
        else:
            # Trailing empty cell
            empty_cell = Image.new("RGB", (cell_w, cell_h), color=(12, 12, 16))
            draw_empty = ImageDraw.Draw(empty_cell)
            draw_empty.text((cell_w // 2 - 25, cell_h // 2 - 5), "[EMPTY]", fill=(60, 60, 70), font=font)
            sheet_img.paste(empty_cell, (cx, cy))

        # Cell border
        draw_sheet.rectangle([cx, cy, cx + cell_w - 1, cy + cell_h - 1], outline=(40, 40, 50), width=1)

    sheet_img.save(card_output_path, "JPEG", quality=90)


def run_review_scene_neighbors(
    queue_path: Path,
    selected_path: Path,
    existing_manifest_path: Path,
    catalog_paths: List[Path],
    output_path: Path,
    top_k: int = 6,
) -> Dict[str, Any]:
    """Execute conservative scene neighbour visual comparison cards and json summary."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 12:
        raise ValueError("top_k must be an integer between 1 and 12")
    final_output = output_path.resolve()
    if final_output.exists():
        raise FileExistsError(f"Output path already exists (refusing overwrite): {final_output}")

    # Ensure parent output directory exists
    final_output.parent.mkdir(parents=True, exist_ok=True)

    # Tool-owned safe staging directory using tempfile in the target parent directory
    staging_path = Path(tempfile.mkdtemp(prefix=f"{final_output.name}.staging.", dir=final_output.parent))

    try:
        # Precompute input evidence hashes
        queue_sha = sha256_file(queue_path.resolve())
        selected_sha = sha256_file(selected_path.resolve())
        manifest_sha = sha256_file(existing_manifest_path.resolve())
        catalogs_evidence = [
            {
                "path": str(p.resolve()),
                "filename": p.name,
                "sha256": sha256_file(p.resolve()),
            }
            for p in catalog_paths
        ]

        # Load inputs fail-closed
        queue_records = load_queue(queue_path)
        selected_records = load_selected(selected_path, queue_records)
        manifest_records = load_frozen_manifest(existing_manifest_path)
        all_catalog_records = load_catalogs(catalog_paths)

        targets_results: List[Dict[str, Any]] = []

        for target in selected_records:
            target_id = target["id"]

            # Compute neighbours
            neigh_result = compute_target_neighbors(
                target=target,
                frozen_candidates=manifest_records,
                supplementary_candidates=all_catalog_records,
                top_k=top_k,
            )

            exact_matches = neigh_result["exact_matches"]
            top_frozen = neigh_result["frozen_neighbors"]
            top_supp = neigh_result["supplementary_neighbors"]

            # Verify actual image SHA on disk before displaying target or any returned neighbour
            verify_image_file_sha256(Path(target["image_path"]), target["file_sha256"], target_id)
            for item in exact_matches:
                verify_image_file_sha256(Path(item["image_path"]), item["sha256"], item["id"])
            for item in top_frozen:
                verify_image_file_sha256(Path(item["image_path"]), item["sha256"], item["id"])
            for item in top_supp:
                verify_image_file_sha256(Path(item["image_path"]), item["sha256"], item["id"])

            # Render 4-column contact card JPEG
            card_filename = f"{target_id}.jpg"
            card_output_path = staging_path / card_filename
            render_contact_card(
                target=target,
                exact_matches=exact_matches,
                frozen_neighbors=top_frozen,
                supplementary_neighbors=top_supp,
                top_k=top_k,
                card_output_path=card_output_path,
            )

            targets_results.append({
                "id": target_id,
                "file_sha256": target["file_sha256"],
                "image_path": str(target["image_path"]),
                "contact_card": card_filename,
                "exact_matches": exact_matches,
                "frozen_neighbors": top_frozen,
                "supplementary_neighbors": top_supp,
            })

        caveats = [
            "status is strictly SCENE_REVIEW_PENDING: no candidates accepted into training or validation splits.",
            "accepted: 0, splits_assigned: 0 across all evaluated candidates.",
            "Stored-hash similarity is only retrieval, never proof of scene independence.",
            "Human visual scene review is strictly required before any data intake or split assignment.",
            "Existing frozen dataset and manifests remain completely unmutated and logically read-only.",
        ]

        full_output_data: Dict[str, Any] = {
            "status": "SCENE_REVIEW_PENDING",
            "accepted": 0,
            "splits_assigned": 0,
            "similarity_disclaimer": "stored-hash similarity is only retrieval, never proof of scene independence",
            "top_k": top_k,
            "evidence_hashes": {
                "queue": {
                    "path": str(queue_path.resolve()),
                    "sha256": queue_sha,
                },
                "selected": {
                    "path": str(selected_path.resolve()),
                    "sha256": selected_sha,
                },
                "existing_manifest": {
                    "path": str(existing_manifest_path.resolve()),
                    "sha256": manifest_sha,
                },
                "catalogs": catalogs_evidence,
            },
            "counts": {
                "selected_targets": len(selected_records),
                "frozen_manifest_images": len(manifest_records),
                "supplementary_catalog_images": len(all_catalog_records),
            },
            "targets": targets_results,
            "caveats": caveats,
        }

        summary_data: Dict[str, Any] = {
            "status": "SCENE_REVIEW_PENDING",
            "accepted": 0,
            "splits_assigned": 0,
            "similarity_disclaimer": "stored-hash similarity is only retrieval, never proof of scene independence",
            "top_k": top_k,
            "counts": full_output_data["counts"],
            "evidence_hashes": full_output_data["evidence_hashes"],
            "targets_summary": [
                {
                    "id": t["id"],
                    "sha256": t["file_sha256"],
                    "contact_card": t["contact_card"],
                    "exact_matches_count": len(t["exact_matches"]),
                    "frozen_neighbors_count": len(t["frozen_neighbors"]),
                    "supplementary_neighbors_count": len(t["supplementary_neighbors"]),
                    "min_frozen_distance": t["frozen_neighbors"][0]["distance"] if t["frozen_neighbors"] else None,
                    "min_supplementary_distance": t["supplementary_neighbors"][0]["distance"] if t["supplementary_neighbors"] else None,
                }
                for t in targets_results
            ],
            "caveats": caveats,
        }

        # Write output JSON files bound to evidence hashes
        json_content = json.dumps(full_output_data, indent=2, ensure_ascii=False) + "\n"
        (staging_path / "neighbours.json").write_text(json_content, encoding="utf-8")

        summary_content = json.dumps(summary_data, indent=2, ensure_ascii=False) + "\n"
        (staging_path / "summary.json").write_text(summary_content, encoding="utf-8")

        # Atomic rename staging -> final destination
        staging_path.rename(final_output)

        return summary_data
    except Exception:
        if staging_path.exists():
            shutil.rmtree(staging_path, ignore_errors=True)
        raise


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command line arguments for the scene neighbour review tool."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--queue",
        required=True,
        type=Path,
        help="Path to review queue JSON array (with id, image_path, file_sha256, phash, phash_mirror).",
    )
    parser.add_argument(
        "--selected",
        required=True,
        type=Path,
        help="Path to selected candidate records JSON array (with id, file_sha256).",
    )
    parser.add_argument(
        "--existing-manifest",
        required=True,
        type=Path,
        help="Path to frozen dataset manifest JSON array (with id, sha256, split, phash, phash_mirror, image).",
    )
    parser.add_argument(
        "--catalog",
        dest="catalogs",
        action="append",
        required=True,
        type=Path,
        help="Path to supplementary catalog JSON array (repeatable).",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output directory path (must not exist).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=6,
        help="Number of nearest neighbours to retrieve per pool (default: 6, range: 1..12).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Main CLI entrypoint."""
    args = parse_args(argv)

    if args.top_k < 1 or args.top_k > 12:
        sys.stderr.write(f"Error: --top-k must be between 1 and 12, got {args.top_k}\n")
        return 1

    try:
        summary = run_review_scene_neighbors(
            queue_path=args.queue,
            selected_path=args.selected,
            existing_manifest_path=args.existing_manifest,
            catalog_paths=args.catalogs,
            output_path=args.output,
            top_k=args.top_k,
        )
        compact_summary = {
            "status": summary["status"],
            "accepted": summary["accepted"],
            "splits_assigned": summary["splits_assigned"],
            "selected_targets": summary["counts"]["selected_targets"],
            "top_k": summary["top_k"],
            "output": str(args.output.resolve()),
        }
        print(json.dumps(compact_summary, separators=(",", ":")))
        return 0
    except Exception as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
