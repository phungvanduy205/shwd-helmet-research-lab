#!/usr/bin/env python3
"""Materialize a review-only batch from SHEL5K reflection-crop proposals.

The source queue and the imported dataset are never mutated.  Cropped images
and transformed YOLO labels are written with explicit pending-review status;
this script does not accept or append data automatically.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

try:
    from scripts.shel5k_reflection_crop import transform_head_boxes
except ModuleNotFoundError:
    from shel5k_reflection_crop import transform_head_boxes


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def compute_file_sha256(path: Path) -> str:
    """Compute sha256 hex digest of a file in chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


def _write_yolo(path: Path, boxes: list[dict[str, Any]]) -> None:
    lines = []
    for box in boxes:
        cls = int(box["class_id"])
        cx, cy, w, h = box["bbox"]
        lines.append(f"{cls} {cx:.10f} {cy:.10f} {w:.10f} {h:.10f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8", newline="")


def _render_page(items: list[tuple[Image.Image, str]], path: Path) -> None:
    thumb_w, thumb_h = 320, 240
    cols = 4
    rows = (len(items) + cols - 1) // cols
    page = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + 24)), "#202124")
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default()
    for i, (image, label) in enumerate(items):
        x = (i % cols) * thumb_w
        y = (i // cols) * (thumb_h + 24)
        preview = image.copy()
        preview.thumbnail((thumb_w - 8, thumb_h - 8))
        px = x + (thumb_w - preview.width) // 2
        py = y + (thumb_h - preview.height) // 2
        page.paste(preview, (px, py))
        draw.text((x + 4, y + thumb_h + 4), label[:42], fill="white", font=font)
    page.save(path, format="JPEG", quality=90)


def prepare_shel5k_reflection_batch(
    queue_path: Path | str,
    packet_path: Path | str,
    output_path: Path | str,
    limit: int = 640,
    exclude_paths: list[Path | str] | None = None,
    render_pages: bool = True,
) -> dict[str, Any]:
    """Materialize a review-only batch from SHEL5K reflection-crop proposals.

    Validates actual PIL dimensions, bounds proposal crops strictly inside real dimensions,
    and sets source_image and source_label directly to the cropped and transformed artifacts
    matching downstream append expectations.
    """
    queue_p = Path(queue_path)
    packet_p = Path(packet_path)
    output_p = Path(output_path)

    if limit <= 0 or limit % 20 != 0:
        raise ValueError("limit must be a positive multiple of 20")
    if output_p.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_p}")

    queue = _load(queue_p)
    if not isinstance(queue, list):
        raise ValueError("queue must be a JSON array")

    excluded: set[str] = set()
    if exclude_paths:
        for p in exclude_paths:
            payload = _load(Path(p))
            rows = payload.get("records", []) if isinstance(payload, dict) else payload
            if not isinstance(rows, list):
                raise ValueError(f"exclude file must contain a list or records list: {p}")
            for r in rows:
                if isinstance(r, dict) and isinstance(r.get("id"), str):
                    excluded.add(r["id"].removeprefix("shel5k_v4_"))

    candidates: list[tuple[dict[str, Any], dict[str, Any], int, int, list[int]]] = []
    for row in queue:
        if not isinstance(row, dict) or row.get("id") in excluded:
            continue
        source_id = row.get("id")
        if not isinstance(source_id, str):
            continue
        proposal = row.get("reflection_proposal") or {}
        if proposal.get("detected") is not True:
            continue
        if row.get("issues") or row.get("needs_near_duplicate_review") is True:
            continue
        image_path = packet_p / "images" / f"{source_id}.png"
        if not image_path.is_file():
            continue

        # Validate actual source PIL dimensions
        with Image.open(image_path) as im:
            real_w, real_h = im.size

        for dim_key in ("source_width", "source_height", "width", "height"):
            if dim_key in row:
                dim_val = row[dim_key]
                if type(dim_val) is not int or dim_val <= 0:
                    raise ValueError(
                        f"Field {dim_key!r} for {source_id} is {dim_val!r} (must be positive int)"
                    )

        source_width = row.get("source_width", row.get("width"))
        source_height = row.get("source_height", row.get("height"))
        if type(source_width) is not int or type(source_height) is not int or source_width <= 0 or source_height <= 0:
            raise ValueError(
                f"Source image dimensions invalid for {source_id}: "
                f"width={source_width!r}, height={source_height!r} (must be positive int)"
            )
        if real_w != source_width or real_h != source_height:
            raise ValueError(
                f"Source image dimensions mismatch for {source_id}: "
                f"PIL is {real_w}x{real_h}, row declared {source_width}x{source_height}"
            )

        # Validate proposal crop strictly inside real dimensions
        crop_xyxy = proposal.get("crop_xyxy")
        if not isinstance(crop_xyxy, (list, tuple)) or len(crop_xyxy) != 4:
            raise ValueError(f"Missing or invalid crop_xyxy in proposal for {source_id}")
        for c in crop_xyxy:
            if type(c) is not int:
                raise ValueError(
                    f"Crop coordinate {c!r} in proposal for {source_id} is not int (type={type(c).__name__})"
                )
        cx1, cy1, cx2, cy2 = crop_xyxy
        if not (0 <= cx1 < cx2 <= real_w and 0 <= cy1 < cy2 <= real_h):
            raise ValueError(
                f"Proposal crop {crop_xyxy} outside real dimensions ({real_w}x{real_h}) for {source_id}"
            )

        crop_w = cx2 - cx1
        crop_h = cy2 - cy1
        if crop_w <= 0 or crop_h <= 0:
            raise ValueError(f"Proposal crop has non-positive area {crop_xyxy} for {source_id}")

        # Restore original uncropped coordinates to avoid applying crop twice.
        # When original_source_xyxy is absent, preserve the provided bbox so transform_head_boxes
        # can enforce geometry consistency.
        source_boxes = []
        for original in row.get("mapped_boxes", []):
            if not isinstance(original, dict):
                continue
            box = dict(original)
            if "original_source_xyxy" in box:
                orig_xyxy = box["original_source_xyxy"]
                if not isinstance(orig_xyxy, (list, tuple)) or len(orig_xyxy) != 4:
                    continue
                x1, y1, x2, y2 = [float(v) for v in orig_xyxy]
                box["source_xyxy"] = [x1, y1, x2, y2]
                box["bbox"] = [
                    (x1 + x2) / (2.0 * source_width),
                    (y1 + y2) / (2.0 * source_height),
                    (x2 - x1) / source_width,
                    (y2 - y1) / source_height,
                ]
            source_boxes.append(box)

        try:
            transformed = transform_head_boxes(source_boxes, source_width, source_height, [cx1, cy1, cx2, cy2])
        except (KeyError, TypeError, ValueError):
            continue

        if not transformed["boxes"] or transformed["issues"]:
            continue

        # Validate transformed boxes match output geometry
        valid_geom = True
        for b in transformed["boxes"]:
            cid = int(b.get("class_id", -1))
            if cid not in (0, 1):
                valid_geom = False
                break
            bcx, bcy, bw, bh = [float(v) for v in b["bbox"]]
            if bw <= 0 or bh <= 0:
                valid_geom = False
                break
            if bcx - bw / 2.0 < -1e-6 or bcx + bw / 2.0 > 1.0 + 1e-6 or bcy - bh / 2.0 < -1e-6 or bcy + bh / 2.0 > 1.0 + 1e-6:
                valid_geom = False
                break
        if not valid_geom:
            continue

        candidates.append((row, transformed, real_w, real_h, [cx1, cy1, cx2, cy2]))

    candidates.sort(
        key=lambda pair: (
            not (int(pair[0].get("class_counts", {}).get("0", 0)) > 0 and int(pair[0].get("class_counts", {}).get("1", 0)) > 0),
            -len(pair[1]["boxes"]),
            pair[0]["id"],
        )
    )
    if len(candidates) < limit:
        raise ValueError(f"Only {len(candidates)} crop candidates available, requested {limit}")

    selected = candidates[:limit]

    # Pre-validation passed; now create output directory
    output_p.mkdir(parents=True, exist_ok=False)
    (output_p / "images").mkdir()
    (output_p / "labels").mkdir()

    records: list[dict[str, Any]] = []
    page_items: list[tuple[Image.Image, str]] = []
    page_no = 1

    for index, (row, transformed, real_w, real_h, crop_bounds) in enumerate(selected):
        source_id = row["id"]
        image_path = packet_p / "images" / f"{source_id}.png"
        cx1, cy1, cx2, cy2 = crop_bounds
        crop_w = cx2 - cx1
        crop_h = cy2 - cy1

        with Image.open(image_path) as source:
            source_rgb = source.convert("RGB")
            cropped = source_rgb.crop((cx1, cy1, cx2, cy2))
            if cropped.size != (crop_w, crop_h):
                raise ValueError(
                    f"Cropped image size {cropped.size} does not match expected ({crop_w}, {crop_h}) for {source_id}"
                )

        out_image = output_p / "images" / f"{source_id}.png"
        out_label = output_p / "labels" / f"{source_id}.txt"

        cropped.save(out_image, format="PNG")
        _write_yolo(out_label, transformed["boxes"])

        img_sha = compute_file_sha256(out_image)
        lbl_sha = compute_file_sha256(out_label)
        orig_img_sha = compute_file_sha256(image_path)

        c0 = sum(1 for b in transformed["boxes"] if int(b["class_id"]) == 0)
        c1 = sum(1 for b in transformed["boxes"] if int(b["class_id"]) == 1)

        slot = index % 20
        split = "train" if slot < 14 else ("val" if slot < 17 else "test")

        prov: dict[str, Any] = {
            "source_dataset": "SHEL5K v4",
            "uncropped_source_image": str(image_path.resolve()),
            "uncropped_source_image_sha256": orig_img_sha,
            "uncropped_source_width": real_w,
            "uncropped_source_height": real_h,
            "crop_xyxy": [cx1, cy1, cx2, cy2],
            "cropped_width": crop_w,
            "cropped_height": crop_h,
            "reflection_proposal": copy.deepcopy(row.get("reflection_proposal")),
            "source_annotation_member": row.get("archive_annotation_member"),
            "source_annotation_sha256": row.get("source_annotation_sha256"),
            "modifications": "reflection_crop_and_label_transform",
        }
        if "license" in row and row["license"]:
            prov["license"] = row["license"]
        if "doi" in row and row["doi"]:
            prov["doi"] = row["doi"]

        records.append(
            {
                "id": f"shel5k_v4_{source_id}",
                "source_id": source_id,
                "split": split,
                "image": str(out_image.resolve()),
                "label": str(out_label.resolve()),
                "source_image": str(out_image.resolve()),
                "source_label": str(out_label.resolve()),
                "width": crop_w,
                "height": crop_h,
                "sha256": img_sha,
                "label_sha256": lbl_sha,
                "class_counts": {"0": c0, "1": c1},
                "crop_xyxy": [cx1, cy1, cx2, cy2],
                "removed_boxes": len(transformed["removed"]),
                "mapped_box_count": len(transformed["boxes"]),
                "status": "PENDING_VISUAL_REVIEW",
                "accepted": False,
                "visual_review_passed": False,
                "annotation_review_passed": False,
                "duplicate_review_passed": False,
                "construction_scene": False,
                "provenance": prov,
            }
        )

        if render_pages:
            page_items.append((cropped, source_id))
            if len(page_items) == 40 or index == len(selected) - 1:
                _render_page(page_items, output_p / f"visual-page-{page_no:03d}.jpg")
                page_items = []
                page_no += 1

    payload = {
        "schema_version": 1,
        "status": "PENDING_VISUAL_REVIEW",
        "review_method": "local_visual_review_required",
        "human_reviewed": False,
        "selection_summary": {
            "queue_total": len(queue),
            "excluded_ids": len(excluded),
            "eligible_crop_candidates": len(candidates),
            "selected": len(records),
            "split_counts": {s: sum(1 for r in records if r["split"] == s) for s in ("train", "val", "test")},
            "selection_rule": "reflection proposal + clean geometry + no near-duplicate flag + transformed labels issue-free",
        },
        "records": records,
    }
    (output_p / "reviewed-supplement.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_p / "summary.json").write_text(
        json.dumps(payload["selection_summary"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=640)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    args = parser.parse_args(argv)

    payload = prepare_shel5k_reflection_batch(
        queue_path=args.queue,
        packet_path=args.packet,
        output_path=args.output,
        limit=args.limit,
        exclude_paths=args.exclude,
    )
    print(json.dumps(payload["selection_summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
