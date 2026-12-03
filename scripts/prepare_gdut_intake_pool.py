"""Stage unused GDUT source annotations for quality review (NOT acceptance or training).

Source objects are upstream ground truth proposals, not model predictions,
not human-certified. Geometry validity never proves semantic accuracy.
Source_group is provisional image identity only: explicitly warn it is NOT scene
independence, visual/near-duplicate grouping still required before splitting.
"""
from __future__ import annotations

import argparse, collections, hashlib, json, math, sys
from pathlib import Path
from typing import Any, Dict, List, Optional
import xml.etree.ElementTree as ET

from PIL import Image

MAP = {"red": 0, "white": 0, "yellow": 0, "blue": 0, "none": 1}
DEFAULT_SOURCE_PAGE = "https://github.com/wujixiu/helmet-detection"
LICENSE_TEXT = (
    "Unspecified image dataset license; repository code Apache-2.0 does not "
    "establish image rights. Permission review pending; no redistribution."
)
SG_WARNING = (
    "Source_group is provisional image identity only: NOT scene independence; "
    "visual/near-duplicate grouping still required before splitting."
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage unused GDUT annotations for review.")
    p.add_argument("--source", required=True, type=Path, help="Local GDUT source directory")
    p.add_argument("--existing-manifest", required=True, type=Path, help="Frozen dataset JSON array")
    p.add_argument("--output", required=True, type=Path, help="Target output directory (must not exist)")
    p.add_argument("--download-record", type=Path, default=None, help="Optional download.json record")
    return p.parse_args()


def load_manifest_ids(path: Path) -> set[str]:
    if not path.is_file():
        sys.exit(f"Error: manifest file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        sys.exit(f"Error: failed to parse manifest JSON: {exc}")
    if not isinstance(data, list) or len(data) == 0:
        sys.exit("Error: existing manifest must be a non-empty JSON array.")
    ids: set[str] = set()
    for idx, item in enumerate(data):
        rec_id = item.get("id") if isinstance(item, dict) else item
        if not isinstance(rec_id, str) or not rec_id:
            sys.exit(f"Error: invalid manifest entry at index {idx}: {item}")
        ids.add(rec_id)
    return ids


def load_download_info(path: Optional[Path]) -> tuple[str, Optional[str]]:
    if path is None:
        return DEFAULT_SOURCE_PAGE, None
    if not path.is_file():
        sys.exit(f"Error: download record not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        sys.exit(f"Error: failed to parse download record JSON: {exc}")
    if not isinstance(data, dict):
        sys.exit("Error: download record JSON must be an object")
    return str(data.get("url") or data.get("source_url") or DEFAULT_SOURCE_PAGE), data.get("sha256")


def main() -> None:
    args = parse_args()
    out_dir = args.output.resolve()
    if out_dir.exists():
        sys.exit(f"Error: output directory already exists: {out_dir}")
    source_dir = args.source.resolve()
    ann_dir, img_dir = source_dir / "extracted/Annotations", source_dir / "extracted/JPEGImages"
    if not ann_dir.is_dir() or not img_dir.is_dir():
        sys.exit("Error: source must contain extracted/Annotations and extracted/JPEGImages")

    existing_ids = load_manifest_ids(args.existing_manifest.resolve())
    dl_path = args.download_record.resolve() if args.download_record else None
    source_url, dl_sha256 = load_download_info(dl_path)

    xml_files = sorted(ann_dir.glob("*.xml"), key=lambda p: p.stem)
    labels_dir = out_dir / "converted-labels"
    records, excluded, pending_labels = [], [], {}
    skipped_existing = 0

    for xml_path in xml_files:
        stem, rec_id = xml_path.stem, f"gdut_{xml_path.stem}"
        if rec_id in existing_ids:
            skipped_existing += 1
            continue
        img_path = img_dir / f"{stem}.jpg"
        if not img_path.is_file():
            excluded.append({"id": rec_id, "stem": stem, "reason": "image_not_found"}); continue
        try:
            with Image.open(img_path) as im:
                w, h = im.size
        except Exception as exc:
            excluded.append({"id": rec_id, "stem": stem, "reason": f"image_open_failed: {exc}"}); continue
        if w < 320 or h < 240:
            excluded.append({"id": rec_id, "stem": stem, "reason": f"dimension_below_minimum_{w}x{h}"}); continue
        try:
            xml_bytes = xml_path.read_bytes()
            xml_root = ET.fromstring(xml_bytes)
            xw, xh = int(xml_root.findtext("size/width") or 0), int(xml_root.findtext("size/height") or 0)
            if (xw, xh) != (w, h):
                excluded.append({"id": rec_id, "stem": stem, "reason": "xml_image_dimension_mismatch"}); continue
        except Exception as exc:
            excluded.append({"id": rec_id, "stem": stem, "reason": f"xml_parse_failed: {exc}"}); continue

        objects = xml_root.findall("object")
        if not objects:
            excluded.append({"id": rec_id, "stem": stem, "reason": "missing_empty_boxes"}); continue

        lines, counts, reason = [], collections.Counter(), None
        for obj in objects:
            name = (obj.findtext("name") or "").strip()
            if name not in MAP:
                reason = f"unknown_class_{name}"; break
            if (obj.findtext("difficult") or "").strip() == "1":
                reason = "box_difficult_1"; break
            if (obj.findtext("truncated") or "").strip() == "1":
                reason = "box_truncated_1"; break
            bndbox = obj.find("bndbox")
            if bndbox is None:
                reason = "missing_bndbox"; break
            try:
                coords = [float(bndbox.findtext(k) or "") for k in ("xmin", "ymin", "xmax", "ymax")]
            except ValueError:
                reason = "missing_or_non_float_coordinate"; break
            if not all(math.isfinite(v) for v in coords):
                reason = "non_finite_box_coordinate"; break
            xmin, ymin, xmax, ymax = coords
            if not (0 <= xmin <= w and 0 <= ymin <= h and 0 <= xmax <= w and 0 <= ymax <= h):
                reason = "box_outside_image"; break
            if xmax <= xmin or ymax <= ymin:
                reason = "non_positive_box_dimension"; break
            x1, y1, x2, y2 = max(0.0, xmin - 1.0), max(0.0, ymin - 1.0), xmax, ymax
            if x2 <= x1 or y2 <= y1:
                reason = "degenerate_box_after_voc_offset"; break
            xc, yc, bw, bh = (x1 + x2) / (2.0 * w), (y1 + y2) / (2.0 * h), (x2 - x1) / w, (y2 - y1) / h
            lines.append(f"{MAP[name]} {xc:.9f} {yc:.9f} {bw:.9f} {bh:.9f}")
            counts[name] += 1

        if reason:
            excluded.append({"id": rec_id, "stem": stem, "reason": reason}); continue

        lbl_path = labels_dir / f"{stem}.txt"
        pending_labels[lbl_path] = "\n".join(lines) + "\n"
        cand: Dict[str, Any] = {
            "id": rec_id,
            "image": img_path.resolve().as_posix(),
            "label": lbl_path.resolve().as_posix(),
            "source_url": source_url,
            "source_page": DEFAULT_SOURCE_PAGE,
            "license": LICENSE_TEXT,
            "source_group": f"gdut_source_{stem}",
            "construction_status": "pending",
            "annotation_status": "source_annotations",
            "tags": ["upstream_gdut", "visual_context_unverified"],
            "source_annotation_sha256": hashlib.sha256(xml_bytes).hexdigest(),
            "source_class_counts": dict(counts),
        }
        if dl_sha256:
            cand["download_archive_sha256"] = str(dl_sha256)
        records.append(cand)

    out_dir.mkdir(parents=True, exist_ok=False)
    labels_dir.mkdir(parents=True, exist_ok=False)
    for path, text in pending_labels.items():
        path.write_text(text, encoding="utf-8")
    (out_dir / "candidates-input.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    (out_dir / "excluded.json").write_text(json.dumps(excluded, indent=2), encoding="utf-8")

    counts_dict = {
        "source_xml": len(xml_files),
        "skipped_existing": skipped_existing,
        "prepared": len(records),
        "rejected": len(excluded),
    }
    summary = {
        "status": "NOT_READY_FOR_TRAINING",
        "rights_review_pending": True,
        "acceptance": "no split or automatic acceptance",
        "source_group_warning": SG_WARNING,
        **counts_dict,
        "counts": counts_dict,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
