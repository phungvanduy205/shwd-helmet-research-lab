#!/usr/bin/env python3
"""Stage explicit, auditable YOLO label corrections without mutating a dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
_ID = re.compile(r"^[A-Za-z0-9_-]+$")
_EPS = 1e-9


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _safe_id(value: Any) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("record_id must contain only letters, digits, '_' or '-'")
    return value


def _hash(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{field} must be a 64-character SHA-256 hex string")
    return value.lower()


def _float(value: Any, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def _parse_rows(text: str) -> List[Tuple[int, float, float, float, float]]:
    rows: List[Tuple[int, float, float, float, float]] = []
    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"invalid YOLO row at line {line_no}: expected 5 fields")
        values = [_float(v, f"line {line_no}") for v in fields]
        cls_float, cx, cy, width, height = values
        if cls_float not in (0.0, 1.0):
            raise ValueError(f"invalid class at line {line_no}: {cls_float}")
        if width <= 0 or height <= 0:
            raise ValueError(f"non-positive box at line {line_no}")
        if not (-_EPS <= cx <= 1 + _EPS and -_EPS <= cy <= 1 + _EPS):
            raise ValueError(f"center outside [0,1] at line {line_no}")
        if not (-_EPS <= cx - width / 2 <= 1 + _EPS and -_EPS <= cx + width / 2 <= 1 + _EPS):
            raise ValueError(f"horizontal bounds outside [0,1] at line {line_no}")
        if not (-_EPS <= cy - height / 2 <= 1 + _EPS and -_EPS <= cy + height / 2 <= 1 + _EPS):
            raise ValueError(f"vertical bounds outside [0,1] at line {line_no}")
        rows.append((int(cls_float), cx, cy, width, height))
    return rows


def _xyxy_to_yolo(xyxy: Sequence[Any], image_width: Any, image_height: Any) -> Tuple[float, float, float, float]:
    if len(xyxy) != 4:
        raise ValueError("source_xyxy must contain four values")
    width = _float(image_width, "image_width")
    height = _float(image_height, "image_height")
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    x1, y1, x2, y2 = [_float(v, "source_xyxy") for v in xyxy]
    if x2 <= x1 or y2 <= y1:
        raise ValueError("source_xyxy must have positive area")
    if x1 < -_EPS or y1 < -_EPS or x2 > width + _EPS or y2 > height + _EPS:
        raise ValueError("source_xyxy lies outside image bounds")
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    return ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
            (x2 - x1) / width, (y2 - y1) / height)


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1 = a[1] - a[3] / 2, a[2] - a[4] / 2
    ax2, ay2 = a[1] + a[3] / 2, a[2] + a[4] / 2
    bx1, by1 = b[1] - b[3] / 2, b[2] - b[4] / 2
    bx2, by2 = b[1] + b[3] / 2, b[2] + b[4] / 2
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    union = a[3] * a[4] + b[3] * b[4] - inter
    return inter / union if union else 0.0


def stage_correction(
    record_id: str,
    source_image_sha256: str,
    source_label_sha256: str,
    original_yolo_text: str,
    additions: Iterable[Dict[str, Any]],
    output_dir: Path,
) -> Dict[str, Any]:
    """Write one pending correction record and label file; never overwrite output."""
    record_id = _safe_id(record_id)
    source_image_sha256 = _hash(source_image_sha256, "source_image_sha256")
    source_label_sha256 = _hash(source_label_sha256, "source_label_sha256")
    original_rows = _parse_rows(original_yolo_text)
    converted: List[Tuple[int, float, float, float, float]] = []
    normalized_additions: List[Dict[str, Any]] = []
    for index, addition in enumerate(list(additions)):
        if not isinstance(addition, dict):
            raise ValueError(f"addition {index} must be an object")
        cls = addition.get("class_id")
        if cls not in (0, 1):
            raise ValueError(f"addition {index} class_id must be 0 or 1")
        source_class = addition.get("source_class")
        if not isinstance(source_class, str) or not source_class.strip():
            raise ValueError(f"addition {index} source_class is required")
        row = (int(cls),) + _xyxy_to_yolo(
            addition.get("source_xyxy", ()), addition.get("image_width"), addition.get("image_height")
        )
        if any(row == existing for existing in converted):
            raise ValueError(f"addition {index} duplicates another addition")
        if any(row[0] == existing[0] and _iou(row, existing) >= 0.9 for existing in original_rows):
            raise ValueError(f"addition {index} overlaps an existing same-class box")
        if any(row[0] == existing[0] and _iou(row, existing) >= 0.9 for existing in converted):
            raise ValueError(f"addition {index} overlaps another same-class box")
        converted.append(row)
        normalized_additions.append({
            "class_id": int(cls),
            "source_class": source_class,
            "source_xyxy": [float(v) for v in addition["source_xyxy"]],
            "image_width": float(addition["image_width"]),
            "image_height": float(addition["image_height"]),
            "normalized_yolo": [round(v, 10) for v in row[1:]],
            "reason": addition.get("reason", ""),
        })

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    label_path = output_dir / f"{record_id}.txt"
    json_path = output_dir / f"{record_id}.json"
    if label_path.exists() or json_path.exists():
        raise FileExistsError(f"correction output already exists for {record_id}")
    corrected_text = original_yolo_text
    if converted:
        if corrected_text and not corrected_text.endswith(("\n", "\r")):
            corrected_text += "\n"
        corrected_text += "".join(
            f"{c} {cx:.10f} {cy:.10f} {w:.10f} {h:.10f}\n" for c, cx, cy, w, h in converted
        )
    label_path.write_text(corrected_text, encoding="utf-8", newline="")
    payload = {
        "record_id": record_id,
        "source_image_sha256": source_image_sha256,
        "source_label_sha256": source_label_sha256,
        "original_label_sha256": _sha256_text(original_yolo_text),
        "corrected_label_sha256": _sha256_text(corrected_text),
        "original_box_count": len(original_rows),
        "corrected_box_count": len(original_rows) + len(converted),
        "additions": normalized_additions,
        "decision": "pending_review",
        "automatic_acceptance": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-id", required=True)
    parser.add_argument("--source-image-sha256", required=True)
    parser.add_argument("--source-label-sha256", required=True)
    parser.add_argument("--original-label", type=Path, required=True)
    parser.add_argument("--additions", type=Path, required=True, help="JSON array of explicit additions")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    additions = json.loads(args.additions.read_text(encoding="utf-8"))
    if not isinstance(additions, list):
        raise ValueError("additions JSON must be an array")
    payload = stage_correction(
        args.record_id,
        args.source_image_sha256,
        args.source_label_sha256,
        args.original_label.read_text(encoding="utf-8"),
        additions,
        args.output_dir,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
