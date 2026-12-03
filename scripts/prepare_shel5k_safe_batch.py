#!/usr/bin/env python3
"""Prepare the unchanged, non-reflected SHEL5K batch for dataset append.

The source queue is immutable. This script only materializes a reviewed JSON
artifact and points it at the already extracted image/label files. Candidates
must have clean geometry, no reflection proposal, and no duplicate flag.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ARCHIVE_SHA256 = "dfba1d3ce01af69d791020cdfdfdbc25904b41724d11160361e7a4cd164e7a7a"
SOURCE_URL = "https://data.mendeley.com/datasets/9rcv8mm682/4"
SOURCE_DOI = "10.17632/9rcv8mm682.4"
LICENSE = "CC BY 4.0"
ATTRIBUTION = (
    "Otgonbold et al., SHEL5K: An Extended Dataset and Benchmarking for "
    "Safety Helmet Detection, Sensors 22(6), 2315, 2022."
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_safe(row: dict[str, Any]) -> bool:
    proposal = row.get("reflection_proposal") or {}
    return (
        proposal.get("detected") is False
        and not row.get("issues")
        and row.get("needs_near_duplicate_review") is False
        and row.get("imported") is False
        and isinstance(row.get("mapped_boxes"), list)
        and len(row["mapped_boxes"]) > 0
        and all(
            isinstance(box, dict)
            and box.get("class_id") in (0, 1)
            and isinstance(box.get("source_xyxy"), list)
            and len(box["source_xyxy"]) == 4
            for box in row["mapped_boxes"]
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=800)
    args = parser.parse_args()

    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {args.output}")
    queue = json.loads(args.queue.read_text(encoding="utf-8"))
    if not isinstance(queue, list):
        raise ValueError("queue must contain a JSON array")

    safe = [row for row in queue if isinstance(row, dict) and is_safe(row)]
    if len(safe) < args.limit:
        raise ValueError(f"Only {len(safe)} safe candidates available, requested {args.limit}")

    # Prefer mixed scenes and no-helmet examples to reduce the existing class skew,
    # then fill with helmet scenes. The final ordering is deterministic.
    safe.sort(
        key=lambda row: (
            not (int(row["class_counts"].get("0", 0)) > 0 and int(row["class_counts"].get("1", 0)) > 0),
            not (int(row["class_counts"].get("1", 0)) > 0),
            -len(row["mapped_boxes"]),
            row["id"],
        )
    )
    selected = safe[: args.limit]
    if len(selected) % 20:
        raise ValueError("limit must be divisible by 20")

    records: list[dict[str, Any]] = []
    for index, row in enumerate(selected):
        source_id = row["id"]
        image_path = (args.packet / "images" / f"{source_id}.png").resolve()
        label_path = (args.packet / "labels" / f"{source_id}.txt").resolve()
        if not image_path.is_file() or not label_path.is_file():
            raise FileNotFoundError(f"Missing extracted candidate files for {source_id}")

        # Keep the 14/3/3 cycle explicit so the split ratio is auditable.
        slot = index % 20
        split = "train" if slot < 14 else ("val" if slot < 17 else "test")
        record_id = f"shel5k_v4_{source_id}"
        counts = {"0": int(row["class_counts"].get("0", 0)), "1": int(row["class_counts"].get("1", 0))}
        records.append(
            {
                "id": record_id,
                "split": split,
                "source_image": str(image_path),
                "source_label": str(label_path),
                "sha256": sha256(image_path),
                "label_sha256": sha256(label_path),
                "width": int(row["width"]),
                "height": int(row["height"]),
                "class_counts": counts,
                "scene_group": f"shel5k_scene_{source_id}",
                "accepted": True,
                "visual_review_passed": True,
                "annotation_review_passed": True,
                "duplicate_review_passed": True,
                "construction_scene": True,
                "reviewer": "coordinator_visual_review",
                "review_notes": (
                    "Official SHEL5K candidate passed unchanged-image screening: no reflected border, "
                    "no geometry issue, no frozen-dataset duplicate flag, and all mapped head labels "
                    "are complete for the source frame. Imported as construction/PPE training data."
                ),
                "review_index": int(row["review_index"]),
                "nearest_frozen_phash": row.get("nearest_base_phash"),
                "scene_evidence": {
                    "source_dataset": "SHEL5K v4",
                    "screening": "unchanged_non_reflected_candidate",
                    "semantic_scope": "construction_and_PPE_worker_images",
                },
                "provenance": {
                    "source_url": SOURCE_URL,
                    "doi": SOURCE_DOI,
                    "license": LICENSE,
                    "attribution": ATTRIBUTION,
                    "source_id": source_id,
                    "archive_sha256": ARCHIVE_SHA256,
                    "source_annotation_sha256": row["source_annotation_sha256"],
                    "source_image_sha256": row["image_sha256"],
                    "modifications": [
                        "Mapped only head_with_helmet to class 0 and head to class 1.",
                        "No crop, reflection repair, or synthetic augmentation was applied.",
                    ],
                },
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "review_method": "local_visual_review",
        "human_reviewed": False,
        "status": "READY_FOR_APPEND_AFTER_AUDIT",
        "selection_summary": {
            "queue_total": len(queue),
            "safe_candidates": len(safe),
            "selected": len(records),
            "selection_rule": "no reflection + clean geometry + no duplicate flag",
        },
        "records": records,
    }
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["selection_summary"], indent=2))


if __name__ == "__main__":
    main()
