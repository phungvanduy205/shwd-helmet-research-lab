"""Verify the handoff copy of the official 10k dataset without mutating it."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "datasets" / "Official" / "SHWD_10K"
DEFAULT_SOURCE = ROOT / "datasets" / "shwd_reviewed_v11"
EXPECTED = {"train": 7000, "val": 1500, "test": 1500}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_label(path: Path) -> tuple[int, int]:
    hats = people = 0
    for line_number, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = raw.split()
        if len(fields) != 5:
            raise ValueError(f"{path}:{line_number}: expected 5 YOLO fields")
        values = [float(value) for value in fields]
        cls, x, y, width, height = values
        if cls not in (0.0, 1.0) or not all(math.isfinite(value) for value in values):
            raise ValueError(f"{path}:{line_number}: invalid class or non-finite value")
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
            raise ValueError(f"{path}:{line_number}: invalid normalized box")
        if min(x - width / 2, y - height / 2) < -1e-5 or max(x + width / 2, y + height / 2) > 1.00001:
            raise ValueError(f"{path}:{line_number}: box leaves image bounds")
        if cls == 0:
            hats += 1
        else:
            people += 1
    return hats, people


def verify(dataset: Path, source: Path | None, expected_counts: dict | None = None) -> dict:
    expected_counts = EXPECTED if expected_counts is None else expected_counts
    errors: list[str] = []
    split_results: dict[str, dict] = {}
    manifest_path = dataset / "manifest.json"
    catalog = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_image = {row["image"]: row for row in catalog}
    if len(by_image) != len(catalog):
        errors.append("manifest contains duplicate image paths")
    source_manifest = source / "manifest.json" if source is not None else None
    source_catalog = json.loads(source_manifest.read_text(encoding="utf-8")) if source_manifest else []
    source_by_id = {(row["split"], row["id"]): row for row in source_catalog}
    seen_hashes: dict[str, str] = {}
    verified_records = set()
    hashes_checked = 0
    for split, expected in expected_counts.items():
        image_dir = dataset / split.title() / "images"
        label_dir = dataset / split.title() / "labels"
        images = sorted(path for path in image_dir.glob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
        labels = sorted(label_dir.glob("*.txt"))
        image_stems = {path.stem for path in images}
        label_stems = {path.stem for path in labels}
        if len(images) != expected:
            errors.append(f"{split}: expected {expected} images, found {len(images)}")
        if image_stems != label_stems or len(image_stems) != len(images):
            errors.append(f"{split}: image/label stem mismatch")
        hats = people = 0
        for image in images:
            label = label_dir / f"{image.stem}.txt"
            if not label.is_file():
                continue
            try:
                image_hats, image_people = validate_label(label)
                if image_hats + image_people == 0:
                    raise ValueError(f"{label}: empty annotation")
                relative_image = image.relative_to(dataset).as_posix()
                row = by_image.get(relative_image)
                if row is None or row["split"] != split or row["label"] != label.relative_to(dataset).as_posix():
                    raise ValueError(f"{image}: missing or inconsistent manifest record")
                image_sha, label_sha = sha256_file(image), sha256_file(label)
                if image_sha != row["sha256"] or label_sha != row["label_sha256"]:
                    raise ValueError(f"{image}: image/label hash mismatch")
                if image_sha in seen_hashes:
                    raise ValueError(f"exact duplicate images: {seen_hashes[image_sha]} and {image}")
                seen_hashes[image_sha] = str(image)
                with Image.open(image) as decoded:
                    if decoded.size != (row["width"], row["height"]):
                        raise ValueError(f"{image}: incorrect dimensions")
                    decoded.verify()
                if row["class_counts"] != {"0": image_hats, "1": image_people}:
                    raise ValueError(f"{label}: class counts differ from manifest")
                if source is not None:
                    source_row = source_by_id.get((split, row["id"]))
                    if source_row is None or source_row["sha256"] != image_sha or source_row["label_sha256"] != label_sha:
                        raise ValueError(f"{image}: split or content differs from frozen source")
                    if (sha256_file(source / source_row["image"]) != image_sha
                            or sha256_file(source / source_row["label"]) != label_sha):
                        raise ValueError(f"{image}: source files changed")
                verified_records.add(relative_image)
                hashes_checked += 2
            except (OSError, ValueError) as exc:
                errors.append(str(exc))
                continue
            hats += image_hats
            people += image_people
        split_results[split] = {
            "images": len(images),
            "labels": len(labels),
            "missingLabels": len(image_stems - label_stems),
            "orphanLabels": len(label_stems - image_stems),
            "hatObjects": hats,
            "personObjects": people,
        }
        print(f"Verified {split}: {len(images)} images / {len(labels)} labels", flush=True)

    if verified_records != set(by_image):
        errors.append("not every manifest record was verified")

    manifest_path = dataset / "manifest.json"
    metadata_path = dataset / "metadata.json"
    manifest_sha = sha256_file(manifest_path) if manifest_path.is_file() else None
    if not manifest_sha:
        errors.append("manifest.json is missing")
    if not metadata_path.is_file():
        errors.append("metadata.json is missing")
    else:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("manifestSha") != manifest_sha:
            errors.append("metadata.manifestSha does not match manifest.json")

    source_comparison = None
    if source is not None and source.is_dir():
        source_comparison = {
            "source": str(source),
            "sourceManifestSha256": sha256_file(source_manifest),
            "sameImagesLabelsAndSplits": not errors and len(source_catalog) == len(catalog),
        }
        if not source_comparison["sameImagesLabelsAndSplits"]:
            errors.append("official copy does not exactly match source images, labels and splits")
    report = {
        "dataset": str(dataset),
        "expectedImages": sum(expected_counts.values()),
        "actualImages": sum(result["images"] for result in split_results.values()),
        "splits": split_results,
        "manifestSha256": manifest_sha,
        "imageAndLabelHashesChecked": hashes_checked,
        "sourceComparison": source_comparison,
        "limitations": [
            "Technical integrity and annotation geometry only; not a new visual review of every object.",
            "Exact image duplicates checked; near-duplicate scenes and historic test exposure are not reassessed.",
        ],
        "errors": errors,
        "status": "PASS" if not errors else "FAIL",
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--report", type=Path, default=ROOT / "docs" / "reports" / "official-dataset-audit.json")
    args = parser.parse_args()
    report = verify(args.dataset.resolve(), args.source.resolve() if args.source else None)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
