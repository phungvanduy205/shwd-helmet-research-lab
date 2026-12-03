"""Validate labels, image pairs and exact file duplication without changing the supplied split."""
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from backend.dataset import get_dataset_root
    dataset = get_dataset_root().resolve()
    catalog = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    expected_by_split = {split: sum(1 for row in catalog if row.get("split") == split) for split in ("train", "val", "test")}
    rows, seen, fingerprint = [], {}, hashlib.sha256()
    errors, duplicates = [], []
    for split, expected in expected_by_split.items():
        images = sorted(path for path in (dataset / "images" / split).iterdir() if path.suffix.lower() in (".jpg", ".jpeg", ".png"))
        labels = {path.stem for path in (dataset / "labels" / split).glob("*.txt")}
        counts = Counter()
        max_objects = 0
        if len(images) != expected or labels != {path.stem for path in images}:
            errors.append(f"{split}: image/label pair or count mismatch")
        for image in images:
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            if digest in seen:
                duplicates.append([seen[digest], f"{split}/{image.name}"])
            seen[digest] = f"{split}/{image.name}"
            label_path = dataset / "labels" / split / f"{image.stem}.txt"
            if not label_path.is_file():
                continue
            raw = label_path.read_bytes()
            max_objects = max(max_objects, len(raw.decode("utf-8-sig").splitlines()))
            fingerprint.update(f"{split}/{image.name}:{digest}:".encode() + raw)
            for index, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
                try:
                    cls, x, y, width, height = map(float, line.split())
                    if cls not in (0, 1) or not all(math.isfinite(v) for v in (x, y, width, height)):
                        raise ValueError("Invalid class or nonfinite coordinates")
                    if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
                        raise ValueError("Invalid normalized coordinates")
                    if min(x - width / 2, y - height / 2) < -0.00001 or max(x + width / 2, y + height / 2) > 1.00001:
                        raise ValueError("Box extends beyond image")
                    counts[("hat", "person")[int(cls)]] += 1
                except ValueError as exc:
                    errors.append(f"{split}/{image.stem}:{index}: {exc}")
        rows.append({"split": split, "images": len(images), "objects": dict(counts), "maxObjectsPerImage": max_objects})
    repairs = set()
    for log_name in ("training-yolov8n-full.log", "full-workflow-final.log"):
        path = ROOT / "docs" / log_name
        if path.is_file():
            repairs.update(re.findall(r"images[\\/](train|val|test)[\\/]([^:\r\n]+): corrupt JPEG restored and saved", path.read_text(encoding="utf-8", errors="replace")))
    repair_manifest = {"method": "Ultralytics JPEG verification restored missing/corrupt JPEG end markers in extracted copies; original ZIP preserved",
                       "files": [f"{split}/{name}" for split, name in sorted(repairs)]}
    (ROOT / "docs/jpeg-repairs.json").write_text(json.dumps(repair_manifest, indent=2), encoding="utf-8")
    result = {"datasetRoot": str(dataset), "splits": rows, "contentSha256": fingerprint.hexdigest(), "errors": errors,
              "exactFileDuplicates": duplicates, "nearDuplicates": "Not assessed; visual similarity can remain",
              "jpegRepairsRecorded": len(repairs)}
    (ROOT / "docs/dataset-audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if errors or duplicates:
        raise SystemExit("Dataset audit failed; review docs/dataset-audit.json")


if __name__ == "__main__":
    main()
