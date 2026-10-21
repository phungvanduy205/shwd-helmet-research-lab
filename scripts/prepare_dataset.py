"""Extract the supplied split without resplitting, and repair its local YAML path."""
import argparse
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=ROOT / "shwd_yolo_v1.zip")
    args = parser.parse_args()
    destination = ROOT / "datasets"
    destination.mkdir(exist_ok=True)
    dataset = destination / "shwd_yolo_v1"
    if args.archive.is_file():
        with zipfile.ZipFile(args.archive) as archive:
            for entry in archive.infolist():
                target = (destination / entry.filename).resolve()
                if not target.is_relative_to(destination.resolve()):
                    raise ValueError("Unsafe archive member")
                # Keep existing data, including JPEG copies repaired by the training verifier.
                if target.exists() and target.is_file():
                    continue
                archive.extract(entry, destination)
    elif not dataset.is_dir():
        parser.error("Place shwd_yolo_v1.zip in the project root or provide --archive")
    for split, count in {"train": 4823, "val": 1205, "test": 1514}.items():
        images = [p for p in (dataset / "images" / split).glob("*") if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        labels = list((dataset / "labels" / split).glob("*.txt"))
        if len(images) != count or len(labels) != count or {p.stem for p in images} != {p.stem for p in labels}:
            raise ValueError(f"Unexpected image/label pairs in {split}")
    (dataset / "data.yaml").write_text("path: " + json.dumps(dataset.resolve().as_posix(), ensure_ascii=True) + "\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: hat\n  1: person\n", encoding="utf-8")
    print(dataset / "data.yaml")


if __name__ == "__main__":
    main()
