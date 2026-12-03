"""Audit a label-free real-world test set without changing training datasets.

The unseen set is for prediction review only. It must not be referenced by a
YOLO data YAML, manifest, training script, or validation/calibration step.
Ground-truth labels, when later created by a reviewer, belong in a separate
private review location and are not copied into train/val/test automatically.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def audit(root: Path, project_root: Path) -> dict[str, object]:
    images_dir = root / "images"
    if not images_dir.is_dir():
        raise ValueError(f"Missing image directory: {images_dir}")

    images = sorted(
        p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    labels = sorted(p for p in root.rglob("labels/**/*",) if p.is_file())
    if labels:
        raise ValueError("Unseen test set must not contain labels")

    forbidden_refs: list[str] = []
    normalized_root = root.resolve()
    for path in project_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".yaml", ".yml", ".json", ".py", ".ps1", ".md"}:
            continue
        if ".venv" in path.parts or ".git" in path.parts:
            continue
        try:
            path.resolve().relative_to(normalized_root)
            continue
        except ValueError:
            pass
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if str(root).replace("\\", "/") in text.replace("\\", "/"):
            forbidden_refs.append(str(path.relative_to(project_root)))

    result = {
        "status": "passed" if not forbidden_refs else "failed",
        "purpose": "unlabeled real-world inference review",
        "root": str(root),
        "images": len(images),
        "labels": len(labels),
        "referencedByProjectFiles": forbidden_refs,
        "trainingAllowed": False,
        "metricsAvailable": False,
        "note": "Predictions on this set are operational evidence, not Precision/Recall/mAP until a reviewer creates independent ground truth.",
    }
    return result


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("datasets/unseen_real_test"))
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.root.resolve(), args.project_root.resolve())
    output = args.output or (args.root / "audit.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
