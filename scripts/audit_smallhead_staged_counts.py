"""Read actual copied labels and verify immutable small-head pilot inputs."""

from collections import Counter
import argparse
import json
from pathlib import Path

from PIL import Image

from render_smallhead_expansion_review import boxes, sha
from stage_smallhead_expansion import rgb_identity

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=ROOT/"datasets/shwd_reviewed_v11_smallhead_barehead_round4_pilot_20261109")
    args = parser.parse_args()
    original = ROOT/"datasets/shwd_reviewed_v11_smallhead_train_pilot_20261109"
    latest = args.pilot.resolve()
    if json.loads((latest/"summary.json").read_text(encoding="utf-8")).get("status") == "WITHDRAWN_DO_NOT_TRAIN":
        raise ValueError("Cannot certify withdrawn data")
    rows = json.loads((latest/"manifest.json").read_text(encoding="utf-8"))
    original_rows = json.loads((original/"manifest.json").read_text(encoding="utf-8"))
    if rows[:len(original_rows)] != original_rows:
        raise ValueError("Original pilot rows were modified")
    if sha(original/"manifest.json") != "6d7fb408df532b0ffd205bd7964b6eb3055caa8d8f3e2ba434efaabdab473e34":
        raise ValueError("Running pilot manifest changed")
    if sha(ROOT/"backend/models/active.json") != "48710bb8b68bbfb089894e16bc864478c1daf21af969f8ba87a3aafb6e252dad":
        raise ValueError("Active registry differs from pre-intake evidence")
    additions = rows[10000:]
    by_batch, files, pixels = {}, set(), set()
    for row in additions:
        image, label = Path(row["image"]), Path(row["label"])
        if row["split"] != "train" or sha(image) != row["sha256"] or sha(label) != row["label_sha256"]:
            raise ValueError(f"Changed bytes/split: {row['id']}")
        with Image.open(image) as source:
            annotations = boxes(label, *source.size)
            rgb = source.convert("RGB")
            identity = rgb_identity(rgb)
        if sha(image) in files or identity & pixels:
            raise ValueError(f"Duplicate supplemental image: {row['id']}")
        files.add(sha(image)); pixels.update(identity)
        batch = image.parents[2].name
        record = by_batch.setdefault(batch, {"images": 0, "all_boxes": Counter(), "small_le24_boxes": Counter()})
        record["images"] += 1
        record["all_boxes"].update(str(b["class_id"]) for b in annotations)
        record["small_le24_boxes"].update(str(b["class_id"]) for b in annotations if b["small"])
    total, small = Counter(), Counter()
    for batch in by_batch.values():
        total.update(batch["all_boxes"]); small.update(batch["small_le24_boxes"])
    unchanged = {split: sha(original/f"{split}_paths.txt") == sha(latest/f"{split}_paths.txt") for split in ("val", "test")}
    if not all(unchanged.values()):
        raise ValueError("Held-out paths changed")
    evidence = {"supplemental_images": len(additions), "class_names": {"0": "hat", "1": "person (no protective helmet)"},
        "latest_pilot": str(latest), "total_manifest_rows": len(rows), "split_counts": dict(Counter(r["split"] for r in rows)),
        "all_boxes": dict(total), "small_le24_boxes": dict(small), "by_batch": by_batch,
        "original_pilot_manifest_sha256": sha(original/"manifest.json"),
        "latest_pilot_manifest_sha256": sha(latest/"manifest.json"),
        "active_registry_sha256": sha(ROOT/"backend/models/active.json"),
        "frozen_paths_unchanged": unchanged, "copied_image_label_hashes_verified": True,
        "no_exact_or_decoded_rgb_duplicates_within_supplement": True,
        "training_improvement": None, "human_certification": False,
        "review_boundary": f"Original 197 images retain earlier contact-sheet review; new {len(additions)-197} images have all-object contextual crop review. Counts do not certify semantic perfection."}
    output = ROOT/"docs/model-quality/smallhead-staged-counts-20261109.json"
    output.write_text(json.dumps(evidence, indent=2, ensure_ascii=True, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(evidence, ensure_ascii=True))


if __name__ == "__main__":
    main()
