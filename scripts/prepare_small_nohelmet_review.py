"""Select mixed-class train candidates for review, never semantic admission."""

from collections import Counter
import argparse
import json
from pathlib import Path

from PIL import Image

from render_smallhead_expansion_review import boxes, sha
from stage_smallhead_expansion import identity_fields

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"datasets/supplement_candidates/roboflow_hard_hats_v2_20261031/candidates.json"
OUT = ROOT/"docs/model-quality/small-nohelmet-mixed-review-20261109"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--allow-no-hat", action="store_true")
    parser.add_argument("--prefilter-references", action="store_true")
    parser.add_argument("--exclude-packet", type=Path, action="append", default=[])
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT) or args.limit < 1:
        raise ValueError("A positive limit and project-local output are required")
    if output.exists():
        raise FileExistsError(output)
    candidates = json.loads(SOURCE.read_text(encoding="utf-8"))
    old = json.loads((ROOT/"docs/model-quality/large-construction1000-review-20261109/records.json").read_text(encoding="utf-8"))
    used = {r["id"] for r in old}
    excluded_files, excluded_pixels, excluded_groups = set(), set(), set()
    ref_hashes = {}
    if args.prefilter_references:
        refs = [
            ROOT/"datasets/shwd_reviewed_v11_smallhead_mixed_pilot_20261109/manifest.json",
            ROOT/"docs/model-quality/protected-image-index-with-development-20261108.json",
            ROOT/"docs/model-quality/tiny-hat-intake-audit-20261107/base-image-index.json",
            ROOT/"docs/model-quality/large-construction600-inputs-20261108/prior-review-exclusions.json",
            ROOT/"docs/model-quality/small-nohelmet-mixed-review-20261109/records.json",
        ]
        refs.extend(path.resolve()/"records.json" for path in args.exclude_packet)
        for path in refs:
            ref_hashes[str(path)] = sha(path)
            for row in json.loads(path.read_text(encoding="utf-8")):
                if row.get("id"):
                    used.add(row["id"])
                used.update(row.get("source_aliases", []))
                f, p, g = identity_fields(row)
                excluded_files.update(f); excluded_pixels.update(p); excluded_groups.update(g)
    eligible = []
    for row in candidates:
        if row.get("source_split") != "train" or row["id"] in used:
            continue
        f, p, g = identity_fields(row)
        if f & excluded_files or p & excluded_pixels or g & excluded_groups:
            continue
        mapped = row.get("mapped_boxes", [])
        if not (3 <= len(mapped) <= 30) or (not args.allow_no_hat and not any(b["class_id"] == 0 for b in mapped)):
            continue
        small_person = sum(b["class_id"] == 1 and 8 <= min(b["bbox"][2]*row["width"], b["bbox"][3]*row["height"]) <= 24 for b in mapped)
        if small_person:
            eligible.append((small_person, row))
    eligible.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
    selected, hashes, groups = [], set(), set()
    for _, row in eligible:
        group = row.get("source_filename_group", row["id"])
        if row["file_sha256"] in hashes or group in groups:
            continue
        image_path, label_path = Path(row["image"]), Path(row["label"])
        if sha(image_path) != row["file_sha256"]:
            raise ValueError("Candidate image bytes changed")
        with Image.open(image_path) as im:
            annotations = boxes(label_path, *im.size)
        if not any(b["class_id"] == 1 and b["small"] for b in annotations):
            continue
        hashes.add(row["file_sha256"]); groups.add(group)
        selected.append({**row, "actual_label_sha256": sha(label_path), "accepted": False,
                         "imported": False, "status": "PENDING_VISUAL_REVIEW"})
        if len(selected) == args.limit:
            break
    output.mkdir(parents=True, exist_ok=False)
    (output/"records.json").write_text(json.dumps(selected, indent=2, ensure_ascii=True), encoding="utf-8")
    (output/"selection.json").write_text(json.dumps({"source_indices": list(range(1,len(selected)+1)),
        "status": "PENDING_VISUAL_REVIEW", "source_sha256": sha(SOURCE),
        "reference_prefilter_sha256": ref_hashes, "allow_no_hat": args.allow_no_hat}, indent=2), encoding="utf-8")
    print(json.dumps({"eligible_train_records": len(eligible), "selected_pending": len(selected),
                     "source_splits": dict(Counter(r["source_split"] for r in selected))}))


if __name__ == "__main__":
    main()
