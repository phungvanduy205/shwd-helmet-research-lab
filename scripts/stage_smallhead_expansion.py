"""Stage an explicitly reviewed train-only batch without touching running data."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image

from prepare_large_construction_review import (
    check_no_symlinks, compute_phash_from_bgr, compute_phash_mirror_from_bgr,
    min_mirror_distance, source_filename_group,
)
from render_smallhead_expansion_review import boxes, sha

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "docs/model-quality/large-construction1000-review-20261109"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False)+"\n", encoding="utf-8")


def rgb_identity(image):
    payload = image.tobytes()
    return {hashlib.sha256(f"{image.width}x{image.height}{prefix}".encode("ascii")+payload).hexdigest()
            for prefix in (":", "_RGB:")}


def identity_fields(row):
    file_hashes = {row.get(k) for k in ("sha256", "file_sha256", "image_sha256") if row.get(k)}
    pixels = {row.get(k) for k in ("rgb_hash", "rgb_sha256", "pixel_sha256", "canonical_pixel_sha256") if row.get(k)}
    pixels.update(row.get("rgb_hashes", []))
    groups = {source_filename_group(row[k]) for k in ("source_filename_group", "source_filename") if row.get(k)}
    return file_hashes, pixels, groups


def stage(base, output, pilot, packet=PACKET, decisions_override=None):
    for path in (base, output, pilot, packet):
        check_no_symlinks(path)
        if not path.resolve().is_relative_to(ROOT):
            raise ValueError("Paths must stay in the project")
    if output.exists() or pilot.exists():
        raise FileExistsError("New output directories required; never overwrite")
    if (base/"summary.json").exists() and read(base/"summary.json").get("status") == "WITHDRAWN_DO_NOT_TRAIN":
        raise ValueError("Cannot extend a withdrawn pilot")
    if output == pilot or output in pilot.parents or pilot in output.parents:
        raise ValueError("Overlapping destinations")
    decisions_path = decisions_override or packet / "expansion-object-decisions-v3.json"
    check_no_symlinks(decisions_path)
    if not decisions_path.resolve().is_relative_to(ROOT):
        raise ValueError("Decisions must stay in project")
    review_path = packet / "expansion-object-review-v3/manifest.json"
    decisions, evidence = read(decisions_path), read(review_path)
    if decisions["human_reviewed"] is not False or evidence["human_reviewed"] is not False:
        raise ValueError("Coordinator review cannot claim human certification")
    originals = read(packet/"records.json")
    if sha(packet/"records.json") != evidence["source_sha256"]:
        raise ValueError("Rendered source catalog changed")
    approvals = decisions["approved_source_indices"]
    reviewed = {r["source_index"]: r for r in evidence["records"]}
    if len(approvals) != len(set(approvals)) or not set(approvals) <= reviewed.keys():
        raise ValueError("Approval missing rendered evidence or duplicated")
    held = {int(i) for i in decisions["held_reasons"]}
    if set(approvals) & held or set(approvals) | held != reviewed.keys():
        raise ValueError("Every rendered record needs exactly one review decision")
    base_manifest = read(base/"manifest.json")
    protected = {p: sha(p) for p in (base/"manifest.json", base/"val_paths.txt", base/"test_paths.txt", ROOT/"backend/models/active.json")}
    development_path = ROOT/"docs/model-quality/development-image-exclusions.json"
    development = read(development_path)["records"]
    reference_paths = [
        ROOT/"docs/model-quality/protected-image-index-with-development-20261108.json",
        ROOT/"docs/model-quality/tiny-hat-intake-audit-20261107/base-image-index.json",
        ROOT/"docs/model-quality/large-construction600-inputs-20261108/prior-review-exclusions.json",
    ]
    reference_hashes = {}
    refs = base_manifest + development
    for path in reference_paths:
        check_no_symlinks(path)
        reference_hashes[str(path)] = sha(path)
        rows = read(path)
        if not isinstance(rows, list):
            raise ValueError(f"Reference index must be a list: {path}")
        refs.extend(rows)
    file_hashes, pixel_hashes, groups, ids = set(), set(), set(), set()
    phashes = []
    for row in refs:
        f, p, g = identity_fields(row)
        file_hashes.update(f); pixel_hashes.update(p); groups.update(g)
        rid = row.get("id") or row.get("image")
        if rid:
            ids.add(rid)
        ids.update(row.get("source_aliases", []))
        if row.get("phash"):
            phashes.append((rid, row["phash"], row.get("phash_mirror")))
    admitted, blocked = [], []
    all_counts, small_counts = Counter(), Counter()
    for index in approvals:
        row, proof = originals[index-1], reviewed[index]
        image_path, label_path = Path(row["image"]), Path(row["label"])
        check_no_symlinks(image_path, label_path)
        if row["id"] != proof["id"] or row["source_split"] != "train":
            raise ValueError("Wrong record/split")
        if sha(image_path) != proof["image_sha256"] or sha(label_path) != proof["label_sha256"]:
            raise ValueError(f"Source bytes changed: {row['id']}")
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        rgb = rgb_identity(image)
        annotations = boxes(label_path, *image.size)
        if not any(b["small"] for b in annotations):
            raise ValueError("Candidate no longer contains a <=24px box")
        f, _, g = identity_fields(row)
        why = []
        if row["id"] in ids or f & file_hashes or rgb & pixel_hashes or g & groups:
            why.append("exact_identity_or_source_group_overlap")
        bgr = np.asarray(image)[:, :, ::-1].copy()
        ph, pm = compute_phash_from_bgr(bgr), compute_phash_mirror_from_bgr(bgr)
        close = [{"id": rid, "distance": min_mirror_distance(ph, pm, rh, rm)}
                 for rid, rh, rm in phashes if min_mirror_distance(ph, pm, rh, rm) <= 6]
        if close:
            why.append("perceptual_neighbor_requires_review_not_proven_duplicate")
        if why:
            blocked.append({"source_index": index, "id": row["id"], "reasons": why, "neighbors": close})
            continue
        file_hashes.update(f); pixel_hashes.update(rgb); groups.update(g); ids.add(row["id"])
        phashes.append((row["id"], ph, pm))
        counts = Counter(str(b["class_id"]) for b in annotations)
        small = Counter(str(b["class_id"]) for b in annotations if b["small"])
        all_counts.update(counts); small_counts.update(small)
        admitted.append({**row, "source_index": index, "split": "train",
            "source_image": str(image_path), "source_label": str(label_path),
            "image": f"images/train/{row['id']}.jpg", "label": f"labels/train/{row['id']}.txt",
            "sha256": sha(image_path), "label_sha256": sha(label_path), "rgb_hash": sorted(rgb)[0],
            "rgb_hashes": sorted(rgb), "phash": ph, "phash_mirror": pm,
            "width": image.width, "height": image.height, "class_counts": dict(counts),
            "small_class_counts": dict(small), "accepted": True, "imported": False,
            "annotation_review_status": "COORDINATOR_VISUAL_REVIEWED_NOT_HUMAN_CERTIFIED",
            "hat_count": counts.get("0", 0), "person_count": counts.get("1", 0),
            "gates": {"visual_review": "coordinator_reviewed", "semantic_review": "coordinator_reviewed",
                      "scene_review": "coordinator_reviewed", "near_duplicate": "no_match_under_recorded_checks"},
            "human_reviewed": False, "reviewer": decisions["reviewer"],
            "review_notes": decisions["approval_reason"], "evidence_page": proof["evidence_page"],
            "status": "REVIEWED_TRAIN_SUPPLEMENT_NOT_ACTIVE"})
    output.mkdir(parents=True, exist_ok=False)
    (output/"images/train").mkdir(parents=True)
    (output/"labels/train").mkdir(parents=True)
    for row in admitted:
        for field, original, hash_field in (("image", "source_image", "sha256"), ("label", "source_label", "label_sha256")):
            shutil.copyfile(row[original], output/row[field])
            if sha(output/row[field]) != row[hash_field] or sha(Path(row[original])) != row[hash_field]:
                raise ValueError("Copy/source checksum mismatch")
    write(output/"manifest.json", admitted)
    audit = {"approved_by_visual_review": len(approvals), "admitted": len(admitted),
        "blocked": blocked, "class_boxes_all": dict(all_counts), "class_boxes_small_le24": dict(small_counts),
        "frozen_inputs_before": {str(p): h for p, h in protected.items()},
        "development_exclusions_sha256": sha(development_path),
        "additional_reference_sha256": reference_hashes,
        "review_packet": str(packet),
        "decisions_sha256": sha(decisions_path), "evidence_manifest_sha256": sha(review_path),
        "limitations": ["pHash neighbors are conservative holds, not proof of leakage.",
                        "Reference hashes are from existing manifests; exhaustive geometric scene audit not performed.",
                        "No human certification or model improvement claim."]}
    write(output/"summary.json", {"images": len(admitted), "split": "train", "status": "NOT_ACTIVE",
        "class_boxes_all": dict(all_counts), "class_boxes_small_le24": dict(small_counts),
        "human_reviewed": False, "accuracy": None})
    write(output/"audit.json", audit)
    pilot.mkdir(parents=True, exist_ok=False)
    additions = [{**r, "image": str((output/r["image"]).resolve()), "label": str((output/r["label"]).resolve())} for r in admitted]
    write(pilot/"manifest.json", base_manifest+additions)
    for split in ("val", "test"):
        shutil.copyfile(base/f"{split}_paths.txt", pilot/f"{split}_paths.txt")
    train = (base/"train_paths.txt").read_text(encoding="utf-8").splitlines()
    (pilot/"train_paths.txt").write_text("\n".join(train+[r["image"] for r in additions])+"\n", encoding="utf-8")
    (pilot/"data.yaml").write_text(f"path: {pilot.as_posix()}\ntrain: train_paths.txt\nval: val_paths.txt\ntest: test_paths.txt\nnc: 2\nnames:\n  0: hat\n  1: person\n", encoding="utf-8")
    for p, digest in protected.items():
        if sha(p) != digest:
            raise ValueError(f"Protected input changed: {p}")
    for path, digest in reference_hashes.items():
        if sha(Path(path)) != digest:
            raise ValueError(f"Reference index changed during admission: {path}")
    for split in ("val", "test"):
        if sha(pilot/f"{split}_paths.txt") != protected[base/f"{split}_paths.txt"]:
            raise ValueError("Frozen split not byte-identical")
    write(pilot/"summary.json", {"status": "PILOT_ONLY_NOT_ACTIVE", "base_dataset": str(base),
        "base_manifest_sha256": protected[base/"manifest.json"], "added_train_images": len(admitted),
        "total_manifest_rows": len(base_manifest)+len(admitted), "counts": dict(Counter(r["split"] for r in base_manifest+additions)),
        "frozen_val_test_byte_identical": True, "active_model_unchanged": True,
        "accuracy_improvement": None})
    print(json.dumps({"admitted": len(admitted), "blocked": len(blocked), "all_boxes": dict(all_counts),
        "small_boxes": dict(small_counts), "pilot_total": len(base_manifest)+len(admitted)}, ensure_ascii=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--packet", type=Path, default=PACKET)
    parser.add_argument("--decisions", type=Path)
    args = parser.parse_args()
    stage(args.base.resolve(), args.output.resolve(), args.pilot.resolve(), args.packet.resolve(),
          args.decisions.resolve() if args.decisions else None)


if __name__ == "__main__":
    main()
