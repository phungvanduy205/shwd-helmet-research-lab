"""Freeze four visually reviewed extra development scenes, never import or train."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

from scripts.prepare_large_construction_review import min_mirror_distance, source_filename_group
from scripts.render_smallhead_expansion_review import sha

ROOT = Path(__file__).resolve().parents[1]
IDS = ("roboflow_hardhats_v2_valid_1463", "roboflow_hardhats_v2_valid_3479",
       "roboflow_hardhats_v2_valid_3910", "roboflow_hardhats_v2_valid_3745")


def blocked(candidate: dict, references: list[dict]) -> bool:
    hash_keys = ("sha256", "file_sha256", "image_sha256", "rgb_hash", "pixel_sha256", "canonical_pixel_sha256")
    hashes = {candidate.get(k) for k in hash_keys} - {None}
    group = source_filename_group(candidate["source_filename"])
    for reference in references:
        if candidate["id"] == reference.get("id") or hashes & ({reference.get(k) for k in hash_keys} - {None}):
            return True
        if any(group == source_filename_group(reference[k]) for k in ("source_filename", "source_filename_group") if reference.get(k)):
            return True
        if reference.get("phash") and min_mirror_distance(candidate["phash"], candidate["phash_mirror"], reference["phash"], reference.get("phash_mirror")) <= 6:
            return True
    return False


def main():
    packet = ROOT / "docs/model-quality/large-construction1000-review-20261109/records.json"
    paths = [packet, ROOT / "backend/models/active.json",
             ROOT / "datasets/shwd_reviewed_v13_corrected_candidate/manifest.json",
             ROOT / "datasets/shwd_reviewed_v16_append40_candidate/manifest.json",
             ROOT / "docs/model-quality/protected-image-index-with-development-20261108.json",
             ROOT / "docs/model-quality/tiny-hat-intake-audit-20261107/base-image-index.json",
             ROOT / "docs/model-quality/development-image-exclusions.json"]
    # Catalogue reads only: no original Test images or labels are accessed.
    paths.extend(sorted((ROOT / "datasets").glob("shwd_reviewed_v11_smallhead*/manifest.json")))
    protected = {str(p): sha(p) for p in paths}
    references = []
    for path in paths[2:]:
        value = json.loads(path.read_text(encoding="utf-8"))
        references.extend(value if isinstance(value, list) else value["records"])
    records = {r["id"]: r for r in json.loads(packet.read_text(encoding="utf-8"))}
    output = ROOT / "docs/model-quality/p2-extra-scenes-20261110"
    if output.exists():
        raise FileExistsError(output)
    cases = {}
    images = {}
    for item_id in IDS:
        row = records[item_id]
        image = Path(row["image"]).resolve()
        label = Path(row["label"]).resolve()
        if (row["source_split"] != "valid" or not image.is_relative_to(ROOT)
                or not label.is_relative_to(ROOT) or sha(image) != row["file_sha256"]
                or sha(label) != row["actual_label_sha256"] or blocked(row, references)):
            raise ValueError(f"Changed or overlapping scene: {item_id}")
        protected[str(image)] = sha(image)
        protected[str(label)] = sha(label)
        with Image.open(image) as source:
            canvas = source.convert("RGB")
        objects = []
        for index, annotation in enumerate(row["mapped_boxes"], 1):
            cx, cy, w, h = annotation["bbox"]
            box = [(cx - w / 2) * canvas.width, (cy - h / 2) * canvas.height,
                   (cx + w / 2) * canvas.width, (cy + h / 2) * canvas.height]
            objects.append({"id": f"head-{index}", "classId": annotation["class_id"], "box": box})
        cases[item_id] = {"image": str(image.relative_to(ROOT)), "inputSha256": sha(image),
                          "objects": objects, "negativeRegions": [], "exhaustive": False,
                          "review": "Coordinator inspected original pixels. Source boxes retained for reviewed heads only; not human-certified or exhaustive ground truth.",
                          "sourceSplit": "valid", "sourceFilenameGroup": row["source_filename_group"]}
        images[item_id] = canvas
    for path, digest in protected.items():
        if sha(Path(path)) != digest:
            raise ValueError(f"Input changed: {path}")
    output.mkdir()
    annotations = {"scope": "Four additional reviewed development scenes. Not independent Test or global P/R. Do not train on these scenes.",
                   "humanReviewed": False, "keepOutsideTrainValTest": True,
                   "selection": "Explicit scene IDs frozen before P2 candidate inference; source valid only; exact/group and perceptual<=6 reference screening.",
                   "sourceHashes": protected, "cases": cases}
    (output / "reviewed-regions.json").write_text(json.dumps(annotations, indent=2), encoding="utf-8")
    for item_id, canvas in images.items():
        draw = ImageDraw.Draw(canvas)
        for obj in cases[item_id]["objects"]:
            color = "yellow" if obj["classId"] == 0 else "cyan"
            draw.rectangle(obj["box"], outline=color, width=2)
            draw.text((obj["box"][0], max(0, obj["box"][1] - 12)), obj["id"], fill=color)
        canvas.save(output / f"{item_id}-review.png")
    print(json.dumps({"output": str(output), "scenes": len(cases),
                      "reviewedHeads": sum(len(c["objects"]) for c in cases.values())}))


if __name__ == "__main__":
    main()
