"""Build a separate, unaccepted Train-only crop candidate with complete heads."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

from PIL import Image


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def labels_to_pixels(text, width, height):
    boxes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5 or parts[0] not in ("0", "1"):
            raise ValueError("Expected only hat/person YOLO labels")
        x, y, w, h = map(float, parts[1:])
        if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
            raise ValueError("Invalid label geometry")
        x1, y1, x2, y2 = x-w/2, y-h/2, x+w/2, y+h/2
        if min(x1, y1) < -1e-6 or max(x2, y2) > 1+1e-6:
            raise ValueError("Box outside image")
        boxes.append((int(parts[0]), max(0, x1)*width, max(0, y1)*height,
                      min(1, x2)*width, min(1, y2)*height))
    return boxes


def enclosing_crop(boxes, target, width, height, *, margin=2, max_area_fraction=.8,
                   min_context_fraction=.2):
    """Expand integer crop edges until every intersecting head is wholly visible."""
    _, x1, y1, x2, y2 = boxes[target]
    context = max(x2-x1, y2-y1)*3.5
    if not 0 < min_context_fraction <= .8:
        raise ValueError("Context fraction must be in (0, .8]")
    crop_w = min(width*.8, max(width*min_context_fraction, context))
    crop_h = min(height*.8, max(height*min_context_fraction, context))
    left = max(0, min(width-crop_w, (x1+x2-crop_w)/2))
    top = max(0, min(height-crop_h, (y1+y2-crop_h)/2))
    rect = (math.floor(left), math.floor(top), math.ceil(left+crop_w), math.ceil(top+crop_h))
    for _ in range(len(boxes)+2):
        left, top, right, bottom = rect
        if (right-left)*(bottom-top) > width*height*max_area_fraction:
            return None
        expanded = [left, top, right, bottom]
        for _, bx1, by1, bx2, by2 in boxes:
            if min(right, bx2) <= max(left, bx1) or min(bottom, by2) <= max(top, by1):
                continue
            if bx1 < left or by1 < top or bx2 > right or by2 > bottom:
                expanded = [min(expanded[0], max(0, math.floor(bx1)-margin)),
                            min(expanded[1], max(0, math.floor(by1)-margin)),
                            max(expanded[2], min(width, math.ceil(bx2)+margin)),
                            max(expanded[3], min(height, math.ceil(by2)+margin))]
        new_rect = tuple(expanded)
        if new_rect == rect:
            return rect
        rect = new_rect
    raise RuntimeError("Crop boundary expansion did not converge")


def crop_labels(boxes, rect):
    left, top, right, bottom = rect
    width, height = right-left, bottom-top
    if min(width, height) <= 0:
        raise ValueError("Invalid crop rectangle")
    rows = []
    for cls, x1, y1, x2, y2 in boxes:
        if min(right, x2) <= max(left, x1) or min(bottom, y2) <= max(top, y1):
            continue
        if x1 < left or y1 < top or x2 > right or y2 > bottom:
            raise ValueError("Refusing to label a partially clipped head")
        rows.append((cls, ((x1+x2)/2-left)/width, ((y1+y2)/2-top)/height,
                     (x2-x1)/width, (y2-y1)/height))
    return rows


def stable_key(seed, *parts):
    return hashlib.sha256((str(seed)+":"+":".join(map(str, parts))).encode()).hexdigest()


def select_diverse(proposals, limit, per_parent=3, per_group=12, seed=42,
                   max_label_ratio=None):
    if min(limit, per_parent, per_group) < 1:
        raise ValueError("Selection limits must be positive")
    if max_label_ratio is not None:
        return select_label_balanced(proposals, limit, per_parent, per_group, seed, max_label_ratio)
    queues = {cls: sorted((p for p in proposals if p["target_class"] == cls),
                         key=lambda p: stable_key(seed, p["parent_id"], p["target_index"])) for cls in (0, 1)}
    parent_count, group_count, class_count = Counter(), Counter(), Counter()
    class_quota = {0: limit//2, 1: limit//2}
    used_rects, selected = set(), []
    # The first pass gives each eligible parent at most one crop before repeats.
    for allowance in range(1, per_parent+1):
        pending = {cls: list(queues[cls]) for cls in (0, 1)}
        positions = {0: 0, 1: 0}
        while len(selected) < limit:
            progressed = False
            for cls in (0, 1):
                if class_count[cls] >= class_quota[cls]:
                    continue
                while positions[cls] < len(pending[cls]):
                    proposal = pending[cls][positions[cls]]
                    positions[cls] += 1
                    parent, group = proposal["parent_id"], proposal["source_group"]
                    key = (parent, tuple(proposal["rectangle"]))
                    if key in used_rects or parent_count[parent] >= allowance or group_count[group] >= per_group:
                        continue
                    selected.append(proposal)
                    used_rects.add(key)
                    parent_count[parent] += 1
                    group_count[group] += 1
                    class_count[cls] += 1
                    progressed = True
                    break
                if len(selected) >= limit:
                    break
            if not progressed:
                break
        if len(selected) >= limit:
            break
    # Never fill a missing minority quota with majority-only crops.
    balanced_count = min(class_count[0], class_count[1])
    kept = Counter()
    balanced = []
    for proposal in selected:
        cls = proposal["target_class"]
        if kept[cls] < balanced_count:
            kept[cls] += 1
            balanced.append(proposal)
    return balanced


def select_label_balanced(proposals, limit, per_parent, per_group, seed, ratio):
    """Select whole target-class pairs; trimming cannot undo label balance."""
    if (isinstance(ratio, bool) or not isinstance(ratio, (int, float))
            or not math.isfinite(ratio) or ratio < 1):
        raise ValueError("Label ratio must be finite and at least one")
    for proposal in proposals:
        counts = proposal.get("crop_label_counts")
        if (not isinstance(counts, dict) or set(counts) != {"0", "1"}
                or any(type(v) is not int or v < 0 for v in counts.values())
                or sum(counts.values()) < 1):
            raise ValueError("Full-label balance requires non-negative crop_label_counts for both classes")
    queues = {cls: sorted((p for p in proposals if p["target_class"] == cls),
                         key=lambda p: stable_key(seed, p["parent_id"], p["target_index"]))
              for cls in (0, 1)}
    parents, groups, totals = Counter(), Counter(), Counter()
    used, selected = set(), []
    for allowance in range(1, per_parent + 1):
        for hat in queues[0]:
            if len(selected) + 2 > limit:
                return selected
            hat_key = (hat["parent_id"], tuple(hat["rectangle"]))
            if (hat_key in used or parents[hat["parent_id"]] >= allowance
                    or groups[hat["source_group"]] >= per_group):
                continue
            for person in queues[1]:
                person_key = (person["parent_id"], tuple(person["rectangle"]))
                if person_key in used or person_key == hat_key:
                    continue
                new_parents = Counter(p["parent_id"] for p in (hat, person))
                new_groups = Counter(p["source_group"] for p in (hat, person))
                if (any(parents[k] + v > allowance for k, v in new_parents.items())
                        or any(groups[k] + v > per_group for k, v in new_groups.items())):
                    continue
                proposed = totals + Counter(hat["crop_label_counts"]) + Counter(person["crop_label_counts"])
                if (not min(proposed["0"], proposed["1"])
                        or max(proposed.values()) > ratio * min(proposed.values()) + 1e-9):
                    continue
                selected.extend((hat, person))
                used.update((hat_key, person_key))
                parents.update(new_parents)
                groups.update(new_groups)
                totals = proposed
                break
    return selected


def contained(root, relative):
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError("Unsafe manifest path")
    return path


def build(dataset, output, *, max_crops=4000, per_parent=3, per_group=12, seed=42, max_projected=38.,
          proposal_targets_per_class=6, max_label_ratio=None, min_context_fraction=.2,
          max_crop_projected=None, exclude_parent_prefixes=()):
    dataset, output = dataset.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError("Refusing to replace a crop dataset")
    if dataset == output or dataset in output.parents or output in dataset.parents:
        raise ValueError("Candidate and source dataset must not overlap")
    if (not (0 < max_projected < 960) or min(max_crops, per_parent, per_group, proposal_targets_per_class) < 1
            or not 0 < min_context_fraction <= .8
            or (max_crop_projected is not None and not 0 < max_crop_projected < 960)):
        raise ValueError("Invalid crop configuration")
    manifest_path = dataset / "manifest.json"
    manifest_sha = sha256(manifest_path)
    original_rows = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if not isinstance(original_rows, list):
        raise ValueError("Expected an original-image manifest array")
    seen = set()
    for row in original_rows:
        if row["id"] in seen or row["split"] not in ("train", "val", "test"):
            raise ValueError("Source must have unique image IDs and explicit splits")
        if row.get("synthetic") and row["split"] != "train":
            raise ValueError("Synthetic images are not allowed in frozen Val/Test")
        seen.add(row["id"])
    train = sorted((r for r in original_rows if r["split"] == "train"), key=lambda row: row["id"])
    parents, proposals, skips = {}, [], Counter()
    for index, row in enumerate(train):
        image, label = contained(dataset, row["image"]), contained(dataset, row["label"])
        if image.parent != dataset/"images"/"train" or label.parent != dataset/"labels"/"train":
            raise ValueError("Train record points outside the Train directories")
        if sha256(image) != row["sha256"] or sha256(label) != row["label_sha256"]:
            raise ValueError("Source image or label changed")
        with Image.open(image) as im:
            width, height = im.size
        if (width, height) != (row["width"], row["height"]):
            raise ValueError("Source image dimensions changed")
        boxes = labels_to_pixels(label.read_text(encoding="utf-8"), width, height)
        parents[row["id"]] = (row, image, label, boxes)
        if row.get("synthetic"):
            skips["synthetic-parent-not-cropped-again"] += 1
            continue
        if any(row["id"].startswith(prefix) for prefix in exclude_parent_prefixes):
            skips["excluded-extra-crop-scene-prefix"] += 1
            continue
        targets = defaultdict(list)
        for target, (cls, x1, y1, x2, y2) in enumerate(boxes):
            projected = min(x2-x1, y2-y1)*960/max(width, height)
            if projected < max_projected:
                targets[cls].append((target, projected))
        for cls, pool in targets.items():
            pool.sort(key=lambda t: (t[1] >= 16, stable_key(seed, row["id"], t[0])))
            for target, projected in pool[:proposal_targets_per_class]:
                rectangle = enclosing_crop(boxes, target, width, height,
                                           min_context_fraction=min_context_fraction)
                if rectangle is None:
                    skips["context-expansion-too-large"] += 1
                    continue
                labels = crop_labels(boxes, rectangle)
                if not labels:
                    raise RuntimeError("Target disappeared from crop")
                projected_after = projected * max(width, height) / max(
                    rectangle[2]-rectangle[0], rectangle[3]-rectangle[1])
                if max_crop_projected is not None and projected_after > max_crop_projected:
                    skips["target-after-crop-too-large"] += 1
                    continue
                counts = Counter(str(item[0]) for item in labels)
                proposals.append({"parent_id": row["id"], "source_group": row.get("source_group") or row["id"],
                                  "target_index": target, "target_class": cls, "rectangle": rectangle,
                                  "target_projected_min_side_at_960": projected,
                                  "target_crop_projected_min_side_at_960": projected_after,
                                  "crop_label_counts": {str(cls): counts[str(cls)] for cls in (0, 1)}})
        if (index+1) % 1000 == 0:
            print(json.dumps({"verifiedTrainParents": index+1, "validCropProposals": len(proposals)}), flush=True)
    selected = select_diverse(proposals, max_crops, per_parent, per_group, seed, max_label_ratio)
    if not selected:
        raise ValueError("No valid crops; no output was created")
    if sha256(manifest_path) != manifest_sha:
        raise RuntimeError("Source manifest changed")
    (output/"images"/"train").mkdir(parents=True)
    (output/"labels"/"train").mkdir(parents=True)
    records, label_counts = [], Counter()
    for index, proposal in enumerate(selected):
        row, image, label, boxes = parents[proposal["parent_id"]]
        if sha256(image) != row["sha256"] or sha256(label) != row["label_sha256"]:
            raise RuntimeError("Source changed while building crops")
        rectangle = proposal["rectangle"]
        rows = crop_labels(boxes, rectangle)
        name = f"context_{index:05d}"
        image_out, label_out = output/"images"/"train"/(name+".jpg"), output/"labels"/"train"/(name+".txt")
        with Image.open(image) as im:
            im.convert("RGB").crop(rectangle).save(image_out, quality=95)
        label_out.write_bytes(("\n".join(f"{cls} {x:.10f} {y:.10f} {w:.10f} {h:.10f}" for cls,x,y,w,h in rows)+"\n").encode("utf-8"))
        label_counts.update(str(row[0]) for row in rows)
        records.append({**proposal, "id": name, "split": "train", "synthetic": True,
                        "parent_image": str(image), "parent_label": str(label), "parent_image_sha256": row["sha256"],
                        "parent_label_sha256": row["label_sha256"], "image": f"images/train/{name}.jpg",
                        "label": f"labels/train/{name}.txt", "sha256": sha256(image_out), "label_sha256": sha256(label_out),
                        "visible_head_fraction": 1.0, "source_group_is_inherited_not_verified_scene_identity": True})
    summary = {"status": "DERIVED_TRAIN_CANDIDATE_NOT_ACCEPTED", "sourceManifestSha256": manifest_sha,
               "sourceDataset": str(dataset), "seed": seed, "maxProjectedTargetSideAt960": max_projected,
               "sourceTrainImages": len(train), "sourceTrainOriginalImages": sum(not r.get("synthetic") for r in train),
               "sourceTrainExistingSyntheticImages": sum(bool(r.get("synthetic")) for r in train),
               "derivedCrops": len(records), "newIndependentImages": 0,
               "uniqueParents": len({r["parent_id"] for r in records}), "uniqueInheritedGroups": len({r["source_group"] for r in records}),
               "maxCropsPerParent": per_parent, "maxCropsPerInheritedGroup": per_group,
               "targetClassSelection": "equal quotas, no majority backfill; parent diversity within quotas",
               "requestedCropLimit": max_crops,
               "minContextFraction": min_context_fraction,
               "maxCropProjectedTargetSideAt960": max_crop_projected,
               "maxFullLabelClassRatio": max_label_ratio,
               "excludedExtraCropParentPrefixes": list(exclude_parent_prefixes),
               "targetClassCounts": dict(Counter(str(r["target_class"]) for r in records)),
               "allCropLabelCounts": dict(label_counts), "validProposals": len(proposals), "skipped": dict(skips),
               "limits": ["No inference or quality improvement has been measured.",
                          "Source labels are inherited; geometric correctness does not establish semantic correctness.",
                          "Inherited source groups do not prove scene/video independence.",
                          "Original training labels are not rebalanced; the optional ratio controls derived labels only."]}
    source_train = [str(contained(dataset, row["image"])) for row in train]
    (output/"train.txt").write_bytes(("\n".join(source_train+[str(output/r["image"]) for r in records])+"\n").encode("utf-8"))
    configuration = {"path": output.as_posix(), "train": "train.txt", "val": (dataset/"images"/"val").as_posix(),
                     "test": (dataset/"images"/"test").as_posix(), "names": {0: "hat", 1: "person"}}
    # JSON is a YAML subset; Ultralytics can read this without another serializer.
    (output/"data.yaml").write_text(json.dumps(configuration, indent=2)+"\n", encoding="utf-8")
    (output/"manifest.json").write_text(json.dumps({**summary, "records": records}, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    (output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    if sha256(manifest_path) != manifest_sha:
        raise RuntimeError("Source manifest changed while crops were generated")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-crops", type=int, default=4000)
    parser.add_argument("--per-parent", type=int, default=3)
    parser.add_argument("--per-group", type=int, default=12)
    parser.add_argument("--max-projected", type=float, default=38.)
    parser.add_argument("--min-context-fraction", type=float, default=.2)
    parser.add_argument("--max-crop-projected", type=float)
    parser.add_argument("--max-label-ratio", type=float)
    parser.add_argument("--exclude-parent-prefix", action='append', default=[])
    args = parser.parse_args()
    print(json.dumps(build(args.dataset, args.output, max_crops=args.max_crops, per_parent=args.per_parent,
                           per_group=args.per_group, max_projected=args.max_projected,
                           min_context_fraction=args.min_context_fraction,
                           max_crop_projected=args.max_crop_projected,
                           max_label_ratio=args.max_label_ratio,
                           exclude_parent_prefixes=args.exclude_parent_prefix), indent=2))


if __name__ == "__main__":
    main()
