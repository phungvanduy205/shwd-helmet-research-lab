"""Verify inherited crop pixels/labels independently before a training experiment."""
from __future__ import annotations

import json
from io import BytesIO
import math
from pathlib import Path

from PIL import Image

from scripts.balanced_training_plan import _validate_label, sha256_file


def _child(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError("Crop paths must be relative")
    candidate = root / relative
    if any(part == ".." for part in Path(relative).parts):
        raise ValueError("Crop path traversal")
    for part in [candidate, *candidate.parents]:
        if part.is_symlink():
            raise ValueError("Crop symlink refused")
        if part == root:
            break
    path = candidate.resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Crop path escapes output")
    return path


def verify_context_crops(directory: Path, dataset: Path, plan: dict) -> dict:
    directory, dataset = Path(directory).resolve(), Path(dataset).resolve()
    if directory.is_relative_to(dataset) or dataset.is_relative_to(directory):
        raise ValueError("Crop output must be separate from source dataset")
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if summary.get("status") == "DERIVED_TRAIN_CANDIDATE_NOT_ACCEPTED":
        return verify_diverse_crops(directory, dataset, plan, summary)
    if summary["datasetManifestSha256"] != plan["datasetManifestSha256"]:
        raise ValueError("Crop dataset provenance mismatch")
    if sha256_file(dataset / "manifest.json") != plan["datasetManifestSha256"]:
        raise ValueError("Source dataset manifest changed")
    source = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    parents = {row["id"]: row for row in source}
    crops = json.loads((directory / "crop-manifest.json").read_text(encoding="utf-8"))
    if not isinstance(crops, list) or not crops:
        raise ValueError("No crop training images")
    if summary["derivedCropImages"] != len(crops) or summary["originalTrainImages"] != len(plan["baseTrainPaths"]):
        raise ValueError("Crop counts disagree")
    seen, paths = set(), []
    counts = {"0": 0, "1": 0}
    for record in crops:
        parent = parents[record["source_id"]]
        if parent["split"] != "train" or parent["id"] in seen:
            raise ValueError("Crop parent is not unique Train-only")
        seen.add(parent["id"])
        if record["source_sha256"] != parent["sha256"] or record["source_label_sha256"] != parent["label_sha256"]:
            raise ValueError("Crop parent hash mismatch")
        if sha256_file(dataset / parent["image"]) != parent["sha256"] or sha256_file(dataset / parent["label"]) != parent["label_sha256"]:
            raise ValueError("Crop source bytes changed")
        image, label = _child(directory, record["image"]), _child(directory, record["label"])
        if image.parent != directory / "images/train" or label.parent != directory / "labels/train" or image.stem != label.stem:
            raise ValueError("Invalid crop Train image/label pair")
        if sha256_file(image) != record["sha256"] or sha256_file(label) != record["label_sha256"]:
            raise ValueError("Crop image/label changed")
        _validate_label(label, record["class_counts"])
        win = record["window"]
        bounds = [win[k] for k in ("x1", "y1", "x2", "y2")]
        if any(type(v) is not int for v in bounds):
            raise ValueError("Crop bounds must be integers")
        x1, y1, x2, y2 = bounds
        side = x2 - x1
        if side != y2 - y1 or side < 128 or max(parent["width"], parent["height"]) / side < 1.3:
            raise ValueError("Crop lacks the required context or enlargement")
        with Image.open(dataset / parent["image"]) as original, Image.open(image) as crop:
            if original.size != (parent["width"], parent["height"]):
                raise ValueError("Parent dimensions disagree")
            if not (0 <= x1 < x2 <= original.width and 0 <= y1 < y2 <= original.height):
                raise ValueError("Crop outside parent")
            expected = original.crop(bounds).convert("RGB")
            if crop.size != expected.size or crop.convert("RGB").tobytes() != expected.tobytes():
                raise ValueError("Crop pixels do not match parent")
        expected_boxes = []
        contains_small_target = False
        for line in (dataset / parent["label"]).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cid, xc, yc, w, h = map(float, line.split())
            ax, ay = xc * parent["width"], yc * parent["height"]
            aw, ah = w * parent["width"], h * parent["height"]
            left, top, right, bottom = ax - aw / 2, ay - ah / 2, ax + aw / 2, ay + ah / 2
            if min(right, x2) - max(left, x1) <= 1e-5 or min(bottom, y2) - max(top, y1) <= 1e-5:
                continue
            if left < x1 - 1e-4 or top < y1 - 1e-4 or right > x2 + 1e-4 or bottom > y2 + 1e-4:
                raise ValueError("Crop cuts an annotated head")
            if min(aw, ah) * 960 / max(parent["width"], parent["height"]) <= 32 + 1e-6:
                contains_small_target = True
            expected_boxes.append([cid, (ax - x1) / (x2 - x1), (ay - y1) / (y2 - y1), aw / (x2 - x1), ah / (y2 - y1)])
        actual = [list(map(float, line.split())) for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not contains_small_target:
            raise ValueError("Crop has no small target")
        if len(expected_boxes) != len(actual) or not expected_boxes:
            raise ValueError("Crop omitted or added head labels")
        for expected_box, actual_box in zip(expected_boxes, actual):
            if any(not math.isclose(a, b, abs_tol=1e-6, rel_tol=0) for a, b in zip(expected_box, actual_box)):
                raise ValueError("Crop label coordinates/class do not match parent")
        for key in counts:
            counts[key] += record["class_counts"][key]
        paths.append(image.as_posix())
    combined = list(plan["baseTrainPaths"]) + paths
    declared = (directory / "train.txt").read_text(encoding="utf-8").splitlines()
    if declared != combined or len(set(combined)) != len(combined):
        raise ValueError("Training list differs from all originals plus validated crops")
    if summary["totalTrainImages"] != len(combined) or summary["classCounts"]["derivedCrops"] != counts:
        raise ValueError("Crop summary totals differ")
    return {"trainPaths": combined, "derivedImages": len(crops), "derivedClassCounts": counts,
            "cropManifestSha256": sha256_file(directory / "crop-manifest.json"),
            "sourceManifestSha256": plan["datasetManifestSha256"],
            "method": "train-only-context-crops; inherited labels; no independent new images"}


def verify_diverse_crops(directory: Path, dataset: Path, plan: dict, summary: dict) -> dict:
    from scripts.build_diverse_context_crops import crop_labels, labels_to_pixels

    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if {k: v for k, v in manifest.items() if k != "records"} != summary:
        raise ValueError("Crop manifest and summary differ")
    if (summary["sourceManifestSha256"] != plan["datasetManifestSha256"]
            or sha256_file(dataset / "manifest.json") != plan["datasetManifestSha256"]
            or Path(summary["sourceDataset"]).resolve() != dataset):
        raise ValueError("Crop source manifest identity differs")
    parents = {r["id"]: r for r in json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))}
    records = manifest["records"]
    if not records or len(records) != summary["derivedCrops"]:
        raise ValueError("Invalid derived crop count")
    from collections import Counter
    totals, parent_counts, group_counts, targets = Counter(), Counter(), Counter(), Counter()
    seen, paths = set(), []
    for record in records:
        parent = parents[record["parent_id"]]
        if parent["split"] != "train" or parent.get("synthetic") or record["split"] != "train":
            raise ValueError("Crop must derive from an original Train-only parent")
        if record["source_group"] != (parent.get("source_group") or parent["id"]):
            raise ValueError("Crop source group differs from parent")
        if any(parent['id'].startswith(prefix) for prefix in summary.get('excludedExtraCropParentPrefixes', [])):
            raise ValueError('Excluded source scene received extra crops')
        rect = record["rectangle"]
        if (len(rect) != 4 or any(type(v) is not int for v in rect)
                or not 0 <= rect[0] < rect[2] <= parent["width"]
                or not 0 <= rect[1] < rect[3] <= parent["height"]):
            raise ValueError("Invalid crop bounds")
        key = parent["id"], tuple(rect)
        if key in seen:
            raise ValueError("Repeated crop rectangle")
        seen.add(key)
        source_image, source_label = _child(dataset, parent["image"]), _child(dataset, parent["label"])
        if (sha256_file(source_image) != parent["sha256"]
                or sha256_file(source_label) != parent["label_sha256"]
                or record["parent_image_sha256"] != parent["sha256"]
                or record["parent_label_sha256"] != parent["label_sha256"]
                or Path(record["parent_image"]).resolve() != source_image
                or Path(record["parent_label"]).resolve() != source_label):
            raise ValueError("Crop parent bytes or provenance changed")
        image, label = _child(directory, record["image"]), _child(directory, record["label"])
        if (image.parent != directory / "images/train" or label.parent != directory / "labels/train"
                or image.stem != label.stem or sha256_file(image) != record["sha256"]
                or sha256_file(label) != record["label_sha256"]):
            raise ValueError("Invalid crop file pair or changed bytes")
        boxes = labels_to_pixels(source_label.read_text(encoding="utf-8"), parent["width"], parent["height"])
        expected = crop_labels(boxes, rect)
        actual = [list(map(float, line.split())) for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(expected) != len(actual) or any(
            len(b) != 5 or any(not math.isclose(a, v, abs_tol=1e-8, rel_tol=0) for a, v in zip(e, b))
            for e, b in zip(expected, actual)
        ):
            raise ValueError("Crop omitted, clipped or altered labels")
        counts = Counter(str(int(row[0])) for row in actual)
        if record["crop_label_counts"] != {str(c): counts[str(c)] for c in (0, 1)}:
            raise ValueError("Crop label counts differ")
        with Image.open(source_image) as original, Image.open(image) as cropped:
            if original.size != (parent["width"], parent["height"]):
                raise ValueError("Source dimensions differ")
            encoded = BytesIO()
            original.convert("RGB").crop(rect).save(encoded, format="JPEG", quality=95)
            encoded.seek(0)
            with Image.open(encoded) as expected_image:
                if cropped.size != expected_image.size or cropped.convert("RGB").tobytes() != expected_image.convert("RGB").tobytes():
                    raise ValueError("Crop pixels do not match parent JPEG derivation")
        target_index = record["target_index"]
        if type(target_index) is not int or not 0 <= target_index < len(boxes):
            raise ValueError("Invalid target index")
        cls, x1, y1, x2, y2 = boxes[target_index]
        before = min(x2-x1, y2-y1)*960/max(parent["width"], parent["height"])
        after = min(x2-x1, y2-y1)*960/max(rect[2]-rect[0], rect[3]-rect[1])
        if (cls != record["target_class"] or not (rect[0] <= x1 < x2 <= rect[2] and rect[1] <= y1 < y2 <= rect[3])
                or not math.isclose(before, record["target_projected_min_side_at_960"], abs_tol=1e-6)
                or not math.isclose(after, record["target_crop_projected_min_side_at_960"], abs_tol=1e-6)
                or before >= summary["maxProjectedTargetSideAt960"]
                or (summary["maxCropProjectedTargetSideAt960"] is not None and after > summary["maxCropProjectedTargetSideAt960"]+1e-6)):
            raise ValueError("Target scale or class claim differs")
        totals.update(counts)
        parent_counts.update([parent["id"]])
        group_counts.update([record["source_group"]])
        targets.update([str(cls)])
        paths.append(image.as_posix())
    ratio = summary["maxFullLabelClassRatio"]
    if (dict(totals) != summary["allCropLabelCounts"] or dict(targets) != summary["targetClassCounts"]
            or targets["0"] != targets["1"]
            or max(parent_counts.values()) > summary["maxCropsPerParent"]
            or max(group_counts.values()) > summary["maxCropsPerInheritedGroup"]
            or (ratio is not None and (min(totals.values()) == 0 or max(totals.values()) > ratio*min(totals.values())+1e-9))):
        raise ValueError("Crop counts, diversity or full-label balance differ")
    combined = [Path(p).resolve().as_posix() for p in plan["baseTrainPaths"]] + paths
    declared = [Path(p).resolve().as_posix() for p in (directory / "train.txt").read_text(encoding="utf-8").splitlines() if p.strip()]
    if declared != combined or len(set(combined)) != len(combined):
        raise ValueError("Training list must preserve all originals plus exactly verified crops")
    return {"trainPaths": combined, "derivedImages": len(records),
            "derivedClassCounts": {str(c): totals[str(c)] for c in (0, 1)},
            "cropManifestSha256": sha256_file(manifest_path),
            "sourceManifestSha256": plan["datasetManifestSha256"],
            "maxTargetSideAt960": summary["maxCropProjectedTargetSideAt960"],
            "maxFullLabelClassRatio": ratio,
            "method": "scale-matched-train-only-context-crops; inherited, not independent images"}
