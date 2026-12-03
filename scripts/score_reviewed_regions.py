"""Score saved HTTP responses against partial manually reviewed development regions."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "docs/model-quality/construction-regression-20261029"


def compute_sha256(file_path):
    """Compute lowercase SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


def validate_box(box, context="box"):
    """Validate that box has 4 finite positive geometry coordinates [x1, y1, x2, y2]."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError(f"{context} must be a list/tuple of 4 numbers, got: {box}")
    for coord in box:
        if isinstance(coord, bool) or not isinstance(coord, (int, float)) or not math.isfinite(coord):
            raise ValueError(f"{context} contains non-finite or non-numeric coordinate: {box}")
    x1, y1, x2, y2 = [float(c) for c in box]
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"{context} has non-positive width or height (x1={x1}, x2={x2}, y1={y1}, y2={y2}): {box}")
    return [x1, y1, x2, y2]


def validate_class_id(class_id, context="classId"):
    """Validate that classId is strict int 0 or 1."""
    if isinstance(class_id, bool) or not isinstance(class_id, int) or class_id not in (0, 1):
        raise ValueError(f"{context} must be strict int 0 or 1, got: {class_id}")
    return class_id


def iou(a, b):
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return float(intersection / union) if union > 0 else 0.0


def match_objects(objects, detections, threshold=None, require_class=False, iou_threshold=None):
    """Maximum-cardinality one-to-one match; no object or prediction is counted twice."""
    if iou_threshold is not None:
        thresh = iou_threshold
    elif threshold is not None:
        thresh = threshold
    else:
        thresh = 0.3

    if (
        isinstance(thresh, bool)
        or not isinstance(thresh, (int, float))
        or not math.isfinite(thresh)
        or thresh <= 0.0
        or thresh > 1.0
    ):
        raise ValueError(f"iou_threshold must be finite and in (0, 1], got {thresh}")
    thresh = float(thresh)

    for obj in objects:
        validate_box(obj["box"], context="object box")
    for det in detections:
        validate_box(det["box"], context="detection box")

    adjacency = []
    for obj in objects:
        candidates = [index for index, det in enumerate(detections)
                      if iou(obj["box"], det["box"]) >= thresh
                      and (not require_class or obj["classId"] == det["classId"])]
        adjacency.append(sorted(candidates, key=lambda j: -iou(obj["box"], detections[j]["box"])))
    owners = {}

    def augment(index, visited):
        for candidate in adjacency[index]:
            if candidate in visited:
                continue
            visited.add(candidate)
            if candidate not in owners or augment(owners[candidate], visited):
                owners[candidate] = index
                return True
        return False

    for index in range(len(objects)):
        augment(index, set())
    return {objects[index]["id"]: candidate for candidate, index in owners.items()}


def score_case(case, detections, iou_threshold=0.3):
    if (
        isinstance(iou_threshold, bool)
        or not isinstance(iou_threshold, (int, float))
        or not math.isfinite(iou_threshold)
        or iou_threshold <= 0.0
        or iou_threshold > 1.0
    ):
        raise ValueError(f"iou_threshold must be finite and in (0, 1], got {iou_threshold}")
    iou_thresh = float(iou_threshold)

    objects = case.get("objects", [])
    if not isinstance(objects, list):
        raise ValueError("case 'objects' must be a list")

    seen_obj_ids = set()
    for idx, obj in enumerate(objects):
        if not isinstance(obj, dict):
            raise ValueError(f"Object at index {idx} must be a dict")
        obj_id = obj.get("id")
        if obj_id is None:
            raise ValueError(f"Object at index {idx} missing 'id'")
        if obj_id in seen_obj_ids:
            raise ValueError(f"Duplicate object id '{obj_id}' in case")
        seen_obj_ids.add(obj_id)
        validate_class_id(obj.get("classId"), context=f"Object '{obj_id}' classId")
        validate_box(obj.get("box"), context=f"Object '{obj_id}' box")

    neg_regions = case.get("negativeRegions", [])
    if not isinstance(neg_regions, list):
        raise ValueError("case 'negativeRegions' must be a list")

    seen_reg_ids = set()
    for idx, reg in enumerate(neg_regions):
        if not isinstance(reg, dict):
            raise ValueError(f"negativeRegion at index {idx} must be a dict")
        reg_id = reg.get("id")
        if reg_id is None:
            raise ValueError(f"negativeRegion at index {idx} missing 'id'")
        if reg_id in seen_reg_ids:
            raise ValueError(f"Duplicate negativeRegion id '{reg_id}' in case")
        seen_reg_ids.add(reg_id)
        validate_box(reg.get("box"), context=f"negativeRegion '{reg_id}' box")

    if not isinstance(detections, list):
        raise ValueError("detections must be a list")

    for idx, det in enumerate(detections):
        if not isinstance(det, dict):
            raise ValueError(f"Detection at index {idx} must be a dict")
        validate_class_id(det.get("classId"), context=f"Detection {idx} classId")
        validate_box(det.get("box"), context=f"Detection {idx} box")

    located = match_objects(objects, detections, threshold=iou_thresh)
    classified = match_objects(objects, detections, threshold=iou_thresh, require_class=True)
    negative_hits = []
    for index, det in enumerate(detections):
        x1, y1, x2, y2 = det["box"]
        center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        for region in neg_regions:
            a, b, c, d = region["box"]
            if a <= center[0] <= c and b <= center[1] <= d:
                negative_hits.append({"prediction": index, "region": region["id"], "classId": det["classId"]})
    return {
        "reviewedObjects": len(objects),
        "locatedReviewedObjects": len(located),
        "correctlyClassifiedReviewedObjects": len(classified),
        "missedReviewedIds": [obj["id"] for obj in objects if obj["id"] not in located],
        "notCorrectlyClassifiedIds": [obj["id"] for obj in objects if obj["id"] not in classified],
        "negativeRegionHits": negative_hits,
        "exhaustiveAnnotations": bool(case.get("exhaustive", False)),
        "matchingIoU": iou_thresh,
        "matching": f"maximum-cardinality, IoU >= {iou_thresh:.2f}; partial development regions only",
    }


def score_report(input_path, annotations_path, output_path, iou_threshold=0.3):
    """Score an HTTP report against reviewed annotations with strict evidence validation."""
    if (
        isinstance(iou_threshold, bool)
        or not isinstance(iou_threshold, (int, float))
        or not math.isfinite(iou_threshold)
        or iou_threshold <= 0.0
        or iou_threshold > 1.0
    ):
        raise ValueError(f"iou_threshold must be finite and in (0, 1], got {iou_threshold}")
    iou_thresh = float(iou_threshold)

    in_path = Path(input_path).resolve()
    ann_path = Path(annotations_path).resolve()
    out_path = Path(output_path).resolve()

    if not in_path.is_file():
        raise FileNotFoundError(f"Input report file not found: {in_path}")
    if not ann_path.is_file():
        raise FileNotFoundError(f"Annotations file not found: {ann_path}")

    if out_path == in_path:
        raise ValueError(f"Output path cannot overwrite input report: {out_path}")
    if out_path == ann_path:
        raise ValueError(f"Output path cannot overwrite annotations file: {out_path}")

    if out_path.exists():
        raise FileExistsError(f"Output file already exists: {out_path}")

    if in_path.is_symlink() or ann_path.is_symlink() or out_path.is_symlink():
        raise ValueError("Symlinks are not permitted")

    try:
        with open(ann_path, "r", encoding="utf-8") as f:
            annotations = json.load(f)
    except Exception as e:
        raise ValueError(f"Failed to parse annotations JSON: {e}")

    try:
        with open(in_path, "r", encoding="utf-8") as f:
            source = json.load(f)
    except Exception as e:
        raise ValueError(f"Failed to parse input report JSON: {e}")

    if not isinstance(annotations, dict):
        raise ValueError("Annotations must be a JSON object")

    if "scope" not in annotations or not isinstance(annotations["scope"], str):
        raise ValueError("Annotations must contain a string 'scope'")

    cases = annotations.get("cases")
    if not isinstance(cases, dict):
        raise ValueError("Annotations must contain a 'cases' object")

    for case_key, case_data in cases.items():
        if not isinstance(case_data, dict):
            raise ValueError(f"Case '{case_key}' must be an object")
        if "image" not in case_data or not isinstance(case_data["image"], str):
            raise ValueError(f"Case '{case_key}' missing valid 'image' string")
        if "exhaustive" not in case_data or not isinstance(case_data["exhaustive"], bool):
            raise ValueError(f"Case '{case_key}' missing valid 'exhaustive' boolean")

        objects = case_data.get("objects", [])
        if not isinstance(objects, list):
            raise ValueError(f"Case '{case_key}' 'objects' must be a list")
        seen_obj_ids = set()
        for idx, obj in enumerate(objects):
            if not isinstance(obj, dict):
                raise ValueError(f"Case '{case_key}' object {idx} is not an object")
            oid = obj.get("id")
            if oid is None:
                raise ValueError(f"Case '{case_key}' object {idx} missing 'id'")
            if oid in seen_obj_ids:
                raise ValueError(f"Duplicate object id '{oid}' in case '{case_key}'")
            seen_obj_ids.add(oid)
            validate_class_id(obj.get("classId"), context=f"Case '{case_key}' object '{oid}' classId")
            validate_box(obj.get("box"), context=f"Case '{case_key}' object '{oid}' box")

        neg_regions = case_data.get("negativeRegions", [])
        if not isinstance(neg_regions, list):
            raise ValueError(f"Case '{case_key}' 'negativeRegions' must be a list")
        seen_reg_ids = set()
        for idx, reg in enumerate(neg_regions):
            if not isinstance(reg, dict):
                raise ValueError(f"Case '{case_key}' negativeRegion {idx} is not an object")
            rid = reg.get("id")
            if rid is None:
                raise ValueError(f"Case '{case_key}' negativeRegion {idx} missing 'id'")
            if rid in seen_reg_ids:
                raise ValueError(f"Duplicate negativeRegion id '{rid}' in case '{case_key}'")
            seen_reg_ids.add(rid)
            validate_box(reg.get("box"), context=f"Case '{case_key}' negativeRegion '{rid}' box")

    if not isinstance(source, dict):
        raise ValueError("Input report must be a JSON object")

    raw_rows = source.get("rows")
    if not isinstance(raw_rows, list):
        raise ValueError("Input report must contain a 'rows' list")

    if len(raw_rows) == 0:
        raise ValueError("Input report rows list is empty; no rows to score")

    seen_case_models = set()
    scored_rows = []
    failed_rows = []

    for row_idx, row in enumerate(raw_rows):
        if not isinstance(row, dict):
            raise ValueError(f"Report row {row_idx} is not an object")
        if not row:
            raise ValueError(f"Report row {row_idx} is an empty object")

        case_key = row.get("case")
        if not isinstance(case_key, str) or not case_key:
            raise ValueError(f"Report row {row_idx} missing valid 'case' name")

        model_name = row.get("model")
        if not isinstance(model_name, str) or not model_name:
            raise ValueError(f"Report row {row_idx} missing valid 'model' name")

        pair = (case_key, model_name)
        if pair in seen_case_models:
            raise ValueError(f"Duplicate case and model row: case='{case_key}', model='{model_name}'")
        seen_case_models.add(pair)

        if case_key not in cases:
            raise ValueError(f"Report row {row_idx} references unknown case key: '{case_key}'")

        case = cases[case_key]
        status = row.get("status", 200)
        if isinstance(status, bool) or not isinstance(status, int):
            raise ValueError(f"Report row {row_idx} has invalid status: {status}")

        if status != 200:
            err_msg = row.get("error") or (row.get("response") or {}).get("error") or f"HTTP status {status}"
            failed_entry = {
                "case": case_key,
                "model": model_name,
                "status": status,
                "error": err_msg,
                "scored": False,
            }
            failed_rows.append(failed_entry)
            scored_rows.append(failed_entry)
            continue

        # Successful row (status == 200)
        raw_img_path = Path(case["image"])
        if raw_img_path.is_absolute():
            resolved_img = raw_img_path.resolve()
        else:
            resolved_img = (ROOT / raw_img_path).resolve()

        try:
            resolved_img.relative_to(ROOT.resolve())
        except ValueError:
            raise ValueError(f"Image path is not workspace-local: {case['image']}")

        if resolved_img.is_symlink():
            raise ValueError(f"Image path cannot be a symlink: {resolved_img}")
        if not resolved_img.is_file():
            raise FileNotFoundError(f"Reviewed image file not found: {resolved_img}")

        actual_image_sha = hashlib.sha256(resolved_img.read_bytes()).hexdigest().lower()

        row_sha = row.get("inputSha256")
        if not row_sha or not isinstance(row_sha, str):
            raise ValueError(f"Row {row_idx} for case '{case_key}' lacks inputSha256; cannot prove reviewed image identity")
        if row_sha.lower() != actual_image_sha:
            raise ValueError(
                f"Row {row_idx} inputSha256 ({row_sha}) does not match reviewed image SHA ({actual_image_sha}) for case '{case_key}'"
            )

        ann_sha = case.get("inputSha256")
        if ann_sha is not None:
            if not isinstance(ann_sha, str) or ann_sha.lower() != actual_image_sha:
                raise ValueError(
                    f"Annotation inputSha256 ({ann_sha}) does not match reviewed image SHA ({actual_image_sha}) for case '{case_key}'"
                )

        resp = row.get("response")
        if not isinstance(resp, dict):
            raise ValueError(f"Successful row {row_idx} for case '{case_key}' missing response object")

        counts = resp.get("counts")
        if not isinstance(counts, dict):
            raise ValueError(f"Successful row {row_idx} for case '{case_key}' missing response counts dict")

        detections = resp.get("detections")
        if not isinstance(detections, list):
            raise ValueError(f"Successful row {row_idx} for case '{case_key}' missing response detections list")

        for d_idx, det in enumerate(detections):
            if not isinstance(det, dict):
                raise ValueError(f"Detection {d_idx} in row {row_idx} is not an object")
            validate_class_id(det.get("classId"), context=f"Detection {d_idx} classId in row {row_idx}")
            validate_box(det.get("box"), context=f"Detection {d_idx} box in row {row_idx}")

        scored_case_res = score_case(case, detections, iou_threshold=iou_thresh)
        scored_entry = {
            "case": case_key,
            "model": model_name,
            "status": 200,
            "inputSha256": actual_image_sha,
            "counts": counts,
            **scored_case_res,
        }
        scored_rows.append(scored_entry)

    successful_count = sum(1 for r in scored_rows if r.get("status") == 200 and r.get("reviewedObjects") is not None)
    if successful_count == 0:
        raise ValueError("Refuse: no successful rows were found to score")

    report = {
        "scope": annotations["scope"],
        "annotationPolicy": annotations.get("annotationPolicy", None),
        "matchingIoU": iou_thresh,
        "matching": f"maximum-cardinality, IoU >= {iou_thresh:.2f}; partial development regions only",
        "annotationPath": str(ann_path),
        "annotationSha256": compute_sha256(ann_path),
        "inputReportPath": str(in_path),
        "inputReportSha256": compute_sha256(in_path),
        "source": in_path.name,
        "rows": scored_rows,
    }
    if failed_rows:
        report["failedRows"] = failed_rows

    out_path.parent.mkdir(parents=True, exist_ok=False if not out_path.parent.exists() else True)
    tmp_out = out_path.with_name(f"{out_path.name}.tmp")
    tmp_out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    tmp_out.replace(out_path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Path to HTTP report JSON")
    parser.add_argument("--output", type=Path, required=True, help="Path to output scored JSON")
    parser.add_argument(
        "--annotations",
        type=Path,
        default=DIRECTORY / "reviewed-regions.json",
        help="Path to reviewed regions annotations JSON (default: docs/.../reviewed-regions.json)",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.30,
        help="IoU threshold for matching (default: 0.30)",
    )
    args = parser.parse_args()
    report = score_report(
        input_path=args.input,
        annotations_path=args.annotations,
        output_path=args.output,
        iou_threshold=args.iou,
    )
    for row in report["rows"]:
        if row.get("status", 200) == 200 and "locatedReviewedObjects" in row:
            print(
                row["case"],
                row["model"],
                "located",
                row["locatedReviewedObjects"],
                "correct class",
                row["correctlyClassifiedReviewedObjects"],
                "/",
                row["reviewedObjects"],
                "negative hits",
                len(row["negativeRegionHits"]),
            )
        else:
            print(row["case"], row["model"], "FAILED:", row.get("error", "unscored"))


if __name__ == "__main__":
    main()

