"""Validation and lineage verification for training-only semantic label revisions."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

HEX64_PATTERN = re.compile(r"^[0-9a-f]{64}$")
LABEL_LINE_PATTERN = re.compile(r"^(\s*)(\d+)(\s+.*)$", re.DOTALL)


def sha256_file(path: str | Path) -> str:
    """Compute sha256 hex digest of a file in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _validate_hex64(value: object, field_name: str) -> str:
    if type(value) is not str or not HEX64_PATTERN.match(value):
        raise ValueError(f"{field_name} must be a 64-character lowercase hex string")
    return value


def _validate_strict_int(value: object, field_name: str, min_val: int | None = None) -> int:
    if type(value) is not int:
        raise TypeError(f"{field_name} must be a strict int, got {type(value).__name__}")
    if min_val is not None and value < min_val:
        raise ValueError(f"{field_name} must be >= {min_val}, got {value}")
    return value


def _validate_strict_bool(value: object, field_name: str, expected: bool | None = None) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{field_name} must be a strict bool, got {type(value).__name__}")
    if expected is not None and value is not expected:
        raise ValueError(f"{field_name} must be {expected}, got {value}")
    return value


def is_symlink_or_junction(p: Path) -> bool:
    """Check if p is a symlink or junction without following target."""
    try:
        if p.is_symlink():
            return True
        is_junc = getattr(p, "is_junction", None)
        if callable(is_junc) and is_junc():
            return True
        import os
        os_is_junc = getattr(os.path, "isjunction", None)
        if callable(os_is_junc) and os_is_junc(str(p)):
            return True
    except (OSError, PermissionError, ValueError):
        pass
    return False


def validate_training_dataset(
    dataset: Path | str,
    baseline_dataset: Path | str,
    _seen: tuple[Path, ...] = (),
) -> dict:
    """Validate a candidate training dataset revision against the frozen baseline.

    Enforces:
    - Candidate is located under the same datasets root in a separate directory.
    - No symlinks or junctions.
    - Manifests have identical unique IDs, image bytes hashes, image paths, splits, and groups.
    - Val and Test splits are 100% identical in manifest declarations and label bytes.
    - Train split allows ONLY explicitly reviewed class-token changes tied to exact source hashes.
    - Exact bounding box tokens and whitespace preserved (no bbox drift).
    - Unchanged train labels have identical hashes.
    - Returns concise lineage metadata without huge path lists.
    """
    raw_dataset = Path(dataset)
    raw_lexical = raw_dataset if raw_dataset.is_absolute() else raw_dataset.absolute()
    curr: Path | None = raw_lexical
    visited_ancestors: set[Path] = set()
    while curr is not None and curr not in visited_ancestors:
        visited_ancestors.add(curr)
        if is_symlink_or_junction(curr):
            raise ValueError(f"Symlink or junction path rejected: {curr}")
        parent = curr.parent
        if parent == curr:
            break
        curr = parent

    dataset_path = raw_dataset.resolve()
    baseline_path = Path(baseline_dataset).resolve()

    if len(_seen) >= 4:
        raise ValueError(f"Lineage validation depth exceeded max 4: {dataset_path}")
    if dataset_path in _seen:
        raise ValueError(f"Lineage cycle detected: {dataset_path}")
    _seen = _seen + (dataset_path,)

    if not baseline_path.is_dir():
        raise FileNotFoundError(f"Baseline dataset directory not found: {baseline_path}")
    baseline_manifest_path = baseline_path / "manifest.json"
    if not baseline_manifest_path.is_file():
        raise FileNotFoundError(f"Baseline manifest not found: {baseline_manifest_path}")

    baseline_manifest_sha = sha256_file(baseline_manifest_path)

    # 1. Default baseline path accepted directly
    if dataset_path == baseline_path:
        return {
            "datasetRoot": str(dataset_path),
            "baselineRoot": str(baseline_path),
            "isBaseline": True,
            "baselineManifestSha256": baseline_manifest_sha,
            "candidateManifestSha256": baseline_manifest_sha,
            "reviewPatchSha256": None,
            "changedTrainImagesCount": 0,
            "changedBoxesCount": 0,
            "classTransitions": {"0_to_1": 0, "1_to_0": 0},
        }

    # 2. Workspace location and separation checks
    datasets_root = baseline_path.parent.resolve()
    if not dataset_path.is_relative_to(datasets_root) or dataset_path == datasets_root:
        raise ValueError(f"Candidate dataset must be located under workspace datasets root: {datasets_root}")
    if dataset_path.is_relative_to(baseline_path) or baseline_path.is_relative_to(dataset_path):
        raise ValueError("Candidate dataset must be a separate directory from baseline")

    # Symlink / junction check
    for p in [dataset_path, *dataset_path.parents]:
        if is_symlink_or_junction(p):
            raise ValueError(f"Symlink or junction path rejected: {p}")
        if p == datasets_root:
            break

    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Candidate dataset directory not found: {dataset_path}")

    # Early dispatch for revision kinds (e.g. train_image_geometry_v1)
    summary_path = dataset_path / "revision-summary.json"
    if summary_path.is_file():
        try:
            summary_raw = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Malformed revision-summary.json: {exc}") from exc

        if type(summary_raw) is not dict:
            raise TypeError("revision-summary.json root must be a JSON object")

        revision_kind = summary_raw.get("revision_kind")
        if revision_kind == "train_image_geometry_v1":
            from scripts.prepare_train_image_revision import validate_train_image_revision
            return validate_train_image_revision(
                dataset_path=dataset_path,
                baseline_path=baseline_path,
                summary=summary_raw,
                _seen=_seen,
            )
        elif revision_kind is not None:
            raise ValueError(f"Unknown revision_kind disallowed: {revision_kind!r}")

    # 3. Required candidate provenance files (for semantic revisions)
    manifest_path = dataset_path / "manifest.json"
    changes_path = dataset_path / "review-changes.json"

    for req_file in (manifest_path, summary_path, changes_path):
        if not req_file.is_file():
            raise FileNotFoundError(f"Required candidate file missing: {req_file}")

    candidate_manifest_sha = sha256_file(manifest_path)

    # 4. Validate revision-summary.json
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Malformed revision-summary.json: {exc}") from exc

    if type(summary) is not dict:
        raise TypeError("revision-summary.json root must be a JSON object")

    _validate_strict_bool(summary.get("candidate"), "revision-summary.candidate", True)
    _validate_strict_bool(summary.get("source_untouched"), "revision-summary.source_untouched", True)
    _validate_strict_bool(
        summary.get("untouched_val_test_label_hashes"),
        "revision-summary.untouched_val_test_label_hashes",
        True,
    )

    summary_source_sha = _validate_hex64(
        summary.get("source_manifest_sha256"), "revision-summary.source_manifest_sha256"
    )
    if summary_source_sha != baseline_manifest_sha:
        raise ValueError("Candidate summary source_manifest_sha256 does not match actual baseline manifest SHA")

    review_patch_sha = _validate_hex64(
        summary.get("review_patch_sha256"), "revision-summary.review_patch_sha256"
    )

    changed_images_count = _validate_strict_int(
        summary.get("changed_train_images_count"), "revision-summary.changed_train_images_count", min_val=1
    )
    changed_boxes_count = _validate_strict_int(
        summary.get("changed_boxes_count"), "revision-summary.changed_boxes_count", min_val=1
    )

    transitions = summary.get("class_transitions")
    if type(transitions) is not dict or set(transitions.keys()) != {"0_to_1", "1_to_0"}:
        raise ValueError("revision-summary class_transitions must have keys '0_to_1' and '1_to_0'")
    t_01 = _validate_strict_int(transitions.get("0_to_1"), "class_transitions.0_to_1", min_val=0)
    t_10 = _validate_strict_int(transitions.get("1_to_0"), "class_transitions.1_to_0", min_val=0)
    if t_01 + t_10 != changed_boxes_count:
        raise ValueError(f"Sum of class transitions ({t_01 + t_10}) != changed_boxes_count ({changed_boxes_count})")

    # 5. Validate review-changes.json
    try:
        changes_data = json.loads(changes_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Malformed review-changes.json: {exc}") from exc

    if type(changes_data) is not dict:
        raise TypeError("review-changes.json root must be a JSON object")

    changes_source_sha = _validate_hex64(
        changes_data.get("sourceManifestSha256"), "review-changes.sourceManifestSha256"
    )
    if changes_source_sha != baseline_manifest_sha:
        raise ValueError("review-changes sourceManifestSha256 does not match actual baseline manifest SHA")

    changes_patch_sha = _validate_hex64(
        changes_data.get("reviewPatchSha256"), "review-changes.reviewPatchSha256"
    )
    if changes_patch_sha != review_patch_sha:
        raise ValueError("review-changes reviewPatchSha256 does not match revision-summary review_patch_sha256")

    if changes_data.get("reviewState") != "candidate":
        raise ValueError("review-changes reviewState must be 'candidate'")

    changes_list = changes_data.get("changes")
    if type(changes_list) is not list or len(changes_list) == 0:
        raise ValueError("review-changes must contain a non-empty list of changes")

    total_changes = _validate_strict_int(
        changes_data.get("totalChanges"), "review-changes.totalChanges", min_val=1
    )
    if total_changes != len(changes_list) or total_changes != changed_boxes_count:
        raise ValueError("Total change counts disagree across review-changes and revision-summary")

    changes_by_image: dict[str, list[dict]] = {}
    seen_change_targets: set[tuple[str, int]] = set()
    actual_01 = 0
    actual_10 = 0

    for idx, c in enumerate(changes_list):
        if type(c) is not dict:
            raise TypeError(f"changes[{idx}] must be a dict")
        image_id = c.get("imageId")
        if type(image_id) is not str or not image_id.strip():
            raise ValueError(f"changes[{idx}].imageId must be a non-empty string")

        line_num = _validate_strict_int(c.get("lineNumber"), f"changes[{idx}].lineNumber", min_val=1)
        target = (image_id, line_num)
        if target in seen_change_targets:
            raise ValueError(f"Duplicate change entry for image {image_id} line {line_num}")
        seen_change_targets.add(target)

        old_cls = _validate_strict_int(c.get("expectedOldClass"), f"changes[{idx}].expectedOldClass")
        new_cls = _validate_strict_int(c.get("newClass"), f"changes[{idx}].newClass")
        if (old_cls, new_cls) not in ((0, 1), (1, 0)):
            raise ValueError(f"changes[{idx}] invalid class transition ({old_cls} -> {new_cls})")

        if old_cls == 0 and new_cls == 1:
            actual_01 += 1
        else:
            actual_10 += 1

        _validate_hex64(c.get("sourceImageSha256"), f"changes[{idx}].sourceImageSha256")
        _validate_hex64(c.get("sourceLabelSha256"), f"changes[{idx}].sourceLabelSha256")

        reason = c.get("reason")
        if type(reason) is not str or not reason.strip():
            raise ValueError(f"changes[{idx}].reason must be a non-empty string")

        evidence = c.get("reviewEvidence")
        if type(evidence) is not str or not evidence.strip():
            raise ValueError(f"changes[{idx}].reviewEvidence must be a non-empty string")

        changes_by_image.setdefault(image_id, []).append(c)

    if len(changes_by_image) != changed_images_count:
        raise ValueError(
            f"Unique changed image count ({len(changes_by_image)}) disagrees with summary ({changed_images_count})"
        )
    if actual_01 != t_01 or actual_10 != t_10:
        raise ValueError("Class transition counts in changes list do not match summary transitions")

    # 6. Load and compare manifests
    baseline_manifest = json.loads(baseline_manifest_path.read_text(encoding="utf-8"))
    candidate_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if type(baseline_manifest) is not list or type(candidate_manifest) is not list:
        raise TypeError("Manifests must be lists of row objects")
    if len(baseline_manifest) != len(candidate_manifest):
        raise ValueError(f"Manifest row count mismatch: {len(candidate_manifest)} vs {len(baseline_manifest)}")

    baseline_by_id = {r["id"]: r for r in baseline_manifest}
    candidate_by_id = {r["id"]: r for r in candidate_manifest}

    if len(baseline_by_id) != len(baseline_manifest) or len(candidate_by_id) != len(candidate_manifest):
        raise ValueError("Duplicate IDs found within manifests")

    if set(candidate_by_id.keys()) != set(baseline_by_id.keys()):
        raise ValueError("Candidate manifest IDs do not exactly match baseline manifest IDs")

    # 7. Row-by-row manifest & label verification
    for rid, base_row in baseline_by_id.items():
        cand_row = candidate_by_id[rid]

        # Invariant attributes for all splits
        for attr in ("image", "split", "sha256"):
            if cand_row.get(attr) != base_row.get(attr):
                raise ValueError(f"Row {rid} changed invariant attribute '{attr}' across manifests")

        for optional_attr in ("group", "width", "height"):
            if optional_attr in base_row and cand_row.get(optional_attr) != base_row.get(optional_attr):
                raise ValueError(f"Row {rid} changed invariant attribute '{optional_attr}' across manifests")

        split = base_row["split"]

        # Holdout splits (Val, Test) must be completely untouched
        if split in ("val", "test"):
            if rid in changes_by_image:
                raise ValueError(f"Holdout image {rid} ({split}) has reviewed changes; holdouts must stay frozen")
            if cand_row.get("label") != base_row.get(attr := "label"):
                raise ValueError(f"Holdout image {rid} ({split}) changed label path")
            if cand_row.get("label_sha256") != base_row.get("label_sha256"):
                raise ValueError(f"Holdout image {rid} ({split}) changed label_sha256")
            if cand_row.get("class_counts") != base_row.get("class_counts"):
                raise ValueError(f"Holdout image {rid} ({split}) changed class_counts")

            cand_label_file = dataset_path / cand_row["label"]
            if not cand_label_file.is_file():
                raise FileNotFoundError(f"Candidate holdout label file missing: {cand_label_file}")
            if sha256_file(cand_label_file) != base_row["label_sha256"]:
                raise ValueError(f"Holdout label bytes changed on disk for {rid} ({split})")
            continue

        # Train split
        if split != "train":
            raise ValueError(f"Unknown split '{split}' for row {rid}")

        # Path traversal guard
        if any(part == ".." for part in Path(cand_row["label"]).parts):
            raise ValueError(f"Candidate label path contains traversal: {cand_row['label']}")

        cand_label_file = dataset_path / cand_row["label"]
        if not cand_label_file.is_file():
            raise FileNotFoundError(f"Candidate train label file missing: {cand_label_file}")

        # Unchanged Train row
        if rid not in changes_by_image:
            if cand_row.get("label") != base_row.get("label"):
                raise ValueError(f"Unreviewed train image {rid} changed label path")
            if cand_row.get("label_sha256") != base_row.get("label_sha256"):
                raise ValueError(f"Unreviewed train image {rid} changed label_sha256")
            if cand_row.get("class_counts") != base_row.get("class_counts"):
                raise ValueError(f"Unreviewed train image {rid} changed class_counts")
            if sha256_file(cand_label_file) != base_row["label_sha256"]:
                raise ValueError(f"Unreviewed train label bytes changed on disk for {rid}")
            continue

        # Changed Train row: verify reconstruction and exact byte match
        img_changes = sorted(changes_by_image[rid], key=lambda x: x["lineNumber"])
        for c in img_changes:
            if c["sourceImageSha256"] != base_row["sha256"]:
                raise ValueError(f"Change for image {rid} declared mismatched sourceImageSha256")
            if c["sourceLabelSha256"] != base_row["label_sha256"]:
                raise ValueError(f"Change for image {rid} declared mismatched sourceLabelSha256")

        base_label_file = baseline_path / base_row["label"]
        if not base_label_file.is_file():
            raise FileNotFoundError(f"Baseline label file missing: {base_label_file}")
        if sha256_file(base_label_file) != base_row["label_sha256"]:
            raise ValueError(f"Baseline label bytes on disk do not match baseline manifest for {rid}")

        base_bytes = base_label_file.read_bytes()
        base_text = base_bytes.decode("utf-8")
        base_lines = base_text.splitlines(keepends=True)
        reconstructed_lines = list(base_lines)

        for c in img_changes:
            line_idx = c["lineNumber"] - 1
            if line_idx < 0 or line_idx >= len(base_lines):
                raise ValueError(f"Line number {c['lineNumber']} out of range for label {rid}")

            original_line = base_lines[line_idx]
            match = LABEL_LINE_PATTERN.match(original_line)
            if not match:
                raise ValueError(f"Invalid label line format in baseline for {rid} line {c['lineNumber']}")

            leading_ws, class_str, remainder = match.groups()
            old_class = int(class_str)
            if old_class != c["expectedOldClass"]:
                raise ValueError(
                    f"Line {c['lineNumber']} old class ({old_class}) != expectedOldClass ({c['expectedOldClass']})"
                )

            # Preserve exact leading whitespace, bounding box tokens, remainder whitespace, and newline
            reconstructed_lines[line_idx] = f"{leading_ws}{c['newClass']}{remainder}"

        expected_text = "".join(reconstructed_lines)
        expected_bytes = expected_text.encode("utf-8")
        expected_sha = hashlib.sha256(expected_bytes).hexdigest()

        actual_bytes = cand_label_file.read_bytes()
        actual_sha = hashlib.sha256(actual_bytes).hexdigest()

        if actual_bytes != expected_bytes:
            raise ValueError(
                f"Candidate label bytes for {rid} do not match expected reconstruction (bbox drift or unlisted edits)"
            )
        if cand_row.get("label_sha256") != actual_sha:
            raise ValueError(f"Candidate manifest label_sha256 does not match candidate file bytes for {rid}")
        if actual_sha == base_row["label_sha256"]:
            raise ValueError(f"Changed train label {rid} has identical hash to baseline")

        # Verify class counts in candidate manifest
        expected_counts = {"0": 0, "1": 0}
        for line in expected_text.splitlines():
            line_stripped = line.strip()
            if not line_stripped:
                continue
            cls_token = line_stripped.split()[0]
            if cls_token in expected_counts:
                expected_counts[cls_token] += 1
            else:
                expected_counts[cls_token] = 1

        if cand_row.get("class_counts") != expected_counts:
            raise ValueError(
                f"Candidate manifest class_counts for {rid} ({cand_row.get('class_counts')}) "
                f"does not match reconstructed label counts ({expected_counts})"
            )

    return {
        "datasetRoot": str(dataset_path),
        "baselineRoot": str(baseline_path),
        "isBaseline": False,
        "baselineManifestSha256": baseline_manifest_sha,
        "candidateManifestSha256": candidate_manifest_sha,
        "reviewPatchSha256": review_patch_sha,
        "changedTrainImagesCount": changed_images_count,
        "changedBoxesCount": changed_boxes_count,
        "classTransitions": {"0_to_1": t_01, "1_to_0": t_10},
    }


__all__ = ["validate_training_dataset", "sha256_file"]
