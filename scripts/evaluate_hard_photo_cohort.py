"""Reusable HTTP evidence runner for quality cohort manifests and reviewed annotations.

Runs actual HTTP inference requests against the local backend server, journals
full server responses, validates detections, and records complete provenance evidence.
"""
import argparse
import hashlib
import json
import math
import mimetypes
import os
import sys
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

ROOT = Path(__file__).resolve().parents[1]
MODEL_QUALITY_DIR = (ROOT / "docs" / "model-quality").resolve()
REPORTS_DIR = (ROOT / "docs" / "reports").resolve()
REGISTRY_PATH = (ROOT / "backend" / "models" / "active.json").resolve()
MODELS = ("yolov8", "yolo11")

MIME_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}


def compute_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def assert_no_symlinks(path: Path, context: str = "Path") -> None:
    """Assert that a path and none of its ancestors are symlinks or junctions."""
    # Check unresolved / provided path hierarchy
    curr = path
    while True:
        if curr.is_symlink() or os.path.islink(str(curr)) or (hasattr(curr, 'is_junction') and curr.is_junction()):
            raise ValueError(f"{context} contains symlink: {curr}")
        if curr.parent == curr or not str(curr.parent):
            break
        curr = curr.parent

    # Check absolute path hierarchy
    curr_abs = path.absolute()
    while True:
        if curr_abs.is_symlink() or os.path.islink(str(curr_abs)) or (hasattr(curr_abs, 'is_junction') and curr_abs.is_junction()):
            raise ValueError(f"{context} contains symlink in absolute ancestor: {curr_abs}")
        if curr_abs.parent == curr_abs:
            break
        curr_abs = curr_abs.parent


def validate_base_url(url_str: str) -> str:
    """Validate that base URL is strictly literal 127.0.0.1 or localhost with no extra parts."""
    parsed = urllib.parse.urlsplit(url_str)
    if parsed.scheme != "http":
        raise ValueError(f"Base URL scheme must be 'http', got: {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Base URL must not contain user credentials")
    if parsed.query:
        raise ValueError("Base URL must not contain query parameters")
    if parsed.fragment:
        raise ValueError("Base URL must not contain a fragment")
    if parsed.path not in ("", "/"):
        raise ValueError(f"Base URL must not contain a path component, got: {parsed.path!r}")

    host = (parsed.hostname or "").lower()
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError(
            f"Base URL host must be literal '127.0.0.1' or 'localhost', got: {parsed.hostname!r}"
        )

    if parsed.port is not None:
        if not (1 <= parsed.port <= 65535):
            raise ValueError(f"Base URL port must be in range 1-65535, got: {parsed.port}")
        return f"http://{host}:{parsed.port}"
    return f"http://{host}"


def get_mime_type(file_path: Path) -> str:
    """Determine multipart MIME type from file extension."""
    ext = file_path.suffix.lower()
    if ext in MIME_TYPES:
        return MIME_TYPES[ext]
    guessed, _ = mimetypes.guess_type(file_path.name)
    return guessed or "application/octet-stream"


def validate_response_detections(
    resp_json: Any, requested_confidence: float
) -> Tuple[bool, bool, bool, str]:
    """Validate detection list structure, classId, box geometry, and confidence preservation.

    Returns:
        (detections_valid, binary_only, confidence_preserved, error_message)
    """
    if not isinstance(resp_json, dict):
        return False, False, False, "Response payload is not a JSON object"

    detections = resp_json.get("detections")
    if not isinstance(detections, list):
        return False, False, False, "Response payload missing 'detections' list"

    binary_only = True
    confidence_preserved = True
    geometry_valid = True
    errors: List[str] = []

    for idx, det in enumerate(detections):
        if not isinstance(det, dict):
            geometry_valid = False
            errors.append(f"Detection {idx} is not an object")
            continue

        # Strict int classId in (0, 1) - no bools
        class_id = det.get("classId")
        if isinstance(class_id, bool) or not isinstance(class_id, int) or class_id not in (0, 1):
            binary_only = False
            errors.append(f"Detection {idx} classId must be strict int 0 or 1, got {class_id!r}")

        # Box coordinates [x1, y1, x2, y2]
        box = det.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            geometry_valid = False
            errors.append(f"Detection {idx} box must be 4 coordinates, got {box!r}")
        else:
            box_coords_ok = True
            for coord in box:
                if (
                    isinstance(coord, bool)
                    or not isinstance(coord, (int, float))
                    or not math.isfinite(coord)
                ):
                    geometry_valid = False
                    box_coords_ok = False
                    errors.append(f"Detection {idx} box coordinate is not finite: {coord!r}")
                    break
            if box_coords_ok and (box[2] <= box[0] or box[3] <= box[1]):
                geometry_valid = False
                errors.append(
                    f"Detection {idx} box has non-positive width/height: x1={box[0]}, x2={box[2]}, y1={box[1]}, y2={box[3]}"
                )

        # Confidence: finite and >= requested
        conf = det.get("confidence")
        if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not math.isfinite(conf):
            confidence_preserved = False
            errors.append(f"Detection {idx} confidence is not finite: {conf!r}")
        else:
            conf_val = float(conf)
            if conf_val < requested_confidence - 1e-6 or not 0 <= conf_val <= 1:
                confidence_preserved = False
                errors.append(
                    f"Detection {idx} confidence {conf_val} < requested {requested_confidence}"
                )

            # rawConfidence if present must equal confidence
            if "rawConfidence" in det and det["rawConfidence"] is not None:
                raw_conf = det["rawConfidence"]
                if (
                    isinstance(raw_conf, bool)
                    or not isinstance(raw_conf, (int, float))
                    or not math.isfinite(raw_conf)
                ):
                    confidence_preserved = False
                    errors.append(f"Detection {idx} rawConfidence is not finite: {raw_conf!r}")
                elif abs(conf_val - float(raw_conf)) > 1e-6:
                    confidence_preserved = False
                    errors.append(
                        f"Detection {idx} confidence ({conf_val}) != rawConfidence ({raw_conf})"
                    )

    detections_valid = geometry_valid and binary_only and confidence_preserved
    err_summary = "; ".join(errors) if errors else ""
    return detections_valid, binary_only, confidence_preserved, err_summary


def save_atomic_json(data: Dict[str, Any], output_path: Path) -> None:
    """Atomically save report JSON using a temporary sibling file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(f"{output_path.name}.tmp")
    temp_path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp_path.replace(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run HTTP inference evidence on quality cohorts and journal raw responses."
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        required=True,
        help="Path to reviewed regions / manifest JSON under docs/model-quality",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path to output report JSON under docs/reports (must be a new file)",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Base URL of local API server (default: http://127.0.0.1:8000)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.35,
        help="Detection confidence threshold in (0, 1) (default: 0.35)",
    )
    parser.add_argument(
        "--pipeline",
        choices=("robust", "baseline"),
        default="robust",
        help="Inference pipeline mode (default: robust)",
    )
    args = parser.parse_args()

    # 1. Validate confidence
    confidence = args.confidence
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isfinite(confidence)
        or confidence <= 0.0
        or confidence >= 1.0
    ):
        raise ValueError(f"Confidence must be a finite float in (0, 1), got: {confidence}")
    confidence = float(confidence)

    # 2. Validate base URL (prevent sending images elsewhere)
    base_url = validate_base_url(args.base_url)

    # 3. Validate annotations path
    ann_path = args.annotations
    assert_no_symlinks(ann_path, context="Annotations path")
    ann_resolved = ann_path.resolve()
    assert_no_symlinks(ann_resolved, context="Resolved annotations path")

    if not ann_resolved.is_file():
        raise FileNotFoundError(f"Annotations file not found: {ann_resolved}")
    if not ann_resolved.is_relative_to(ROOT):
        raise ValueError(f"Annotations path is outside project workspace: {ann_resolved}")
    if not ann_resolved.is_relative_to(MODEL_QUALITY_DIR):
        raise ValueError(f"Annotations file must be under {MODEL_QUALITY_DIR}: {ann_resolved}")

    # 4. Validate output path
    out_path = args.output
    if out_path.is_symlink() or os.path.islink(str(out_path)):
        raise ValueError(f"Output path cannot be a symlink: {out_path}")
    assert_no_symlinks(out_path.parent, context="Output parent directory")

    out_resolved = out_path.resolve()
    if out_resolved.is_symlink() or os.path.islink(str(out_resolved)):
        raise ValueError(f"Resolved output path cannot be a symlink: {out_resolved}")
    assert_no_symlinks(out_resolved.parent, context="Resolved output parent directory")

    if not out_resolved.is_relative_to(ROOT):
        raise ValueError(f"Output path is outside project workspace: {out_resolved}")
    if not out_resolved.is_relative_to(REPORTS_DIR):
        raise ValueError(f"Output file must be under {REPORTS_DIR}: {out_resolved}")
    if out_resolved.exists():
        raise FileExistsError(f"Output file already exists; cannot overwrite: {out_resolved}")
    if out_resolved == ann_resolved:
        raise ValueError("Output path cannot be the same as annotations path")

    # 5. Load and validate annotations JSON structure
    try:
        annotations = json.loads(ann_resolved.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse annotations JSON: {exc}")

    if not isinstance(annotations, dict):
        raise ValueError("Annotations JSON root must be an object")

    cases = annotations.get("cases")
    if not isinstance(cases, dict) or len(cases) == 0:
        raise ValueError("Annotations JSON must contain a non-empty 'cases' dictionary")

    # 6. Validate all cases and image files before making any HTTP request
    validated_cases: List[Tuple[str, Dict[str, Any], Path, str]] = []
    seen_resolved_images = set()

    for case_name, case_data in cases.items():
        if not isinstance(case_name, str) or not case_name.strip():
            raise ValueError(f"Case name must be a non-empty string, got: {case_name!r}")
        if not isinstance(case_data, dict):
            raise ValueError(f"Case '{case_name}' data must be a dictionary")

        img_field = case_data.get("image")
        if not isinstance(img_field, str) or not img_field.strip():
            raise ValueError(f"Case '{case_name}' missing valid 'image' string")

        raw_img_path = Path(img_field)
        img_path = raw_img_path if raw_img_path.is_absolute() else (ROOT / raw_img_path)

        assert_no_symlinks(img_path, context=f"Case '{case_name}' image path")
        resolved_img = img_path.resolve()
        assert_no_symlinks(resolved_img, context=f"Case '{case_name}' resolved image path")

        if not resolved_img.is_file():
            raise FileNotFoundError(f"Case '{case_name}' image file not found: {resolved_img}")
        if not resolved_img.is_relative_to(ROOT):
            raise ValueError(f"Case '{case_name}' image is outside workspace: {resolved_img}")
        if not resolved_img.is_relative_to(MODEL_QUALITY_DIR):
            raise ValueError(
                f"Case '{case_name}' image must be under {MODEL_QUALITY_DIR}: {resolved_img}"
            )

        if resolved_img in seen_resolved_images:
            raise ValueError(
                f"Duplicate resolved image detected across cases: {resolved_img} (case '{case_name}')"
            )
        seen_resolved_images.add(resolved_img)

        # Verify hash match if specified in manifest
        actual_img_sha = compute_sha256(resolved_img)
        expected_sha = case_data.get("inputSha256")
        if expected_sha is not None:
            if not isinstance(expected_sha, str) or expected_sha.strip().lower() != actual_img_sha:
                raise ValueError(
                    f"Case '{case_name}' image SHA-256 mismatch: expected {expected_sha}, got {actual_img_sha}"
                )

        validated_cases.append((case_name, case_data, resolved_img, actual_img_sha))

    # 7. Record provenance hashes before test run
    ann_sha256 = compute_sha256(ann_resolved)
    registry_sha_before = (
        compute_sha256(REGISTRY_PATH) if REGISTRY_PATH.is_file() else None
    )

    report: Dict[str, Any] = {
        "scope": annotations.get("scope", "HTTP evaluation cohort evidence; development regression journal"),
        "startedAt": datetime.now(timezone.utc).isoformat(),
        "finishedAt": None,
        "baseUrl": base_url,
        "pipeline": args.pipeline,
        "confidence": confidence,
        "annotationPath": ann_resolved.relative_to(ROOT).as_posix(),
        "annotationSha256": ann_sha256,
        "localRegistryPath": REGISTRY_PATH.relative_to(ROOT).as_posix() if REGISTRY_PATH.is_file() else None,
        "localRegistrySha256Before": registry_sha_before,
        "localRegistrySha256After": None,
        "registryUnchanged": None,
        "healthEvidence": None,
        "limits": [
            "Local registry hash does not independently establish server loaded checkpoint or weights",
            "Partial annotations or unannotated cases cannot establish global Precision, Recall, or mAP",
            "HTTP evidence runner records server responses; does not claim throughput or FPS",
        ],
        "state": "running",
        "rows": [],
    }

    # Atomic initial write
    save_atomic_json(report, out_resolved)

    session = requests.Session()
    session.trust_env = False
    has_failure = False

    # 8. Capture GET /api/health evidence without claiming throughput/FPS
    health_url = f"{base_url}/api/health"
    try:
        h_resp = session.get(health_url, timeout=30, allow_redirects=False)
        h_content_type = h_resp.headers.get("content-type", "")
        h_payload = h_resp.json() if "application/json" in h_content_type else h_resp.text
        report["healthEvidence"] = {
            "status": h_resp.status_code,
            "url": health_url,
            "response": h_payload,
        }
        if h_resp.status_code != 200:
            has_failure = True
    except Exception as exc:
        report["healthEvidence"] = {
            "status": 0,
            "url": health_url,
            "error": str(exc),
        }
        has_failure = True

    save_atomic_json(report, out_resolved)

    # 9. Execute prediction loop for every case and both models
    for case_name, case_data, resolved_img, img_sha in validated_cases:
        mime_type = get_mime_type(resolved_img)
        img_bytes = resolved_img.read_bytes()

        for model in MODELS:
            started = time.perf_counter()
            row: Dict[str, Any] = {
                "case": case_name,
                "model": model,
                "input": case_data["image"],
                "inputSha256": img_sha,
            }

            try:
                response = session.post(
                    f"{base_url}/api/predict",
                    params={"model": model, "pipeline": args.pipeline, "confidence": confidence},
                    files={"file": (resolved_img.name, img_bytes, mime_type)},
                    timeout=600,
                    allow_redirects=False,
                )
                wall_seconds = round(time.perf_counter() - started, 3)
                row["status"] = response.status_code
                row["wallSeconds"] = wall_seconds

                if response.status_code == 200:
                    try:
                        resp_json = response.json()
                        row["response"] = resp_json
                        det_ok, bin_ok, conf_ok, val_err = validate_response_detections(
                            resp_json, confidence
                        )
                        row["binaryOnly"] = bin_ok
                        row["confidencePreserved"] = conf_ok
                        row["detectionsValid"] = det_ok
                        if not (det_ok and bin_ok and conf_ok):
                            row["validationError"] = val_err
                            has_failure = True
                    except Exception as json_err:
                        row["error"] = f"Failed to parse JSON response: {json_err}"
                        row["binaryOnly"] = False
                        row["confidencePreserved"] = False
                        row["detectionsValid"] = False
                        has_failure = True
                else:
                    err_text = response.text[:500] if response.text else f"HTTP status {response.status_code}"
                    row["error"] = err_text
                    row["binaryOnly"] = False
                    row["confidencePreserved"] = False
                    row["detectionsValid"] = False
                    has_failure = True

            except Exception as exc:
                wall_seconds = round(time.perf_counter() - started, 3)
                row["status"] = 0
                row["wallSeconds"] = wall_seconds
                row["error"] = str(exc)
                row["binaryOnly"] = False
                row["confidencePreserved"] = False
                row["detectionsValid"] = False
                has_failure = True

            report["rows"].append(row)
            save_atomic_json(report, out_resolved)

            counts = row.get("response", {}).get("counts") if isinstance(row.get("response"), dict) else None
            status_desc = f"status={row['status']}" if row['status'] == 200 else f"status={row['status']} error={row.get('error', '')}"
            print(f"[{case_name}] [{model}] {status_desc} counts={counts} wall={row['wallSeconds']}s", flush=True)

    # 10. Post-run registry check and final report update
    registry_sha_after = (
        compute_sha256(REGISTRY_PATH) if REGISTRY_PATH.is_file() else None
    )
    registry_unchanged = (
        registry_sha_before is not None and registry_sha_before == registry_sha_after
    )
    if not registry_unchanged:
        has_failure = True

    all_rows_ok = (
        len(report["rows"]) > 0
        and all(r.get("status") == 200 for r in report["rows"])
        and all(r.get("binaryOnly") is True for r in report["rows"])
        and all(r.get("confidencePreserved") is True for r in report["rows"])
        and all(r.get("detectionsValid") is True for r in report["rows"])
    )
    health_ok = report.get("healthEvidence", {}).get("status") == 200

    report["finishedAt"] = datetime.now(timezone.utc).isoformat()
    report["localRegistrySha256After"] = registry_sha_after
    report["registryUnchanged"] = registry_unchanged
    report["state"] = "completed" if (all_rows_ok and health_ok and registry_unchanged and not has_failure) else "failed"

    save_atomic_json(report, out_resolved)

    if report["state"] != "completed":
        print(f"Cohort run failed; see {out_resolved.name} for details.", file=sys.stderr)
        sys.exit(1)

    print(f"Cohort run completed successfully: {out_resolved.name}")
    sys.exit(0)


if __name__ == "__main__":
    main()
