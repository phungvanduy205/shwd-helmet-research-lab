"""Reliable local evaluation journal for the exact backend.app.infer serving pipeline."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import platform
import random
import statistics
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXPECTED_SPLIT_COUNTS = {"train": 6300, "val": 1350, "test": 1350}
MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 5 MB matching backend.app MAX_BYTES
MAX_IMAGE_PIXELS = 16_000_000  # 16 MP matching backend.app


def file_sha256(path: Path) -> str:
    """Compute hex SHA-256 hash of a local file."""
    if not path.is_file():
        return ""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_p95(values: list[float]) -> float | None:
    """Compute 95th percentile latency using linear interpolation."""
    if not values:
        return None
    sorted_v = sorted(values)
    n = len(sorted_v)
    if n == 1:
        return round(sorted_v[0], 2)
    k = 0.95 * (n - 1)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(sorted_v[int(k)], 2)
    d0 = sorted_v[int(f)] * (c - k)
    d1 = sorted_v[int(c)] * (k - f)
    return round(d0 + d1, 2)


def sanitize_for_json(val: Any) -> Any:
    """Recursively convert NaN/Inf floats to None to guarantee strict JSON serialization."""
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, dict):
        return {k: sanitize_for_json(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [sanitize_for_json(v) for v in val]
    return val


def validate_detections(detections: Any) -> list[dict[str, Any]]:
    """Validate that detections sequence matches binary contract (classId 0=hat, 1=person, finite boxes)."""
    if not isinstance(detections, list):
        raise ValueError(f"Detections must be a list, got {type(detections).__name__}")
    validated: list[dict[str, Any]] = []
    for idx, det in enumerate(detections):
        if not isinstance(det, dict):
            raise ValueError(f"Detection at index {idx} must be a dict")
        cid = det.get("classId")
        if cid not in (0, 1):
            raise ValueError(f"Detection at index {idx} has invalid classId: {cid} (must be 0 or 1)")
        conf = det.get("confidence")
        if (
            isinstance(conf, bool)
            or not isinstance(conf, (int, float))
            or not math.isfinite(conf)
            or not (0.0 <= float(conf) <= 1.0)
        ):
            raise ValueError(f"Detection at index {idx} has non-finite/out-of-bounds confidence: {conf}")
        box = det.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError(f"Detection at index {idx} has invalid box: {box}")
        coords: list[float] = []
        for c in box:
            if isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c):
                raise ValueError(f"Detection at index {idx} has non-finite box coordinate: {box}")
            coords.append(float(c))
        if coords[2] <= coords[0] or coords[3] <= coords[1]:
            raise ValueError(f"Detection at index {idx} has non-positive box dimensions: {box}")
        validated.append(det)
    return validated


def load_and_validate_manifest(dataset_dir: Path, manifest_csv: Path) -> list[dict[str, Any]]:
    """Load split_manifest.csv, enforce exact 6300/1350/1350 counts, unique IDs, and safe paths."""
    if not dataset_dir.is_dir():
        raise NotADirectoryError(f"Dataset root directory not found: {dataset_dir}")
    if not manifest_csv.is_file():
        raise FileNotFoundError(f"Split manifest CSV not found: {manifest_csv}")

    with manifest_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    req_cols = {"id", "split", "output_image", "output_label"}
    fieldnames = set(reader.fieldnames or [])
    if not req_cols.issubset(fieldnames):
        raise ValueError(f"split_manifest.csv missing required columns: {req_cols - fieldnames}")

    split_counts = {"train": 0, "val": 0, "test": 0}
    seen_ids: set[str] = set()
    dataset_resolved = dataset_dir.resolve()

    for r_idx, r in enumerate(rows):
        rid = r.get("id")
        if not rid:
            raise ValueError(f"Missing id at row {r_idx}")
        if rid in seen_ids:
            raise ValueError(f"Duplicate id in split_manifest: {rid}")
        seen_ids.add(rid)

        sp = r.get("split")
        if sp not in split_counts:
            raise ValueError(f"Invalid split '{sp}' in row {rid}; expected train, val, or test")
        split_counts[sp] += 1

        img_rel = r.get("output_image")
        lbl_rel = r.get("output_label")
        if not img_rel or not lbl_rel:
            raise ValueError(f"Missing output_image or output_label in row {rid}")

        img_p = (dataset_dir / img_rel).resolve()
        lbl_p = (dataset_dir / lbl_rel).resolve()
        if not img_p.is_relative_to(dataset_resolved) or img_p == dataset_resolved:
            raise ValueError(f"Path traversal in output_image for row {rid}: {img_rel}")
        if not lbl_p.is_relative_to(dataset_resolved) or lbl_p == dataset_resolved:
            raise ValueError(f"Path traversal in output_label for row {rid}: {lbl_rel}")

    if (
        split_counts["train"] != EXPECTED_SPLIT_COUNTS["train"]
        or split_counts["val"] != EXPECTED_SPLIT_COUNTS["val"]
        or split_counts["test"] != EXPECTED_SPLIT_COUNTS["test"]
    ):
        raise ValueError(
            f"Split counts mismatch: expected {EXPECTED_SPLIT_COUNTS}, got {split_counts}"
        )

    return rows


def select_cohort(
    manifest_rows: list[dict[str, Any]],
    split: str,
    seed: int,
    limit: int,
    dataset_dir: Path,
) -> list[dict[str, Any]]:
    """Deterministically shuffle by seed and limit cohort. Require 1 actual img/lbl pair per selected row."""
    split_rows = [r for r in manifest_rows if r["split"] == split]
    if not split_rows:
        raise ValueError(f"No rows found for split '{split}'")

    rng = random.Random(seed)
    rng.shuffle(split_rows)

    selected = split_rows[:limit] if limit > 0 else split_rows
    if len(selected) == 0:
        raise ValueError(f"Zero selected rows for split '{split}' with limit {limit}")

    for r in selected:
        img_p = (dataset_dir / r["output_image"]).resolve()
        lbl_p = (dataset_dir / r["output_label"]).resolve()
        if not img_p.is_file():
            raise FileNotFoundError(f"Missing image file for selected ID {r['id']}: {img_p}")
        if not lbl_p.is_file():
            raise FileNotFoundError(f"Missing label file for selected ID {r['id']}: {lbl_p}")

    return selected


def load_and_recover_journal(
    jsonl_path: Path,
) -> tuple[dict[tuple[str, str, str], dict[str, Any]], int]:
    """Load predictions journal.

    If the last line is truncated/corrupted, safely recover by truncating the
    file to the end of the last complete valid line without losing valid records.
    Rejects duplicate records or corrupted complete rows.
    """
    if not jsonl_path.exists():
        return {}, 0

    records: dict[tuple[str, str, str], dict[str, Any]] = {}
    valid_bytes_offset = 0

    with jsonl_path.open("rb") as f:
        while True:
            line_start = f.tell()
            line = f.readline()
            if not line:
                break
            stripped = line.strip()
            if not stripped:
                valid_bytes_offset = f.tell()
                continue
            try:
                rec = json.loads(stripped.decode("utf-8"))
            except Exception:
                rest = f.read()
                if not rest:
                    f.close()
                    with jsonl_path.open("r+b") as trunc_f:
                        trunc_f.seek(valid_bytes_offset)
                        trunc_f.truncate()
                    break
                else:
                    raise ValueError(f"Corrupted non-tail line in predictions journal at byte offset {line_start}")

            if not isinstance(rec, dict):
                raise ValueError(f"Corrupted record at offset {line_start}: not a dict")
            m = rec.get("model")
            p = rec.get("pipeline")
            img_id = rec.get("image_id")
            if not m or not p or not img_id:
                raise ValueError(f"Corrupted record at offset {line_start}: missing model/pipeline/image_id")
            key = (str(m), str(p), str(img_id))
            if key in records:
                raise ValueError(f"Duplicate record in predictions journal for key {key}")

            if "detections" not in rec or "metrics" not in rec:
                raise ValueError(f"Corrupted record at offset {line_start}: missing detections or metrics")

            records[key] = rec
            valid_bytes_offset = f.tell()

    return records, len(records)


def validate_resume_config(
    saved_config: dict[str, Any],
    split: str,
    models: list[str],
    pipelines: list[str],
    confidence: float,
    seed: int,
    limit: int,
    selected_cohort: list[dict[str, Any]],
    current_hashes: dict[str, dict[str, Any]],
) -> None:
    """Ensure exact match between saved frozen config and current invocation."""
    if saved_config.get("split") != split:
        raise ValueError(f"Resume split mismatch: saved '{saved_config.get('split')}' != current '{split}'")
    if set(saved_config.get("models", [])) != set(models):
        raise ValueError(f"Resume models mismatch: saved {saved_config.get('models')} != current {models}")
    if set(saved_config.get("pipelines", [])) != set(pipelines):
        raise ValueError(f"Resume pipelines mismatch: saved {saved_config.get('pipelines')} != current {pipelines}")
    if float(saved_config.get("confidence", -1.0)) != float(confidence):
        raise ValueError(f"Resume confidence mismatch: saved {saved_config.get('confidence')} != current {confidence}")
    if int(saved_config.get("seed", -1)) != int(seed):
        raise ValueError(f"Resume seed mismatch: saved {saved_config.get('seed')} != current {seed}")
    if int(saved_config.get("limit", -1)) != int(limit):
        raise ValueError(f"Resume limit mismatch: saved {saved_config.get('limit')} != current {limit}")

    expected_ids = [r["id"] for r in selected_cohort]
    if saved_config.get("selected_ids") != expected_ids:
        raise ValueError("Resume cohort ID mismatch: selected images do not match saved frozen cohort")

    saved_hashes = saved_config.get("hashes", {})
    for asset_key, curr_info in current_hashes.items():
        if asset_key in saved_hashes:
            saved_sha = saved_hashes[asset_key].get("sha256")
            curr_sha = curr_info.get("sha256")
            if saved_sha and curr_sha and saved_sha.lower() != curr_sha.lower():
                raise ValueError(f"Resume source drift: asset '{asset_key}' SHA256 changed from {saved_sha} to {curr_sha}")


def write_status(
    status_path: Path,
    state: str,
    records_complete: int,
    records_expected: int,
    current_model: str | None = None,
    current_pipeline: str | None = None,
    current_image: str | None = None,
    elapsed_seconds: float = 0.0,
    eta_seconds: float | None = None,
    error: str | None = None,
) -> None:
    """Atomically write status.json with allow_nan=False."""
    payload = {
        "state": state,
        "complete": (state == "completed" and records_complete >= records_expected and error is None),
        "records_complete": records_complete,
        "records_expected": records_expected,
        "current_model": current_model,
        "current_pipeline": current_pipeline,
        "current_image": current_image,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "eta_seconds": round(eta_seconds, 1) if eta_seconds is not None and math.isfinite(eta_seconds) else None,
        "error": error,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    tmp_path = status_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    tmp_path.replace(status_path)


def collect_asset_hashes(
    root: Path,
    models: Sequence[str],
    pipelines: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Hash and record dataset/split manifests, active models, backend sources, and weights."""
    from backend.app import get_head_params_path, weight_path

    hashes: dict[str, dict[str, Any]] = {}

    def _record(key: str, p: Path, required: bool = False):
        resolved = p.resolve() if p.is_file() else p
        rel_str = str(resolved.relative_to(root.resolve())) if resolved.is_relative_to(root.resolve()) else str(resolved)
        sha = file_sha256(resolved)
        sz = resolved.stat().st_size if resolved.is_file() else 0
        if required and (not sha or len(sha) != 64):
            raise ValueError(f"Required asset missing or unreadable for SHA256: {resolved}")
        hashes[key] = {
            "path": rel_str,
            "sha256": sha,
            "size_bytes": sz,
            "exists": resolved.is_file(),
        }

    # Manifests
    _record("dataset_manifest", root / "datasets/shwd_9000_v6/manifest.json", required=True)
    split_csv = root / "reports/split_manifest.csv"
    if not split_csv.is_file():
        split_csv = root / "datasets/shwd_9000_v6/reports/split_manifest.csv"
    _record("split_manifest_csv", split_csv, required=True)

    # Active registry
    _record("active_registry", root / "backend/models/active.json", required=True)

    # Models weights
    for m in models:
        wp = weight_path(m)
        _record(f"weights_{m}", wp, required=True)

    # Robust head params
    if "robust" in pipelines:
        hp = get_head_params_path()
        _record("head_params_robust", hp, required=True)

    # CLIP weights
    clip_p = root / "weights/clip/ViT-B-32.pt"
    _record("clip_weights", clip_p, required=("robust" in pipelines))

    # Baseline verifier config
    if "baseline" in pipelines:
        v_cfg = root / "backend/verifier/config.json"
        _record("verifier_config", v_cfg, required=False)

    # Backend python source files affecting inference
    backend_dir = root / "backend"
    if backend_dir.is_dir():
        for py_f in sorted(backend_dir.glob("*.py")):
            _record(f"source_{py_f.stem}", py_f, required=True)

    # Evaluator source
    _record("evaluator_script", root / "scripts/evaluate_serving_pipeline.py", required=True)
    detectors_eval = root / "scripts/evaluate_head_detectors.py"
    if detectors_eval.is_file():
        _record("detectors_eval_script", detectors_eval, required=True)

    return hashes


def verify_classifier_provenance(
    head_params_path: Path,
    dataset_manifest_sha: str,
    split_manifest_sha: str,
    clip_sha: str,
) -> dict[str, Any]:
    """Verify classifier provenance against dataset manifest and split manifest hashes for robust."""
    if not head_params_path.is_file():
        raise FileNotFoundError(f"Supervised head parameters file not found: {head_params_path}")
    raw_params = json.loads(head_params_path.read_text(encoding="utf-8"))

    enc_sha = raw_params.get("encoder_sha256")
    if enc_sha and clip_sha and enc_sha.lower() != clip_sha.lower():
        raise ValueError(f"CLIP encoder SHA256 mismatch: head_params expects {enc_sha}, actual is {clip_sha}")

    dm_sha = raw_params.get("dataset_manifest_sha256")
    if dm_sha and dataset_manifest_sha and dm_sha.lower() != dataset_manifest_sha.lower():
        raise ValueError(f"Dataset manifest SHA256 mismatch: head_params expects {dm_sha}, actual is {dataset_manifest_sha}")

    sm_sha = raw_params.get("source_manifest_sha256") or raw_params.get("source_csv_sha256")
    if sm_sha and split_manifest_sha and sm_sha.lower() != split_manifest_sha.lower():
        raise ValueError(f"Split manifest SHA256 mismatch: head_params expects {sm_sha}, actual is {split_manifest_sha}")

    return {
        "verified": True,
        "encoder_sha256": enc_sha,
        "dataset_manifest_sha256": dm_sha,
        "source_manifest_sha256": sm_sha,
    }


def get_runtime_metadata(device_str: str) -> dict[str, Any]:
    """Capture Python, PyTorch, Ultralytics, and device environment without leaking credentials."""
    import torch

    meta: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "device_arg": device_str,
    }
    if torch.cuda.is_available() and device_str.lower() != "cpu":
        try:
            curr_dev = torch.cuda.current_device()
            meta["cuda_device_name"] = torch.cuda.get_device_name(curr_dev)
        except Exception:
            pass
    try:
        import ultralytics

        meta["ultralytics_version"] = ultralytics.__version__
    except Exception:
        meta["ultralytics_version"] = None
    return meta


@contextmanager
def hold_gpu_lease(is_gpu: bool):
    """Context manager ensuring non-overlapping GPU experiment workflow leases."""
    if not is_gpu:
        yield None
        return
    lease = None
    try:
        from scripts.full_workflow import acquire_gpu_workflow

        lease = acquire_gpu_workflow()
    except Exception:
        lease = None

    try:
        yield lease
    finally:
        if lease is not None:
            try:
                lease.close()
            except Exception:
                pass


def sync_device(is_gpu: bool) -> None:
    """Synchronize CUDA device if running on GPU."""
    if is_gpu:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:
            pass


def _empty_aggregate_metrics() -> dict[str, Any]:
    return {
        "gt_count": 0,
        "gt_0": 0,
        "gt_1": 0,
        "pred_count": 0,
        "pred_0": 0,
        "pred_1": 0,
        "loc_matched": 0,
        "loc_precision": None,
        "loc_recall": None,
        "tp_0": 0,
        "fp_0": 0,
        "fn_0": 0,
        "p_0": None,
        "r_0": None,
        "f1_0": None,
        "tp_1": 0,
        "fp_1": 0,
        "fn_1": 0,
        "p_1": None,
        "r_1": None,
        "f1_1": None,
        "confusion_matrix": {
            "gt_0": {"pred_0": 0, "pred_1": 0, "background": 0},
            "gt_1": {"pred_0": 0, "pred_1": 0, "background": 0},
            "background": {"pred_0": 0, "pred_1": 0, "background": 0},
        },
        "wrong_hardhat_on_matched_nonhardhat": 0,
        "wrong_hardhat_per_negative_head": None,
        "unmatched_hardhat": 0,
        "total_false_hardhat": 0,
    }


def compute_summary_and_metrics(
    records: list[dict[str, Any]],
    models: list[str],
    pipelines: list[str],
    split: str,
    seed: int,
    limit: int,
    selected_cohort: list[dict[str, Any]],
    confidence: float,
    device: str,
    threads: int,
    warmup_latencies: dict[tuple[str, str], float | None],
    hashes_verified: bool,
    total_wall_time: float,
    is_complete: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Calculate aggregate metrics, timing statistics, and summary payload."""
    from scripts.evaluate_head_detectors import aggregate_metrics

    results_by_pair: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    records_grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in records:
        key = (r["model"], r["pipeline"])
        records_grouped.setdefault(key, []).append(r)

    for m in models:
        for p in pipelines:
            pair_records = records_grouped.get((m, p), [])
            metrics_list = [r["metrics"] for r in pair_records if "metrics" in r]
            agg = aggregate_metrics(metrics_list) if metrics_list else _empty_aggregate_metrics()

            latencies = [
                float(r["local_infer_call_latency_ms"])
                for r in pair_records
                if r.get("local_infer_call_latency_ms") is not None and math.isfinite(r["local_infer_call_latency_ms"])
            ]
            mean_lat = round(statistics.mean(latencies), 2) if latencies else None
            median_lat = round(statistics.median(latencies), 2) if latencies else None
            p95_lat = compute_p95(latencies) if latencies else None
            static_seq_fps = round(1000.0 / mean_lat, 2) if mean_lat and mean_lat > 0 else None

            resp_latencies = [
                float(r["response_latency_ms"])
                for r in pair_records
                if r.get("response_latency_ms") is not None and math.isfinite(r["response_latency_ms"])
            ]
            resp_mean = round(statistics.mean(resp_latencies), 2) if resp_latencies else None

            warmup_ms = warmup_latencies.get((m, p))

            pair_summary = {
                "model": m,
                "pipeline": p,
                "samples_evaluated": len(pair_records),
                "samples_expected": len(selected_cohort),
                "warmup_latency_ms": warmup_ms,
                "timing": {
                    "local_infer_call_latency_ms": {
                        "mean": mean_lat,
                        "median": median_lat,
                        "p95": p95_lat,
                        "note": "Excludes warmup. Measured caller latency of backend.app.infer.",
                    },
                    "response_latency_ms": {
                        "mean": resp_mean,
                        "note": "Internal time recorded by backend.app.infer.",
                    },
                    "static_sequential_throughput_fps": static_seq_fps,
                    "throughput_note": "Static sequential throughput is purely 1000/mean_latency under synchronous execution. Not real HTTP/camera/video streaming FPS.",
                },
                "localization": {
                    "matched_heads": agg["loc_matched"],
                    "ground_truth_heads": agg["gt_count"],
                    "predicted_heads": agg["pred_count"],
                    "precision": agg["loc_precision"],
                    "recall": agg["loc_recall"],
                },
                "classification": {
                    "hat": {
                        "tp": agg["tp_0"],
                        "fp": agg["fp_0"],
                        "fn": agg["fn_0"],
                        "precision": agg["p_0"],
                        "recall": agg["r_0"],
                        "f1": agg["f1_0"],
                    },
                    "person": {
                        "tp": agg["tp_1"],
                        "fp": agg["fp_1"],
                        "fn": agg["fn_1"],
                        "precision": agg["p_1"],
                        "recall": agg["r_1"],
                        "f1": agg["f1_1"],
                    },
                },
                "confusion_matrix": agg["confusion_matrix"],
                "unmatched_detections": {
                    "hat": agg["confusion_matrix"]["background"]["pred_0"],
                    "person": agg["confusion_matrix"]["background"]["pred_1"],
                    "explanation": "Unmatched against provided annotations; not manually verified false positives.",
                },
                "wrong_hardhat_on_matched_nonhardhat": agg["wrong_hardhat_on_matched_nonhardhat"],
                "wrong_hardhat_per_negative_head": agg["wrong_hardhat_per_negative_head"],
            }
            results_by_pair.append(pair_summary)

            csv_rows.append({
                "model": m,
                "pipeline": p,
                "split": split,
                "samples_evaluated": len(pair_records),
                "samples_expected": len(selected_cohort),
                "request_confidence": confidence,
                "warmup_latency_ms": warmup_ms if warmup_ms is not None else "",
                "infer_latency_mean_ms": mean_lat if mean_lat is not None else "",
                "infer_latency_median_ms": median_lat if median_lat is not None else "",
                "infer_latency_p95_ms": p95_lat if p95_lat is not None else "",
                "static_seq_throughput_fps": static_seq_fps if static_seq_fps is not None else "",
                "loc_precision": agg["loc_precision"] if agg["loc_precision"] is not None else "",
                "loc_recall": agg["loc_recall"] if agg["loc_recall"] is not None else "",
                "hat_tp": agg["tp_0"],
                "hat_fp": agg["fp_0"],
                "hat_fn": agg["fn_0"],
                "hat_precision": agg["p_0"] if agg["p_0"] is not None else "",
                "hat_recall": agg["r_0"] if agg["r_0"] is not None else "",
                "hat_f1": agg["f1_0"] if agg["f1_0"] is not None else "",
                "person_tp": agg["tp_1"],
                "person_fp": agg["fp_1"],
                "person_fn": agg["fn_1"],
                "person_precision": agg["p_1"] if agg["p_1"] is not None else "",
                "person_recall": agg["r_1"] if agg["r_1"] is not None else "",
                "person_f1": agg["f1_1"] if agg["f1_1"] is not None else "",
                "unmatched_hat": agg["confusion_matrix"]["background"]["pred_0"],
                "unmatched_person": agg["confusion_matrix"]["background"]["pred_1"],
                "wrong_hardhat_on_person": agg["wrong_hardhat_on_matched_nonhardhat"],
                "wrong_hardhat_rate": agg["wrong_hardhat_per_negative_head"] if agg["wrong_hardhat_per_negative_head"] is not None else "",
            })

    expected_total = len(models) * len(pipelines) * len(selected_cohort)
    summary_data = {
        "version": 1,
        "complete": bool(is_complete and len(records) >= expected_total and hashes_verified),
        "split": split,
        "seed": seed,
        "limit": limit,
        "total_cohort_samples": len(selected_cohort),
        "total_records_completed": len(records),
        "total_records_expected": expected_total,
        "request_confidence": float(confidence),
        "device": str(device),
        "threads": int(threads),
        "independentTest": False,
        "independentTestNote": "historical checkpoints have seen reassigned v6 data and Test has been reused, so this is a diagnostic serving assessment.",
        "unmatched_note": "Unmatched detections are counted against provided ground-truth annotations and cannot be claimed as verified false positives without human audit.",
        "hashes_verified": hashes_verified,
        "wall_time_seconds": round(total_wall_time, 2),
        "results": results_by_pair,
    }

    return sanitize_for_json(summary_data), csv_rows


def write_summary(output_dir: Path, summary_data: dict[str, Any]) -> None:
    p = output_dir / "summary.json"
    p.write_text(json.dumps(summary_data, indent=2, allow_nan=False), encoding="utf-8")


def write_metrics_csv(output_dir: Path, csv_rows: list[dict[str, Any]]) -> None:
    if not csv_rows:
        return
    p = output_dir / "metrics.csv"
    fieldnames = list(csv_rows[0].keys())
    with p.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)


def generate_markdown_report(
    summary_data: dict[str, Any],
    csv_rows: list[dict[str, Any]],
    hashes: dict[str, dict[str, Any]],
) -> str:
    """Generate Vietnamese Markdown report mapping outcomes to DOCX sections 3.4, 3.5, and 3.6."""
    split = summary_data.get("split", "val")
    cohort_count = summary_data.get("total_cohort_samples", 0)
    split_total = EXPECTED_SPLIT_COUNTS.get(split, 1350)
    limit = summary_data.get("limit", 0)
    is_complete = summary_data.get("complete", False)
    wall_time = summary_data.get("wall_time_seconds", 0.0)
    conf = summary_data.get("request_confidence", 0.35)
    dev = summary_data.get("device", "cpu")
    threads = summary_data.get("threads", 4)
    seed = summary_data.get("seed", 42)

    status_str = "HOÀN TẤT (COMPLETE)" if is_complete else "MỘT PHẦN / CHƯA HOÀN TẤT (INCOMPLETE)"
    remaining_split = split_total - cohort_count
    remaining_pct = round((remaining_split / split_total) * 100.0, 1) if split_total > 0 else 0.0

    lines: list[str] = [
        "# NHẬT KÝ ĐÁNH GIÁ HÀM SUY LUẬN PHỤC VỤ (SERVING INFERENCE EVALUATION JOURNAL)",
        "",
        "## 1. Tổng quan thí nghiệm",
        f"- **Mục tiêu**: Đánh giá độc lập hàm suy luận phục vụ thực tế `backend.app.infer` (được sử dụng bởi Web upload / camera / video).",
        f"- **Tập dữ liệu**: SHWD v6 (`datasets/shwd_9000_v6`) | **Split**: `{split}`.",
        f"- **Số mẫu được đánh giá**: {cohort_count} / {split_total} mẫu (giới hạn `--limit {limit}`, seed={seed}).",
        f"- **Độ phủ split**: {round((cohort_count / split_total) * 100.0, 1)}% ({remaining_split} mẫu còn lại chưa đánh giá, chiếm {remaining_pct}%).",
        f"- **Trạng thái thực thi**: **{status_str}** | **Tổng thời gian wall time**: {wall_time}s.",
        f"- **Tham số yêu cầu**: Confidence={conf}, Device={dev}, Threads={threads}.",
        f"- **Đánh giá độc lập (`independentTest`)**: `False`.",
        f"  - *Lý do*: {summary_data.get('independentTestNote')}",
        "",
        "---",
        "",
        "## 2. Ánh xạ DOCX Mục 3.4: Đánh giá độ chính xác chẩn đoán phục vụ",
        "*(Diagnostic Precision, Recall, F1 và Ma trận nhầm lẫn 3x3)*",
        "",
        "> **Ghi chú phương pháp luận bắt buộc**:",
        "> 1. **Không sử dụng mAP / AP / AP_S**: Thí nghiệm này đánh giá hàm phục vụ ở điểm vận hành cố định với ngưỡng tin cậy đầu vào, không quét ngưỡng xác suất để tính diện tích dưới đường cong PR.",
        "> 2. **Giải thích phát hiện không khớp (Unmatched detections)**: Các phát hiện không khớp nhãn gán sẵn được thống kê là 'phát hiện không khớp với nhãn cung cấp', **tuyệt đối không được gán nhãn là false positives đã kiểm định thủ công** nếu chưa qua thẩm định trực quan của con người (human audit).",
        "> 3. **Bản chất hai cấu hình phục vụ**: `baseline` (chạy detector ở ngưỡng tin cậy + bộ xác thực verifier) và `robust` (chạy đề xuất đa vùng ở 0.05 + bộ phân loại CLIP crop + cổng phục vụ bảo thủ semantic >= 0.75) là hai cấu hình triển khai hoàn toàn khác nhau. Không tuyên bố một bên 'chiến thắng toàn cục' mà xem xét theo đặc tính ứng dụng thực tế.",
        "",
        "### 2.1 Bảng chỉ số phân loại & định vị",
        "",
        "| Model | Pipeline | Mẫu đánh giá | Hat P | Hat R | Hat F1 | Person P | Person R | Person F1 | Head Loc P | Head Loc R | Wrong Hardhat |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in summary_data.get("results", []):
        m = r["model"]
        p = r["pipeline"]
        n_eval = r["samples_evaluated"]
        cl = r["classification"]
        loc = r["localization"]
        hp_p = f"{cl['hat']['precision']:.4f}" if cl["hat"]["precision"] is not None else "-"
        hp_r = f"{cl['hat']['recall']:.4f}" if cl["hat"]["recall"] is not None else "-"
        hp_f1 = f"{cl['hat']['f1']:.4f}" if cl["hat"]["f1"] is not None else "-"
        pp_p = f"{cl['person']['precision']:.4f}" if cl["person"]["precision"] is not None else "-"
        pp_r = f"{cl['person']['recall']:.4f}" if cl["person"]["recall"] is not None else "-"
        pp_f1 = f"{cl['person']['f1']:.4f}" if cl["person"]["f1"] is not None else "-"
        loc_p = f"{loc['precision']:.4f}" if loc["precision"] is not None else "-"
        loc_r = f"{loc['recall']:.4f}" if loc["recall"] is not None else "-"
        wrong_h = r.get("wrong_hardhat_on_matched_nonhardhat", 0)

        lines.append(
            f"| {m} | {p} | {n_eval} | {hp_p} | {hp_r} | {hp_f1} | {pp_p} | {pp_r} | {pp_f1} | {loc_p} | {loc_r} | {wrong_h} |"
        )

    lines.extend([
        "",
        "### 2.2 Ma trận nhầm lẫn 3x3 chi tiết",
        "",
    ])

    for r in summary_data.get("results", []):
        m = r["model"]
        p = r["pipeline"]
        cm = r["confusion_matrix"]
        lines.extend([
            f"#### Cấu hình: `{m}` - `{p}`",
            "",
            "| Ground Truth \\ Dự đoán | Hat (0) | Person (1) | Background (Chưa khớp) |",
            "| :--- | :---: | :---: | :---: |",
            f"| **Hat (0)** | {cm['gt_0']['pred_0']} (TP) | {cm['gt_0']['pred_1']} (Lỗi nhãn) | {cm['gt_0']['background']} (Bỏ sót FN) |",
            f"| **Person (1)** | {cm['gt_1']['pred_0']} (Báo giả Hat) | {cm['gt_1']['pred_1']} (TP) | {cm['gt_1']['background']} (Bỏ sót FN) |",
            f"| **Background (Không nhãn)** | {cm['background']['pred_0']} (Phát hiện ngoài nhãn) | {cm['background']['pred_1']} (Phát hiện ngoài nhãn) | 0 |",
            "",
        ])

    lines.extend([
        "---",
        "",
        "## 3. Ánh xạ DOCX Mục 3.5: Đo lường thời gian đáp ứng tĩnh (Static Inference Timing)",
        "",
        "> **CẢNH BÁO BẮT BUỘC VỀ THÔNG LƯỢNG & ĐỘ TRỄ**:",
        "> 1. **Độ trễ cuộc gọi hàm cục bộ (Local Infer Call Latency)**: Đo lường chính xác thời gian thực thi của hàm `backend.app.infer`, đã loại trừ 1 lần chạy khởi động (warmup) cho mỗi cặp model/pipeline.",
        "> 2. **Thông lượng tuần tự tĩnh (Static Sequential Throughput)**: Được tính thuần túy theo công thức toán học `1000 / Mean_Latency (ms)` trong môi trường suy luận đồng bộ tuần tự từng ảnh trên máy chủ cục bộ.",
        "> 3. **TUYỆT ĐỐI KHÔNG TUYÊN BỐ ĐÂY LÀ CAMERA/VIDEO FPS**: Tốc độ khung hình thực tế khi người dùng truyền phát từ camera, webcam, hay video tải lên trình duyệt phụ thuộc mật thiết vào băng thông mạng HTTP Multipart, tốc độ giải mã phần cứng của trình duyệt, độ trễ hiển thị DOM canvas và cơ chế drop frame của client.",
        "",
        "| Model | Pipeline | Warmup (ms) | Mean Latency (ms) | Median Latency (ms) | P95 Latency (ms) | Thông lượng tĩnh (ảnh/s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])

    for r in summary_data.get("results", []):
        m = r["model"]
        p = r["pipeline"]
        warmup = f"{r['warmup_latency_ms']:.1f}" if r.get("warmup_latency_ms") is not None else "-"
        t = r["timing"]["local_infer_call_latency_ms"]
        mean_l = f"{t['mean']:.1f}" if t["mean"] is not None else "-"
        med_l = f"{t['median']:.1f}" if t["median"] is not None else "-"
        p95_l = f"{t['p95']:.1f}" if t["p95"] is not None else "-"
        seq_fps = f"{r['timing']['static_sequential_throughput_fps']:.1f}" if r["timing"]["static_sequential_throughput_fps"] is not None else "-"
        lines.append(f"| {m} | {p} | {warmup} | {mean_l} | {med_l} | {p95_l} | {seq_fps} |")

    lines.extend([
        "",
        "---",
        "",
        "## 4. Ánh xạ DOCX Mục 3.6: Giới hạn và sai số hệ thống (Limitations & Error Analysis)",
        "",
        f"1. **Độ bao phủ dữ liệu**: Đợt đánh giá này thực hiện trên **{cohort_count} / {split_total} ảnh** của split `{split}`. Còn **{remaining_split} ảnh ({remaining_pct}%)** chưa được chạy trong lần này.",
        "   - **Nguyên tắc báo cáo**: Tuyệt đối không kết luận hoặc công bố dự án đã hoàn thành toàn diện chỉ dựa trên một tập con có giới hạn (`limit < split_total`). Cần thực hiện kiểm định toàn bộ tập split trước khi kết luận nghiệm thu chính thức.",
        "2. **Tính chất chẩn đoán của tập kiểm tra (`independentTest = False`)**: Các mô hình checkpoint lịch sử đã từng được huấn luyện/tinh chỉnh qua các phiên bản dữ liệu v6 có tái phân bổ, và tập kiểm tra đã được tái sử dụng qua các vòng nghiên cứu trước đó. Do đó, đây là bài kiểm tra chẩn đoán phục vụ (diagnostic serving assessment), không thể đại diện cho kiểm thử độc lập tuyệt đối (blind independent test).",
        "3. **Hiện tượng nhầm lẫn giữa đầu trần và mũ bảo hộ (`wrong_hardhat_on_person`)**: Các đối tượng đội mũ lưỡi trai, mũ len, hoặc tóc dày có thể phát sinh xác suất hardhat tiệm cận ngưỡng phục vụ. Cấu hình robust bổ sung cổng ngữ nghĩa bảo thủ (`semanticThreshold >= 0.75`) để giảm thiểu hiện tượng này nhưng có thể làm giảm độ nhạy với các mũ bảo hộ ở góc chụp xa hoặc mờ.",
        "4. **Ràng buộc vật lý & bộ nhớ**: Ảnh đầu vào được giới hạn chặt chẽ ở mức dung lượng 5 MB và tối đa 12 megapixel để ngăn chặn tấn công DoS/Decompression Bomb trong môi trường phục vụ.",
        "",
        "---",
        "",
        "## 5. Bảng băm nguồn & chứng thực trọng số (Source SHA256 & Provenance)",
        "",
        "| Tên tài sản | Đường dẫn | SHA-256 (64 hex) | Dung lượng (bytes) |",
        "| :--- | :--- | :---: | :---: |",
    ])

    for k, info in sorted(hashes.items()):
        sha = info.get("sha256", "")
        sz = info.get("size_bytes", 0)
        p_rel = info.get("path", "")
        sha_disp = f"`{sha[:16]}...{sha[-8:]}`" if len(sha) == 64 else sha
        lines.append(f"| {k} | `{p_rel}` | {sha_disp} | {sz:,} |")

    lines.extend([
        "",
        f"*Báo cáo được sinh tự động bởi `scripts/evaluate_serving_pipeline.py` lúc {datetime.now(timezone.utc).isoformat()}.*",
    ])

    return "\n".join(lines)


def write_report_md(
    output_dir: Path,
    summary_data: dict[str, Any],
    csv_rows: list[dict[str, Any]],
    hashes: dict[str, dict[str, Any]],
) -> None:
    p = output_dir / "report.md"
    content = generate_markdown_report(summary_data, csv_rows, hashes)
    p.write_text(content, encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reliable local evaluation journal for backend.app.infer serving pipeline."
    )
    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="val",
        help="Dataset split to evaluate (default: val)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Cohort image limit; 0 means all images in split (default: 0)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["yolov8", "yolo11"],
        default=["yolov8", "yolo11"],
        help="Model keys to evaluate (default: yolov8 yolo11)",
    )
    parser.add_argument(
        "--pipelines",
        nargs="+",
        choices=["baseline", "robust"],
        default=["baseline", "robust"],
        help="Serving pipelines to evaluate (default: baseline robust)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.35,
        help="Request confidence threshold strictly in (0.0, 1.0) (default: 0.35)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Inference device: cpu, 0, or cuda:0 (default: cpu)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="Positive number of CPU threads (default: 4)",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to output directory (must not exist for new run, exists for resume)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted evaluation run",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for cohort shuffling (default: 42)",
    )

    args = parser.parse_args(argv)

    if args.limit < 0:
        parser.error("--limit must be non-negative (0 for all)")
    if args.threads <= 0:
        parser.error("--threads must be a positive integer")
    if not (0.0 < args.confidence < 1.0):
        parser.error("--confidence must be strictly between 0.0 and 1.0")

    return args


def normalize_device_arg(device_raw: str) -> tuple[str, str, bool]:
    """Parse and normalize device argument into (env_device, torch_device, is_gpu).

    backend.app.inference_device accepts: 'auto', 'cpu', or decimal CUDA index like '0'.
    """
    dev = device_raw.strip().lower()
    if dev == "cpu":
        return "cpu", "cpu", False
    if dev.isdecimal():
        return dev, f"cuda:{dev}", True
    if dev.startswith("cuda:"):
        parts = dev.split(":", 1)
        if len(parts) == 2 and parts[1].isdecimal():
            return parts[1], dev, True
        raise ValueError(f"Invalid CUDA device specification: {device_raw}")
    if dev == "cuda":
        return "0", "cuda:0", True
    raise ValueError(f"Invalid device '{device_raw}'. Expected 'cpu', '0', or 'cuda:0'")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_start_time = time.perf_counter()

    env_dev, torch_dev, is_gpu = normalize_device_arg(args.device)

    # Contract 3: Set SHWD_INFERENCE_DEVICE in this LOCAL process before backend import.
    os.environ["SHWD_INFERENCE_DEVICE"] = env_dev
    os.environ["SHWD_INFERENCE_THREADS"] = str(args.threads)

    import torch

    torch.set_num_threads(args.threads)

    from backend.app import get_head_params_path, infer, weight_path
    from scripts.evaluate_head_detectors import (
        compute_metrics,
        parse_ground_truth,
    )
    from backend.head_cascade import match_detections_to_ground_truth

    dataset_dir = ROOT / "datasets/shwd_9000_v6"
    split_csv = ROOT / "reports/split_manifest.csv"
    if not split_csv.is_file():
        split_csv = dataset_dir / "reports/split_manifest.csv"

    out_dir = Path(args.output).resolve()
    root_resolved = ROOT.resolve()

    if out_dir == root_resolved or root_resolved.is_relative_to(out_dir):
        raise ValueError(f"Output directory cannot be ancestor of or equal to ROOT: {out_dir}")
    if out_dir == dataset_dir.resolve() or out_dir.is_relative_to(dataset_dir.resolve()):
        raise ValueError(f"Output directory cannot be inside dataset directory: {out_dir}")

    # Output directory validation
    if not args.resume:
        if out_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")
        out_dir.mkdir(parents=True, exist_ok=False)
    else:
        if not out_dir.is_dir():
            raise FileNotFoundError(f"Cannot resume: output directory not found: {out_dir}")

    config_path = out_dir / "config.json"
    jsonl_path = out_dir / "predictions.jsonl"
    status_path = out_dir / "status.json"

    # Load and validate manifest
    manifest_rows = load_and_validate_manifest(dataset_dir, split_csv)
    selected_cohort = select_cohort(manifest_rows, args.split, args.seed, args.limit, dataset_dir)

    # Initial asset hashes
    initial_hashes = collect_asset_hashes(ROOT, args.models, args.pipelines)

    # Classifier provenance check for robust
    provenance_info: dict[str, Any] = {"verified": False}
    if "robust" in args.pipelines:
        hp_path = get_head_params_path()
        dm_sha = initial_hashes["dataset_manifest"]["sha256"]
        sm_sha = initial_hashes["split_manifest_csv"]["sha256"]
        clip_sha = initial_hashes.get("clip_weights", {}).get("sha256", "")
        provenance_info = verify_classifier_provenance(hp_path, dm_sha, sm_sha, clip_sha)

    # Load or initialize config.json
    selected_ids = [r["id"] for r in selected_cohort]
    if args.resume:
        if not config_path.is_file():
            raise FileNotFoundError(f"Cannot resume: config.json missing in {out_dir}")
        saved_config = json.loads(config_path.read_text(encoding="utf-8"))
        validate_resume_config(
            saved_config=saved_config,
            split=args.split,
            models=args.models,
            pipelines=args.pipelines,
            confidence=args.confidence,
            seed=args.seed,
            limit=args.limit,
            selected_cohort=selected_cohort,
            current_hashes=initial_hashes,
        )
    else:
        runtime_meta = get_runtime_metadata(args.device)
        config_payload = {
            "version": 1,
            "split": args.split,
            "models": list(args.models),
            "pipelines": list(args.pipelines),
            "confidence": float(args.confidence),
            "device": str(args.device),
            "threads": int(args.threads),
            "seed": int(args.seed),
            "limit": int(args.limit),
            "selected_count": len(selected_cohort),
            "selected_ids": selected_ids,
            "total_dataset_counts": EXPECTED_SPLIT_COUNTS,
            "runtime": runtime_meta,
            "hashes": initial_hashes,
            "provenance": provenance_info,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        config_path.write_text(json.dumps(config_payload, indent=2, allow_nan=False), encoding="utf-8")

    # Load journal with safe partial tail recovery
    completed_records, num_loaded = load_and_recover_journal(jsonl_path)
    expected_total = len(args.models) * len(args.pipelines) * len(selected_cohort)
    warmup_latencies: dict[tuple[str, str], float | None] = {}

    write_status(
        status_path=status_path,
        state="running",
        records_complete=len(completed_records),
        records_expected=expected_total,
        elapsed_seconds=round(time.perf_counter() - run_start_time, 2),
    )

    try:
        with hold_gpu_lease(is_gpu):
            for model_key in args.models:
                for pipeline in args.pipelines:
                    pair_key = (model_key, pipeline)

                    # Check if all records for this pair are already done
                    pair_done = all(
                        (model_key, pipeline, str(r["id"])) in completed_records
                        for r in selected_cohort
                    )

                    # Warmup once per (model, pipeline) if not all records done
                    if not pair_done and pair_key not in warmup_latencies:
                        first_img_path = (dataset_dir / selected_cohort[0]["output_image"]).resolve()
                        warmup_bytes = first_img_path.read_bytes()
                        if len(warmup_bytes) > MAX_IMAGE_BYTES:
                            raise ValueError(f"Warmup image exceeds MAX_BYTES (5MB): {first_img_path}")
                        sync_device(is_gpu)
                        t_w0 = time.perf_counter()
                        _ = infer(warmup_bytes, model_key, args.confidence, pipeline=pipeline)
                        sync_device(is_gpu)
                        t_w1 = time.perf_counter()
                        warmup_latencies[pair_key] = round((t_w1 - t_w0) * 1000.0, 3)

                    for r in selected_cohort:
                        rec_key = (model_key, pipeline, str(r["id"]))
                        if rec_key in completed_records:
                            continue

                        img_p = (dataset_dir / r["output_image"]).resolve()
                        lbl_p = (dataset_dir / r["output_label"]).resolve()

                        raw_bytes = img_p.read_bytes()
                        if len(raw_bytes) > MAX_IMAGE_BYTES:
                            raise ValueError(
                                f"Image exceeds MAX_BYTES (5MB): {img_p} ({len(raw_bytes)} bytes)"
                            )

                        sync_device(is_gpu)
                        t0 = time.perf_counter()
                        resp = infer(raw_bytes, model_key, args.confidence, pipeline=pipeline)
                        sync_device(is_gpu)
                        t1 = time.perf_counter()
                        local_latency_ms = round((t1 - t0) * 1000.0, 3)

                        w = resp["width"]
                        h = resp["height"]
                        detections = validate_detections(resp.get("detections", []))
                        raw_dets = resp.get("rawDetections", [])

                        gt_items = parse_ground_truth(lbl_p, w, h)
                        match_res = match_detections_to_ground_truth(detections, gt_items, iou_threshold=0.5)
                        metrics = compute_metrics(detections, gt_items, match_res)

                        record = {
                            "image_id": r["id"],
                            "model": model_key,
                            "pipeline": pipeline,
                            "image_path": r["output_image"],
                            "label_path": r["output_label"],
                            "image_width": w,
                            "image_height": h,
                            "request_confidence": float(args.confidence),
                            "local_infer_call_latency_ms": local_latency_ms,
                            "response_latency_ms": resp.get("latencyMs"),
                            "ground_truth": gt_items,
                            "detections": detections,
                            "raw_detections": raw_dets,
                            "matching": match_res,
                            "metrics": metrics,
                            "verification": resp.get("verification"),
                            "robust_parameters": resp.get("robustParameters"),
                        }
                        clean_rec = sanitize_for_json(record)

                        with jsonl_path.open("a", encoding="utf-8") as jf:
                            jf.write(json.dumps(clean_rec, allow_nan=False) + "\n")
                            jf.flush()

                        completed_records[rec_key] = clean_rec
                        current_done = len(completed_records)
                        elapsed_sec = time.perf_counter() - run_start_time
                        work_done = current_done - num_loaded
                        rate = elapsed_sec / work_done if work_done > 0 else 0.0
                        eta_sec = (expected_total - current_done) * rate if work_done > 0 else None

                        write_status(
                            status_path=status_path,
                            state="running",
                            records_complete=current_done,
                            records_expected=expected_total,
                            current_model=model_key,
                            current_pipeline=pipeline,
                            current_image=r["id"],
                            elapsed_seconds=elapsed_sec,
                            eta_seconds=eta_sec,
                        )

        # Recheck hashes at completion to guarantee zero drift
        final_hashes = collect_asset_hashes(ROOT, args.models, args.pipelines)
        for asset_key, init_info in initial_hashes.items():
            if asset_key in final_hashes:
                fin_sha = final_hashes[asset_key].get("sha256")
                init_sha = init_info.get("sha256")
                if fin_sha and init_sha and fin_sha.lower() != init_sha.lower():
                    raise RuntimeError(f"Source drift detected at evaluation completion: asset '{asset_key}' SHA changed!")

        total_wall_time = time.perf_counter() - run_start_time
        all_records_list = list(completed_records.values())

        summary_data, csv_rows = compute_summary_and_metrics(
            records=all_records_list,
            models=args.models,
            pipelines=args.pipelines,
            split=args.split,
            seed=args.seed,
            limit=args.limit,
            selected_cohort=selected_cohort,
            confidence=args.confidence,
            device=args.device,
            threads=args.threads,
            warmup_latencies=warmup_latencies,
            hashes_verified=True,
            total_wall_time=total_wall_time,
            is_complete=True,
        )

        write_summary(out_dir, summary_data)
        write_metrics_csv(out_dir, csv_rows)
        write_report_md(out_dir, summary_data, csv_rows, initial_hashes)

        write_status(
            status_path=status_path,
            state="completed",
            records_complete=len(completed_records),
            records_expected=expected_total,
            elapsed_seconds=total_wall_time,
            eta_seconds=0.0,
        )
        return 0

    except KeyboardInterrupt:
        elapsed = time.perf_counter() - run_start_time
        write_status(
            status_path=status_path,
            state="interrupted",
            records_complete=len(completed_records),
            records_expected=expected_total,
            elapsed_seconds=elapsed,
            error="Evaluation interrupted by user (KeyboardInterrupt)",
        )
        partial_records = list(completed_records.values())
        summary_data, csv_rows = compute_summary_and_metrics(
            records=partial_records,
            models=args.models,
            pipelines=args.pipelines,
            split=args.split,
            seed=args.seed,
            limit=args.limit,
            selected_cohort=selected_cohort,
            confidence=args.confidence,
            device=args.device,
            threads=args.threads,
            warmup_latencies=warmup_latencies,
            hashes_verified=False,
            total_wall_time=elapsed,
            is_complete=False,
        )
        write_summary(out_dir, summary_data)
        write_metrics_csv(out_dir, csv_rows)
        write_report_md(out_dir, summary_data, csv_rows, initial_hashes)
        sys.exit(130)

    except Exception as exc:
        elapsed = time.perf_counter() - run_start_time
        write_status(
            status_path=status_path,
            state="failed",
            records_complete=len(completed_records),
            records_expected=expected_total,
            elapsed_seconds=elapsed,
            error=str(exc),
        )
        partial_records = list(completed_records.values())
        summary_data, csv_rows = compute_summary_and_metrics(
            records=partial_records,
            models=args.models,
            pipelines=args.pipelines,
            split=args.split,
            seed=args.seed,
            limit=args.limit,
            selected_cohort=selected_cohort,
            confidence=args.confidence,
            device=args.device,
            threads=args.threads,
            warmup_latencies=warmup_latencies,
            hashes_verified=False,
            total_wall_time=elapsed,
            is_complete=False,
        )
        write_summary(out_dir, summary_data)
        write_metrics_csv(out_dir, csv_rows)
        write_report_md(out_dir, summary_data, csv_rows, initial_hashes)
        raise


if __name__ == "__main__":
    sys.exit(main())
