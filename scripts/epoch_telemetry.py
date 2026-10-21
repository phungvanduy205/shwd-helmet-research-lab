"""Epoch telemetry callback for ultralytics YOLO training.

Provides lightweight, stdlib-only callback telemetry for YOLO training runs.
Records per-class detection metrics (precision, recall, f1, mAP50, mAP50-95,
support) for SHWD classes (0: hat, 1: person) at each validated epoch and
atomically persists them to 'epoch-metrics.json' in trainer.save_dir.
"""
from __future__ import annotations

import json
import logging
import math
import os
import sys
import warnings
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SHWD_CLASSES = {0: "hat", 1: "person"}
MAX_SIDECAR_ROWS = 500
MAX_SIDECAR_BYTES = 2 * 1024 * 1024  # 2 MiB


def _is_final_eval_call() -> bool:
    """Return True if currently executing inside trainer.final_eval()."""
    try:
        frame = sys._getframe(1)
        while frame:
            if frame.f_code.co_name == "final_eval":
                return True
            frame = frame.f_back
    except (AttributeError, ValueError):
        pass
    return False


def _clean_metric_val(val: Any) -> float | None:
    """Validate and return float in [0.0, 1.0] or None."""
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        if math.isfinite(f) and 0.0 <= f <= 1.0:
            return round(f, 5)
    except (ValueError, TypeError, OverflowError):
        pass
    return None


def _clean_support_val(val: Any) -> int | None:
    """Validate and return non-negative int or None."""
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        if math.isfinite(f) and f >= 0 and f.is_integer():
            return int(f)
    except (ValueError, TypeError, OverflowError):
        pass
    return None


def _extract_per_class_metrics(trainer: Any) -> dict[str, Any] | None:
    """Extract per-class metrics for SHWD classes from trainer.validator.metrics.

    Returns dict mapping class name to metrics dict (or None for missing class),
    or None if ontology is mismatched or metrics are unavailable.
    """
    # 1. Inspect trainer names and validate ontology
    names_source = None
    if hasattr(trainer, "data") and isinstance(trainer.data, dict) and "names" in trainer.data:
        names_source = trainer.data["names"]
    elif hasattr(trainer, "model") and hasattr(trainer.model, "names"):
        names_source = trainer.model.names
    elif hasattr(trainer, "validator") and hasattr(trainer.validator, "names"):
        names_source = trainer.validator.names

    names_dict: dict[int, str] = {}
    if isinstance(names_source, (list, tuple)):
        names_dict = {i: str(v).strip().lower() for i, v in enumerate(names_source)}
    elif isinstance(names_source, dict):
        for k, v in names_source.items():
            try:
                names_dict[int(k)] = str(v).strip().lower()
            except (ValueError, TypeError):
                pass

    # Reject mismatched ontology: must have class 0 as 'hat' and class 1 as 'person'
    if len(names_dict) != 2 or names_dict.get(0) != "hat" or names_dict.get(1) != "person":
        logger.warning(
            "Ontology mismatch: expected SHWD classes {0: 'hat', 1: 'person'}, got %s",
            names_dict,
        )
        return None

    validator = getattr(trainer, "validator", None)
    if validator is None:
        return None
    val_metrics = getattr(validator, "metrics", None)
    if val_metrics is None:
        return None

    # Get ap_class_index (class IDs present in validation)
    ap_classes = getattr(val_metrics, "ap_class_index", None)
    if ap_classes is None and hasattr(val_metrics, "box"):
        ap_classes = getattr(val_metrics.box, "ap_class_index", None)

    if ap_classes is None:
        return None

    try:
        ap_class_list = [int(x) for x in ap_classes]
    except (TypeError, ValueError):
        return None

    # nt_per_class for support
    nt_per_class = getattr(val_metrics, "nt_per_class", None)

    # Function to get class_result
    class_result_fn = getattr(val_metrics, "class_result", None)
    if not callable(class_result_fn) and hasattr(val_metrics, "box"):
        class_result_fn = getattr(val_metrics.box, "class_result", None)

    if not callable(class_result_fn):
        return None

    per_class: dict[str, Any] = {}
    has_valid_class = False

    for cls_id, cls_name in SHWD_CLASSES.items():
        if cls_id not in ap_class_list:
            # Missing class in this validation run; remain null
            per_class[cls_name] = None
            continue

        try:
            res_idx = ap_class_list.index(cls_id)
            p, r, m50, m95 = class_result_fn(res_idx)
        except Exception:
            per_class[cls_name] = None
            continue

        p_clean = _clean_metric_val(p)
        r_clean = _clean_metric_val(r)
        m50_clean = _clean_metric_val(m50)
        m95_clean = _clean_metric_val(m95)

        if p_clean is not None and r_clean is not None:
            f1_clean = round((2.0 * p_clean * r_clean) / (p_clean + r_clean), 5) if (p_clean + r_clean) > 0 else 0.0
        else:
            f1_clean = None

        sup_clean = None
        if nt_per_class is not None:
            try:
                sup_clean = _clean_support_val(nt_per_class[cls_id])
            except (IndexError, TypeError, KeyError):
                sup_clean = None

        per_class[cls_name] = {
            "precision": p_clean,
            "recall": r_clean,
            "f1": f1_clean,
            "map50": m50_clean,
            "map5095": m95_clean,
            "support": sup_clean,
        }
        has_valid_class = True

    return per_class if has_valid_class else None


def _upsert_epoch_metrics(save_dir: Path, epoch: int, per_class: dict[str, Any] | None) -> None:
    """Atomic bounded upsert into save_dir/epoch-metrics.json."""
    sidecar_path = save_dir / "epoch-metrics.json"
    rows_map: dict[int, dict[str, Any]] = {}

    if sidecar_path.is_file():
        try:
            stat = sidecar_path.stat()
            if 0 < stat.st_size <= MAX_SIDECAR_BYTES:
                content = sidecar_path.read_text(encoding="utf-8", errors="replace")
                data = json.loads(content)
                if isinstance(data, dict) and data.get("version") == 1 and isinstance(data.get("rows"), list):
                    for r in data["rows"]:
                        if isinstance(r, dict) and "epoch" in r:
                            ep = r["epoch"]
                            if isinstance(ep, int) and ep > 0:
                                rows_map[ep] = r
        except Exception as read_exc:
            logger.warning("Failed to read existing sidecar %s: %s", sidecar_path, read_exc)

    # Upsert current epoch row
    rows_map[epoch] = {
        "epoch": epoch,
        "perClass": per_class,
    }

    # Sort rows by epoch
    sorted_rows = [rows_map[ep] for ep in sorted(rows_map.keys())]

    # Bounded history
    if len(sorted_rows) > MAX_SIDECAR_ROWS:
        sorted_rows = sorted_rows[-MAX_SIDECAR_ROWS:]

    payload = {
        "version": 1,
        "rows": sorted_rows,
    }

    # Atomic write via temporary file in save_dir
    save_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = save_dir / f".epoch-metrics.json.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        tmp_path.replace(sidecar_path)
    finally:
        if tmp_path.is_file():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def record_epoch(trainer: Any) -> None:
    """Callback registered on 'on_fit_epoch_end' to record per-class epoch metrics."""
    try:
        if trainer is None:
            return

        # Guard 1: Skip if called from trainer.final_eval()
        if _is_final_eval_call():
            return

        # Guard 2: Skip if epoch is outside valid range
        epochs_total = getattr(trainer, "epochs", None)
        current_epoch_idx = getattr(trainer, "epoch", None)
        if current_epoch_idx is None:
            return
        if epochs_total is not None and current_epoch_idx >= epochs_total:
            return

        # Guard 3: Skip validation-skipped epochs
        args = getattr(trainer, "args", None)
        val_arg = getattr(args, "val", True)
        is_final = epochs_total is not None and (current_epoch_idx + 1 >= epochs_total)
        stopper = getattr(trainer, "stopper", None)
        possible_stop = getattr(stopper, "possible_stop", False) if stopper else False
        stop_flag = getattr(trainer, "stop", False)

        if not (val_arg or is_final or possible_stop or stop_flag):
            # Validation was not executed for this epoch
            return

        save_dir_raw = getattr(trainer, "save_dir", None)
        if not save_dir_raw:
            return
        save_dir = Path(save_dir_raw)

        # 1-based epoch number matching results.csv
        epoch_num = int(current_epoch_idx) + 1

        per_class = _extract_per_class_metrics(trainer)

        _upsert_epoch_metrics(save_dir, epoch_num, per_class)

    except Exception as exc:
        warnings.warn(f"epoch_telemetry failed to record epoch: {exc}", stacklevel=2)
        logger.warning("epoch_telemetry failed to record epoch: %s", exc)


def attach_epoch_telemetry(model: Any) -> None:
    """Register record_epoch callback on on_fit_epoch_end for a YOLO model."""
    if hasattr(model, "add_callback"):
        model.add_callback("on_fit_epoch_end", record_epoch)
    else:
        warnings.warn("Model does not support add_callback; epoch telemetry not attached.", stacklevel=2)
