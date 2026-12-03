"""Live training progress adapter for occlusion CPU experiment.

Provides lightweight, read-only telemetry parsing for YOLO training runs.
Parses status JSON, results CSV, and the tail of tqdm log output without
heavy torch/YOLO dependencies or background processes.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EXPERIMENT_NAME = "occlusion_20261021_cpu"
MODELS = ["yolov8n", "yolo11n"]
MAX_LOG_TAIL_BYTES = 128 * 1024  # Read at most 128 KiB from log tail
MAX_CSV_HISTORY = 500
STALE_THRESHOLD_SECONDS = 120.0
MAX_SIDECAR_BYTES = 2 * 1024 * 1024  # 2 MiB
ALLOWED_CLASSES = ("hat", "person")

# Regex for training progress line:
# e.g. "       8/12         0G      1.374     0.5675     0.9608        346        640: 25% ━━━───────── 165/641 1.6s/it 4:20<12:56"
# or   "       7/12         0G      1.399     0.5672     0.9551        160        640: 87% [bar] 560/641 1.5s/it 15:25<2:02"
TRAIN_LINE_PATTERN = re.compile(
    r"^\s*(\d+)/(\d+)\s+"                 # 1: epoch, 2: total_epochs
    r"\S+\s+"                             # GPU_mem (e.g. 0G)
    r"([0-9\.]+)\s+"                      # 3: box_loss
    r"([0-9\.]+)\s+"                      # 4: cls_loss
    r"([0-9\.]+)\s+"                      # 5: dfl_loss
    r"\d+\s+\d+:\s*"                      # Instances, Size:
    r"(\d+)%\s*"                          # 6: percent
    r".*?\s*"                             # progress bar
    r"(\d+)/(\d+)"                        # 7: batch_idx, 8: batch_total
    r"(?:\s+([\d\.]+(?:s/it|it/s)))?"     # 9: rate (optional)
    r"(?:\s+([\d\.:]+s?)(?:<([\d\.:]+s?))?)?"  # 10: elapsed, 11: eta (optional)
    r"\s*$"
)

# Regex for validation progress line:
# e.g. "Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 47% [bar] 36/76 1.1it/s 30.9s<35.1s"
VAL_LINE_PATTERN = re.compile(
    r"^\s*(?:Class\s+Images\s+Instances\s+Box\(.*?\)|\S+:\s*val|val:)?.*?"
    r"mAP50-95\)?:\s*"                    # prefix ending with mAP50-95):
    r"(\d+)%\s*"                          # 1: percent
    r".*?\s*"                             # progress bar
    r"(\d+)/(\d+)"                        # 2: batch_idx, 3: batch_total
    r"(?:\s+([\d\.]+(?:s/it|it/s)))?"     # 4: rate (optional)
    r"(?:\s+([\d\.:]+s?)(?:<([\d\.:]+s?))?)?"  # 5: elapsed, 6: eta (optional)
    r"\s*$"
)

ANSI_ESCAPE_PATTERN = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]")


def normalize_model_id(val: Any) -> str | None:
    """Normalize model string to yolov8n or yolo11n."""
    if not val:
        return None
    s = str(val).lower().strip()
    if "yolo11" in s or "11n" in s:
        return "yolo11n"
    if "yolov8" in s or "v8n" in s or "yolo8" in s:
        return "yolov8n"
    return s


def get_file_mtime_safely(path: Path) -> float | None:
    """Return file st_mtime safely catching OSError including removal."""
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def parse_nonnegative_int(val: Any, default: int | None = None) -> int | None:
    """Parse non-negative finite integral number safely catching ValueError, TypeError, OverflowError."""
    if val is None:
        return default
    try:
        f = float(val)
        if not math.isfinite(f) or f < 0:
            return default
        i = int(f)
        return i if i >= 0 else default
    except (ValueError, TypeError, OverflowError):
        return default


def parse_duration_seconds(time_str: str | None) -> float | None:
    """Parse time string like '12:56', '1:01', '15:25', '1:15:25', '30.9s', '1.7s' to seconds."""
    if not time_str:
        return None
    s = time_str.strip().rstrip("s")
    parts = s.split(":")
    try:
        if len(parts) == 1:
            val = float(parts[0])
            return val if math.isfinite(val) and val >= 0 else None
        elif len(parts) == 2:
            m = float(parts[0])
            sec = float(parts[1])
            val = m * 60.0 + sec
            return val if math.isfinite(val) and val >= 0 else None
        elif len(parts) == 3:
            h = float(parts[0])
            m = float(parts[1])
            sec = float(parts[2])
            val = h * 3600.0 + m * 60.0 + sec
            return val if math.isfinite(val) and val >= 0 else None
    except (ValueError, TypeError, OverflowError):
        return None
    return None


def parse_rate_seconds(rate_str: str | None) -> float | None:
    """Parse rate like '1.6s/it' or '1.1it/s' to seconds per batch."""
    if not rate_str:
        return None
    s = rate_str.strip().lower()
    try:
        if s.endswith("s/it"):
            val = float(s[:-4])
            return val if math.isfinite(val) and val >= 0 else None
        elif s.endswith("it/s"):
            val = float(s[:-4])
            if math.isfinite(val) and val > 0:
                return round(1.0 / val, 3)
    except (ValueError, TypeError, OverflowError):
        return None
    return None


def clean_error_message(err: Any) -> str | None:
    """Strip local filesystem paths and tracebacks from error string."""
    if not err:
        return None
    lines = [ln.strip() for ln in str(err).splitlines() if ln.strip()]
    if not lines:
        return None
    msg = lines[0]
    # Replace absolute local path patterns
    msg = re.sub(r"[A-Za-z]:\\[^\s:]+", "<path>", msg)
    msg = re.sub(r"/[^\s:]+", "<path>", msg)
    return msg[:200].strip()


def _clean_positive_float(val: Any) -> float | None:
    """Return finite non-negative float or None."""
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("nan", "null", "none", "inf", "-inf"):
        return None
    try:
        f = float(s)
        if math.isfinite(f) and f >= 0.0:
            return f
    except (ValueError, TypeError, OverflowError):
        pass
    return None


def _clean_metric_float(val: Any) -> float | None:
    """Return finite float in [0.0, 1.0] or None."""
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("nan", "null", "none", "inf", "-inf"):
        return None
    try:
        f = float(s)
        if math.isfinite(f) and 0.0 <= f <= 1.0:
            return f
    except (ValueError, TypeError, OverflowError):
        pass
    return None


def _calc_percent(idx: int | None, total: int | None) -> float | None:
    """Calculate bounded percentage 0.0 .. 100.0."""
    if idx is None or total is None or total <= 0:
        return None
    val = (float(idx) / float(total)) * 100.0
    return round(max(0.0, min(100.0, val)), 1)


def _clean_percent(val: Any) -> float | None:
    """Return a finite progress percentage in the inclusive 0..100 range."""
    try:
        number = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    return round(max(0.0, min(100.0, number)), 1)


def read_log_tail(log_path: Path, max_bytes: int = MAX_LOG_TAIL_BYTES) -> tuple[str, float | None]:
    """Read up to max_bytes from end of log file without loading the whole file.

    Drops initial partial fragment if bounded seek starts midline.
    Drops trailing fragment after the last CR/LF boundary.
    Supports CR-only, LF, and CRLF complete records.
    """
    try:
        stat = log_path.stat()
        mtime = stat.st_mtime
        size = stat.st_size
        if size == 0:
            return "", mtime
        with open(log_path, "rb") as f:
            if size > max_bytes:
                f.seek(size - max_bytes - 1)
                prev_byte = f.read(1)
                raw = f.read(max_bytes)
                if prev_byte not in (b"\r", b"\n"):
                    # Started midline; drop initial partial fragment up to first CR/LF
                    m = re.search(rb"[\r\n]+", raw)
                    if m:
                        raw = raw[m.end():]
                    else:
                        raw = b""
                elif prev_byte == b"\r" and raw.startswith(b"\n"):
                    # Midline split across CRLF boundary; drop orphan LF
                    raw = raw[1:]
            else:
                raw = f.read()

        # Drop trailing fragment after the last CR or LF boundary
        last_nl = max(raw.rfind(b"\n"), raw.rfind(b"\r"))
        if last_nl == -1:
            return "", mtime
        raw = raw[: last_nl + 1]

        return raw.decode("utf-8", errors="replace"), mtime
    except OSError:
        return "", None


def _read_recall_v14_batch_progress(root: Path) -> dict[str, Any]:
    """Read the newest recall-v14 tqdm line so the web view shows live batches."""
    artifacts = root / "artifacts"
    try:
        logs = [p for p in artifacts.glob("*recall-v14*.log") if p.is_file()]
        log_path = max(logs, key=lambda p: p.stat().st_mtime) if logs else None
    except OSError:
        log_path = None
    if log_path is None:
        return {}
    content, log_mtime = read_log_tail(log_path)
    for line in reversed(content.splitlines()):
        clean = ANSI_ESCAPE_PATTERN.sub("", line).strip()
        match = TRAIN_LINE_PATTERN.match(clean)
        if not match:
            continue
        try:
            epoch = int(match.group(1))
            batch_index = int(match.group(7))
            batch_total = int(match.group(8))
        except (TypeError, ValueError):
            continue
        return {
            "epoch": epoch,
            "batchIndex": batch_index,
            "batchTotal": batch_total,
            "batchPercent": _calc_percent(batch_index, batch_total),
            "batchLog": log_path.name,
            "logMtime": log_mtime,
        }
    return {}


def _read_sidecar_epoch_metrics(sidecar_path: Path) -> dict[int, dict[str, Any] | None]:
    """Read epoch-metrics.json sidecar safely up to 2 MiB, returning map of epoch -> validated perClass dict or None."""
    try:
        if not sidecar_path.is_file():
            return {}
        stat = sidecar_path.stat()
        if stat.st_size > MAX_SIDECAR_BYTES or stat.st_size == 0:
            return {}
        with open(sidecar_path, "r", encoding="utf-8", errors="replace") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}
        if data.get("version") != 1:
            return {}
        rows = data.get("rows")
        if not isinstance(rows, list):
            return {}

        result: dict[int, dict[str, Any] | None] = {}
        for r in rows:
            if not isinstance(r, dict):
                continue
            raw_epoch = r.get("epoch")
            ep = raw_epoch if isinstance(raw_epoch, int) and not isinstance(raw_epoch, bool) else None
            if ep is None or ep <= 0:
                continue

            raw_pc = r.get("perClass")
            if not isinstance(raw_pc, dict):
                result[ep] = None
                continue

            # Validate ontology: reject if any unexpected class is present
            if any(k not in ALLOWED_CLASSES for k in raw_pc.keys()):
                result[ep] = None
                continue

            parsed_pc: dict[str, Any] = {}
            has_any_valid_class = False

            for c in ALLOWED_CLASSES:
                if c not in raw_pc:
                    parsed_pc[c] = None
                    continue
                c_data = raw_pc[c]
                if c_data is None or not isinstance(c_data, dict):
                    parsed_pc[c] = None
                    continue

                def rate(key):
                    value = c_data.get(key)
                    return None if isinstance(value, bool) else _clean_metric_float(value)

                p = rate("precision")
                rec = rate("recall")
                f1_val = rate("f1")
                if f1_val is None and p is not None and rec is not None:
                    f1_val = round(2.0 * p * rec / (p + rec), 5) if (p + rec) > 0 else 0.0
                m50 = rate("map50")
                m5095 = rate("map5095")
                raw_support = c_data.get("support")
                sup = raw_support if isinstance(raw_support, int) and not isinstance(raw_support, bool) and raw_support >= 0 else None

                if all(v is None for v in (p, rec, f1_val, m50, m5095, sup)):
                    parsed_pc[c] = None
                else:
                    parsed_pc[c] = {
                        "precision": p,
                        "recall": rec,
                        "f1": f1_val,
                        "map50": m50,
                        "map5095": m5095,
                        "support": sup,
                    }
                    has_any_valid_class = True

            result[ep] = parsed_pc if has_any_valid_class else None

        return result
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, ValueError):
        return {}


def parse_results_csv(csv_path: Path, max_rows: int = MAX_CSV_HISTORY) -> tuple[list[dict[str, Any]], float | None]:
    """Parse results.csv, returning valid EpochMetrics rows up to max_rows."""
    mtime = get_file_mtime_safely(csv_path)
    if mtime is None:
        return [], None
    try:
        sidecar_path = csv_path.parent / "epoch-metrics.json"
        sidecar_metrics = _read_sidecar_epoch_metrics(sidecar_path)

        epoch_rows: dict[int, dict[str, Any]] = {}
        with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            header_row = next(reader, None)
            if not header_row:
                return [], mtime
            header = [col.strip() for col in header_row]
            if "epoch" not in header:
                return [], mtime
            col_map = {name: idx for idx, name in enumerate(header)}

            for row in reader:
                if not row or len(row) < len(header):
                    # Incomplete or trailing partial row; skip safely
                    continue

                def get_val(col_name: str) -> str | None:
                    idx = col_map.get(col_name)
                    if idx is not None and idx < len(row):
                        return row[idx].strip()
                    return None

                epoch_str = get_val("epoch")
                if not epoch_str:
                    continue
                try:
                    epoch_f = float(epoch_str)
                    if not math.isfinite(epoch_f) or epoch_f <= 0 or abs(epoch_f - int(epoch_f)) > 1e-5:
                        continue
                    epoch_num = int(epoch_f)
                except (ValueError, TypeError, OverflowError):
                    continue

                p = _clean_metric_float(get_val("metrics/precision(B)"))
                r = _clean_metric_float(get_val("metrics/recall(B)"))
                if p is not None and r is not None:
                    f1 = round((2.0 * p * r) / (p + r), 5) if (p + r) > 0.0 else 0.0
                else:
                    f1 = None

                tb = _clean_positive_float(get_val("train/box_loss"))
                tc = _clean_positive_float(get_val("train/cls_loss"))
                td = _clean_positive_float(get_val("train/dfl_loss"))
                if tb is not None and tc is not None and td is not None:
                    train_loss = round(tb + tc + td, 5)
                else:
                    train_loss = None

                vb = _clean_positive_float(get_val("val/box_loss"))
                vc = _clean_positive_float(get_val("val/cls_loss"))
                vd = _clean_positive_float(get_val("val/dfl_loss"))
                if vb is not None and vc is not None and vd is not None:
                    val_loss = round(vb + vc + vd, 5)
                else:
                    val_loss = None

                if val_loss is not None and train_loss is not None:
                    val_train_loss_gap = round(val_loss - train_loss, 5)
                else:
                    val_train_loss_gap = None

                lr = _clean_positive_float(get_val("lr/pg0"))
                per_class = sidecar_metrics.get(epoch_num, None)

                item = {
                    "epoch": epoch_num,
                    "precision": p,
                    "recall": r,
                    "f1": f1,
                    "map50": _clean_metric_float(get_val("metrics/mAP50(B)")),
                    "map5095": _clean_metric_float(get_val("metrics/mAP50-95(B)")),
                    "trainBoxLoss": tb,
                    "trainClsLoss": tc,
                    "trainDflLoss": td,
                    "trainLoss": train_loss,
                    "valBoxLoss": vb,
                    "valClsLoss": vc,
                    "valDflLoss": vd,
                    "valLoss": val_loss,
                    "valTrainLossGap": val_train_loss_gap,
                    "seconds": _clean_positive_float(get_val("time")),
                    "epochSeconds": None,
                    "learningRate": lr,
                    "perClass": per_class,
                }
                # Dedupe epochs safely: later row overwrites earlier for the same epoch
                epoch_rows[epoch_num] = item

        # Deduplicate and sort by epoch
        history = [epoch_rows[ep] for ep in sorted(epoch_rows.keys())]

        # Calculate epochSeconds: diff of cumulative seconds only for consecutive epochs and nonnegative diff
        for i in range(len(history)):
            if i == 0:
                history[i]["epochSeconds"] = None
                continue
            prev = history[i - 1]
            curr = history[i]
            if curr["epoch"] == prev["epoch"] + 1 and curr["seconds"] is not None and prev["seconds"] is not None:
                diff = curr["seconds"] - prev["seconds"]
                if diff >= 0.0:
                    history[i]["epochSeconds"] = round(diff, 5)
                else:
                    # Timer reset or clock skew
                    history[i]["epochSeconds"] = None
            else:
                history[i]["epochSeconds"] = None

        if len(history) > max_rows:
            history = history[-max_rows:]
        return history, mtime
    except (OSError, csv.Error):
        return [], None


def read_device_from_run(root: Path, run_name: str) -> str:
    """Read device setting from run's args.yaml if available, else 'cpu'."""
    args_file = root / "runs" / run_name / "args.yaml"
    try:
        if args_file.is_file():
            content = args_file.read_text(encoding="utf-8", errors="replace")
            m = re.search(r"^\s*device:\s*([^\r\n#]+)", content, re.MULTILINE)
            if m:
                dev = m.group(1).strip().strip("'\"").lower()
                if dev:
                    return dev
    except OSError:
        pass
    return "cpu"


def read_json_safely(path: Path) -> dict[str, Any] | None:
    """Read JSON safely catching OSError, JSONDecodeError, UnicodeDecodeError."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, ValueError):
        return None


def _is_current_run_marker(line: str, model: str | None, run_name: str) -> bool:
    """Check if log line marks the current model run boundary."""
    if not model:
        return False
    norm = line.lower()
    m_norm = model.lower()
    r_norm = run_name.lower()
    base_val = f"baselineval-{m_norm}"
    if "logging results to" in norm:
        if r_norm in norm or base_val in norm or (m_norm in norm and "baselineval" in norm):
            return True
    if "save_dir" in norm:
        if r_norm in norm or base_val in norm or (m_norm in norm and "baselineval" in norm):
            return True
    return False


def _is_other_model_marker(line: str, current_model: str | None) -> bool:
    """Check if log line marks a different model initialization or run."""
    if not current_model:
        return False
    norm = line.lower()
    c_norm = current_model.lower()
    for other in MODELS:
        if other != c_norm:
            o_norm = other.lower()
            if o_norm in norm or (o_norm == "yolov8n" and ("yolov8" in norm or "v8n" in norm)) or (o_norm == "yolo11n" and ("yolo11" in norm or "11n" in norm)):
                if any(k in norm for k in ("logging results to", "save_dir", "model summary", "ultralytics", "trainer")):
                    return True
    return False


def _is_model_init_line(line: str, current_model: str | None) -> bool:
    """Check if log line is a model initialization line for the current model."""
    norm = line.lower()
    if not current_model:
        return False
    c_norm = current_model.lower()
    if c_norm in norm or (c_norm == "yolov8n" and ("yolov8" in norm or "v8n" in norm)) or (c_norm == "yolo11n" and ("yolo11" in norm or "11n" in norm)):
        if any(k in norm for k in ("model summary", "ultralytics", "trainer", "transferred", "freezing", "initializing", "starting training")):
            return True
    if "model summary:" in norm or "model summary (fused):" in norm:
        return True
    return False


def _read_recall_v14_progress(root: Path, now: float | None = None) -> dict[str, Any] | None:
    """Adapt the live recall-v14 run into the frontend training contract.

    This is deliberately read-only: it consumes the runner's status/results
    files and never promotes a checkpoint or changes serving configuration.
    """
    runs_root = root / "runs"
    candidates: list[tuple[float, Path, dict[str, Any], str, list[dict[str, Any]]]] = []
    try:
        run_dirs = [
            p for p in runs_root.iterdir()
            if p.is_dir() and (
                p.name.startswith("yolov8n_recall_v14_")
                or p.name.startswith("yolo11n_recall_v14_")
            )
        ]
    except OSError:
        return None
    for run_dir in run_dirs:
        status = read_json_safely(run_dir / "status.json")
        if not isinstance(status, dict):
            continue
        state = str(status.get("state", "")).strip().lower()
        if state not in {"preflight", "starting", "resuming", "training", "completed", "failed"}:
            continue
        try:
            mtime = (run_dir / "status.json").stat().st_mtime
        except OSError:
            mtime = 0.0
        model_id = normalize_model_id(status.get("model")) or (
            "yolo11n" if run_dir.name.startswith("yolo11n_") else "yolov8n"
        )
        history, _ = parse_results_csv(run_dir / "results.csv")
        candidates.append((mtime, run_dir, status, model_id, history))
    if not candidates:
        return None

    _, run_dir, status, current_model, history = max(candidates, key=lambda item: item[0])
    total = parse_nonnegative_int(status.get("epochs"), default=50)
    if total is None or total <= 0:
        total = 50
    completed = len(history)
    raw_epoch = parse_nonnegative_int(status.get("epoch"), default=completed)
    epoch = max(completed, raw_epoch or 0)
    raw_state = str(status.get("state", "training")).strip().lower()
    if raw_state == "completed":
        state = "completed"
        phase = "completed"
    elif raw_state == "failed":
        state = "failed"
        phase = "failed"
    else:
        state = "running"
        phase = "training"

    status_path = run_dir / "status.json"
    try:
        mtime = status_path.stat().st_mtime
    except OSError:
        mtime = None
    live_batch = _read_recall_v14_batch_progress(root)
    live_mtime = live_batch.get("logMtime")
    freshest_mtime = max(value for value in (mtime, live_mtime) if isinstance(value, (int, float))) if any(isinstance(value, (int, float)) for value in (mtime, live_mtime)) else None
    current_time = time.time() if now is None else float(now)
    age = max(0.0, round(current_time - freshest_mtime, 1)) if freshest_mtime is not None else None
    # Epoch validation is written only after each epoch. Allow a full epoch's
    # normal duration plus a margin before labelling a live run stale.
    stale = bool(state == "running" and age is not None and age > 900.0)
    updated_at = status.get("updatedAt")
    if live_mtime is not None and (mtime is None or live_mtime >= mtime):
        updated_at = datetime.fromtimestamp(live_mtime, tz=timezone.utc).isoformat()
    elif not isinstance(updated_at, str) or not updated_at:
        updated_at = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat() if mtime is not None else None

    latest = history[-1] if history else None
    losses = {
        "box": latest.get("trainBoxLoss") if latest else None,
        "cls": latest.get("trainClsLoss") if latest else None,
        "dfl": latest.get("trainDflLoss") if latest else None,
    }
    # Expose both model runs in the queue. The newest status is the active
    # source, while the sibling run remains visible with its own epoch count.
    model_runs: dict[str, tuple[float, dict[str, Any], list[dict[str, Any]]]] = {}
    for mtime, _path, m_status, m_id, m_history in candidates:
        previous = model_runs.get(m_id)
        if previous is None or mtime >= previous[0]:
            model_runs[m_id] = (mtime, m_status, m_history)

    models = []
    for m_id in MODELS:
        sibling = model_runs.get(m_id)
        if sibling is None:
            models.append({"id": m_id, "completedEpochs": 0, "epochs": total, "state": "queued"})
            continue
        _sibling_mtime, sibling_status, sibling_history = sibling
        sibling_state = str(sibling_status.get("state", "training")).strip().lower()
        sibling_total = parse_nonnegative_int(sibling_status.get("epochs"), default=total) or total
        if m_id == current_model:
            queue_state = "active" if state == "running" else "completed" if state == "completed" else "queued"
        else:
            queue_state = "completed" if sibling_state == "completed" else "queued"
        models.append({
            "id": m_id,
            "completedEpochs": len(sibling_history),
            "epochs": sibling_total,
            "state": queue_state,
        })
    warnings: list[str] = []
    if stale:
        warnings.append("Tiến độ không cập nhật quá 15 phút; cần kiểm tra tiến trình huấn luyện.")
    return {
        "available": True,
        "experiment": run_dir.name,
        "state": "stale" if stale else state,
        "phase": phase,
        # Return the model belonging to the newest run.  `model_id` is a
        # loop-local value used while building the sibling queue and can
        # otherwise leak the last directory's model into the active card.
        "model": current_model,
        "device": str(status.get("device") or "0"),
        "epoch": max(epoch, live_batch.get("epoch") or 0),
        "epochs": total,
        "completedEpochs": completed,
        "batchIndex": parse_nonnegative_int(status.get("batchIndex"), live_batch.get("batchIndex")),
        "batchTotal": parse_nonnegative_int(status.get("batchTotal"), live_batch.get("batchTotal")),
        "batchPercent": _clean_percent(status.get("batchPercent")) if status.get("batchPercent") is not None else live_batch.get("batchPercent"),
        "elapsedSeconds": None,
        "etaSeconds": None,
        "secondsPerBatch": latest.get("epochSeconds") if latest else None,
        "losses": losses,
        "updatedAt": updated_at,
        "ageSeconds": age,
        "stale": stale,
        "latestMetrics": latest,
        "history": history,
        "models": models,
        "error": clean_error_message(status.get("error")) if raw_state == "failed" else None,
        "warnings": warnings,
    }


def read_training_progress(
    root: Path,
    experiment_name: str = EXPERIMENT_NAME,
    now: float | None = None,
) -> dict[str, Any]:
    """Read live occlusion experiment progress.

    Returns a standardized dictionary matching frontend API contract:
    {
      available, experiment, state, phase, model, device, epoch, epochs,
      completedEpochs, batchIndex, batchTotal, batchPercent, elapsedSeconds,
      etaSeconds, secondsPerBatch, losses, updatedAt, ageSeconds, stale,
      latestMetrics, history, models, error
    }
    """
    # The current recall-v14 runner writes its own status and CSV directly in
    # runs/. Prefer that authoritative telemetry when present so the web view
    # follows the actual active experiment instead of the legacy fixture.
    recall_progress = _read_recall_v14_progress(root, now=now)
    if recall_progress is not None:
        return recall_progress

    source = read_json_safely(root / "backend" / "training-progress-source.json")
    run_names: dict[str, str] = {}
    selected_source = False
    if experiment_name == EXPERIMENT_NAME and isinstance(source, dict):
        candidate = source.get("experiment")
        names = source.get("runs")
        if (isinstance(candidate, str) and re.fullmatch(r"[A-Za-z0-9_-]+", candidate)
                and isinstance(names, dict) and all(
                    isinstance(names.get(model), str) and re.fullmatch(r"[A-Za-z0-9_-]+", names[model])
                    for model in MODELS)):
            experiment_name = candidate
            run_names = names
            selected_source = True
    status_dir = root / "docs" / "model-quality" / experiment_name
    status_file = status_dir / "status.json"
    status = read_json_safely(status_file)

    # Some training runners write their live status beside each model run
    # instead of creating the legacy docs/model-quality status directory.
    # Read that status as a compatibility bridge so the UI can follow the
    # active run without copying or fabricating telemetry.
    if (not status or not isinstance(status, dict)) and selected_source:
        for model_id in reversed(MODELS):
            run_name = run_names.get(model_id)
            if not run_name:
                continue
            run_status_file = root / "runs" / run_name / "status.json"
            candidate = read_json_safely(run_status_file)
            if not isinstance(candidate, dict):
                continue
            raw_state = str(candidate.get("state", "training")).strip().lower()
            status = {
                "phase": "completed" if raw_state == "completed" else "failed" if raw_state == "failed" else "training",
                "model": candidate.get("model") or model_id,
                "epoch": candidate.get("epoch", 0),
                "total": candidate.get("epochs") or candidate.get("total") or 0,
                "name": candidate.get("name") or run_name,
                "error": candidate.get("error"),
            }
            status_file = run_status_file
            break

    # Empty default structure if experiment is unavailable
    if not status or not isinstance(status, dict):
        return {
            "available": False,
            "experiment": experiment_name,
            "state": "unavailable",
            "phase": "unavailable",
            "model": None,
            "device": None,
            "epoch": None,
            "epochs": None,
            "completedEpochs": 0,
            "batchIndex": None,
            "batchTotal": None,
            "batchPercent": None,
            "elapsedSeconds": None,
            "etaSeconds": None,
            "secondsPerBatch": None,
            "losses": {"box": None, "cls": None, "dfl": None},
            "updatedAt": None,
            "ageSeconds": None,
            "stale": False,
            "latestMetrics": None,
            "history": [],
            "models": [
                {"id": "yolov8n", "completedEpochs": 0, "epochs": None, "state": "queued"},
                {"id": "yolo11n", "completedEpochs": 0, "epochs": None, "state": "queued"},
            ],
            "error": None,
        }

    status_phase = str(status.get("phase", "training")).strip().lower()
    raw_model = status.get("model")
    explicit_model = normalize_model_id(raw_model)

    total_epochs = parse_nonnegative_int(status.get("total"), default=12)
    if total_epochs is None or total_epochs <= 0:
        total_epochs = 12

    status_epoch = parse_nonnegative_int(status.get("epoch"), default=0)
    if status_epoch is None:
        status_epoch = 0

    # Read incremental result.json if present
    result_file = status_dir / "result.json"
    result_data = read_json_safely(result_file)
    result_mtime = get_file_mtime_safely(result_file)
    completed_model_keys = set()
    if isinstance(result_data, dict) and isinstance(result_data.get("models"), dict):
        for k in result_data["models"]:
            norm = normalize_model_id(k)
            if norm:
                completed_model_keys.add(norm)

    # Inspect per-model CSVs and determine each model's state
    models_info: list[dict[str, Any]] = []
    models_csv_data: dict[str, tuple[list[dict[str, Any]], float | None]] = {}
    csv_mtimes: list[float] = []

    for m_id in MODELS:
        m_run_name = run_names.get(m_id, f"{m_id}_{experiment_name}")
        m_csv = root / "runs" / m_run_name / "results.csv"
        m_history, m_mtime = parse_results_csv(m_csv)
        models_csv_data[m_id] = (m_history, m_mtime)
        if m_mtime is not None:
            csv_mtimes.append(m_mtime)

    # Infer current model:
    # If explicit_model is present, use it.
    # Otherwise (e.g. runner status completed with only phase/prefix/result_file):
    # Infer last actual completed model from result models or valid CSV, else model null.
    if explicit_model:
        current_model: str | None = explicit_model
    elif status_phase == "completed":
        inferred = None
        for m_id in reversed(MODELS):
            if m_id in completed_model_keys:
                inferred = m_id
                break
        if not inferred:
            for m_id in reversed(MODELS):
                h, _ = models_csv_data.get(m_id, ([], None))
                if h:
                    inferred = m_id
                    break
        current_model = inferred
    else:
        current_model = "yolov8n"

    for m_id in MODELS:
        m_history, _ = models_csv_data[m_id]
        m_completed = len(m_history)

        if m_id in completed_model_keys:
            m_state = "completed"
        elif status_phase == "completed":
            if m_completed >= total_epochs or (current_model == m_id and m_completed > 0):
                m_state = "completed"
            elif m_completed > 0:
                m_state = "completed"
            else:
                m_state = "queued"
        elif m_id == current_model:
            if status_phase in ("finetuned_val", "final_test", "challenge_post") or m_completed >= total_epochs:
                m_state = "evaluating"
            else:
                m_state = "active"
        else:
            if m_completed > 0:
                if m_completed >= total_epochs:
                    m_state = "evaluating"
                else:
                    m_state = "active"
            else:
                m_state = "queued"

        models_info.append({
            "id": m_id,
            "completedEpochs": m_completed,
            "epochs": total_epochs,
            "state": m_state,
        })

    active_history, _ = models_csv_data.get(current_model, ([], None)) if current_model else ([], None)
    active_completed = len(active_history)
    latest_metrics = active_history[-1] if active_history else None
    current_run_name = str(status.get("name") or run_names.get(current_model, "")
                           or (f"{current_model}_{experiment_name}" if current_model else experiment_name))

    log_mtime: float | None = None

    # Determine current phase, epoch, batch details, and ETA
    if status_phase == "completed":
        phase = "completed"
        current_epoch = total_epochs if current_model else None
        batch_index = None
        batch_total = None
        batch_percent = None
        elapsed_seconds = None
        eta_seconds = None
        seconds_per_batch = None
        losses = {"box": None, "cls": None, "dfl": None}
    elif status_phase == "failed":
        phase = "failed"
        current_epoch = status_epoch
        batch_index = None
        batch_total = None
        batch_percent = None
        elapsed_seconds = None
        eta_seconds = None
        seconds_per_batch = None
        losses = {"box": None, "cls": None, "dfl": None}
    else:
        # Read log tail
        log_file = (status_dir / "training.log" if selected_source else
                    root / "docs" / "supplemental-data-research" / "training-v3-cpu.log")
        if not log_file.is_file():
            # Fallbacks for test fixtures or alternate locations
            alt1 = status_dir / "training.log"
            alt2 = root / "docs" / "supplemental-data-research" / f"{experiment_name}.log"
            if alt1.is_file():
                log_file = alt1
            elif alt2.is_file():
                log_file = alt2
            else:
                # The v4 runner keeps one shared log in docs/reports.
                report_candidates = [
                    root / "docs" / "reports" / f"training-{experiment_name}.log",
                    root / "docs" / "reports" / f"training-{experiment_name.replace('_', '-')}.log",
                ]
                for report_log in report_candidates:
                    if report_log.is_file():
                        log_file = report_log
                        break

        log_tail_text, log_mtime = read_log_tail(log_file)

        # Drop trailing unterminated line if not ending with newline/CR
        if log_tail_text and not (log_tail_text.endswith("\n") or log_tail_text.endswith("\r")):
            last_break = max(log_tail_text.rfind("\n"), log_tail_text.rfind("\r"))
            if last_break == -1:
                log_tail_text = ""
            else:
                log_tail_text = log_tail_text[: last_break + 1]

        # Normalize log tail: replace CR, CRLF, ANSI clear line, and ANSI escapes
        cleaned_tail = log_tail_text.replace("\r\n", "\n").replace("\r", "\n")
        cleaned_tail = re.sub(r"\x1b\[K", "\n", cleaned_tail)
        cleaned_tail = ANSI_ESCAPE_PATTERN.sub("", cleaned_tail)
        log_lines = [ln.strip() for ln in cleaned_tail.split("\n") if ln.strip()]

        # Bound scan using latest current-run marker or model initialization
        current_markers = [i for i, ln in enumerate(log_lines) if _is_current_run_marker(ln, current_model, current_run_name)]
        has_current_marker = len(current_markers) > 0

        if has_current_marker:
            scan_lines = log_lines[max(current_markers):]
        else:
            # Look for model initialization
            init_indices = [i for i, ln in enumerate(log_lines) if _is_model_init_line(ln, current_model)]
            if init_indices:
                scan_lines = log_lines[max(init_indices):]
            else:
                other_indices = [i for i, ln in enumerate(log_lines) if _is_other_model_marker(ln, current_model)]
                if other_indices and active_completed == 0:
                    scan_lines = log_lines[max(other_indices) + 1:]
                else:
                    scan_lines = log_lines

        # Scan scan_lines backwards for the latest valid complete records
        last_record: dict[str, Any] | None = None
        last_train_record: dict[str, Any] | None = None
        last_val_record: dict[str, Any] | None = None

        for line in reversed(scan_lines):
            if last_train_record is None:
                m_train = TRAIN_LINE_PATTERN.match(line)
                if m_train:
                    ep = int(m_train.group(1))
                    tot = int(m_train.group(2))
                    b_idx = int(m_train.group(7))
                    b_tot = int(m_train.group(8))
                    last_train_record = {
                        "type": "train",
                        "epoch": ep,
                        "epochs": tot,
                        "losses": {
                            "box": _clean_positive_float(m_train.group(3)),
                            "cls": _clean_positive_float(m_train.group(4)),
                            "dfl": _clean_positive_float(m_train.group(5)),
                        },
                        "batchIndex": b_idx,
                        "batchTotal": b_tot,
                        "batchPercent": _calc_percent(b_idx, b_tot),
                        "secondsPerBatch": parse_rate_seconds(m_train.group(9)),
                        "elapsedSeconds": parse_duration_seconds(m_train.group(10)),
                        "etaSeconds": parse_duration_seconds(m_train.group(11)),
                    }
                    if last_record is None:
                        last_record = last_train_record

            if last_val_record is None:
                m_val = VAL_LINE_PATTERN.match(line)
                if m_val:
                    b_idx = int(m_val.group(2))
                    b_tot = int(m_val.group(3))
                    last_val_record = {
                        "type": "val",
                        "batchIndex": b_idx,
                        "batchTotal": b_tot,
                        "batchPercent": _calc_percent(b_idx, b_tot),
                        "secondsPerBatch": parse_rate_seconds(m_val.group(4)),
                        "elapsedSeconds": parse_duration_seconds(m_val.group(5)),
                        "etaSeconds": parse_duration_seconds(m_val.group(6)),
                    }
                    if last_record is None:
                        last_record = last_val_record

            if last_train_record is not None and last_val_record is not None:
                break

        # Guard against prior model epochs and model switch leftover records
        if current_model:
            if active_completed == 0:
                # Model has not completed any epochs yet; valid training epoch can ONLY be 1
                if last_train_record is not None and last_train_record["epoch"] != 1:
                    last_train_record = None
                    if last_record and last_record.get("type") == "train":
                        last_record = None
                # During baseline with no matching new marker/CSV, discard old train AND old val
                if status_phase == "baseline_val" and not has_current_marker:
                    init_in_scan = any(_is_model_init_line(ln, current_model) for ln in scan_lines)
                    if not init_in_scan:
                        last_val_record = None
                        if last_record and last_record.get("type") == "val":
                            last_record = None
            else:
                # Model has active_completed rows; valid training epoch is active_completed or active_completed + 1
                if last_train_record is not None and last_train_record["epoch"] not in (active_completed, active_completed + 1):
                    last_train_record = None
                    if last_record and last_record.get("type") == "train":
                        last_record = None
                    last_val_record = None
                    if last_record and last_record.get("type") == "val":
                        last_record = None

        if status_phase in ("finetuned_val", "final_test", "challenge_post"):
            phase = status_phase
            current_epoch = total_epochs
            if last_record and last_record.get("type") == "val":
                batch_index = last_record["batchIndex"]
                batch_total = last_record["batchTotal"]
                batch_percent = last_record["batchPercent"]
                elapsed_seconds = last_record["elapsedSeconds"]
                eta_seconds = last_record["etaSeconds"]
                seconds_per_batch = last_record["secondsPerBatch"]
            else:
                batch_index = None
                batch_total = None
                batch_percent = None
                elapsed_seconds = None
                eta_seconds = None
                seconds_per_batch = None
        elif last_record and last_record.get("type") == "train":
            phase = "training"
            current_epoch = last_record["epoch"]
            batch_index = last_record["batchIndex"]
            batch_total = last_record["batchTotal"]
            batch_percent = last_record["batchPercent"]
            elapsed_seconds = last_record["elapsedSeconds"]
            eta_seconds = last_record["etaSeconds"]
            seconds_per_batch = last_record["secondsPerBatch"]
        elif last_record and last_record.get("type") == "val":
            if active_completed > 0 or last_train_record is not None:
                phase = "validation"
                current_epoch = last_train_record["epoch"] if last_train_record else (active_completed or status_epoch or 1)
            else:
                phase = "baseline_val"
                current_epoch = 0
            batch_index = last_record["batchIndex"]
            batch_total = last_record["batchTotal"]
            batch_percent = last_record["batchPercent"]
            elapsed_seconds = last_record["elapsedSeconds"]
            eta_seconds = last_record["etaSeconds"]
            seconds_per_batch = last_record["secondsPerBatch"]
        else:
            # Fallback to status phase and epoch
            phase = status_phase
            current_epoch = status_epoch if status_epoch > 0 else (active_completed if active_completed > 0 else 0)
            batch_index = None
            batch_total = None
            batch_percent = None
            elapsed_seconds = None
            eta_seconds = None
            seconds_per_batch = None

        losses = last_train_record["losses"] if last_train_record is not None else {"box": None, "cls": None, "dfl": None}

    # Device
    device = read_device_from_run(root, current_run_name)

    # Freshness calculation
    status_mtime = get_file_mtime_safely(status_file)
    mtimes = [
        status_mtime,
        log_mtime,
        *csv_mtimes,
        result_mtime,
    ]
    valid_mtimes = [t for t in mtimes if t is not None]
    newest_mtime = max(valid_mtimes) if valid_mtimes else None

    current_time = time.time() if now is None else float(now)
    if newest_mtime is not None:
        age_seconds = max(0.0, round(current_time - newest_mtime, 1))
        updated_at = datetime.fromtimestamp(newest_mtime, tz=timezone.utc).isoformat()
        is_stale = age_seconds > STALE_THRESHOLD_SECONDS
    else:
        age_seconds = None
        updated_at = None
        is_stale = False

    # Overall State
    if status_phase == "completed":
        state = "completed"
        is_stale = False
        eta_seconds = None
    elif status_phase == "failed":
        state = "failed"
        is_stale = False
        eta_seconds = None
    elif is_stale:
        state = "stale"
        eta_seconds = None
    else:
        state = "running"

    error_msg = clean_error_message(status.get("error")) if status_phase == "failed" else None

    return {
        "available": True,
        "experiment": experiment_name,
        "state": state,
        "phase": phase,
        "model": current_model,
        "device": device,
        "epoch": current_epoch,
        "epochs": total_epochs,
        "completedEpochs": active_completed,
        "batchIndex": batch_index,
        "batchTotal": batch_total,
        "batchPercent": batch_percent,
        "elapsedSeconds": elapsed_seconds,
        "etaSeconds": eta_seconds,
        "secondsPerBatch": seconds_per_batch,
        "losses": losses,
        "updatedAt": updated_at,
        "ageSeconds": age_seconds,
        "stale": is_stale,
        "latestMetrics": latest_metrics,
        "history": active_history,
        "models": models_info,
        "error": error_msg,
    }
