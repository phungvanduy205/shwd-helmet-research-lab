"""Read-only API for two-stage head localization research progress (v6)."""
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "head_localization_v6_20261022"
PROTOCOL = "head-localization-nc1-v6"
REPORT_STEM = 'head-cascade-v6-20261022'
MAX_BYTES = 2 * 1024 * 1024
DATASET_CONTRACT = {"train": 6300, "val": 1350, "test": 1350, "total": 9000, "source": "contract"}

router = APIRouter()


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("nan", "null", "none", "inf", "-inf"):
        return None
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except (ValueError, TypeError):
        return None


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if not path.is_file() or path.stat().st_size > MAX_BYTES:
            return None
        data = json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda _: None)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _count(value, minimum=0, maximum=None):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        return None
    return value if maximum is None or value <= maximum else None


def _read_csv_metrics(path: Path, warnings: List[str]):
    if not path.is_file():
        return [], None, None
    if path.stat().st_size > MAX_BYTES:
        warnings.append(f"{path.name} vuot qua dung luong cho phep.")
        return [], None, None
    rows = []
    try:
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for raw_row in reader:
                row = {k.strip(): v.strip() if isinstance(v, str) else '' for k, v in raw_row.items() if k}
                ep = _safe_float(row.get("epoch"))
                if (ep is None or ep != int(ep) or not 1 <= ep <= 12
                        or any(r['epoch'] == int(ep) for r in rows)):
                    warnings.append(f"Bo qua dong khong hop le trong {path.name}.")
                    continue
                p = _safe_float(row.get("metrics/precision(B)") or row.get("metrics/precision"))
                r = _safe_float(row.get("metrics/recall(B)") or row.get("metrics/recall"))
                m50 = _safe_float(row.get("metrics/mAP50(B)") or row.get("metrics/mAP50"))
                m95 = _safe_float(row.get("metrics/mAP50-95(B)") or row.get("metrics/mAP50-95"))
                p, r, m50, m95 = (v if v is not None and 0 <= v <= 1 else None for v in (p, r, m50, m95))
                if any(v is None for v in (p, r, m50, m95)):
                    warnings.append(f"Chi so thieu hoac NaN tai epoch {int(ep)} trong {path.name}.")
                rows.append({"epoch": int(ep), "precision": p, "recall": r, "map50": m50, "map50_95": m95})
    except Exception as exc:
        warnings.append(f"Loi doc file CSV {path.name}: {exc}")
    if not rows:
        return [], None, None
    rows.sort(key=lambda row: row['epoch'])
    latest = rows[-1]
    delta = None
    if len(rows) >= 2 and rows[-1]['epoch'] == rows[-2]['epoch'] + 1:
        prev = rows[-2]
        delta = {
            k: (latest[k] - prev[k]) if (latest[k] is not None and prev[k] is not None) else None
            for k in ("precision", "recall", "map50", "map50_95")
        }
    return rows, latest, delta


def build_head_research(root: Path = ROOT, now: Optional[datetime] = None) -> Dict[str, Any]:
    root = Path(root)
    exp_dir = root / "runs" / EXPERIMENT
    warnings: List[str] = []
    prog = _read_json(exp_dir / "progress.json")

    state = "unknown"
    active_model = None
    updated_at = None
    stale = False

    if prog is None:
        warnings.append("Chua co tep tien do huan luyen (progress.json).")
    else:
        raw_state = str(prog.get("state", "unknown")).lower()
        state = raw_state if raw_state in ("training", "completed", "failed") else "unknown"
        active_model = prog.get("model")
        updated_at = prog.get("updatedAt")
        if updated_at:
            try:
                dt = datetime.fromisoformat(str(updated_at).replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                ref = now if now is not None else datetime.now(timezone.utc)
                if ref.tzinfo is None:
                    ref = ref.replace(tzinfo=timezone.utc)
                if state == 'training' and abs((ref - dt).total_seconds()) > 120:
                    stale = True
                    warnings.append("Tien do chua cap nhat hon 120 giay (stale).")
            except Exception:
                stale = state == 'training'
                warnings.append("Dinh dang updatedAt khong hop le.")
        else:
            stale = state == 'training'

    models = []
    for mid, mname in (("yolov8", "YOLOv8"), ("yolo11", "YOLO11")):
        m_dir = exp_dir / mid
        m_status = _read_json(m_dir / "status.json") or {}
        csv_rows, latest_m, delta_m = _read_csv_metrics(m_dir / "results.csv", warnings)
        completed_epochs = len(csv_rows) if csv_rows else None
        raw_total = m_status.get("total", prog.get("total") if prog else None)
        total_epochs = _count(raw_total, 1, 12)
        if raw_total is not None and total_epochs is None:
            warnings.append('Tong epoch khong hop le.')

        m_state = "unknown"
        status_state = str(m_status.get("state", "")).lower()
        if status_state == "completed":
            m_state = "completed"
        elif state == "training" and active_model == mid:
            m_state = "training"
        elif state == "training" and mid == "yolo11" and active_model == "yolov8":
            m_state = "queued"
            completed_epochs = 0 if not m_dir.exists() else completed_epochs
        elif state == "failed" and active_model == mid:
            m_state = "failed"
        elif prog is not None and not completed_epochs and not status_state:
            m_state = "queued" if (mid == "yolo11" and active_model == "yolov8") else "unknown"

        is_active = (m_state == "training" and prog is not None and active_model == mid)
        cur_epoch = _count(prog.get('epoch'), 1, total_epochs) if is_active else None
        b_tot = _count(prog.get('batchTotal'), 1) if is_active else None
        b_idx = _count(prog.get('batchIndex'), 0, b_tot) if is_active and b_tot else None
        if is_active and (cur_epoch is None or b_tot is None or b_idx is None):
            warnings.append('Bo dem epoch/batch khong hop le; gia tri khong ro de trong.')
        if completed_epochs is not None and total_epochs is not None and completed_epochs > total_epochs:
            warnings.append(f"So epoch luu ({completed_epochs}) vuot tong epoch {total_epochs}.")

        models.append({
            "id": mid,
            "name": mname,
            "state": m_state,
            "completedEpochs": completed_epochs,
            "totalEpochs": total_epochs,
            "currentEpoch": cur_epoch,
            "batchIndex": b_idx,
            "batchTotal": b_tot,
            "metrics": latest_m,
            "delta": delta_m,
        })

    return {
        "protocol": PROTOCOL,
        "servingActivated": False,
        "state": state,
        "activeModel": active_model,
        "updatedAt": updated_at,
        "stale": stale,
        "dataset": DATASET_CONTRACT,
        "models": models,
        "warnings": warnings,
        "reports": [{"label": 'Báo cáo hiện tại (.docx)', "url": '/api/head-research/report/docx'}]
        if (root / 'docs/reports' / f'{REPORT_STEM}.docx').is_file() else [],
    }


@router.get("/api/head-research")
def get_head_research():
    return build_head_research(ROOT)


@router.get('/api/head-research/report/{extension}')
def get_head_report(extension: str):
    if extension not in {'docx', 'csv', 'md', 'json'}:
        raise HTTPException(404, 'Report not found')
    target = ROOT / 'docs/reports' / f'{REPORT_STEM}.{extension}'
    if not target.is_file():
        raise HTTPException(404, 'Report not generated')
    return FileResponse(target, filename=target.name)
