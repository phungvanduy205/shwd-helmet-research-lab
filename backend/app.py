"""Local SHWD inference service. Only explicitly registered SHWD weights are served."""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import copy
import inspect
import io
import json
import math
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image, ImageOps, UnidentifiedImageError

_open_uploaded_image = Image.open
from starlette.concurrency import run_in_threadpool

from backend.dataset import router as dataset_router
from backend.expansion_report import router as expansion_router
from backend import head_cascade
from backend.head_cascade import (
    _boxes_overlap,
    _is_valid_box,
    add_mirrored_proposals,
    associate_with_baseline,
    classify_proposals,
    compute_ios,
    compute_iou,
    refine_clipped_proposals,
    rescue_small_heads,
)
from backend.head_proposals import is_plausible_head_box, should_run_supplemental_scans
from backend.head_research import router as head_research_router
from backend.helmet_verifier import load_verifier
from backend.small_head_profile import load_small_head_profile, verify_serving_heads
from backend.training_progress import read_training_progress

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 5 * 1024 * 1024
# Accept common 4K camera frames (for example 4032x3024 is about 12.2 MP)
# while keeping a bounded input size for the local inference service.
MAX_INPUT_PIXELS = 16_000_000
# Keep dense construction frames from being truncated while preserving the
# caller-controlled confidence threshold.
MAX_SERVING_DETECTIONS = 400
Image.MAX_IMAGE_PIXELS = MAX_INPUT_PIXELS
app = FastAPI(title="SHWD local inference")
app.include_router(dataset_router)
app.include_router(expansion_router)
app.include_router(head_research_router)
lock = threading.Lock()
model_lock = threading.Lock()
cache = {}


def configure_inference_threads():
    val = os.getenv("SHWD_INFERENCE_THREADS")
    if val is not None:
        try:
            threads = int(val.strip())
            if threads > 0:
                import torch
                torch.set_num_threads(threads)
        except Exception:
            pass


configure_inference_threads()


def is_verifier_enabled() -> bool:
    return os.getenv("SHWD_HELMET_VERIFIER", "on").strip().lower() != "off"


def safe_error_message(exc: Exception) -> str:
    if not exc:
        return "Verifier unavailable"
    msg = str(exc).splitlines()[0].strip() if str(exc) else "Verifier unavailable"
    for r in (ROOT, ROOT.resolve()):
        s = str(r)
        if s:
            pattern = re.compile(re.escape(s), re.IGNORECASE)
            msg = pattern.sub("<root>", msg)
    msg = re.sub(r"[A-Za-z]:[\\/][^\"'\n\r]+", lambda m: Path(m.group(0).strip()).name, msg)
    msg = re.sub(r"/(?:[a-zA-Z0-9._ -]+/)+[a-zA-Z0-9._-]+", lambda m: Path(m.group(0).strip()).name, msg)
    msg = re.sub(r"<root>[\\/](?:[^\"'\n\r:]+[\\/])?([^\"'\n\r:\\]+)", r"\1", msg)
    msg = msg.strip().strip(":").strip()
    return msg or "Verifier unavailable"


def inference_device():
    value = os.getenv("SHWD_INFERENCE_DEVICE", "auto").strip().lower()
    if value == "auto":
        return None
    if value == "cpu" or value.isdecimal():
        return value
    raise ValueError("SHWD_INFERENCE_DEVICE must be auto, cpu or a CUDA device index")


def _camera_half_precision(device: Any) -> bool:
    """Opt into FP16 only after a local hardware benchmark proves it helps."""
    if os.getenv("SHWD_CAMERA_FP16", "0").strip().lower() not in {"1", "true", "yes", "on"}:
        return False
    if device == "cpu":
        return False
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    return JSONResponse(status_code=422, content={"detail": "; ".join(error["msg"] for error in exc.errors())})


_active_registry_cache = None
_active_registry_mtime = None


def load_active_registry():
    active_path = ROOT / "backend" / "models" / "active.json"
    if not active_path.exists():
        return None
    if not active_path.is_file():
        raise ValueError(f"Malformed active.json: '{active_path}' is not a regular file")
    try:
        content = active_path.read_text(encoding="utf-8")
        data = json.loads(content)
    except Exception as exc:
        raise ValueError(f"Malformed active.json: invalid JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise ValueError("Malformed active.json: root must be a dict")
    if type(data.get("version")) is not int or isinstance(data.get("version"), bool) or data.get("version") != 1:
        raise ValueError(f"Malformed active.json: expected version 1, got {data.get('version')!r}")
    models = data.get("models")
    if not isinstance(models, dict):
        raise ValueError("Malformed active.json: 'models' must be a dict")
    root_resolved = ROOT.resolve()
    for model_name, entry in models.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Malformed active.json: model '{model_name}' entry must be a dict")
        weights = entry.get("weights")
        if not isinstance(weights, str) or not weights.strip():
            raise ValueError(f"Malformed active.json: model '{model_name}' weights must be a non-empty string")
        weights_path = Path(weights)
        if weights_path.is_absolute() or weights_path.anchor != "":
            raise ValueError(f"Malformed active.json: model '{model_name}' weights must be a relative path")
        resolved = (ROOT / weights_path).resolve()
        if not resolved.is_relative_to(root_resolved) or resolved == root_resolved:
            raise ValueError(f"Malformed active.json: model '{model_name}' weights path traverses outside ROOT")
        sha = entry.get("sha256")
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", sha):
            raise ValueError(f"Malformed active.json: model '{model_name}' sha256 must be a 64-hex string")
    return data


def weight_path(key):
    env_weights = os.getenv(f"SHWD_{key.upper()}_WEIGHTS")
    if env_weights is not None and env_weights.strip():
        return Path(env_weights.strip())
    registry = load_active_registry()
    if registry is not None:
        entry = registry.get("models", {}).get(key)
        if entry is not None:
            return (ROOT / entry["weights"]).resolve()
    return ROOT / "backend" / "models" / key / "best.pt"


def load_model(key):
    with model_lock:
        return _load_model(key)


def _load_model(key):
    env_weights = os.getenv(f"SHWD_{key.upper()}_WEIGHTS")
    is_explicit_env = env_weights is not None and bool(env_weights.strip())
    path = weight_path(key)
    manifest_path = path.with_suffix(".json")
    if not path.is_file() or not manifest_path.is_file():
        raise ValueError("Chua co best.pt va best.json SHWD. Hay huan luyen va dang ky model.")

    expected_sha = None
    if not is_explicit_env:
        registry = load_active_registry()
        if registry is not None:
            entry = registry.get("models", {}).get(key)
            if entry is not None:
                expected_sha = entry.get("sha256")

    manifest = None
    if expected_sha is not None:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_sha = manifest.get("sha256")
        if expected_sha.lower() != str(manifest_sha or "").lower():
            raise ValueError("Active registry SHA256 does not match manifest SHA256.")

    signature = (str(path.resolve()), path.stat().st_mtime_ns, manifest_path.stat().st_mtime_ns, expected_sha)
    if key not in cache or cache[key][0] != signature:
        if manifest is None:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("dataset") != "SHWD" or manifest.get("model") != key or manifest.get("classes") != ["hat", "person"]:
            raise ValueError("Model manifest khong dung SHWD / hai lop hat, person.")
        import hashlib
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest.lower() != str(manifest.get("sha256", "")).lower():
            raise ValueError("Trong so khong khop SHA256 trong manifest. Dang ky lai model.")
        from ultralytics import YOLO
        model = YOLO(str(path), task="detect")
        names = model.names
        if [names[i] for i in range(len(names))] != ["hat", "person"] or model.task != "detect":
            raise ValueError("Can model detect SHWD: 0=hat, 1=person (dau khong mu).")
        cache[key] = (signature, model)
    return cache[key][1]


def verification_readiness() -> dict:
    if not is_verifier_enabled():
        return {
            "method": "none",
            "required": False,
            "ready": False,
            "detail": "Verifier disabled via SHWD_HELMET_VERIFIER=off",
        }
    try:
        verifier = load_verifier(ROOT)
        info = verifier.verification_info()
        return {
            "method": "clip",
            "required": True,
            "ready": True,
            **info,
        }
    except Exception as exc:
        safe_msg = safe_error_message(exc)
        return {
            "method": "clip",
            "required": True,
            "ready": False,
            "detail": safe_msg,
        }
        safe_msg = safe_error_message(exc)
        return {
            "method": "clip",
            "required": True,
            "ready": False,
            "detail": safe_msg,
            "error": safe_msg,
        }


def readiness():
    states = {}
    for key in ("yolov8", "yolo11"):
        try:
            device = inference_device()
            load_model(key)
            states[key] = {"ready": True, "detail": f"SHWD weights ready (device={device or 'auto'})", "device": device or "auto"}
        except Exception as exc:
            states[key] = {"ready": False, "detail": str(exc)}
    return {"models": states, "verification": verification_readiness()}


@app.get("/api/health")
def health():
    return readiness()


@app.get("/api/experiments")
def experiments():
    def read_json(path, default):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return default
    workflow = read_json(ROOT / "runs/workflow.json", None)
    published = read_json(ROOT / "runs/published/results.json", {"version": 1, "runs": [], "models": []})
    progress = []
    if workflow:
        for name in workflow.get("runs", []):
            if Path(name).name != name:
                continue
            state = read_json(ROOT / "runs" / name / "status.json", None)
            if state:
                progress.append(state)
    return {
        **published,
        "workflow": workflow,
        "progress": progress,
        "training": read_training_progress(ROOT),
    }


@app.get("/api/artifacts/{run}/{relative_path:path}")
def artifact(run: str, relative_path: str):
    folder = (ROOT / "runs" / run).resolve()
    target = (folder / relative_path).resolve()
    allowed = {".png", ".jpg", ".jpeg", ".json", ".csv", ".md", ".docx", ".pdf"}
    if (folder.parent != (ROOT / "runs").resolve() or not target.is_relative_to(folder)
            or target.suffix.lower() not in allowed or not target.is_file()):
        raise HTTPException(404, "Artifact not found")
    return FileResponse(target)


@app.get("/api/quality")
def quality_assessment():
    path = ROOT / "runs/quality/latest.json"
    if not path.is_file():
        return {"version": 1, "generatedAt": None, "targetNote": "Mục tiêu của dự án; chưa có báo cáo đo.", "limitations": [], "runs": [], "reports": []}
    try:
        if path.stat().st_size > 2 * 1024 * 1024:
            raise ValueError("Report too large")
        payload = json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda _: None)
        if not isinstance(payload, dict) or payload.get("version") != 1 or not isinstance(payload.get("runs"), list):
            raise ValueError("Invalid quality report")
    except (OSError, ValueError):
        raise HTTPException(503, "Báo cáo đánh giá chưa đọc được. Hãy tạo lại báo cáo.")
    return payload


@app.get("/api/quality/reports/{name}")
def quality_report(name: str):
    if name not in {"assessment.md", "assessment.csv", "assessment.docx"}:
        raise HTTPException(404, "Report not found")
    folder = (ROOT / "runs/quality").resolve()
    target = (folder / name).resolve()
    if target.parent != folder or not target.is_file():
        raise HTTPException(404, "Report not found")
    return FileResponse(target, filename=name)


def filter_visible_detections(detections, confidence):
    """Apply the caller's threshold without modifying measured scores."""
    visible = []
    for det in detections:
        score = det.get("confidence")
        if (isinstance(score, (int, float)) and not isinstance(score, bool)
                and math.isfinite(score) and confidence <= score <= 1.0):
            visible.append(det)
    return visible


def deduplicate_tiled_hats(detections):
    """IoU misses a partial helmet almost entirely contained in a larger box."""
    kept = []
    for det in sorted(detections, key=lambda d: d["confidence"], reverse=True):
        if det["classId"] == 0 and any(
            other["classId"] == 0 and compute_ios(det["box"], other["box"]) >= 0.90
            for other in kept
        ):
            continue
        kept.append(det)
    return kept


def recover_occluded_hats(picture, detections, model, verifier, predict_kwargs):
    """Use smoothed images only for proposals. Verify on the original pixels."""
    short = min(picture.size)
    # Limit the extra scan to low-resolution scenes with a visible helmet for scale.
    if short < 240 or max(picture.size) > 800 or len(detections) > 8:
        return []
    if not any(d["classId"] == 0 and d["box"][2] - d["box"][0] >= short * 0.1 for d in detections):
        return []

    import cv2
    import numpy as np
    import torch

    pixels = np.asarray(picture)
    views = [Image.fromarray(cv2.medianBlur(pixels, round(short * scale) | 1))
             for scale in (0.04, 0.055)]
    # A weak second view can corroborate a proposal, never set its visible score.
    params = {**predict_kwargs, "imgsz": 320, "conf": 0.1, "max_det": 32}
    with torch.inference_mode():
        results = model.predict(views, **params)
        proposals = []
        for result in results:
            hats = []
            for x1, y1, x2, y2, score, cls in result.boxes.data.cpu().tolist():
                w, h = x2 - x1, y2 - y1
                if cls == 0 and short * 0.08 <= min(w, h) and max(w, h) <= short * 0.5 and 0.6 <= w / h <= 1.6:
                    hats.append({"classId": 0, "label": "hat", "confidence": score,
                                 "box": [x1, y1, x2, y2], "origin": {"method": "median_consensus"}})
            proposals.append(hats)
        candidates = []
        for first in proposals[0]:
            for second in proposals[1]:
                if compute_iou(first["box"], second["box"]) < 0.6:
                    continue
                best = max((first, second), key=lambda d: d["confidence"])
                if best["confidence"] < max(0.35, predict_kwargs["conf"]):
                    continue
                if any(compute_ios(best["box"], d["box"]) > 0.4 for d in detections + candidates):
                    continue
                candidates.append(best)
        if not candidates:
            return []
        return [d for d in verifier.verify(picture, candidates)
                if d["classId"] == 0 and d["verification"]["margin"] > 0]


def is_tiled_body_fragment(det, detections):
    """Reject a weak lower box seen only in views that cut off the helmet."""
    origin = det.get("origin") or {}
    region = origin.get("region")
    if (det["classId"] != 1 or not region
            or det.get("headPresence", {}).get("margin", 1) > 0.03):
        return False

    x1, y1, x2, y2 = det["box"]
    w, h = x2 - x1, y2 - y1
    if max(w, h) > 24:
        return False
    for hat in detections:
        if (hat["classId"] != 0 or hat.get("verification", {}).get("status") != "verified"
                or hat["confidence"] <= det["confidence"]):
            continue
        hx1, hy1, hx2, hy2 = hat["box"]
        # Overlapping tiles in the same row may all hide the same worker's head.
        if (hx1 <= (x1 + x2) / 2 <= hx2 and 0 <= y1 - hy2 <= 1.5 * (hy2 - hy1)
                and w < hx2 - hx1 and h < hy2 - hy1
                and region[1] >= hy2 and origin.get("minViewTop", 0) >= hy2):
            return True
    return False


def suppress_person_boxes_under_hat(detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove a duplicate person box directly attached below a detected hat.

    The tiled rescue pass can return the same worker twice: a small hat box and
    a second, slightly lower box covering the upper torso.  Treating both as
    separate heads is a serving error, especially on low-resolution frames.
    Only suppress the lower box when horizontal alignment, near-contiguous
    vertical geometry, and the confidence ordering all agree; nearby workers
    remain untouched.
    """
    if not isinstance(detections, list):
        raise ValueError("detections must be a list")
    kept: list[dict[str, Any]] = []
    hats = [d for d in detections if isinstance(d, dict) and d.get("classId") == 0 and _is_valid_box(d.get("box"))]
    for det in detections:
        if not isinstance(det, dict) or det.get("classId") != 1 or not _is_valid_box(det.get("box")):
            kept.append(det)
            continue
        x1, y1, x2, y2 = (float(v) for v in det["box"])
        dw = x2 - x1
        dcx = (x1 + x2) / 2.0
        dconf = float(det.get("confidence", 0.0)) if isinstance(det.get("confidence"), (int, float)) else 0.0
        duplicate = False
        for hat in hats:
            hx1, hy1, hx2, hy2 = (float(v) for v in hat["box"])
            hw = hx2 - hx1
            hcx = (hx1 + hx2) / 2.0
            overlap = max(0.0, min(x2, hx2) - max(x1, hx1)) / max(1.0, min(dw, hw))
            gap = y1 - hy2
            hconf = float(hat.get("confidence", 0.0)) if isinstance(hat.get("confidence"), (int, float)) else 0.0
            if (
                overlap >= 0.65
                and abs(dcx - hcx) <= max(5.0, 0.60 * min(dw, hw))
                and -0.25 * (hy2 - hy1) <= gap <= max(4.0, 0.35 * (hy2 - hy1))
                and dconf <= hconf
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(det)
    return kept


def select_robust_imgsz(image_width: int, image_height: int) -> int:
    """Choose a resolution-aware full-frame size without changing user confidence."""
    if (
        isinstance(image_width, bool)
        or isinstance(image_height, bool)
        or not isinstance(image_width, int)
        or not isinstance(image_height, int)
        or image_width <= 0
        or image_height <= 0
    ):
        raise ValueError("image dimensions must be positive integers")
    # A frequent serving input is a 4:3 upload around 500x380. At 960px the
    # smallest heads are still represented by only a handful of source pixels;
    # the detector can miss them before the rescue cascade helps. Upscale this
    # bounded low-resolution case to a measured 1088px operating point. Very
    # tiny thumbnails stay on 960px to avoid a memory spike.
    low_resolution_recall_case = (
        320 <= min(image_width, image_height) <= 480
        and max(image_width, image_height) >= 480
    )
    return 1088 if low_resolution_recall_case else (1280 if (
        max(image_width, image_height) >= 1280
        or min(image_width, image_height) >= 720
    ) else 960)


def select_context_expansions() -> list[float]:
    """Read an optional bounded semantic context sweep for controlled ablations."""
    raw = os.getenv("SHWD_CONTEXT_EXPANSIONS", "0.0,0.12,0.25")
    values: list[float] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            value = float(token)
        except ValueError:
            continue
        if math.isfinite(value) and 0.0 <= value <= 0.75 and value not in values:
            values.append(value)
    if not values or len(values) > 6:
        return [0.0, 0.12, 0.25]
    return values


def select_internal_rescue_confidence(default: float) -> float:
    """Select an opt-in detector floor for supplemental tiny-head ROI scans.

    This floor is only used to discover weak candidates inside rescue tiles. It
    never changes the caller's visible confidence threshold or the semantic and
    industrial-helmet gates applied later in the robust pipeline.
    """
    if (
        isinstance(default, bool)
        or not isinstance(default, (int, float))
        or not math.isfinite(default)
        or not 0.0 <= float(default) <= 1.0
    ):
        raise ValueError("default rescue confidence must be a finite probability")
    raw = os.getenv("SHWD_INTERNAL_RESCUE_CONFIDENCE", "").strip()
    if not raw:
        return float(default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return float(default)
    # Keep the opt-in knob narrow and never let it exceed the normal proposal
    # floor. Values below 0.01 would mostly expose numerical/background noise.
    if not math.isfinite(value) or not 0.01 <= value <= float(default):
        return float(default)
    return value


def select_refinement_imgsz(default: int) -> int:
    """Choose the ROI refinement size without changing the public confidence threshold.

    The clipped-proposal pass used to be fixed at 640px even when the full-frame
    pass ran at 960/1280px.  That loses tiny heads in crowded frames.  Keep 640px
    as the latency-safe default and expose a bounded opt-in value for evidence
    runs before changing the serving default.
    """
    if isinstance(default, bool) or not isinstance(default, int) or default < 320:
        raise ValueError("default refinement image size must be an integer >= 320")
    raw = os.getenv("SHWD_REFINEMENT_IMGSZ", "").strip()
    if not raw:
        return 640
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return 640
    if value < 320 or value > 1536:
        return 640
    return value


def should_run_small_frame_tta(image_width: int, image_height: int) -> bool:
    """Enable one augmented pass for low-resolution crowded frames.

    The extra pass is intentionally limited to source frames below 720p so the
    normal camera path stays fast. It improves recall when heads occupy only a
    few source pixels; semantic verification and the caller confidence still
    decide what is returned.
    """
    if (
        isinstance(image_width, bool)
        or isinstance(image_height, bool)
        or not isinstance(image_width, int)
        or not isinstance(image_height, int)
        or image_width <= 0
        or image_height <= 0
    ):
        raise ValueError("image dimensions must be positive integers")
    return max(image_width, image_height) <= 720 and image_width * image_height <= 500_000


def apply_scene_consistency_veto(
    detections: list[dict[str, Any]],
    scene_margin: float,
    scene_threshold: float = 0.0,
    weak_motorcycle_margin: float = 0.03,
) -> tuple[list[dict[str, Any]], int]:
    """Pure helper applying a conservative scene-consistency veto after semantic verification.

    Downgrades verified hardhat (classId 0) candidates to internal classId 2 ('uncertain')
    when the full-image scene margin is inconsistent with construction (scene_margin <= scene_threshold)
    and the candidate's motorcycle_helmet margin is weak (<= 0.03).
    Preserves detector confidence, rawClassId 0, and candidate bounding box while adding
    scene-consistency evidence and reason. All other detections are preserved unchanged.
    """
    if not isinstance(detections, list):
        raise ValueError("detections must be a list")
    values = (scene_margin, scene_threshold, weak_motorcycle_margin)
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
           for value in values):
        raise ValueError("scene veto scores must be finite numbers")
    if weak_motorcycle_margin < -2.0 or weak_motorcycle_margin > 2.0:
        raise ValueError("weak_motorcycle_margin must be in [-2, 2]")

    result = copy.deepcopy(detections)
    if scene_margin > scene_threshold or scene_margin > 0.0:
        return result, 0

    downgraded = 0
    for item in result:
        if not isinstance(item, dict) or item.get("classId") != 0:
            continue
        verification = item.get("verification")
        if not isinstance(verification, dict) or verification.get("status") != "verified":
            continue
        category_margins = verification.get("categoryMargins")
        if not isinstance(category_margins, dict):
            continue
        motorcycle_margin = category_margins.get("motorcycle_helmet")
        if (
            motorcycle_margin is None
            or isinstance(motorcycle_margin, bool)
            or not isinstance(motorcycle_margin, (int, float))
            or not math.isfinite(motorcycle_margin)
        ):
            continue
        # A weak scene-level motorcycle signal must not override a strong,
        # calibrated native-small head consensus. This guard is deliberately
        # narrower than the normal veto and still leaves explicit negative
        # category evidence fail-closed.
        classification = item.get("classification")
        if isinstance(classification, dict):
            try:
                raw_confidence = float(item.get("rawConfidence", item.get("confidence", 0.0)))
                p_hardhat = float(classification.get("pHardhat"))
            except (TypeError, ValueError):
                raw_confidence = 0.0
                p_hardhat = 0.0
            if (
                isinstance(classification.get("smallHeadProfileSha256"), str)
                and raw_confidence >= 0.55
                and p_hardhat >= 0.85
                and not verification.get("rejectedCategories")
            ):
                continue
        if motorcycle_margin <= weak_motorcycle_margin:
            item["classId"] = 2
            item["label"] = "uncertain"
            item["rawClassId"] = 0
            reason = "scene_inconsistent_weak_motorcycle_margin"
            item["reason"] = reason
            scene_evidence = {
                "sceneMargin": float(scene_margin),
                "sceneThreshold": float(scene_threshold),
                "motorcycleHelmetMargin": float(motorcycle_margin),
                "weakMarginThreshold": float(weak_motorcycle_margin),
            }
            item["sceneConsistency"] = scene_evidence
            item["verification"] = {
                **verification,
                "status": "uncertain",
                "reason": reason,
                "sceneConsistency": scene_evidence,
            }
            downgraded += 1
    return result, downgraded


def apply_ambiguous_hat_guard(
    detections: list[dict[str, Any]],
    raw_confidence_floor: float = 0.60,
    hardhat_probability_floor: float = 0.80,
    verifier_margin_floor: float = 0.01,
) -> tuple[list[dict[str, Any]], int]:
    """Downgrade weak, low-confidence hat decisions to ``person``.

    The SHWD detector is binary and the industrial verifier can still mark a
    marginal crop as a hardhat when the crop contains too little visual
    evidence.  Requiring both classifier and verifier evidence for low-score
    hat boxes prevents the known ``bare head -> hardhat`` failure without
    changing the caller's confidence threshold or touching strong detections.
    This is deliberately narrow: a proposal is changed only when detector
    confidence, classifier probability, and verifier margin are all weak.
    """
    if not isinstance(detections, list):
        raise ValueError("detections must be a list")
    floors = (raw_confidence_floor, hardhat_probability_floor, verifier_margin_floor)
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        for value in floors
    ):
        raise ValueError("hat guard floors must be finite numbers")

    result = copy.deepcopy(detections)
    downgraded = 0
    for item in result:
        if not isinstance(item, dict) or item.get("classId") != 0:
            continue
        # A baseline detector hat that already passed the calibrated industrial
        # verifier is authoritative.  The robust proposal classifier is an
        # auxiliary small-head rescue stage and must not undo that verified
        # decision merely because its crop is ambiguous.
        baseline_verification = item.get("baselineVerification")
        if isinstance(baseline_verification, dict) and baseline_verification.get("status") == "verified":
            continue
        verification = item.get("verification")
        classification = item.get("classification")
        if not isinstance(verification, dict) or verification.get("status") != "verified":
            continue
        try:
            raw_confidence = float(item.get("rawConfidence", item.get("confidence", 0.0)))
            hardhat_probability = float(
                classification.get("pHardhat", float("nan"))
                if isinstance(classification, dict)
                else float("nan")
            )
            verifier_margin = float(verification.get("margin", float("nan")))
        except (TypeError, ValueError, OverflowError):
            continue
        if not all(math.isfinite(value) for value in (raw_confidence, hardhat_probability, verifier_margin)):
            continue
        if not (
            raw_confidence < float(raw_confidence_floor)
            and hardhat_probability < float(hardhat_probability_floor)
            and verifier_margin < float(verifier_margin_floor)
        ):
            continue

        item["classId"] = 1
        item["label"] = "person"
        item["rawClassId"] = 0
        item["verification"] = {
            **verification,
            "status": "rejected",
            "reason": "low_confidence_helmet_ambiguity",
            "hatGuard": {
                "rawConfidence": raw_confidence,
                "pHardhat": hardhat_probability,
                "verifierMargin": verifier_margin,
                "rawConfidenceFloor": float(raw_confidence_floor),
                "pHardhatFloor": float(hardhat_probability_floor),
                "verifierMarginFloor": float(verifier_margin_floor),
            },
        }
        item["semanticGuard"] = "low_confidence_helmet_ambiguity"
        downgraded += 1
    return result, downgraded


def preserve_verified_baseline_hats(
    detections: list[dict[str, Any]],
    sources: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Prevent robust post-processing from degrading a verified baseline hat.

    The robust cascade is allowed to add small-head candidates, but its crop
    classifier is not a replacement for the calibrated detector+helmet
    verifier used by the baseline path.  If both paths refer to the same raw
    detector hat and the baseline verifier accepted it, keep ``hat`` unless
    the robust verifier supplied explicit motorcycle/bicycle rejection.
    """
    if not isinstance(detections, list) or not isinstance(sources, list):
        raise ValueError("detections and sources must be lists")
    if len(detections) != len(sources):
        raise ValueError("detections and sources must have equal length")

    result = copy.deepcopy(detections)
    restored = 0
    for item, source in zip(result, sources):
        if not isinstance(item, dict) or not isinstance(source, dict):
            continue
        association = source.get("association")
        baseline = association.get("baseline") if isinstance(association, dict) else None
        if not isinstance(baseline, dict):
            baseline = source if source.get("rawClassId", source.get("classId")) == 0 else None
        if not isinstance(baseline, dict):
            continue
        raw_class = baseline.get("rawClassId", baseline.get("classId"))
        baseline_verification = baseline.get("baselineVerification")
        if raw_class != 0 or not isinstance(baseline_verification, dict):
            continue
        if baseline_verification.get("status") != "verified":
            continue

        item["baselineVerification"] = copy.deepcopy(baseline_verification)
        current_verification = item.get("verification")
        rejected_categories = (
            current_verification.get("rejectedCategories", [])
            if isinstance(current_verification, dict) else []
        )
        if set(rejected_categories).intersection({"motorcycle_helmet", "bicycle_sports_helmet"}):
            continue

        item["classId"] = 0
        item["rawClassId"] = 0
        item["label"] = "hat"
        item["verification"] = {
            **copy.deepcopy(baseline_verification),
            "status": "verified",
            "method": "baseline_detector_verifier_preserved",
            "robustPriorVerification": copy.deepcopy(current_verification),
        }
        item["semanticGuard"] = "baseline_verified_hat_preserved"
        restored += 1
    return result, restored


def suppress_rejected_raw_hat_candidates(
    detections: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Drop rejected rescue proposals that would turn body regions into people.

    A newly added proposal whose raw detector class is ``hat`` is not evidence
    of an uncovered head when semantic verification rejects it.  Showing that
    proposal as ``person`` creates the observed false box on a worker's back.
    Baseline-associated detections are intentionally left untouched because
    they have an independent full-frame detector decision.
    """
    if not isinstance(detections, list):
        raise ValueError("detections must be a list")
    kept: list[dict[str, Any]] = []
    suppressed = 0
    for item in detections:
        if not isinstance(item, dict):
            continue
        association = item.get("association")
        verification = item.get("verification")
        raw_class = item.get("rawClassId")
        source = association.get("source") if isinstance(association, dict) else None
        rejected = isinstance(verification, dict) and verification.get("status") in {"rejected", "uncertain"}
        # A raw-hat candidate with no verifier record is only suppressed when
        # the head-presence stage also says the box is not head-like.  Genuine
        # no-helmet detections still retain their person result when semantic
        # evidence is present.
        head_presence = item.get("headPresence")
        try:
            head_margin = float(head_presence.get("margin")) if isinstance(head_presence, dict) else float("nan")
        except (TypeError, ValueError, OverflowError):
            head_margin = float("nan")
        missing_verification_body = (
            not isinstance(verification, dict)
            and (not math.isfinite(head_margin) or head_margin < 0.005)
        )
        explicit_ambiguous = (
            rejected
            and isinstance(verification, dict)
            and verification.get("reason") == "low_confidence_helmet_ambiguity"
        )
        insufficient_evidence_body = (
            isinstance(verification, dict)
            and verification.get("reason") == "insufficient_helmet_evidence"
            and math.isfinite(head_margin)
            and head_margin < 0.005
        )
        suppressible_projection = item.get("classId") == 1 or (
            # Keep the generic ``uncertain`` state for the existing semantic
            # contract, but discard the specific body/ambiguous rescue cases
            # before projection turns them into visible ``person`` boxes.
            item.get("classId") == 2
            and (explicit_ambiguous or insufficient_evidence_body or missing_verification_body)
        )
        if (
            suppressible_projection
            and raw_class == 0
            and source in {"new_supported_candidate", "refined_candidate", "small_head_rescue", "candidate_semantics"}
            and (explicit_ambiguous or insufficient_evidence_body or missing_verification_body)
        ):
            suppressed += 1
            continue
        kept.append(item)
    return kept, suppressed


def preserve_construction_detector_hats(
    detections: list[dict[str, Any]],
    sources: list[dict[str, Any]],
    image_width: int,
    image_height: int,
    scene_margin: float,
    scene_threshold: float = 0.0,
) -> tuple[list[dict[str, Any]], int]:
    """Recover strong detector hats that the crop classifier over-downgrades.

    The binary SHWD detector can be correct on a clear construction hardhat while
    the wider semantic crop is dominated by vest/background pixels.  This narrow
    recovery is enabled only for a positive construction scene, strong raw hat
    evidence, plausible head geometry, and no explicit motorcycle/bicycle
    rejection.  Detached-helmet is allowed only when head-presence evidence is
    positive; this covers worn hardhats whose crop resembles a standalone dome.
    """
    if not isinstance(detections, list) or not isinstance(sources, list):
        raise ValueError("detections and sources must be lists")
    if len(detections) != len(sources):
        raise ValueError("detections and sources must have equal length")
    if (
        isinstance(image_width, bool)
        or isinstance(image_height, bool)
        or image_width <= 0
        or image_height <= 0
        or not math.isfinite(float(scene_margin))
        or not math.isfinite(float(scene_threshold))
    ):
        raise ValueError("invalid construction recovery inputs")

    result = copy.deepcopy(detections)
    recovered = 0
    for item, source in zip(result, sources):
        if not isinstance(item, dict) or not isinstance(source, dict):
            continue
        source_raw_class = source.get("rawClassId", source.get("classId"))
        if source_raw_class != 0:
            baseline = source.get("association", {}).get("baseline", {}) if isinstance(source.get("association"), dict) else {}
            source_raw_class = baseline.get("rawClassId", baseline.get("classId", source_raw_class))
        # ``classId == 2`` is the internal uncertain state.  It is eligible
        # only for the narrow small-semantic consensus below; other uncertain
        # candidates remain suppressed by the normal gates.
        if item.get("classId") not in (1, 2) or source_raw_class != 0:
            continue
        if scene_margin <= scene_threshold:
            continue
        box = source.get("box") or item.get("box")
        if not _is_valid_box(box):
            continue
        x1, y1, x2, y2 = [float(value) for value in box]
        side = min(x2 - x1, y2 - y1)
        box_width = x2 - x1
        box_height = y2 - y1
        aspect = box_width / box_height if box_height > 0 else 0.0
        geometry_ok = is_plausible_head_box(box, image_width, image_height)
        # A compact worn helmet can be rejected as ``detached_helmet`` by the
        # crop verifier even when the detector and head-presence signal agree.
        # Permit that narrow case with explicit head-like geometry.
        detached_geometry_ok = (
            side >= 40.0
            and 0.45 <= aspect <= 2.20
            and (box_width * box_height) / (float(image_width) * float(image_height)) <= 0.08
        )
        # Small detector-confirmed heads are eligible for the narrow consensus
        # rule below; larger recovery rules still enforce their own size floor.
        if not geometry_ok or side < 10.0:
            continue
        try:
            raw_confidence = float(source.get("rawConfidence", source.get("confidence", 0.0)))
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(raw_confidence):
            continue

        verification = item.get("verification")
        if not isinstance(verification, dict):
            verification = {}
        rejected = set(verification.get("rejectedCategories") or [])
        negative_rejection_only = bool(rejected) and rejected.issubset(
            {"motorcycle_helmet", "bicycle_sports_helmet"}
        )

        classification = item.get("classification")
        if not isinstance(classification, dict):
            classification = source.get("classification")
        if not isinstance(classification, dict):
            classification = {}
        try:
            p_hardhat = float(classification.get("pHardhat", 0.0))
        except (TypeError, ValueError, OverflowError):
            p_hardhat = 0.0
        head_presence = item.get("headPresence") or source.get("headPresence")
        try:
            head_margin = float(head_presence.get("margin", -1.0)) if isinstance(head_presence, dict) else -1.0
        except (TypeError, ValueError, OverflowError):
            head_margin = -1.0

        # Large, high-confidence detector boxes need only construction context;
        # medium boxes additionally require classifier and head-presence support.
        large_consensus = side >= 80.0 and raw_confidence >= 0.80
        medium_consensus = (
            side >= 40.0
            and raw_confidence >= 0.65
            and p_hardhat >= 0.80
            and head_margin >= 0.0
        )
        # Small, clearly head-like crops can receive a weak binary-detector
        # score even when the semantic head classifier is decisive. Keep this
        # recovery narrow: construction context, high hardhat probability,
        # positive head evidence, and at most the detached-helmet rejection.
        small_semantic_consensus = (
            40.0 <= side < 80.0
            and raw_confidence >= 0.42
            and p_hardhat >= 0.90
            and head_margin >= 0.015
            and rejected in (set(), {"detached_helmet"})
        )
        # At the far end of a worksite frame a real helmet can occupy only
        # 10-16 source pixels.  Permit that case only when the raw detector,
        # head classifier and head-presence signal agree; raw person/body
        # proposals never enter this function because ``source_raw_class``
        # must be ``hat``.
        tiny_semantic_consensus = (
            10.0 <= side < 16.0
            and raw_confidence >= 0.30
            and p_hardhat >= 0.80
            and head_margin >= 0.005
            and rejected in (set(), {"detached_helmet"}, {"bare_head"}, {"object_over_head"})
        )
        # A green construction cap can be confused with a riding helmet by the
        # auxiliary negative-category verifier.  Override that rejection only
        # when all independent signals are strong and the crop is a real head,
        # not an edge artifact or a generic candidate.
        strong_construction_negative_consensus = (
            negative_rejection_only
            and 16.0 <= side < 40.0
            and raw_confidence >= 0.60
            and p_hardhat >= 0.92
            and head_margin >= 0.015
        )
        detached_only_consensus = (
            rejected == {"detached_helmet"}
            and side >= 40.0
            and raw_confidence >= 0.70
            and head_margin >= 0.0
        )
        if not (
            large_consensus
            or medium_consensus
            or small_semantic_consensus
            or tiny_semantic_consensus
            or detached_only_consensus
            or strong_construction_negative_consensus
        ):
            continue
        if rejected and rejected != {"detached_helmet"} and not strong_construction_negative_consensus:
            continue

        prior_status = verification.get("status")
        item["classId"] = 0
        item["label"] = "hat"
        item["rawClassId"] = 0
        item["box"] = list(box)
        item["verification"] = {
            **verification,
            "status": "verified",
            "method": "construction_detector_consensus",
            "priorStatus": prior_status,
            "rejectedCategories": [],
            "recovery": {
                "rawDetectorConfidence": raw_confidence,
                "classifierPHardhat": p_hardhat,
                "headPresenceMargin": head_margin,
                "sceneMargin": float(scene_margin),
                "rule": "positive-construction-context-without-motorcycle-or-bicycle-rejection",
                "smallSemanticConsensus": bool(small_semantic_consensus),
                "strongConstructionNegativeConsensus": bool(strong_construction_negative_consensus),
                "overriddenRejectedCategories": sorted(rejected) if strong_construction_negative_consensus else [],
            },
        }
        recovered += 1
    return result, recovered


def is_implausible_camera_person_geometry(
    box: Any,
    image_width: Any,
    image_height: Any,
) -> bool:
    """Check if a low-confidence person box is an implausibly large non-head region.

    Conservative gate: rejects boxes covering > 22% of frame area, or vertical span >= 75%,
    or elongated upper-body (h >= 60% and aspect w/h < 0.55), or wide torso/full-frame span.
    """
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return False
    try:
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        iw, ih = float(image_width), float(image_height)
    except (TypeError, ValueError):
        return False

    if not (
        math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)
        and math.isfinite(iw) and math.isfinite(ih)
    ):
        return False

    if iw <= 0.0 or ih <= 0.0:
        return False

    inter_x1 = max(0.0, x1)
    inter_y1 = max(0.0, y1)
    inter_x2 = min(iw, x2)
    inter_y2 = min(ih, y2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    if inter_w <= 0.0 or inter_h <= 0.0:
        return False

    norm_area = (inter_w * inter_h) / (iw * ih)
    norm_h = inter_h / ih
    norm_w = inter_w / iw
    aspect_w_h = inter_w / inter_h

    if norm_area > 0.22:
        return True
    if norm_h >= 0.75:
        return True
    if norm_h >= 0.60 and aspect_w_h < 0.55:
        return True
    if (norm_w >= 0.70 and norm_h >= 0.45) or (norm_h >= 0.65 and norm_area >= 0.18):
        return True

    return False


def filter_camera_geometry(
    detections: list[dict[str, Any]],
    image_width: Any,
    image_height: Any,
) -> tuple[list[dict[str, Any]], int]:
    """Pure helper for camera_fast to filter out implausible non-head geometry.

    Only applies to class 1/person with confidence < 0.50.
    Returns (kept_detections, geometry_filtered_count).
    """
    kept = []
    filtered_count = 0
    for det in detections:
        class_id = det.get("classId")
        label = det.get("label")
        is_person = (class_id == 1) or (label == "person")
        conf = det.get("confidence")
        if (
            is_person
            and isinstance(conf, (int, float))
            and not isinstance(conf, bool)
            and math.isfinite(conf)
            and conf < 0.50
        ):
            if is_implausible_camera_person_geometry(det.get("box"), image_width, image_height):
                filtered_count += 1
                continue
        kept.append(det)
    return kept, filtered_count


def filter_camera_person_heads(
    detections: list[dict[str, Any]],
    picture: Image.Image,
    verifier: Any,
) -> tuple[list[dict[str, Any]], int]:
    """Drop camera ``person`` boxes that have no visual head evidence.

    YOLO's ``person`` class in SHWD is a head/no-helmet class, but the detector
    can still return torso, clothing, or background regions as that class. The
    semantic helmet verifier intentionally leaves class ``person`` unchanged,
    so camera serving needs a separate head-presence gate before it reaches the
    response. Industrial-hat candidates are left for the existing verifier.
    """
    if not detections or verifier is None:
        return list(detections), 0

    person_detections = [
        det for det in detections
        if isinstance(det, dict) and (det.get("classId") == 1 or det.get("label") == "person")
    ]
    if not person_detections:
        return list(detections), 0

    encoder = getattr(verifier, "_model", None)
    preprocess = getattr(verifier, "_preprocess", None)
    device = getattr(verifier, "_device", "cpu")
    if encoder is None or not callable(preprocess):
        # Test doubles and explicitly disabled semantic resources may not expose
        # CLIP internals. Keep the old behavior in that case rather than inventing
        # a score; production verifier instances always expose both objects.
        return list(detections), 0

    try:
        from backend.head_presence import filter_head_regions

        accepted, _rejected = filter_head_regions(
            picture,
            person_detections,
            encoder,
            preprocess,
            ROOT,
            device=device,
        )
    except Exception:
        # Do not expose a raw ``person`` box when the head gate itself cannot
        # produce evidence. Failing closed is safer than turning a transient
        # CLIP error into a false no-helmet alert.
        return [
            det for det in detections
            if not (isinstance(det, dict) and (det.get("classId") == 1 or det.get("label") == "person"))
        ], len(person_detections)

    def _key(det: dict[str, Any]) -> tuple[Any, ...]:
        box = det.get("box")
        box_key = tuple(round(float(v), 3) for v in box) if isinstance(box, (list, tuple)) and len(box) == 4 else ()
        return (
            int(det.get("classId", 1)),
            round(float(det.get("confidence", 0.0)), 6),
            box_key,
        )

    accepted_by_key: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for item in accepted:
        if isinstance(item, dict):
            accepted_by_key.setdefault(_key(item), []).append(item)

    filtered: list[dict[str, Any]] = []
    removed = 0
    for det in detections:
        is_person = isinstance(det, dict) and (det.get("classId") == 1 or det.get("label") == "person")
        if not is_person:
            filtered.append(det)
            continue
        bucket = accepted_by_key.get(_key(det), [])
        if bucket:
            filtered.append(bucket.pop(0))
        else:
            removed += 1
    return filtered, removed


def project_binary_detections(detections, image_width, image_height, *, omit_uncertain=False):
    """Pure projection of verifier detections to conservative binary SHWD classes (0=hat, 1=person).

    Deepcopies input. Skips malformed, non-finite, empty, or outside-image boxes,
    and candidates with reason='invalid_box'.
    Omit unverified candidates for detailed images, otherwise preserve the legacy binary mapping.
    Preserves verified hat (0) and original person (1).
    Raises ValueError on unrecognized classId.
    """
    copied = copy.deepcopy(detections)
    projected = []
    for det in copied:
        class_id = det.get("classId")
        if class_id not in (0, 1, 2):
            raise ValueError(f"Unrecognized classId: {class_id}")

        verification = det.get("verification")
        reason = None
        if isinstance(verification, dict):
            reason = verification.get("reason")
        if not reason:
            reason = det.get("reason")
        if reason == "invalid_box":
            continue

        box = det.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)):
            continue
        if x2 <= x1 or y2 <= y1:
            continue

        inter_x1 = max(0.0, x1)
        inter_y1 = max(0.0, y1)
        inter_x2 = min(float(image_width), x2)
        inter_y2 = min(float(image_height), y2)
        if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
            continue

        if class_id == 2:
            if omit_uncertain:
                continue
            det["classId"] = 1
            det["label"] = "person"
            det.setdefault("rawClassId", 0)
            if isinstance(verification, dict):
                verification["status"] = "rejected"
            else:
                det["verification"] = {"status": "rejected"}

        projected.append(det)

    return projected


def _resolve_torch_device(dev):
    if dev is None:
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    if dev == "cpu":
        return "cpu"
    if str(dev).isdecimal():
        return f"cuda:{dev}"
    return dev


def get_head_params_path() -> Path:
    env_params = os.getenv("SHWD_HEAD_PARAMS") or os.getenv("SHWD_SUPERVISED_HEAD_PARAMS")
    if env_params is not None and env_params.strip():
        p = Path(env_params.strip())
        return (ROOT / p).resolve() if not p.is_absolute() else p.resolve()

    registry = load_active_registry()
    if registry is not None:
        models = registry.get("models", {})
        for k in ("supervised_head", "head_params", "head", "classifier"):
            entry = models.get(k)
            if entry and isinstance(entry, dict):
                rel = entry.get("params") or entry.get("weights")
                if rel:
                    return (ROOT / rel).resolve()

    candidate_paths = [
        ROOT / "backend" / "models" / "supervised_head.json",
        ROOT / "backend" / "models" / "head_params.json",
        ROOT / "backend" / "models" / "supervised_head" / "head_params.json",
        ROOT / "runs" / "supervised_head_v6_20261022" / "head.json",
        ROOT / "runs" / "supervised_head" / "head_params.json",
        ROOT / "backend" / "classifier" / "head_params.json",
    ]
    for cp in candidate_paths:
        if cp.is_file():
            return cp.resolve()

    return (ROOT / "backend" / "models" / "supervised_head.json").resolve()


def load_head_params() -> dict[str, Any]:
    from backend.supervised_head import validate_head_params
    path = get_head_params_path()
    if not path.is_file():
        raise OSError(f"Supervised head parameters file not found: {path.name}")
    try:
        content = path.read_text(encoding="utf-8")
        data = json.loads(content)
    except Exception as exc:
        raise ValueError(f"Malformed supervised head parameters JSON in {path.name}: {exc}") from exc
    return validate_head_params(data)


_robust_cache = {}
_robust_cache_lock = threading.Lock()


def load_robust_resources(device: str = "cpu"):
    with model_lock:
        return _load_robust_resources(device)


def _load_robust_resources(device: str = "cpu"):
    from backend.supervised_head import load_clip_encoder
    head_params = load_head_params()
    params_path = get_head_params_path()
    params_mtime = params_path.stat().st_mtime_ns if params_path.is_file() else 0
    cache_key = (str(params_path), params_mtime, str(device))

    with _robust_cache_lock:
        if cache_key in _robust_cache:
            return _robust_cache[cache_key]

    encoder, preprocess, actual_sha, _ = load_clip_encoder(ROOT, device=device)
    if head_params["encoder_sha256"].lower() != actual_sha.lower():
        raise ValueError(
            f"Encoder SHA256 mismatch between head params ({head_params['encoder_sha256']}) and CLIP weights ({actual_sha})"
        )

    result = (head_params, encoder, preprocess)
    with _robust_cache_lock:
        _robust_cache[cache_key] = result
    return result


def _get_propose_heads_fn():
    fn = getattr(sys.modules.get("backend.head_cascade"), "propose_heads", None)
    if fn is not None:
        return fn
    try:
        from backend.head_cascade import propose_heads
        return propose_heads
    except ImportError:
        pass
    try:
        from backend.head_proposals import propose_heads
        import backend.head_cascade as _hc
        setattr(_hc, "propose_heads", propose_heads)
        return propose_heads
    except ImportError:
        pass
    return None


def _call_propose_heads(model, image, confidence, device, baseline_detections=None, proposal_imgsz=960):
    fn = _get_propose_heads_fn()
    if fn is None:
        raise OSError("propose_heads function not available in backend.head_cascade or backend.head_proposals")

    sig = inspect.signature(fn)
    kwargs = {}
    params = sig.parameters

    for k in ("confidence", "conf"):
        if k in params:
            kwargs[k] = confidence
    if "device" in params:
        kwargs["device"] = _resolve_torch_device(device)
    if "imgsz" in params:
        if isinstance(proposal_imgsz, bool) or not isinstance(proposal_imgsz, int) or proposal_imgsz < 320:
            raise ValueError("proposal_imgsz must be an integer >= 320")
        kwargs["imgsz"] = proposal_imgsz
    if "max_det" in params:
        kwargs["max_det"] = MAX_SERVING_DETECTIONS
    if "min_dimension" in params:
        # Small uploads can contain several heads despite being below 320 px.
        kwargs["min_dimension"] = 160
    # Small source frames can still contain many distant heads. Keep a
    # half-frame corner pass available from 320 px onward instead of forcing
    # the whole image through one resized prediction.
    can_highres_corners = (
        min(image.width, image.height) >= 240
        and max(image.width, image.height) >= 320
    )
    can_edge_regions = image.width >= 320 and image.height >= 320

    if baseline_detections is not None:
        supp_enabled, supp_reason = should_run_supplemental_scans(
            (image.width, image.height), baseline_detections
        )
        # Wide CCTV frames commonly contain distant heads that are too small for
        # the full-frame pass. Keep the fast path for ordinary uploads, but run
        # the high-resolution supplemental scan on wide/high-resolution frames
        # even when two nearby detections already exist.
        wide_recall_frame = (
            max(image.width, image.height) >= 1280
            or min(image.width, image.height) >= 720
        )
        if wide_recall_frame and not supp_enabled:
            supp_enabled = True
            supp_reason = "wide_frame_recall_scan"
        full_frame_only = bool(len(baseline_detections) > 0 and not supp_enabled)
        corners_active = bool(supp_enabled and can_highres_corners)
        edges_active = bool(supp_enabled and can_edge_regions)
    else:
        supp_enabled = bool(can_highres_corners or can_edge_regions)
        supp_reason = "baseline_detections_not_provided"
        full_frame_only = False
        corners_active = can_highres_corners
        edges_active = can_edge_regions

    if "highres_corners" in params:
        # A full frame plus the four overlapping quadrants covers ordinary
        # camera frames. Distant heads can be tiny even in ordinary 720p/800px
        # uploads, so enable the supplemental corner passes when supplemental
        # scans are warranted. The full-frame pass remains the source of truth;
        # these passes only add candidates for semantic review.
        kwargs["highres_corners"] = corners_active
    if "include_edge_regions" in params:
        # Edge-centered supplemental tiles cover distant heads in the interior
        # and along frame boundaries when supplemental scans are warranted.
        kwargs["include_edge_regions"] = edges_active
    if "full_frame_only" in params:
        kwargs["full_frame_only"] = full_frame_only
    if "augment" in params:
        # TTA is limited to genuinely tiny source frames. On ordinary phone
        # uploads the supplemental tiles already provide the recall gain; an
        # extra augmented full-frame pass multiplies memory/latency and was
        # the trigger for intermittent ``bad allocation`` responses.
        kwargs["augment"] = bool(max(image.width, image.height) <= 480)

    for k in ("proposals", "baseline", "detections", "raw_detections"):
        if k in params and baseline_detections is not None:
            kwargs[k] = baseline_detections

    param_list = [p for p in params.values() if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    if len(param_list) >= 2:
        if param_list[0].name in ("image", "picture", "img"):
            res = fn(image, model, **kwargs)
        else:
            res = fn(model, image, **kwargs)
    else:
        res = fn(model, image, **kwargs)

    if isinstance(res, dict):
        res["fullFrameOnly"] = full_frame_only
        res["supplemental_scans"] = {
            "enabled": supp_enabled,
            "reason": supp_reason,
            "cornersActive": corners_active,
            "edgeRegionsActive": edges_active,
            "fullFrameOnly": full_frame_only,
        }
    return res


def extract_proposals(result: Any) -> list[dict[str, Any]]:
    """Extract sequence of proposal dicts from propose_heads result.

    Fails closed with ValueError if the result shape is invalid.
    """
    if isinstance(result, dict):
        if "merged_detections" in result and result["merged_detections"] is not None:
            proposals = result["merged_detections"]
        elif "detections" in result and result["detections"] is not None:
            proposals = result["detections"]
        elif "merged_detections" in result:
            proposals = result["merged_detections"]
        elif "detections" in result:
            proposals = result["detections"]
        else:
            raise ValueError("Head proposals result missing 'merged_detections' and 'detections' keys")
    elif isinstance(result, (list, tuple)) and not isinstance(result, (str, bytes)):
        proposals = result
    else:
        raise ValueError(f"Invalid head proposals result shape: expected dict or sequence, got {type(result).__name__}")

    if not isinstance(proposals, (list, tuple)) or isinstance(proposals, (str, bytes)):
        raise ValueError(f"Expected proposals sequence, got {type(proposals).__name__}")

    for idx, cand in enumerate(proposals):
        if not isinstance(cand, dict):
            raise ValueError(f"Proposal item at index {idx} must be a dict, got {type(cand).__name__}")

    return list(proposals)


def _ensure_verifier_device(verifier, device):
    """Ensure verifier runs on CUDA when available and device is not explicitly cpu."""
    if verifier is None:
        return verifier
    if type(verifier).__module__.startswith("unittest.mock"):
        return verifier
    if device is None or device == "auto" or str(device).lower() == "auto":
        try:
            import torch
            target_dev = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            target_dev = "cpu"
    elif device == "cpu" or str(device).lower() == "cpu":
        target_dev = "cpu"
    elif str(device).isdecimal():
        target_dev = f"cuda:{device}"
    elif str(device).startswith("cuda"):
        target_dev = str(device)
    else:
        target_dev = str(device)

    current_dev = getattr(verifier, "_device", None)
    if current_dev != target_dev and hasattr(verifier, "_model"):
        try:
            model = getattr(verifier, "_model", None)
            if hasattr(model, "to"):
                verifier._model = model.to(target_dev)
                verifier._device = target_dev
                proto = getattr(verifier, "_prototype", None)
                if hasattr(proto, "to"):
                    verifier._prototype = proto.to(target_dev)
                neg_proto = getattr(verifier, "_neg_prototypes", None)
                if hasattr(neg_proto, "to"):
                    verifier._neg_prototypes = neg_proto.to(target_dev)
        except Exception:
            pass
    return verifier


_extract_proposals = extract_proposals


def infer(raw, key, confidence, pipeline="baseline", tiling=False):
    if pipeline not in ("baseline", "camera_fast", "robust"):
        raise HTTPException(422, "pipeline must be 'baseline', 'camera_fast' or 'robust'")
    if not lock.acquire(blocking=False):
        raise HTTPException(429, "Model busy; retry next frame")
    try:
        try:
            with _open_uploaded_image(io.BytesIO(raw)) as original:
                if original.format not in ("JPEG", "PNG", "WEBP"):
                    raise ValueError("Use JPEG, PNG or WebP")
                if original.width * original.height > MAX_INPUT_PIXELS:
                    raise ValueError("Image exceeds 16 megapixels")
                exif = original.getexif()
                if exif and 0x0112 in exif and exif[0x0112] != 1:
                    picture = ImageOps.exif_transpose(original)
                else:
                    picture = original
                if picture.mode != "RGB":
                    picture = picture.convert("RGB")
                else:
                    picture.load()
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
            raise HTTPException(400, f"Invalid image: {exc}") from exc

        started = time.perf_counter()
        try:
            device = inference_device()
            model = load_model(key)
        except Exception as exc:
            raise HTTPException(503, str(exc)) from exc

        if pipeline in ("baseline", "camera_fast"):
            verifier = None
            if is_verifier_enabled():
                try:
                    verifier = load_verifier(ROOT)
                    _ensure_verifier_device(verifier, device)
                except Exception as exc:
                    raise HTTPException(503, safe_error_message(exc)) from exc

            # Keep the whole source frame, but use the model's native 640px
            # operating size. The previous 960px camera path was slower and
            # missed more heads on the fixed validation cohort.
            inference_imgsz = 640
            predict_kwargs = {
                "conf": confidence,
                "imgsz": inference_imgsz,
                "rect": False,
                "iou": 0.7,
                "max_det": MAX_SERVING_DETECTIONS,
                "device": device,
                "stream": False,
                "verbose": False,
            }
            # Omitting the deprecated `half` kwarg avoids an Ultralytics
            # warning and keeps FP32 as the safe default on this laptop.
            if _camera_half_precision(device):
                predict_kwargs["half"] = True
            raw_detections = []
            detailed_image = tiling and pipeline == "camera_fast"
            regions = [(0, 0, picture.width, picture.height)]
            if tiling and picture.width >= 64 and picture.height >= 64:
                pw, ph = picture.width, picture.height
                mw, mh = max(32, int(pw * 0.6)), max(32, int(ph * 0.6))
                regions = [
                    (0, 0, pw, ph),
                    (0, 0, mw, mh),
                    (pw - mw, 0, pw, mh),
                    (0, ph - mh, mw, ph),
                    (pw - mw, ph - mh, pw, ph),
                ]
                if detailed_image and 240 <= min(pw, ph) and max(pw, ph) <= 800:
                    # Overlap adjacent tiles so small heads near seams have full context.
                    mw, mh = round(pw * 0.42), round(ph * 0.42)
                    regions = regions[:1] + [
                        (x, y, x + mw, y + mh)
                        for y in (0, (ph - mh) // 2, ph - mh)
                        for x in (0, (pw - mw) // 2, pw - mw)
                    ]
                crops = [picture if r == (0, 0, pw, ph) else picture.crop(r) for r in regions]
                try:
                    import torch
                    from torchvision.ops import nms
                    with torch.inference_mode():
                        batch_results = [
                            result for start in range(0, len(crops), 5)
                            for result in model.predict(crops[start:start + 5], **predict_kwargs)
                        ]
                    all_boxes, all_scores, all_cls, origins = [], [], [], []
                    for (x0, y0, x1, y1), crop, res in zip(regions, crops, batch_results):
                        sx = (x1 - x0) / max(1, crop.width)
                        sy = (y1 - y0) / max(1, crop.height)
                        for b, c, s in zip(
                            res.boxes.xyxy.cpu().tolist(),
                            res.boxes.cls.cpu().tolist(),
                            res.boxes.conf.cpu().tolist(),
                        ):
                            cid = int(c)
                            if cid not in (0, 1):
                                raise HTTPException(503, "Model output does not match SHWD classes")
                            # Discard fragments clipped by internal seams, never the image border.
                            if detailed_image and crop is not picture and (
                                b[2] - b[0] > 0.8 * crop.width or b[3] - b[1] > 0.8 * crop.height
                                or (x0 > 0 and b[0] <= 2) or (y0 > 0 and b[1] <= 2)
                                or (x1 < pw and b[2] >= crop.width - 2)
                                or (y1 < ph and b[3] >= crop.height - 2)
                            ):
                                continue
                            origins.append([x0, y0, x1, y1])
                            all_boxes.append([x0 + b[0] * sx, y0 + b[1] * sy, x0 + b[2] * sx, y0 + b[3] * sy])
                            all_scores.append(float(s))
                            all_cls.append(cid)
                    if all_boxes:
                        keep = nms(
                            torch.tensor(all_boxes, dtype=torch.float32),
                            torch.tensor(all_scores, dtype=torch.float32),
                            0.5,
                        ).tolist()
                        for idx in keep[:MAX_SERVING_DETECTIONS]:
                            cid = all_cls[idx]
                            origin = {"region": origins[idx]}
                            if detailed_image and cid == 1 and origins[idx][1] > 0:
                                # Record the highest context available before NMS merges views.
                                origin["minViewTop"] = min((
                                    other_region[1]
                                    for other_cls, other_region, other_box in zip(all_cls, origins, all_boxes)
                                    if other_cls == 1 and other_region[1] < origins[idx][1]
                                    and compute_iou(all_boxes[idx], other_box) >= 0.4
                                ), default=origins[idx][1])
                            raw_detections.append({
                                "classId": cid,
                                "label": ("hat", "person")[cid],
                                "confidence": all_scores[idx],
                                "box": all_boxes[idx],
                                **({"origin": origin} if detailed_image else {}),
                            })
                except ImportError:
                    result = model.predict(picture, **predict_kwargs)[0]
                    for box, cls, score in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist()):
                        class_id = int(cls)
                        if class_id not in (0, 1):
                            raise HTTPException(503, "Model output does not match SHWD classes")
                        raw_detections.append({"classId": class_id, "label": ("hat", "person")[class_id], "confidence": score, "box": box})
            else:
                try:
                    import torch
                    with torch.inference_mode():
                        result = model.predict(picture, **predict_kwargs)[0]
                except ImportError:
                    result = model.predict(picture, **predict_kwargs)[0]
                for box, cls, score in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist()):
                    class_id = int(cls)
                    if class_id not in (0, 1):
                        raise HTTPException(503, "Model output does not match SHWD classes")
                    label = ("hat", "person")[class_id]
                    raw_detections.append({"classId": class_id, "label": label, "confidence": score, "box": box})

            geometry_filtered_count = 0
            if pipeline == "camera_fast":
                candidate_detections, geometry_filtered_count = filter_camera_geometry(
                    raw_detections, picture.width, picture.height
                )
            else:
                candidate_detections = raw_detections

            person_head_filtered_count = 0
            if pipeline == "camera_fast" and verifier is not None:
                candidate_detections, person_head_filtered_count = filter_camera_person_heads(
                    candidate_detections, picture, verifier
                )

            if verifier is not None:
                try:
                    try:
                        import torch
                        with torch.inference_mode():
                            verify = verifier.verify_small_heads if detailed_image else verifier.verify
                            detections = verify(picture, candidate_detections)
                    except ImportError:
                        detections = verifier.verify(picture, candidate_detections)
                except Exception as exc:
                    raise HTTPException(503, safe_error_message(exc)) from exc
                verification_metadata = {
                    **verifier.verification_info(),
                    "required": True,
                }
            else:
                detections = copy.deepcopy(candidate_detections)
                verification_metadata = {
                    "method": "none",
                    "required": False,
                    "ready": False,
                }

            try:
                projected_detections = filter_visible_detections(
                    project_binary_detections(detections, picture.width, picture.height,
                                              omit_uncertain=detailed_image), confidence
                )
            except ValueError as exc:
                raise HTTPException(503, safe_error_message(exc)) from exc

            counts = {"hat": 0, "person": 0}
            if detailed_image:
                projected_detections = deduplicate_tiled_hats(projected_detections)
                if verifier is not None:
                    try:
                        recovered = recover_occluded_hats(
                            picture, projected_detections, model, verifier, predict_kwargs
                        )
                    except (ImportError, RuntimeError, OSError, ValueError):
                        # The optional pass must not discard successful full-frame detections.
                        recovered = []
                        verification_metadata["occlusionScanFailed"] = True
                    projected_detections.extend(recovered)
                    verification_metadata["occludedHatsRecovered"] = len(recovered)
                before = len(projected_detections)
                projected_detections = [
                    det for det in projected_detections
                    if not is_tiled_body_fragment(det, projected_detections)
                ]
                person_head_filtered_count += before - len(projected_detections)
            for det in projected_detections:
                lbl = det.get("label")
                if lbl in counts:
                    counts[lbl] += 1

            latency_ms = round((time.perf_counter() - started) * 1000, 1)
            resp = {
                "width": picture.width,
                "height": picture.height,
                "latencyMs": latency_ms,
                "detections": projected_detections,
                "rawDetections": copy.deepcopy(raw_detections),
                "counts": counts,
                "verification": verification_metadata,
            }
            if pipeline != "baseline":
                resp["pipeline"] = pipeline
            if pipeline == "camera_fast":
                resp["cameraParameters"] = {
                    "scanScope": "full_frame_and_tiles" if len(regions) > 1 else "full_frame",
                    "inputCoverage": "100% source image",
                    "imgsz": inference_imgsz,
                    "singlePass": len(regions) == 1,
                    "regionCount": len(regions),
                    "halfPrecision": _camera_half_precision(device),
                    "fp16OptIn": os.getenv("SHWD_CAMERA_FP16", "0").strip().lower() in {"1", "true", "yes", "on"},
                    "geometryFilteredCount": geometry_filtered_count,
                    "personHeadFilteredCount": person_head_filtered_count,
                }
            return resp

        # --- Robust pipeline path ---
        torch_dev = _resolve_torch_device(device)
        try:
            head_params, clip_encoder, clip_preprocess = load_robust_resources(device=torch_dev)
        except Exception as exc:
            raise HTTPException(503, safe_error_message(exc)) from exc

        # Search weak proposals internally; only scores above the caller's
        # threshold are returned as visible detections.
        robust_confidence = 0.05
        rescue_confidence = select_internal_rescue_confidence(robust_confidence)
        # Preserve border geometry only at final baseline association; early
        # admission can change rescue seeds and displace a correctly classified head.
        preserve_image_edges = os.getenv('SHWD_PRESERVE_IMAGE_EDGE_HEADS', 'off').strip().lower() == 'on'
        edge_flag = {'preserve_image_edge_heads': True} if preserve_image_edges else {}
        # Use a higher full-frame resolution only for genuinely wide/high
        # resolution inputs. This preserves the faster 960 path for ordinary
        # uploads while keeping distant heads visible before tile rescue.
        robust_imgsz = select_robust_imgsz(picture.width, picture.height)
        # Keep the detector's authoritative full-frame class/score at its
        # calibrated 640px operating point.  The larger robust scan is useful
        # for finding additional tiny heads, but using its changed class logits
        # as the baseline can turn a real hat into ``person`` before semantic
        # verification ever runs (especially on YOLO11).
        baseline_imgsz = 640
        result = model.predict(
            picture,
            # Match the user-visible baseline operating point.  Running the
            # authoritative full-frame NMS at 0.05 can select a competing
            # ``person`` class for the same head that baseline selects as
            # ``hat`` at 0.35.  Low-confidence discovery remains confined to
            # supplemental tile/proposal scans below.
            conf=float(confidence),
            imgsz=baseline_imgsz,
            rect=False,
            iou=0.7,
            max_det=MAX_SERVING_DETECTIONS,
            device=device,
            verbose=False,
        )[0]
        raw_detections = []
        for box, cls, score in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist()):
            class_id = int(cls)
            if class_id not in (0, 1):
                raise HTTPException(503, "Model output does not match SHWD classes")
            label = ("hat", "person")[class_id]
            # Keep raw detector geometry for display and association. Elongated
            # boxes are cropped conservatively later during semantic scoring.
            norm_box = box
            raw_detections.append({
                "classId": class_id,
                "label": label,
                "confidence": score,
                "box": norm_box,
                "rawClassId": class_id,
                "rawConfidence": score,
                # Preserve the authoritative full-frame origin so the
                # small-head verifier can apply its calibrated 8px path to
                # tiny baseline hats instead of rejecting them as a generic
                # too-small region during robust association.
                "origin": {"method": "full_frame", "region_tag": "full"},
            })

        dev_arg = torch_dev
        try:
            raw_proposals = _call_propose_heads(
                model, picture, robust_confidence, dev_arg,
                baseline_detections=raw_detections,
                proposal_imgsz=robust_imgsz,
            )
            initial_proposals = extract_proposals(raw_proposals)
            # Re-score baseline boxes as well as new tiled proposals so a normal cap
            # cannot remain a hardhat solely because the detector called it "hat".
            initial_proposals = raw_detections + initial_proposals
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(503, safe_error_message(exc)) from exc

        postprocess_fast_path = False
        if isinstance(raw_proposals, dict):
            if raw_proposals.get("fullFrameOnly") is True:
                postprocess_fast_path = True
            elif (
                raw_proposals.get("fullFrameOnly") is None
                and isinstance(raw_proposals.get("supplemental_scans"), dict)
                and raw_proposals["supplemental_scans"].get("fullFrameOnly") is True
            ):
                postprocess_fast_path = True

        if postprocess_fast_path:
            # The full-frame proposal pass can include the same baseline box
            # again.  Merge before semantic scoring so the fast path preserves
            # the duplicate suppression normally performed by the cascade.
            fast_proposals = head_cascade.merge_head_proposals(
                initial_proposals, min_score=0.0, max_det=MAX_SERVING_DETECTIONS
            )
            mirrored_proposals = fast_proposals
            refined_proposals = fast_proposals
            rescued_proposals = list(fast_proposals)
        else:
            refinement_imgsz = select_refinement_imgsz(robust_imgsz)
            try:
                mirrored_proposals = add_mirrored_proposals(
                    model, picture, initial_proposals, device=dev_arg, imgsz=refinement_imgsz, confidence=robust_confidence,
                )
            except Exception as exc:
                raise HTTPException(503, safe_error_message(exc)) from exc

            try:
                refined_proposals = refine_clipped_proposals(
                    model, picture, mirrored_proposals, device=dev_arg, imgsz=refinement_imgsz, confidence=robust_confidence, require_confirmation=True,
                )
            except Exception as exc:
                raise HTTPException(503, safe_error_message(exc)) from exc

            try:
                rescued_proposals = rescue_small_heads(
                    model,
                    picture,
                    refined_proposals,
                    device=dev_arg,
                    # Keep the rescue tiles at the same resolution selected
                    # for the full frame. Small heads in crowded rows were
                    # still being downsampled to 640 here, so the tile pass
                    # could not recover candidates that the 960 full-frame
                    # pass had localized only weakly.
                    imgsz=robust_imgsz,
                    confidence=rescue_confidence,
                    target_confidence=float(confidence),
                )
            except Exception as exc:
                raise HTTPException(503, safe_error_message(exc)) from exc

        # Three context views retain the calibrated head/background check
        # while avoiding two redundant CLIP passes on every camera frame.
        context_expansions = select_context_expansions()
        # Apply the conservative serving gate during classification itself so
        # ordinary caps can become `person` before baseline association.
        # Keep enough sensitivity for small or partly occluded hardhats. The
        # CLIP verifier below remains the final industrial-hardhat check, so a
        # lower proposal threshold does not expose an unverified raw `hat`.
        # The calibrated head threshold is the lower bound for ordinary
        # proposals.  Small detector-confirmed heads may need a slightly more
        # sensitive semantic pass because context expansion dilutes a tiny
        # hardhat; the verifier still remains the final industrial-hardhat gate.
        semantic_floor = 0.68
        configured_floor = os.getenv("SHWD_SEMANTIC_THRESHOLD_FLOOR", "0.68").strip()
        try:
            parsed_floor = float(configured_floor)
            if math.isfinite(parsed_floor) and 0.50 <= parsed_floor <= 0.90:
                semantic_floor = parsed_floor
        except (TypeError, ValueError):
            pass
        semantic_threshold = max(float(head_params.get("threshold", 0.53)), semantic_floor)
        rejected_proposals = []
        serving_head_params = {
            **head_params,
            "threshold": semantic_threshold,
            # Permit a resolution-aware context rule for small raw hardhat
            # proposals; larger boxes remain fail-closed on the minimum score.
            "small_head_context_rule": "maximum",
            "require_head_presence": True,
            # Some close workers are returned as upper-body boxes. Classify the
            # head-focused top region so reflective shirts/vests cannot drive
            # the hardhat decision; keep detector scores unchanged.
            "crop_large_upper_body": True,
            # Focus the crop only for semantic scoring. Keep the detector/source
            # box for display so the UI does not appear to merely resize boxes.
            "project_focused_box": False,
            "proposal_confidence": robust_confidence,
            "rejected_proposals": rejected_proposals,
        }
        small_profile = load_small_head_profile(ROOT, head_params.get("encoder_sha256"))
        if small_profile:
            serving_head_params["small_head_profile"] = small_profile
        try:
            classified_candidates = classify_proposals(
                picture,
                rescued_proposals,
                encoder=clip_encoder,
                preprocess=clip_preprocess,
                params=serving_head_params,
                device=torch_dev,
                context_expansions=context_expansions,
            )
        except Exception as exc:
            raise HTTPException(503, safe_error_message(exc)) from exc

        # Serving uses a conservative hardhat gate to reject ordinary caps and
        # other head coverings that score only marginally above the calibration floor.
        try:
            # Expose the candidate-vs-baseline geometry choice for controlled
            # A/B evaluation. The default remains the previously measured
            # candidate-first serving behavior until a full cohort proves the
            # alternative is safer.
            prefer_candidate_geometry = os.getenv(
                "SHWD_PREFER_CANDIDATE_GEOMETRY", "on"
            ).strip().lower() in {"1", "true", "yes", "on"}
            associated_detections = associate_with_baseline(
                baseline=raw_detections,
                candidates=classified_candidates,
                # Keep low confidence for proposal discovery, but require the
                # caller's threshold before a candidate becomes a visible result.
                candidate_confidence=max(float(confidence), robust_confidence),
                min_candidate_side=8.0,
                semantic_threshold=semantic_threshold,
                prefer_candidates=prefer_candidate_geometry,
                image_width=picture.width,
                image_height=picture.height,
                suppressed_boxes=[
                    item.get("box") for item in rejected_proposals
                    if isinstance(item, dict) and item.get("box") is not None
                ],
                **edge_flag,
            )
        except Exception as exc:
            raise HTTPException(503, safe_error_message(exc)) from exc

        # Collect all proposals explicitly rejected by head-presence/classifier/verifier.
        explicitly_rejected = list(rejected_proposals)
        for cand in list(rescued_proposals) + list(classified_candidates):
            if not isinstance(cand, dict):
                continue
            is_rejected = False
            if cand.get("status") in ("rejected", "uncertain") or cand.get("rejected") is True or cand.get("classId") == 2:
                is_rejected = True
            hp = cand.get("headPresence")
            if isinstance(hp, dict) and (hp.get("rejection") or hp.get("status") in ("rejected", "uncertain") or hp.get("margin", 1.0) <= 0):
                is_rejected = True
            cls_info = cand.get("classification")
            if isinstance(cls_info, dict) and (cls_info.get("status") in ("rejected", "uncertain") or cls_info.get("rejected") is True):
                is_rejected = True
            v_info = cand.get("verification")
            if isinstance(v_info, dict) and (v_info.get("status") in ("rejected", "uncertain") or bool(v_info.get("rejectedCategories"))):
                is_rejected = True
            if is_rejected and cand not in explicitly_rejected:
                explicitly_rejected.append(cand)

        # In robust infer, rejected candidate proposals must not be resurrected as
        # unmatched raw baseline detections. If an original baseline box overlaps a proposal
        # that was explicitly rejected by head-presence/classifier/verifier, suppress that
        # baseline fallback. Keep legitimate baseline person boxes that have no rejected overlap.
        filtered_associated = []
        for det in associated_detections:
            if isinstance(det.get("classification"), dict):
                filtered_associated.append(det)
                continue
            # A baseline `person` is already a valid non-hardhat head
            # detection.  Semantic rejection is allowed to downgrade a
            # baseline hat, but it must not erase a person box; doing so made
            # the robust path lose most distant/occluded workers even though
            # the detector had localized them correctly.
            if det.get("classId") == 1:
                filtered_associated.append(det)
                continue
            b_box = det.get("box")
            if not _is_valid_box(b_box):
                continue
            b_coords = [float(v) for v in b_box]
            overlaps_rejected = False
            for rej in explicitly_rejected:
                r_box = rej.get("box") if isinstance(rej, dict) else None
                if not _is_valid_box(r_box):
                    continue
                r_coords = [float(v) for v in r_box]
                if (
                    compute_iou(b_coords, r_coords) >= 0.20
                    or compute_ios(b_coords, r_coords) >= 0.50
                    or _boxes_overlap(b_coords, r_coords)
                ):
                    overlaps_rejected = True
                    break
            if not overlaps_rejected:
                filtered_associated.append(det)
        associated_detections = filtered_associated

        for det in associated_detections:
            det.setdefault("rawConfidence", det.get("confidence", 0.0))
            det.setdefault("rawClassId", det.get("classId", 0))
            assoc = det.get("association")
            if isinstance(assoc, dict):
                cand = assoc.get("candidate")
                if isinstance(cand, dict):
                    if "classification" in cand and "classification" not in det:
                        det["classification"] = copy.deepcopy(cand["classification"])
                    if "classProbability" in cand and "classProbability" not in det:
                        det["classProbability"] = cand["classProbability"]

            # Robust serving requires semantic evidence before exposing a hardhat.
            # A baseline-only hat is conservatively treated as a visible head.
            if det.get("classId") == 0 and not isinstance(det.get("classification"), dict):
                det["classId"] = 1
                det["label"] = "person"
                det["verification"] = {
                    "status": "rejected",
                    "reason": "missing_classifier_confirmation",
                }

        # The candidate verifier is part of the production robust path.  The
        # raw detector is trained on a binary `hat` class and cannot distinguish
        # industrial hardhats from motorcycle helmets on its own.  Keep an
        # explicit opt-out for baseline research and offline ablation runs.
        semantic_verifier = None
        semantic_detections = associated_detections
        scene_gate_evidence = None
        candidate_gate_applied = False
        if os.getenv("SHWD_RIDING_HELMET_GATE", "on").strip().lower() == "on":
            try:
                semantic_verifier = load_verifier(ROOT, config_path=ROOT / "backend/verifier/riding-candidate.json")
                _ensure_verifier_device(semantic_verifier, device)
                sg_config = getattr(semantic_verifier, "scene_gate", None)
                if not isinstance(sg_config, dict):
                    sg_config = getattr(semantic_verifier, "_config", {}).get("sceneGate")
                if not isinstance(sg_config, dict):
                    sg_config = {}

                # Keep an independent record only for the production riding
                # verifier. Test doubles and custom ablations should retain
                # their single-call contract. The calibrated default verifier
                # is authoritative for hats already found by the full-frame
                # detector; the riding verifier remains an additional guard.
                if sg_config:
                    baseline_hats = [
                        item for item in raw_detections
                        if isinstance(item, dict) and item.get("classId") == 0
                    ]
                    if baseline_hats:
                        baseline_verifier = load_verifier(ROOT)
                        _ensure_verifier_device(baseline_verifier, device)
                        baseline_verified = baseline_verifier.verify(
                            picture,
                            baseline_hats,
                            allow_small_heads=True,
                        )
                        if len(baseline_verified) != len(baseline_hats):
                            raise ValueError("Baseline verifier result count does not match input")
                        for baseline_item, verified_item in zip(baseline_hats, baseline_verified):
                            verification = verified_item.get("verification") if isinstance(verified_item, dict) else None
                            if (
                                isinstance(verified_item, dict)
                                and verified_item.get("classId") == 0
                                and isinstance(verification, dict)
                                and verification.get("status") == "verified"
                            ):
                                baseline_item["baselineVerification"] = copy.deepcopy(verification)
                        for source in associated_detections:
                            association = source.get("association") if isinstance(source, dict) else None
                            baseline = association.get("baseline") if isinstance(association, dict) else None
                            if not isinstance(baseline, dict) or baseline.get("classId") != 0:
                                continue
                            for baseline_item in baseline_hats:
                                if _boxes_overlap(baseline.get("box"), baseline_item.get("box")) and baseline_item.get("baselineVerification"):
                                    baseline["baselineVerification"] = copy.deepcopy(baseline_item["baselineVerification"])
                                    break

                scene_category = sg_config.get("category", "motorcycle_helmet")
                scene_threshold = float(sg_config.get("threshold", 0.0))

                scene_margin = float(semantic_verifier.scene_category_margin(picture, scene_category))
                if not math.isfinite(scene_margin):
                    raise RuntimeError("Non-finite scene margin score")

                # Verify every detector hat candidate.  A positive full-frame
                # scene score is not sufficient evidence: a single rider in a
                # mixed worksite frame can still be mislabeled by YOLO.
                verify_target = getattr(semantic_verifier.verify, "side_effect", None) or semantic_verifier.verify
                try:
                    sig = inspect.signature(verify_target)
                    accepts_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                    supports_small_heads = "allow_small_heads" in sig.parameters or accepts_kw
                except (ValueError, TypeError):
                    supports_small_heads = False

                if supports_small_heads:
                    semantic_detections = verify_serving_heads(
                        semantic_verifier, picture, associated_detections, small_profile
                    )
                else:
                    semantic_detections = semantic_verifier.verify(
                        picture, associated_detections
                    )
                # A hardhat clipped by the right/left frame edge can be too
                # small for the crop verifier. Retain a detector-confirmed
                # edge partial as `hat` only when verifier status is verified
                # and no negative category is rejected; otherwise keep the verifier result.
                for verified, source in zip(semantic_detections, associated_detections):
                    rescue = source.get("rescue") if isinstance(source, dict) else None
                    if isinstance(rescue, dict) and rescue.get("method") == "edge_partial_detector_confirmed":
                        v_info = verified.get("verification") if isinstance(verified, dict) else {}
                        v_status = v_info.get("status") if isinstance(v_info, dict) else None
                        rejected_cats = v_info.get("rejectedCategories") if isinstance(v_info, dict) else None
                        if v_status == "verified" and not rejected_cats:
                            verified["classId"] = 0
                            verified["rawClassId"] = 0
                            verified["label"] = "hat"
                            verified["verification"] = {
                                **(verified.get("verification") or {}),
                                "method": "edge_partial_detector_confirmed",
                            }
                semantic_detections, scene_veto_count = apply_scene_consistency_veto(
                    semantic_detections,
                    scene_margin=scene_margin,
                    scene_threshold=scene_threshold,
                )
                # Recover clear construction hardhats when the wider semantic
                # crop is dominated by vest/background pixels.
                semantic_detections, construction_recovery_count = preserve_construction_detector_hats(
                    semantic_detections,
                    associated_detections,
                    picture.width,
                    picture.height,
                    scene_margin=scene_margin,
                    scene_threshold=scene_threshold,
                )
                candidate_gate_applied = True

                scene_gate_evidence = {
                    "category": scene_category,
                    "margin": scene_margin,
                    "threshold": scene_threshold,
                    "applied": candidate_gate_applied,
                    "weakCandidateVetoCount": scene_veto_count,
                }
            except Exception as exc:
                raise HTTPException(503, safe_error_message(exc)) from exc

        # A low-confidence detector box with weak classifier and verifier
        # evidence is ambiguous headwear, not a confirmed industrial hardhat.
        # Downgrade only this narrow intersection; the caller still controls
        # the public confidence threshold and strong hat detections are kept.
        ambiguous_hat_guard_enabled = (
            os.getenv("SHWD_AMBIGUOUS_HAT_GUARD", "on").strip().lower()
            not in {"0", "false", "no", "off"}
        )
        ambiguous_hat_guard_count = 0
        construction_recovery_count = locals().get("construction_recovery_count", 0)
        if ambiguous_hat_guard_enabled:
            semantic_detections, ambiguous_hat_guard_count = apply_ambiguous_hat_guard(
                semantic_detections
            )

        semantic_detections, baseline_preserved_count = preserve_verified_baseline_hats(
            semantic_detections,
            associated_detections,
        )
        semantic_detections, rejected_raw_hat_suppressed_count = suppress_rejected_raw_hat_candidates(
            semantic_detections,
        )
        # A tiled low-resolution rescue can leave a second person box directly
        # below an already accepted hat. Remove only this geometrically proven
        # duplicate before the public confidence filter.
        semantic_detections = suppress_person_boxes_under_hat(semantic_detections)

        try:
            projected_detections = filter_visible_detections(
                project_binary_detections(semantic_detections, picture.width, picture.height), confidence
            )
        except ValueError as exc:
            raise HTTPException(503, safe_error_message(exc)) from exc

        counts = {"hat": 0, "person": 0}
        for det in projected_detections:
            lbl = det.get("label")
            if lbl in counts:
                counts[lbl] += 1

        latency_ms = round((time.perf_counter() - started) * 1000, 1)

        verification_metadata = {
            "method": str(head_params.get("method", "supervised_head")),
            "required": True,
            "ready": True,
            "threshold": semantic_threshold,
            "cropExpansion": float(head_params.get("crop_expansion", 0.12)),
            "encoderSha256": str(head_params.get("encoder_sha256", "")),
            "semanticGateApplied": candidate_gate_applied,
            "constructionDetectorRecoveryCount": int(construction_recovery_count),
            "baselineVerifiedHatPreservedCount": int(baseline_preserved_count),
            "rejectedRawHatCandidateSuppressedCount": int(rejected_raw_hat_suppressed_count),
            **({"sceneGate": scene_gate_evidence} if scene_gate_evidence is not None else {}),
            **({"sceneMargin": scene_gate_evidence["margin"], "sceneThreshold": scene_gate_evidence["threshold"], "sceneGateApplied": candidate_gate_applied, "sceneVetoCount": scene_gate_evidence.get("weakCandidateVetoCount", 0)} if scene_gate_evidence is not None else {}),
            **({"semanticVerifier": semantic_verifier.verification_info()} if semantic_verifier else {}),
        }

        supp_diag = raw_proposals.get("supplemental_scans") if isinstance(raw_proposals, dict) else None
        if isinstance(supp_diag, dict):
            supp_enabled = bool(supp_diag.get("enabled", True))
            supp_reason = str(supp_diag.get("reason", "unknown"))
            top_level_flag = raw_proposals.get("fullFrameOnly")
            nested_flag = supp_diag.get("fullFrameOnly")
            if isinstance(top_level_flag, bool):
                full_frame_only = top_level_flag
            elif isinstance(nested_flag, bool):
                full_frame_only = nested_flag
            else:
                full_frame_only = bool(not supp_enabled)
        else:
            supp_enabled, supp_reason = should_run_supplemental_scans(
                (picture.width, picture.height), raw_detections
            )
            if isinstance(raw_proposals, dict) and "fullFrameOnly" in raw_proposals:
                full_frame_only = bool(raw_proposals["fullFrameOnly"])
            else:
                full_frame_only = bool(raw_detections and not supp_enabled)

        robust_parameters = {
            "scanScope": "full_frame",
            "inputCoverage": "100% source image; corner tiles are supplemental",
            "contextExpansions": context_expansions,
            "requireConfirmation": True,
            "confidence": float(confidence),
            "proposalConfidence": robust_confidence,
            "internalRescueConfidence": rescue_confidence,
            "maxDet": MAX_SERVING_DETECTIONS,
            "semanticThreshold": semantic_threshold,
            "semanticThresholdFloor": semantic_floor,
            "preserveProposalSource": os.getenv('SHWD_PRESERVE_PROPOSAL_SOURCE', 'off').strip().lower() == 'on',
            "minCandidateSide": 8.0,
            "maxAdded": 64,
            "proposalImageSize": robust_imgsz,
            "tileMinDimension": 160,
            "tilePolicy": "full_frame_plus_deterministic_5_or_9_tiles; interior coverage is always enabled",
            "preferCandidateGeometry": prefer_candidate_geometry,
            "smallHeadRescue": True,
            "refinementImageSize": select_refinement_imgsz(robust_imgsz),
            "threshold": float(head_params.get("threshold", 0.5)),
            "cropExpansion": float(head_params.get("crop_expansion", 0.12)),
            "fullFrameOnly": full_frame_only,
            "postprocessFastPath": postprocess_fast_path,
            "supplementalScansEnabled": supp_enabled,
            "supplementalScansReason": supp_reason,
            "supplementalScans": {
                "enabled": supp_enabled,
                "reason": supp_reason,
                "cornersActive": supp_diag.get("cornersActive", False) if isinstance(supp_diag, dict) else False,
                "edgeRegionsActive": supp_diag.get("edgeRegionsActive", False) if isinstance(supp_diag, dict) else False,
                "fullFrameOnly": full_frame_only,
            },
            "smallFrameTTA": bool(max(picture.width, picture.height) <= 600),
            "ambiguousHatGuard": {
                "enabled": ambiguous_hat_guard_enabled,
                "downgradedCount": ambiguous_hat_guard_count,
                "rawConfidenceFloor": 0.60,
                "pHardhatFloor": 0.80,
                "verifierMarginFloor": 0.01,
            },
        }

        clean_raw_detections = [
            {"classId": d["classId"], "label": d["label"], "confidence": d["confidence"], "box": d["box"]}
            for d in raw_detections
        ]

        return {
            "width": picture.width,
            "height": picture.height,
            "latencyMs": latency_ms,
            "detections": projected_detections,
            "rawDetections": clean_raw_detections,
            "counts": counts,
            "verification": verification_metadata,
            "pipeline": "robust",
            "robustParameters": robust_parameters,
        }
    finally:
        lock.release()


@app.post("/api/predict")
async def predict(
    request: Request,
    model: str = Query(pattern="^(yolov8|yolo11)$"),
    confidence: float = Query(0.35, ge=0.05, le=0.95),
    pipeline: str = Query("baseline", pattern="^(baseline|camera_fast|robust)$"),
    tiling: bool = Query(False),
):
    # Bound the entire multipart request before the multipart parser buffers any file.
    body = bytearray()
    async for part in request.stream():
        body.extend(part)
        if len(body) > MAX_BYTES + 65536:
            raise HTTPException(413, "Maximum upload is 5 MB")
    request._body = bytes(body)
    async with request.form(max_files=1, max_fields=0) as form:
        upload = form.get("file")
        if not upload or not hasattr(upload, "read"):
            raise HTTPException(400, "Missing multipart file field")
        raw = await upload.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Maximum upload is 5 MB")
    return await run_in_threadpool(infer, raw, model, confidence, pipeline, tiling)
