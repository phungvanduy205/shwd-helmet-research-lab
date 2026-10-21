"""Local SHWD inference service. Only explicitly registered SHWD weights are served."""
import copy
import io
import json
import os
import re
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image, ImageOps, UnidentifiedImageError

_open_uploaded_image = Image.open
from starlette.concurrency import run_in_threadpool

from backend.dataset import router as dataset_router
from backend.helmet_verifier import load_verifier
from backend.training_progress import read_training_progress

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 5 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 12_000_000
app = FastAPI(title="SHWD local inference")
app.include_router(dataset_router)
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


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    return JSONResponse(status_code=422, content={"detail": "; ".join(error["msg"] for error in exc.errors())})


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


def infer(raw, key, confidence):
    if not lock.acquire(blocking=False):
        raise HTTPException(429, "Model busy; retry next frame")
    try:
        try:
            with _open_uploaded_image(io.BytesIO(raw)) as original:
                if original.format not in ("JPEG", "PNG", "WEBP"):
                    raise ValueError("Use JPEG, PNG or WebP")
                if original.width * original.height > Image.MAX_IMAGE_PIXELS:
                    raise ValueError("Image exceeds 12 megapixels")
                picture = ImageOps.exif_transpose(original).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
            raise HTTPException(400, f"Invalid image: {exc}") from exc

        started = time.perf_counter()
        try:
            device = inference_device()
            model = load_model(key)
        except Exception as exc:
            raise HTTPException(503, str(exc)) from exc

        verifier = None
        if is_verifier_enabled():
            try:
                verifier = load_verifier(ROOT)
            except Exception as exc:
                raise HTTPException(503, safe_error_message(exc)) from exc

        result = model.predict(picture, conf=confidence, imgsz=640, rect=False, iou=0.7, max_det=300, device=device, verbose=False)[0]
        raw_detections = []
        for box, cls, score in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist()):
            class_id = int(cls)
            if class_id not in (0, 1):
                raise HTTPException(503, "Model output does not match SHWD classes")
            label = ("hat", "person")[class_id]
            raw_detections.append({"classId": class_id, "label": label, "confidence": score, "box": box})

        if verifier is not None:
            try:
                detections = verifier.verify(picture, raw_detections)
            except Exception as exc:
                raise HTTPException(503, safe_error_message(exc)) from exc
            verification_metadata = {
                **verifier.verification_info(),
                "required": True,
            }
        else:
            detections = copy.deepcopy(raw_detections)
            verification_metadata = {
                "method": "none",
                "required": False,
                "ready": False,
            }

        counts = {"hat": 0, "person": 0, "uncertain": 0}
        for det in detections:
            lbl = det.get("label")
            if lbl in counts:
                counts[lbl] += 1

        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        return {
            "width": picture.width,
            "height": picture.height,
            "latencyMs": latency_ms,
            "detections": detections,
            "rawDetections": copy.deepcopy(raw_detections),
            "counts": counts,
            "verification": verification_metadata,
        }
    finally:
        lock.release()


@app.post("/api/predict")
async def predict(request: Request, model: str = Query(pattern="^(yolov8|yolo11)$"), confidence: float = Query(0.35, ge=0.05, le=0.95)):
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
    return await run_in_threadpool(infer, raw, model, confidence)
