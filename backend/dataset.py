"""SHWD dataset service providing paginated samples and allowlisted image assets."""
import csv
import hashlib
import io
import json
import math
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Union

from fastapi import APIRouter, HTTPException, Query, Response
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

from backend.reviewed_dataset import validate_reviewed_catalog

DATASET_ROOT = Path(__file__).resolve().parents[1] / "datasets" / "shwd_yolo_v1"
DEFAULT_DATASET_ROOT = DATASET_ROOT
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

_index_lock = threading.Lock()
_v6_cache_lock = threading.Lock()
_v6_validation_cache: dict[tuple, bool] = {}


@lru_cache(maxsize=8)
def _reviewed_catalog_cached(root: str, signature: tuple) -> bool:
    return validate_reviewed_catalog(Path(root))


def _reviewed_catalog_ready(root: Path) -> bool:
    # Cache against all catalog files so browsing does not reparse 9,000+ rows per image.
    names = ("manifest.json", "summary.json", "audit.json", "metadata.json",
             "reports/split_manifest.csv", "reports/image_inventory.csv")
    try:
        signature = tuple((p.stat().st_mtime_ns, p.stat().st_size) for p in (root / n for n in names))
    except OSError:
        return False
    return _reviewed_catalog_cached(str(root.resolve()), signature)


def _compute_file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def _validate_v6_catalog_uncached(manifest_path: Path, summary_path: Path, audit_path: Path) -> bool:
    try:
        # 1. Audit check
        audit_raw = audit_path.read_text(encoding="utf-8")
        audit = json.loads(audit_raw)
        if not isinstance(audit, dict):
            return False
        if audit.get("state") != "passed":
            return False
        audit_manifest_sha = audit.get("manifestSha")
        if not isinstance(audit_manifest_sha, str) or not audit_manifest_sha.strip():
            return False
        audit_manifest_sha = audit_manifest_sha.strip().lower()

        # 2. Summary check
        summary_raw = summary_path.read_text(encoding="utf-8")
        summary = json.loads(summary_raw)
        if not isinstance(summary, dict):
            return False
        if summary.get("complete") is not True:
            return False
        if summary.get("totalImages") != 9000:
            return False
        if summary.get("counts") != {"train": 6300, "val": 1350, "test": 1350}:
            return False
        summary_manifest_sha = summary.get("manifestSha")
        if not isinstance(summary_manifest_sha, str) or not summary_manifest_sha.strip():
            return False
        summary_manifest_sha = summary_manifest_sha.strip().lower()

        if audit_manifest_sha != summary_manifest_sha:
            return False

        # 3. Manifest sha256 check
        actual_manifest_sha = _compute_file_sha256(manifest_path)
        if actual_manifest_sha != summary_manifest_sha:
            return False

        # 4. Manifest list content check
        manifest_raw = manifest_path.read_text(encoding="utf-8")
        manifest = json.loads(manifest_raw)
        if not isinstance(manifest, list) or len(manifest) != 9000:
            return False

        seen_ids: set[str] = set()
        counts = {"train": 0, "val": 0, "test": 0}
        for item in manifest:
            if not isinstance(item, dict):
                return False
            item_id = item.get("id")
            if item_id is None:
                return False
            str_id = str(item_id).strip()
            if not str_id or str_id in seen_ids:
                return False
            seen_ids.add(str_id)

            split = item.get("split")
            if not isinstance(split, str):
                return False
            split = split.strip().lower()
            if split not in counts:
                return False
            counts[split] += 1

        if counts != {"train": 6300, "val": 1350, "test": 1350}:
            return False

        return True
    except Exception:
        # Avoid exception leakage for invalid catalog
        return False


def validate_v6_catalog(v6_root: Path) -> bool:
    """Validate v6 catalog integrity with stat-based caching."""
    manifest_path = v6_root / "manifest.json"
    summary_path = v6_root / "summary.json"
    audit_path = v6_root / "audit.json"

    try:
        if not (manifest_path.is_file() and summary_path.is_file() and audit_path.is_file()):
            return False

        m_stat = manifest_path.stat()
        s_stat = summary_path.stat()
        a_stat = audit_path.stat()
        cache_key = (
            str(v6_root.resolve()),
            (m_stat.st_mtime_ns, m_stat.st_size),
            (s_stat.st_mtime_ns, s_stat.st_size),
            (a_stat.st_mtime_ns, a_stat.st_size),
        )
    except OSError:
        return False

    with _v6_cache_lock:
        if cache_key in _v6_validation_cache:
            return _v6_validation_cache[cache_key]

    is_valid = _validate_v6_catalog_uncached(manifest_path, summary_path, audit_path)

    with _v6_cache_lock:
        _v6_validation_cache[cache_key] = is_valid

    return is_valid


def get_dataset_root() -> Path:
    """Return configured dataset root path."""
    current_root = Path(DATASET_ROOT)
    default_root = Path(DEFAULT_DATASET_ROOT)

    # Explicit DATASET_ROOT overrides preserved without checking automatic v6
    if current_root != default_root:
        return current_root

    # Prefer the newest independently audited append-only catalog. Older
    # reviewed catalogs remain available as immutable fallbacks.
    reviewed_v11_candidate = default_root.parent / "shwd_reviewed_v11"
    if _reviewed_catalog_ready(reviewed_v11_candidate):
        return reviewed_v11_candidate

    reviewed_v10_candidate = default_root.parent / "shwd_reviewed_v10"
    if _reviewed_catalog_ready(reviewed_v10_candidate):
        return reviewed_v10_candidate

    reviewed_v9_candidate = default_root.parent / "shwd_reviewed_v9"
    if _reviewed_catalog_ready(reviewed_v9_candidate):
        return reviewed_v9_candidate

    reviewed_v8_candidate = default_root.parent / "shwd_reviewed_v8"
    if _reviewed_catalog_ready(reviewed_v8_candidate):
        return reviewed_v8_candidate

    reviewed_candidate = default_root.parent / "shwd_reviewed_v7"
    if _reviewed_catalog_ready(reviewed_candidate):
        return reviewed_candidate

    v6_candidate = default_root.parent / "shwd_9000_v6"
    if validate_v6_catalog(v6_candidate):
        return v6_candidate

    expanded = default_root.parent / "shwd_construction_v4"
    if (expanded / "audit.json").is_file():
        try:
            audit = json.loads((expanded / "audit.json").read_text(encoding="utf-8"))
            if audit.get("state") == "passed":
                return expanded
        except (OSError, ValueError):
            pass

    return current_root


@dataclass(frozen=True)
class DatasetItem:
    id: str
    split: str
    output_image: str
    output_label: str
    filename: str
    width: int
    height: int
    hat_objects: int
    person_objects: int


@dataclass(frozen=True)
class DatasetIndex:
    items: tuple[DatasetItem, ...]
    by_split_filename: dict[tuple[str, str], DatasetItem]
    root: Path

    def __len__(self) -> int:
        return len(self.items)


@lru_cache(maxsize=1)
def get_dataset_index(root_override: Optional[str] = None) -> DatasetIndex:
    """Thread-safe lazy builder for cached immutable dataset index."""
    with _index_lock:
        root = Path(root_override).resolve() if root_override else get_dataset_root().resolve()
        manifest_path = root / "reports" / "split_manifest.csv"
        inventory_path = root / "reports" / "image_inventory.csv"

        if not root.is_dir() or not manifest_path.is_file() or not inventory_path.is_file():
            raise HTTPException(
                status_code=503,
                detail=(
                    f"SHWD dataset not found at '{root}'. "
                    "Ensure reports/split_manifest.csv and reports/image_inventory.csv exist."
                ),
            )

        inventory_by_id: dict[str, dict[str, int]] = {}
        try:
            with open(inventory_path, mode="r", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    img_id = row.get("id", "").strip()
                    if not img_id:
                        continue
                    try:
                        width = int(row.get("width", 0))
                        height = int(row.get("height", 0))
                        hat_objects = int(row.get("hat_objects", 0))
                        person_objects = int(row.get("person_objects", 0))
                    except (ValueError, TypeError):
                        width, height, hat_objects, person_objects = 0, 0, 0, 0

                    inventory_by_id[img_id] = {
                        "width": width,
                        "height": height,
                        "hat_objects": hat_objects,
                        "person_objects": person_objects,
                    }
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Failed to read dataset inventory at '{inventory_path}': {exc}",
            ) from exc

        items: list[DatasetItem] = []
        by_split_filename: dict[tuple[str, str], DatasetItem] = {}

        try:
            with open(manifest_path, mode="r", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    img_id = row.get("id", "").strip()
                    if not img_id:
                        continue
                    split = row.get("split", "").strip().lower()
                    output_image = row.get("output_image", "").strip().replace("\\", "/")
                    output_label = row.get("output_label", "").strip().replace("\\", "/")
                    filename = Path(output_image).name

                    inv = inventory_by_id.get(img_id, {})
                    item = DatasetItem(
                        id=img_id,
                        split=split,
                        output_image=output_image,
                        output_label=output_label,
                        filename=filename,
                        width=inv.get("width", 0),
                        height=inv.get("height", 0),
                        hat_objects=inv.get("hat_objects", 0),
                        person_objects=inv.get("person_objects", 0),
                    )
                    items.append(item)
                    by_split_filename[(split, filename)] = item
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Failed to read dataset manifest at '{manifest_path}': {exc}",
            ) from exc

        items.sort(key=lambda x: x.id)
        return DatasetIndex(items=tuple(items), by_split_filename=by_split_filename, root=root)


load_dataset_index = get_dataset_index


@lru_cache(maxsize=128)
def get_thumbnail_bytes(image_path_str: str, mtime_ns: int) -> bytes:
    """Generate and cache thumbnail bytes (<= 480x320, aspect ratio preserved)."""
    with Image.open(image_path_str) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((480, 320), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()


def clear_caches() -> None:
    """Clear index, thumbnail, and catalog validation caches."""
    get_dataset_index.cache_clear()
    get_thumbnail_bytes.cache_clear()
    _reviewed_catalog_cached.cache_clear()
    with _v6_cache_lock:
        _v6_validation_cache.clear()


router = APIRouter()


@router.get("/api/dataset")
def get_dataset(
    page: int = Query(1, ge=1, description="Page number, 1-indexed"),
    pageSize: int = Query(24, ge=1, le=60, description="Items per page"),
    split: str = Query("all", pattern="^(all|train|val|test)$", description="Split filter"),
    classFilter: str = Query("all", pattern="^(all|hat|person|both)$", description="Class filter"),
    search: str = Query("", max_length=80, description="Search term for ID or split"),
) -> dict[str, Any]:
    index = get_dataset_index()
    q = search.strip().lower()

    filtered: list[DatasetItem] = []
    for item in index.items:
        # Split filter
        if split != "all" and item.split != split:
            continue

        # Class filter
        has_hat = item.hat_objects > 0
        has_person = item.person_objects > 0
        if classFilter == "hat" and not has_hat:
            continue
        if classFilter == "person" and not has_person:
            continue
        if classFilter == "both" and (not has_hat or not has_person):
            continue

        # Search filter: case-insensitive trimmed substring across id and split
        if q and q not in item.id.lower() and q not in item.split.lower():
            continue

        filtered.append(item)

    total = len(filtered)
    totalDataset = len(index)

    # Clamp excessive page to last (empty total => page 1, totalPages 0)
    if total == 0:
        totalPages = 0
        page = 1
        page_items: list[DatasetItem] = []
    else:
        totalPages = math.ceil(total / pageSize)
        if page > totalPages:
            page = totalPages
        start = (page - 1) * pageSize
        end = start + pageSize
        page_items = filtered[start:end]

    # Load labels only for requested page
    sample_images: list[dict[str, Any]] = []
    for item in page_items:
        boxes: list[list[Union[int, float]]] = []
        if not item.output_label:
            raise HTTPException(status_code=503, detail=f"Missing dataset annotation: {item.id}")

        expected_split_dir = (index.root / "labels" / item.split).resolve()
        label_path = (index.root / item.output_label).resolve()
        try:
            label_path.relative_to(expected_split_dir)
        except ValueError:
            raise HTTPException(status_code=404, detail="Symlink or traversal escape rejected")

        if not label_path.is_file():
            raise HTTPException(status_code=503, detail=f"Missing dataset annotation: {item.id}")

        try:
            content = label_path.read_text(encoding="utf-8")
            for line in content.splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 5:
                    raise ValueError(f"Expected 5 fields, got {len(parts)}")
                cls_id = int(parts[0])
                if cls_id not in (0, 1):
                    raise ValueError(f"Invalid class ID: {cls_id}")
                xc = float(parts[1])
                yc = float(parts[2])
                w = float(parts[3])
                h = float(parts[4])
                if not (math.isfinite(xc) and math.isfinite(yc) and math.isfinite(w) and math.isfinite(h)):
                    raise ValueError("Coordinates must be finite")
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0):
                    raise ValueError(f"Center out of bounds: ({xc}, {yc})")
                if not (0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                    raise ValueError(f"Dimensions out of bounds: ({w}, {h})")
                boxes.append([cls_id, xc, yc, w, h])
        except (OSError, ValueError):
            raise HTTPException(
                status_code=503,
                detail=f"Invalid dataset annotation: {item.id}",
            )

        sample_images.append({
            "id": item.id,
            "split": item.split,
            "width": item.width,
            "height": item.height,
            "src": f"/api/dataset/images/{item.split}/{item.filename}",
            "boxes": boxes,
        })

    return {
        "items": sample_images,
        "total": total,
        "totalDataset": totalDataset,
        "page": page,
        "pageSize": pageSize,
        "totalPages": totalPages,
    }


@router.get("/api/dataset/images/{split}/{filename}")
def get_dataset_image(
    split: str,
    filename: str,
    thumbnail: bool = Query(False, description="Whether to serve a <=480x320 thumbnail"),
):
    # Reject directory traversal early
    if ".." in split or ".." in filename or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=404, detail="Invalid traversal")

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=404, detail="Invalid image extension")

    index = get_dataset_index()
    key = (split.lower(), filename)
    if key not in index.by_split_filename:
        key = (split, filename)
        if key not in index.by_split_filename:
            raise HTTPException(status_code=404, detail="Image not found in dataset index")

    item = index.by_split_filename[key]
    image_path = (index.root / item.output_image).resolve()
    root_resolved = index.root.resolve()

    # Containment resolve check rejects symlink escape
    try:
        image_path.relative_to(root_resolved)
    except ValueError:
        raise HTTPException(status_code=404, detail="Symlink or traversal escape rejected")

    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="Image file not found on disk")

    if not thumbnail:
        media_type = "image/png" if ext == ".png" else "image/jpeg"
        return FileResponse(image_path, media_type=media_type)

    try:
        mtime = image_path.stat().st_mtime_ns
        payload = get_thumbnail_bytes(str(image_path), mtime)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=f"Failed to load image thumbnail: {exc}")

    return Response(
        content=payload,
        media_type="image/jpeg",
        headers={"Cache-Control": "public,max-age=3600"},
    )
