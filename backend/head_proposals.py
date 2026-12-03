"""Reusable explicit opt-in multi-head candidate inference for research / still images.

Identical inference path for YOLOv8 and YOLO11 while preserving the raw single-pass
production path in app.py. Does not resolve class semantics (e.g. helmet verification);
preserves raw YOLO confidences and classes with origin provenance.

No claim is made that detections represent unique individuals or guarantee complete recall.
"""

from __future__ import annotations

import copy
import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from PIL import Image

DEFAULT_IMGSZ: int = 960
DEFAULT_MIN_SCORE: float = 0.05
DEFAULT_PREDICT_CONF: float = 0.05
DEFAULT_IOU_THRESHOLD: float = 0.5
DEFAULT_IOS_THRESHOLD: float = 0.85
DEFAULT_IOS_CENTER_RATIO: float = 0.60
DEFAULT_MAX_DET: int = 300
DEFAULT_MIN_DIMENSION: int = 320
DEFAULT_OVERLAP: float = 0.20

RegionBox = Tuple[int, int, int, int]


def plan_regions(
    image_or_size: Union[Image.Image, Tuple[int, int], Sequence[int]],
    min_dimension: int = DEFAULT_MIN_DIMENSION,
    overlap: float = DEFAULT_OVERLAP,
    highres_corners: bool = False,
    include_edge_regions: bool = False,
    full_frame_only: bool = False,
) -> List[RegionBox]:
    """Plan regions for multi-head candidate inference.

    If full_frame_only is True:
      returns [full_image] (exactly one full-frame region).
    Otherwise, if width >= min_dimension and height >= min_dimension:
      returns 5 regions: [full_image, top_left, top_right, bottom_left, bottom_right]
      using a generic 2x2 grid with symmetrical overlap ratio.
      If include_edge_regions is True, additionally appends 4 edge-centered tiles:
      [edge_left, edge_right, edge_top, edge_bottom] for recovering distant peripheral heads.
    Otherwise:
      returns [full_image] (single region for small images).

    All coordinates are integer pixel bounds: (x1, y1, x2, y2).
    """
    if hasattr(image_or_size, "size"):
        width, height = int(image_or_size.size[0]), int(image_or_size.size[1])
    elif hasattr(image_or_size, "width") and hasattr(image_or_size, "height"):
        width, height = int(image_or_size.width), int(image_or_size.height)
    elif isinstance(image_or_size, (list, tuple)) and len(image_or_size) == 2:
        width, height = int(image_or_size[0]), int(image_or_size[1])
    else:
        raise TypeError(f"Expected PIL Image or (width, height) pair, got {type(image_or_size)!r}")

    if width <= 0 or height <= 0:
        return []

    full_region: RegionBox = (0, 0, width, height)
    if full_frame_only:
        return [full_region]
    if width < min_dimension or height < min_dimension:
        if not highres_corners:
            return [full_region]
        c_w = max(1, min(width, max(48, width // 2)))
        c_h = max(1, min(height, max(48, height // 2)))
        return [
            full_region,
            (0, 0, c_w, c_h),
            (width - c_w, 0, width, c_h),
            (0, height - c_h, c_w, height),
            (width - c_w, height - c_h, width, height),
        ]

    safe_overlap = max(0.0, min(0.8, float(overlap)))

    x_split_1 = int(round(width * (1.0 - safe_overlap) / 2.0))
    x_split_2 = int(round(width * (1.0 + safe_overlap) / 2.0))
    y_split_1 = int(round(height * (1.0 - safe_overlap) / 2.0))
    y_split_2 = int(round(height * (1.0 + safe_overlap) / 2.0))

    # Boundary safety clamps
    x_split_1 = max(0, min(x_split_1, width - 1))
    x_split_2 = max(x_split_1 + 1, min(x_split_2, width))
    y_split_1 = max(0, min(y_split_1, height - 1))
    y_split_2 = max(y_split_1 + 1, min(y_split_2, height))

    top_left: RegionBox = (0, 0, x_split_2, y_split_2)
    top_right: RegionBox = (x_split_1, 0, width, y_split_2)
    bottom_left: RegionBox = (0, y_split_1, x_split_2, height)
    bottom_right: RegionBox = (x_split_1, y_split_1, width, height)

    regions: List[RegionBox] = [full_region, top_left, top_right, bottom_left, bottom_right]

    if highres_corners:
        c_w = int(round(width * 0.40))
        c_h = int(round(height * 0.40))
        c_w = max(min_dimension // 2, min(c_w, width))
        c_h = max(min_dimension // 2, min(c_h, height))
        c_tl: RegionBox = (0, 0, c_w, c_h)
        c_tr: RegionBox = (width - c_w, 0, width, c_h)
        c_bl: RegionBox = (0, height - c_h, c_w, height)
        c_br: RegionBox = (width - c_w, height - c_h, width, height)
        regions.extend([c_tl, c_tr, c_bl, c_br])

    if include_edge_regions:
        x_q1 = int(round(width * 0.25))
        x_q2 = int(round(width * 0.75))
        y_q1 = int(round(height * 0.25))
        y_q2 = int(round(height * 0.75))

        # Clamp boundary coordinates
        x_q1 = max(0, min(x_q1, width - 1))
        x_q2 = max(x_q1 + 1, min(x_q2, width))
        y_q1 = max(0, min(y_q1, height - 1))
        y_q2 = max(y_q1 + 1, min(y_q2, height))

        edge_left: RegionBox = (0, y_q1, x_split_2, y_q2)
        edge_right: RegionBox = (x_split_1, y_q1, width, y_q2)
        edge_top: RegionBox = (x_q1, 0, x_q2, y_split_2)
        edge_bottom: RegionBox = (x_q1, y_split_1, x_q2, height)
        regions.extend([edge_left, edge_right, edge_top, edge_bottom])

    return regions


def map_box_to_original(
    box: Sequence[float],
    region: RegionBox,
    image_width: int,
    image_height: int,
) -> Optional[List[float]]:
    """Map a bounding box from tile-local coordinates back to full image coordinates

    and clip strictly to full image boundaries.
    Returns None if the coordinates are non-finite or degenerate.
    """
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None

    try:
        bx1, by1, bx2, by2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    except (TypeError, ValueError):
        return None

    if not (math.isfinite(bx1) and math.isfinite(by1) and math.isfinite(bx2) and math.isfinite(by2)):
        return None

    rx1, ry1, _, _ = region
    gx1 = bx1 + rx1
    gy1 = by1 + ry1
    gx2 = bx2 + rx1
    gy2 = by2 + ry1

    # Clip strictly to image pixel bounds
    cx1 = max(0.0, min(float(image_width), gx1))
    cy1 = max(0.0, min(float(image_height), gy1))
    cx2 = max(0.0, min(float(image_width), gx2))
    cy2 = max(0.0, min(float(image_height), gy2))

    if cx2 <= cx1 or cy2 <= cy1:
        return None

    return [cx1, cy1, cx2, cy2]


def normalize_head_box(
    box: Sequence[float],
    image_width: Optional[float] = None,
    image_height: Optional[float] = None,
    preserve_image_edge_heads: bool = False,
) -> Optional[List[float]]:
    """Validate candidate box geometry against plausible human head bounds.

    Conservative finite geometry helper:
    - Validates finite numerical coordinates and strictly positive area.
    - If image dimensions are provided, clips bounds strictly to [0, width] x [0, height].
    - Rejects clearly broad boxes (aspect ratio > 1.55, e.g. clothing, torso vests, banners).
    - Rejects overly tall/elongated full-body or torso-only boxes (aspect ratio < 0.45).
    - Rejects boxes spanning >85% of both dimensions or >50% of total image area.
    - Does NOT invent or shrink a torso-only box into a head just because it is tall.
    - Preserves genuine head/face rectangles and tiny heads.
    - When preserve_image_edge_heads=True (explicit opt-in) with valid dimensions,
      relaxes aspect bounds for original-frame border truncation:
      * touching left/right edge within 1px permits narrow aspect down to half normal lower bound;
      * touching top/bottom edge within 1px permits broad aspect up to twice normal upper bound;
      * opposite-axis touches never grant the exception.
    - Returns [x1, y1, x2, y2] as floats, or None if rejected.
    """
    if type(preserve_image_edge_heads) is not bool:
        raise ValueError(
            f"preserve_image_edge_heads must be bool, got {type(preserve_image_edge_heads)!r}"
        )
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    except (TypeError, ValueError, OverflowError):
        return None

    if not (math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)):
        return None

    if x2 <= x1 or y2 <= y1:
        return None

    orig_x1, orig_y1, orig_x2, orig_y2 = x1, y1, x2, y2
    orig_w = x2 - x1
    orig_h = y2 - y1
    if orig_w <= 0.0 or orig_h <= 0.0:
        return None
    orig_aspect = orig_w / orig_h

    # Boundary clipping if image dimensions are provided
    img_w: Optional[float] = None
    img_h: Optional[float] = None
    was_clipped = False
    if image_width is not None and image_height is not None:
        try:
            iw, ih = float(image_width), float(image_height)
            if math.isfinite(iw) and math.isfinite(ih) and iw > 0.0 and ih > 0.0:
                img_w, img_h = iw, ih
                cx1 = max(0.0, min(img_w, x1))
                cy1 = max(0.0, min(img_h, y1))
                cx2 = max(0.0, min(img_w, x2))
                cy2 = max(0.0, min(img_h, y2))
                if cx1 != x1 or cy1 != y1 or cx2 != x2 or cy2 != y2:
                    was_clipped = True
                x1, y1, x2, y2 = cx1, cy1, cx2, cy2
                if x2 <= x1 or y2 <= y1:
                    return None
        except (TypeError, ValueError, OverflowError):
            pass

    w = x2 - x1
    h = y2 - y1
    if w <= 0.0 or h <= 0.0:
        return None

    aspect = w / h
    # A human head (with or without hardhat) has aspect ratio in [0.45, 1.55].
    # Broad boxes (aspect > 1.55) represent shoulders, chest, or vests.
    # Overly tall boxes (aspect < 0.45) represent full torso or full body.
    # For small/distant heads (short side <= 40px) or heads partially clipped by
    # the image boundary, allow aspect ratio down to 0.40 (or unclipped aspect in [0.40, 1.60])
    # so pixel discretization or frame-edge truncation does not discard tiny distant heads.
    short_side = min(w, h)
    normal_min = 0.40 if short_side <= 40.0 else 0.45
    normal_max = 1.60 if short_side <= 40.0 else 1.55

    if was_clipped and (0.40 <= orig_aspect <= 1.60):
        pass
    elif normal_min <= aspect <= normal_max:
        pass
    elif preserve_image_edge_heads and img_w is not None and img_h is not None:
        tol = 1.0
        touches_left = (orig_x1 <= tol or x1 <= tol)
        touches_right = (orig_x2 >= img_w - tol or x2 >= img_w - tol)
        touches_top = (orig_y1 <= tol or y1 <= tol)
        touches_bottom = (orig_y2 >= img_h - tol or y2 >= img_h - tol)
        touches_h = (touches_left or touches_right)
        touches_v = (touches_top or touches_bottom)

        if aspect < normal_min:
            # Overly narrow aspect: relaxed ONLY by left/right boundary truncation.
            # Opposite-axis (top/bottom) touch must not grant the exception.
            # Defensible lower bound: at least half normal lower bound.
            if touches_h and not touches_v and aspect >= (0.5 * normal_min):
                pass
            else:
                return None
        elif aspect > normal_max:
            # Overly broad aspect: relaxed ONLY by top/bottom boundary truncation.
            # Opposite-axis (left/right) touch must not grant the exception.
            # Defensible upper bound: at most twice normal upper bound.
            if touches_v and not touches_h and aspect <= (2.0 * normal_max):
                pass
            else:
                return None
        else:
            return None
    else:
        return None

    # Image fraction constraints
    if img_w is not None and img_h is not None:
        if w > 0.85 * img_w and h > 0.85 * img_h:
            return None
        if (w * h) > 0.50 * (img_w * img_h):
            return None

    return [x1, y1, x2, y2]


def is_plausible_head_box(
    box: Sequence[float],
    image_width: Optional[float] = None,
    image_height: Optional[float] = None,
    preserve_image_edge_heads: bool = False,
) -> bool:
    """Validate candidate box geometry against plausible human head proportions.

    Rejects broad torso/vest boxes, tall body boxes, degenerate dimensions,
    and boxes whose area/context indicates clothing or background.
    Does not use color-only rules.
    """
    return normalize_head_box(
        box,
        image_width=image_width,
        image_height=image_height,
        preserve_image_edge_heads=preserve_image_edge_heads,
    ) is not None


def extract_head_box(box: Sequence[float]) -> List[float]:
    """Extract a head-centered bounding box from a candidate box.

    If a candidate box extends downward into the neck or upper torso/vest (h > 1.15 * w),
    bounds the bottom coordinates to center on the plausible head region so that
    torso/vest clothing does not dominate subsequent crop extraction.
    """
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    if w > 0.0 and h > 1.15 * w:
        head_h = min(h, w * 1.15)
        return [x1, y1, x2, y1 + head_h]
    return [x1, y1, x2, y2]


def compute_box_area(box: Sequence[float]) -> float:
    w = max(0.0, float(box[2]) - float(box[0]))
    h = max(0.0, float(box[3]) - float(box[1]))
    return w * h


def compute_iou(box1: Sequence[float], box2: Sequence[float]) -> float:
    ix1 = max(float(box1[0]), float(box2[0]))
    iy1 = max(float(box1[1]), float(box2[1]))
    ix2 = min(float(box1[2]), float(box2[2]))
    iy2 = min(float(box1[3]), float(box2[3]))

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0

    a1 = compute_box_area(box1)
    a2 = compute_box_area(box2)
    union = a1 + a2 - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def compute_ios(box1: Sequence[float], box2: Sequence[float]) -> float:
    """Intersection over smaller box area (IoS)."""
    ix1 = max(float(box1[0]), float(box2[0]))
    iy1 = max(float(box1[1]), float(box2[1]))
    ix2 = min(float(box1[2]), float(box2[2]))
    iy2 = min(float(box1[3]), float(box2[3]))

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0

    a1 = compute_box_area(box1)
    a2 = compute_box_area(box2)
    smaller = min(a1, a2)
    if smaller <= 0.0:
        return 0.0
    return inter / smaller


def centers_sufficiently_close(
    box1: Sequence[float],
    box2: Sequence[float],
    ratio: float = DEFAULT_IOS_CENTER_RATIO,
) -> bool:
    """Check if Euclidean distance between box centers is within ratio * diagonal

    of the smaller bounding box, preventing accidental suppression of neighboring heads.
    """
    cx1 = (float(box1[0]) + float(box1[2])) / 2.0
    cy1 = (float(box1[1]) + float(box1[3])) / 2.0
    cx2 = (float(box2[0]) + float(box2[2])) / 2.0
    cy2 = (float(box2[1]) + float(box2[3])) / 2.0

    dist = math.hypot(cx1 - cx2, cy1 - cy2)

    w1 = max(0.0, float(box1[2]) - float(box1[0]))
    h1 = max(0.0, float(box1[3]) - float(box1[1]))
    w2 = max(0.0, float(box2[2]) - float(box2[0]))
    h2 = max(0.0, float(box2[3]) - float(box2[1]))

    a1 = w1 * h1
    a2 = w2 * h2
    if a1 <= a2:
        ws, hs = w1, h1
    else:
        ws, hs = w2, h2

    smaller_diag = math.hypot(ws, hs)
    if smaller_diag <= 0.0:
        return False
    return dist <= float(ratio) * smaller_diag


def _is_full_frame_origin(
    cand: Dict[str, Any],
    image_width: Optional[float],
    image_height: Optional[float],
) -> bool:
    """Grant the geometry exception only to explicit, untransformed frame sources."""
    if cand.get("refinement") is not None:
        return False
    assoc = cand.get("association")
    if isinstance(assoc, dict) and assoc.get("source") in ("small_head_rescue", "new_supported_candidate"):
        return False
    origin = cand.get("origin")
    # The app's direct detector dictionaries have no origin or crop metadata.
    if origin is None:
        return not any(cand.get(key) is not None for key in
                       ("region_box", "origin_region", "provenance", "rescue"))
    if not isinstance(origin, dict) or origin.get("region_tag") != "full":
        return False
    if origin.get("method") not in (None, "", "full_frame"):
        return False
    for idx in (origin.get("region_index"), cand.get("origin_region")):
        if idx is None:
            continue
        if isinstance(idx, bool) or not isinstance(idx, int) or idx != 0:
            return False
    for bounds in (origin.get("region_box"), cand.get("region_box")):
        if bounds is None:
            continue
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 4:
            return False
        if any(isinstance(v, bool) or not isinstance(v, (int, float))
               or not math.isfinite(v) for v in bounds):
            return False
        if list(bounds) != [0, 0, image_width, image_height]:
            return False
    return True


def merge_head_proposals(
    candidates: Sequence[Dict[str, Any]],
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    ios_threshold: Optional[float] = DEFAULT_IOS_THRESHOLD,
    ios_center_ratio: float = DEFAULT_IOS_CENTER_RATIO,
    min_score: float = DEFAULT_MIN_SCORE,
    max_det: int = DEFAULT_MAX_DET,
    image_width: Optional[float] = None,
    image_height: Optional[float] = None,
    preserve_image_edge_heads: bool = False,
) -> List[Dict[str, Any]]:
    """Merge cross-tile duplicate head boxes CLASS AGNOSTIC.

    - Rejects invalid, non-finite, out-of-class (not 0 or 1), or score < min_score boxes.
    - Deterministic highest-score greedy selection.
    - Suppresses candidates with IoU >= iou_threshold regardless of class.
    - If ios_threshold is provided, also suppresses candidates with IoS >= ios_threshold
      only if centers are sufficiently close (nested partial box deduplication).
    - Caps merged output at max_det (default 300).
    - Preserves YOLO confidence and raw class/origin provenance.
    - When preserve_image_edge_heads=True, passes image dimensions to normalize_head_box
      to preserve original-frame border-clipped heads (restricted to full-frame origins).
    """
    if type(preserve_image_edge_heads) is not bool:
        raise ValueError(
            f"preserve_image_edge_heads must be bool, got {type(preserve_image_edge_heads)!r}"
        )
    valid: List[Dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        if not isinstance(cand, dict):
            continue

        class_id = cand.get("classId")
        if class_id is None:
            class_id = cand.get("rawClassId")
        try:
            cid = int(class_id)
        except (TypeError, ValueError):
            continue
        if cid not in (0, 1):
            continue

        conf = cand.get("confidence")
        try:
            score = float(conf)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(score) or score < float(min_score):
            continue

        box = cand.get("box")
        if preserve_image_edge_heads and image_width is not None and image_height is not None:
            allow_edge = _is_full_frame_origin(cand, image_width, image_height)
            norm_box = normalize_head_box(
                box,
                image_width=image_width,
                image_height=image_height,
                preserve_image_edge_heads=allow_edge,
            )
        else:
            norm_box = normalize_head_box(box)
        if norm_box is None:
            continue

        item = copy.deepcopy(cand)
        item["classId"] = cid
        item["rawClassId"] = cand.get("rawClassId", cid)
        item["label"] = "hat" if cid == 0 else "person"
        item["confidence"] = score
        raw_conf = cand.get("rawConfidence")
        if raw_conf is not None:
            try:
                rc = float(raw_conf)
                item["rawConfidence"] = rc if math.isfinite(rc) else score
            except (TypeError, ValueError):
                item["rawConfidence"] = score
        else:
            item["rawConfidence"] = score
        item["box"] = norm_box
        item["_orig_idx"] = idx
        valid.append(item)

    if not valid:
        return []

    # Full-frame proposals are authoritative for an overlapping duplicate.
    # Tile crops can score higher after difficult context is removed; allowing
    # them to win can erase a complete head before edge refinement confirms it.
    def _source_rank(item: Dict[str, Any]) -> int:
        origin = item.get("origin")
        if not isinstance(origin, dict):
            return 0
        tag = str(origin.get("region_tag", ""))
        method = str(origin.get("method", ""))
        if tag == "full":
            return 0
        if tag.startswith("corner_") or tag.startswith("edge_") or method in ("highres_corner", "small_head_rescue"):
            return 2
        if "region_box" in origin or "region_index" in origin:
            return 1
        return 0

    # Deterministic sort: authoritative source first, then score and geometry.
    def _sort_key(item: Dict[str, Any]):
        bx = item["box"]
        return (_source_rank(item), -item["confidence"], bx[0], bx[1], bx[2], bx[3], item["classId"], item["_orig_idx"])

    sorted_candidates = sorted(valid, key=_sort_key)

    preserve_source = os.getenv('SHWD_PRESERVE_PROPOSAL_SOURCE', 'off').strip().lower() == 'on'

    def _record_confirmation(keep, other):
        origin = other.get('origin')
        method = origin.get('method') if isinstance(origin, dict) else None
        if method not in ('highres_corner', 'small_head_rescue'):
            return
        box = keep['box']
        native_small_head = min(box[2] - box[0], box[3] - box[1]) <= 72.0
        if preserve_source and not native_small_head:
            # A duplicate confirms a detection; it does not become its source.
            # Leave the separately calibrated <=72px rescue pipeline unchanged.
            methods = set(keep.get('duplicateConfirmationMethods', []))
            methods.add(method)
            keep['duplicateConfirmationMethods'] = sorted(methods)
        else:
            keep.setdefault('origin', {})['method'] = method

    merged: List[Dict[str, Any]] = []
    suppressed = [False] * len(sorted_candidates)

    for i in range(len(sorted_candidates)):
        if suppressed[i]:
            continue

        keep = sorted_candidates[i]
        merged.append(keep)
        if len(merged) >= max_det:
            break

        keep_box = keep["box"]
        for j in range(i + 1, len(sorted_candidates)):
            if suppressed[j]:
                continue

            other = sorted_candidates[j]
            other_box = other["box"]

            # Class-agnostic IoU check
            iou = compute_iou(keep_box, other_box)
            if iou >= iou_threshold:
                _record_confirmation(keep, other)
                suppressed[j] = True
                continue

            # Optional IoS nested partial check with center proximity
            if ios_threshold is not None and ios_threshold > 0:
                ios = compute_ios(keep_box, other_box)
                if ios >= ios_threshold:
                    if centers_sufficiently_close(keep_box, other_box, ratio=ios_center_ratio):
                        _record_confirmation(keep, other)
                        suppressed[j] = True
                        continue

    for m in merged:
        m.pop("_orig_idx", None)

    return merged


def _extract_predictions(result: Any) -> List[Tuple[Sequence[float], Any, Any]]:
    """Extract (box, class_id, score) tuples from Ultralytics Results or mock predictors."""
    if result is None:
        return []

    # Direct dict representation
    if isinstance(result, dict):
        boxes = result.get("boxes", [])
        classes = result.get("classes", result.get("cls", []))
        confs = result.get("confidences", result.get("conf", []))
        return list(zip(boxes, classes, confs))

    boxes_obj = getattr(result, "boxes", None)
    if boxes_obj is None:
        return []

    xyxy = getattr(boxes_obj, "xyxy", None)
    cls = getattr(boxes_obj, "cls", None)
    conf = getattr(boxes_obj, "conf", None)
    if xyxy is None or cls is None or conf is None:
        return []

    def _to_list(val: Any) -> List[Any]:
        if val is None:
            return []
        if isinstance(val, (list, tuple)):
            return list(val)
        if hasattr(val, "cpu"):
            val = val.cpu()
        if hasattr(val, "tolist"):
            return val.tolist()
        if hasattr(val, "__iter__"):
            return list(val)
        return []

    return list(zip(_to_list(xyxy), _to_list(cls), _to_list(conf)))


def propose_heads(
    model: Any,
    image: Image.Image,
    imgsz: int = DEFAULT_IMGSZ,
    conf: float = DEFAULT_PREDICT_CONF,
    min_score: float = DEFAULT_MIN_SCORE,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    ios_threshold: Optional[float] = DEFAULT_IOS_THRESHOLD,
    ios_center_ratio: float = DEFAULT_IOS_CENTER_RATIO,
    max_det: int = DEFAULT_MAX_DET,
    device: Optional[Any] = None,
    min_dimension: int = DEFAULT_MIN_DIMENSION,
    overlap: float = DEFAULT_OVERLAP,
    include_edge_regions: bool = False,
    highres_corners: bool = False,
    full_frame_only: bool = False,
    augment: bool = False,
) -> Dict[str, Any]:
    """Execute multi-head candidate inference over planned image regions.

    Arguments:
      model: YOLOv8 or YOLO11 model object exposing .predict(...)
      image: PIL Image
      imgsz: Input resolution for predict (configurable, default 960)
      conf: Predict confidence threshold passed to model (enforced >= 0.05)
      min_score: Minimum confidence score to retain (configurable, default 0.05)
      iou_threshold: Class-agnostic IoU threshold for greedy suppression (default 0.5)
      ios_threshold: IoS threshold for nested partial dedup (default 0.85; None to disable)
      ios_center_ratio: Max center distance ratio relative to smaller diagonal (default 0.5)
      max_det: Maximum detections after merge (default 300)
      device: Forwarded device argument ('cpu', CUDA index, or None)
      min_dimension: Minimum dimension to trigger 2x2 tiling (default 320)
      overlap: Overlap fraction between tiles (default 0.20)
      include_edge_regions: Whether to append 4 edge-centered high-resolution tiles (default False)
      highres_corners: Whether to append corner high-resolution tiles (default False)
      full_frame_only: Whether to restrict planning and inference strictly to the full frame (default False)
      augment: Whether to use Ultralytics test-time augmentation on each planned region.

    Returns:
      Dictionary containing:
        source_candidates: all valid candidates mapped to original image bounds
        merged_detections: class-agnostic deduplicated proposals (capped at max_det)
        detections: alias to merged_detections
        inference_wall_timing_ms: total wall time in ms
        latency_ms: alias to inference_wall_timing_ms
        region_count: number of regions inferred (1, 5, or 9)
        regions: planned bounding boxes
        width: original image width
        height: original image height
    """
    start_time = time.perf_counter()

    if not hasattr(image, "size"):
        raise TypeError(f"Expected PIL Image, got {type(image)!r}")

    img_width, img_height = int(image.size[0]), int(image.size[1])
    if img_width <= 0 or img_height <= 0:
        return {
            "source_candidates": [],
            "merged_detections": [],
            "detections": [],
            "inference_wall_timing_ms": 0.0,
            "latency_ms": 0.0,
            "region_count": 0,
            "regions": [],
            "width": img_width,
            "height": img_height,
            "full_frame_only": full_frame_only,
            "fullFrameOnly": full_frame_only,
        }

    regions = plan_regions(
        image,
        min_dimension=min_dimension,
        overlap=overlap,
        highres_corners=highres_corners,
        include_edge_regions=include_edge_regions,
        full_frame_only=full_frame_only,
    )
    if len(regions) == 1:
        region_tags = ["full"]
    elif len(regions) == 5 and highres_corners and (img_width < min_dimension or img_height < min_dimension):
        region_tags = ["full", "corner_tl", "corner_tr", "corner_bl", "corner_br"]
    elif len(regions) == 5:
        region_tags = ["full", "top_left", "top_right", "bottom_left", "bottom_right"]
    elif len(regions) == 9 and highres_corners and not include_edge_regions:
        region_tags = [
            "full", "top_left", "top_right", "bottom_left", "bottom_right",
            "corner_tl", "corner_tr", "corner_bl", "corner_br",
        ]
    elif len(regions) == 9 and include_edge_regions and not highres_corners:
        region_tags = [
            "full", "top_left", "top_right", "bottom_left", "bottom_right",
            "edge_left", "edge_right", "edge_top", "edge_bottom",
        ]
    elif len(regions) == 13:
        region_tags = [
            "full", "top_left", "top_right", "bottom_left", "bottom_right",
            "corner_tl", "corner_tr", "corner_bl", "corner_br",
            "edge_left", "edge_right", "edge_top", "edge_bottom",
        ]
    else:
        region_tags = [f"region_{i}" for i in range(len(regions))]

    if isinstance(max_det, bool) or not isinstance(max_det, int) or max_det < 1:
        raise ValueError("max_det must be a positive integer")

    # Required predict arguments: conf >= 0.05, iou 0.7, caller-selected max_det,
    # rect False, imgsz.
    predict_conf = max(0.05, float(conf))
    predict_kwargs = {
        "conf": predict_conf,
        "imgsz": int(imgsz),
        "iou": 0.7,
        "max_det": int(max_det),
        "rect": False,
        "device": device,
        "verbose": False,
    }
    if not isinstance(augment, bool):
        raise ValueError("augment must be a boolean")
    if augment:
        predict_kwargs["augment"] = True

    source_candidates: List[Dict[str, Any]] = []

    for reg_idx, region in enumerate(regions):
        rx1, ry1, rx2, ry2 = region
        tag = region_tags[reg_idx] if reg_idx < len(region_tags) else f"tile_{reg_idx}"

        if rx1 == 0 and ry1 == 0 and rx2 == img_width and ry2 == img_height:
            tile_img = image
        else:
            tile_img = image.crop(region)

        region_kwargs = predict_kwargs
        if augment and tag != "full":
            # Keep the recall benefit of one full-frame TTA pass without
            # multiplying latency across every supplemental tile.
            region_kwargs = dict(region_kwargs)
            region_kwargs["augment"] = False
        if highres_corners and tag.startswith("corner_"):
            region_kwargs = dict(predict_kwargs)
            region_kwargs["imgsz"] = max(int(imgsz), 1280)
            # Corner crops are used only for small-object recall. Let the
            # semantic cascade decide; do not lower the normal full-frame
            # detector threshold.
            region_kwargs["conf"] = min(float(predict_conf), 0.01)
        pred_output = model.predict(tile_img, **region_kwargs)
        if isinstance(pred_output, (list, tuple)):
            result = pred_output[0] if len(pred_output) > 0 else None
        else:
            result = pred_output

        raw_items = _extract_predictions(result)
        for raw_box, raw_cls, raw_score in raw_items:
            try:
                cid = int(raw_cls)
            except (TypeError, ValueError):
                continue
            if cid not in (0, 1):
                continue

            try:
                score = float(raw_score)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(score) or score < float(min_score):
                continue

            mapped_box = map_box_to_original(raw_box, region, img_width, img_height)
            if mapped_box is None:
                continue
            norm_box = normalize_head_box(mapped_box, img_width, img_height)
            if norm_box is None:
                continue

            try:
                tile_coords = [float(x) for x in raw_box]
            except (TypeError, ValueError):
                tile_coords = list(raw_box)

            orig_meta: Dict[str, Any] = {
                "region_index": reg_idx,
                "region_tag": tag,
                "region_box": [rx1, ry1, rx2, ry2],
                "tile_box": tile_coords,
            }
            if tag.startswith("corner_") or tag.startswith("edge_"):
                orig_meta["method"] = "highres_corner"

            candidate: Dict[str, Any] = {
                "classId": cid,
                "rawClassId": cid,
                "label": "hat" if cid == 0 else "person",
                "confidence": score,
                "rawConfidence": score,
                "box": norm_box,
                "origin": orig_meta,
                "origin_region": reg_idx,
                "region_box": [rx1, ry1, rx2, ry2],
            }
            source_candidates.append(candidate)

    # A small person at a corner can occupy only a few pixels after the
    # screenshot is resized.  Re-scan corner crops at a larger input size,
    # but keep the provenance separate so serving can apply a stricter rescue
    # gate instead of lowering the global detector threshold.
    if not full_frame_only and highres_corners and img_width >= 320 and img_height >= 320:
        corner_regions = [
            (0, 0, max(1, int(img_width * 0.55)), max(1, int(img_height * 0.55))),
            (min(img_width - 1, int(img_width * 0.45)), 0, img_width, max(1, int(img_height * 0.55))),
            (0, min(img_height - 1, int(img_height * 0.45)), max(1, int(img_width * 0.55)), img_height),
            (min(img_width - 1, int(img_width * 0.45)), min(img_height - 1, int(img_height * 0.45)), img_width, img_height),
        ]
        corner_kwargs = dict(predict_kwargs)
        corner_kwargs["imgsz"] = max(int(imgsz), 1280)
        corner_kwargs["conf"] = min(float(predict_conf), 0.01)
        for corner_idx, corner in enumerate(corner_regions):
            crop = image.crop(corner)
            pred_output = model.predict(crop, **corner_kwargs)
            result = pred_output[0] if isinstance(pred_output, (list, tuple)) and pred_output else pred_output
            for raw_box, raw_cls, raw_score in _extract_predictions(result):
                try:
                    cid, score = int(raw_cls), float(raw_score)
                except (TypeError, ValueError):
                    continue
                if cid not in (0, 1) or not math.isfinite(score) or score < 0.01:
                    continue
                mapped_box = map_box_to_original(raw_box, corner, img_width, img_height)
                if mapped_box is None:
                    continue
                norm_box = normalize_head_box(mapped_box, img_width, img_height)
                if norm_box is None:
                    continue
                source_candidates.append({
                    "classId": cid,
                    "rawClassId": cid,
                    "label": "hat" if cid == 0 else "person",
                    "confidence": score,
                    "rawConfidence": score,
                    "box": norm_box,
                    "origin": {
                        "method": "highres_corner",
                        "corner_index": corner_idx,
                        "region_box": list(corner),
                        "tile_box": [float(x) for x in raw_box],
                        "imgsz": corner_kwargs["imgsz"],
                    },
                    "origin_region": len(regions) + corner_idx,
                    "region_box": list(corner),
                })

    merged = merge_head_proposals(
        source_candidates,
        iou_threshold=iou_threshold,
        ios_threshold=ios_threshold,
        ios_center_ratio=ios_center_ratio,
        min_score=min_score,
        max_det=max_det,
    )

    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

    return {
        "source_candidates": source_candidates,
        "merged_detections": merged,
        "detections": merged,
        "inference_wall_timing_ms": elapsed_ms,
        "latency_ms": elapsed_ms,
        "region_count": len(regions),
        "regions": regions,
        "width": img_width,
        "height": img_height,
        "full_frame_only": full_frame_only,
        "fullFrameOnly": full_frame_only,
    }


# Opt-in function alias
infer_head_proposals = propose_heads


def should_run_supplemental_scans(
    image_size: Union[Image.Image, Tuple[int, int], Sequence[int], Any],
    baseline_detections: Optional[Sequence[Dict[str, Any]]],
) -> Tuple[bool, str]:
    """Determine whether supplemental high-resolution corner and edge scans should run.

    Pure deterministic decision helper:
    - Supplemental scans are ENABLED for:
      * Missing or weak baseline evidence.
      * Small image frames where resolution limits single-pass discernment.
      * Tiny candidate boxes (short side <= 40 px).
      * Edge-touching candidate boxes.
      * Fewer than two candidates in a frame large enough to contain multiple heads.
    - Supplemental scans are DISABLED for:
      * Clearly confident ordinary cases with at least two non-tiny, non-edge boxes.
    - Never disables the always-on full-frame pass.
    """
    if hasattr(image_size, "size"):
        try:
            width, height = int(image_size.size[0]), int(image_size.size[1])
        except (TypeError, ValueError, IndexError):
            return True, "invalid_image_size"
    elif hasattr(image_size, "width") and hasattr(image_size, "height"):
        try:
            width, height = int(image_size.width), int(image_size.height)
        except (TypeError, ValueError):
            return True, "invalid_image_size"
    elif isinstance(image_size, (list, tuple)) and len(image_size) == 2:
        try:
            width, height = int(image_size[0]), int(image_size[1])
        except (TypeError, ValueError):
            return True, "invalid_image_size"
    else:
        return True, "invalid_image_size"

    if width <= 0 or height <= 0:
        return True, "invalid_image_size"

    if baseline_detections is None:
        return True, "missing_baseline_detections"

    if not isinstance(baseline_detections, (list, tuple)):
        try:
            dets = list(baseline_detections)
        except TypeError:
            return True, "missing_baseline_detections"
    else:
        dets = list(baseline_detections)

    if len(dets) == 0:
        return True, "missing_baseline_detections"

    # Low-resolution uploads can contain several people whose heads vanish
    # when the full frame is resized to the detector input.  A single-pass
    # result may also contain two overlapping class hypotheses for one person,
    # so do not treat "two boxes" as proof that the frame is fully covered.
    # Keep the threshold bounded to ordinary phone/screenshot frames; larger
    # camera frames retain the measured fast path unless other evidence asks
    # for supplemental scans.
    if min(width, height) < 360 or max(width, height) < 480 or max(width, height) <= 600:
        return True, "small_resolution_frame"

    if len(dets) < 2:
        return True, "fewer_than_two_candidates_in_large_frame"

    confident_ordinary_count = 0
    edge_margin = 4.0

    for item in dets:
        if not isinstance(item, dict):
            return True, "invalid_candidate_entry"

        score = item.get("confidence")
        if score is None:
            score = item.get("rawConfidence")
        try:
            conf_val = float(score)
        except (TypeError, ValueError):
            return True, "missing_or_invalid_confidence"

        if not math.isfinite(conf_val) or conf_val < 0.35:
            return True, "weak_candidate_confidence"

        box = item.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            return True, "invalid_candidate_box"

        try:
            bx1, by1, bx2, by2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        except (TypeError, ValueError):
            return True, "invalid_candidate_box_coordinates"

        if not (math.isfinite(bx1) and math.isfinite(by1) and math.isfinite(bx2) and math.isfinite(by2)):
            return True, "invalid_candidate_box_coordinates"

        cx1 = max(0.0, min(float(width), bx1))
        cy1 = max(0.0, min(float(height), by1))
        cx2 = max(0.0, min(float(width), bx2))
        cy2 = max(0.0, min(float(height), by2))

        bw = cx2 - cx1
        bh = cy2 - cy1
        if bw <= 0.0 or bh <= 0.0:
            return True, "degenerate_candidate_box"

        short_side = min(bw, bh)
        if short_side <= 40.0:
            return True, "tiny_candidate_box"

        touches_edge = (
            cx1 <= edge_margin
            or cy1 <= edge_margin
            or cx2 >= float(width) - edge_margin
            or cy2 >= float(height) - edge_margin
        )
        if touches_edge:
            return True, "edge_touching_candidate"

        confident_ordinary_count += 1

    if confident_ordinary_count >= 2:
        return False, "confident_ordinary_detections"

    return True, "fewer_than_two_candidates_in_large_frame"

