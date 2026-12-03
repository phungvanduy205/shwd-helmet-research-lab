"""Supervised head crop classifier cascade for multi-head candidate detections."""
from __future__ import annotations

import copy
import math
import os
import sys
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
from PIL import Image, ImageOps, ImageStat

ROOT = Path(__file__).resolve().parents[1]
MAX_HEAD_DETECTIONS = 400
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.head_proposals import (
    _extract_predictions,
    centers_sufficiently_close,
    compute_ios,
    compute_iou,
    extract_head_box,
    is_plausible_head_box,
    merge_head_proposals,
)
from backend.supervised_head import predict_prob, sanitize_box


def _resolve_bounded_presence_path(base: Path, rel: str | Path) -> Path:
    if not isinstance(rel, (str, Path)):
        raise ValueError(f"learned_presence_profile_path must be str or Path, got {type(rel)!r}")
    rel_str = str(rel).strip()
    if not rel_str:
        raise ValueError("Empty learned_presence_profile_path rejected")
    if rel_str.startswith("/") or rel_str.startswith("\\"):
        raise ValueError(f"Anchored learned_presence_profile_path rejected: {rel_str}")
    p = Path(rel_str)
    if p.is_absolute() or bool(p.drive) or bool(p.root):
        raise ValueError(f"Absolute learned_presence_profile_path rejected: {rel_str}")
    if any(part == ".." for part in p.parts):
        raise ValueError(f"Path traversal detected in learned_presence_profile_path: {rel_str}")
    b = base.resolve()
    target = (b / p).resolve()
    try:
        target.relative_to(b)
    except ValueError:
        raise ValueError(f"learned_presence_profile_path escapes base directory: {rel_str}")
    return target


def _with_head_presence(image, proposals, encoder, preprocess, params, device):
    if not params.get("require_head_presence", False):
        return proposals

    learned_path = params.get("learned_presence_profile_path")
    if learned_path is not None:
        resolved_path = _resolve_bounded_presence_path(ROOT, learned_path)
        encoder_sha = params.get("encoder_sha256")
        if (
            not isinstance(encoder_sha, str)
            or len(encoder_sha) != 64
            or not all(c in "0123456789abcdefABCDEF" for c in encoder_sha)
        ):
            raise ValueError("Valid 64-hex encoder_sha256 is required for learned presence profile")
        from backend.learned_head_presence import filter_learned_regions, load_profile

        profile = load_profile(resolved_path, encoder_sha.lower())
        accepted, rejected = filter_learned_regions(
            image, proposals, encoder, preprocess, profile, device=device
        )
        if isinstance(params.get("rejected_proposals"), list):
            params["rejected_proposals"].extend(rejected)
        return accepted

    from backend.head_presence import filter_head_regions
    accepted, rejected = filter_head_regions(image, proposals, encoder, preprocess, ROOT, device=device)
    # The generic presence gate intentionally rejects torso-sized crops.  A
    # small number of high-confidence SHWD boxes are nevertheless valid
    # helmets whose annotation includes the upper body (especially clipped
    # edge workers).  Keep only that narrow detector-confirmed subset for the
    # downstream hardhat verifier; all other rejected artifacts stay rejected.
    body_rescues = []
    kept_rejected = []
    for item in rejected:
        hp = item.get("headPresence") if isinstance(item, dict) else None
        raw_class = item.get("rawClassId", item.get("classId")) if isinstance(item, dict) else None
        try:
            raw_conf = float(item.get("rawConfidence", item.get("confidence", 0.0)))
            box = item.get("box")
            side = min(float(box[2]) - float(box[0]), float(box[3]) - float(box[1]))
        except (TypeError, ValueError, OverflowError, IndexError, KeyError):
            raw_conf, side = 0.0, 0.0
        if (
            isinstance(hp, dict)
            and hp.get("rejection") == "large_body_artifact"
            and raw_class == 0
            and math.isfinite(raw_conf)
            and raw_conf >= 0.80
            and side >= 40.0
        ):
            rescued = copy.deepcopy(item)
            rescued_hp = rescued.setdefault("headPresence", {})
            rescued_hp.pop("rejection", None)
            rescued_hp["rescue"] = "high-confidence-large-box-hat"
            body_rescues.append(rescued)
        else:
            kept_rejected.append(item)
    if isinstance(params.get("rejected_proposals"), list):
        params["rejected_proposals"].extend(kept_rejected)
    return accepted + body_rescues


def _classification_box(
    box: Sequence[float],
    image_width: int,
    image_height: int,
    params: dict[str, Any],
) -> list[float]:
    """Return a head-focused crop for large upper-body detector boxes.

    Some SHWD checkpoints return a near worker box instead of a tight head box.
    The robust serving path can opt into a top-region crop for semantic scoring;
    the detector confidence and source geometry remain unchanged unless the
    caller explicitly asks to project the focused box.
    """
    base = extract_head_box(box)
    if not params.get("crop_large_upper_body", False):
        return base
    x1, y1, x2, y2 = (float(v) for v in base)
    width, height = x2 - x1, y2 - y1
    if width <= 0 or height <= 0:
        return base
    large_upper_body = (
        min(width, height) >= 48.0
        and (
            width >= float(image_width) * 0.14
            or height >= float(image_height) * 0.28
            or width * height >= float(image_width * image_height) * 0.08
        )
    )
    if not large_upper_body:
        return base

    # Keep the upper part where the head and helmet appear; trim the sides a
    # little so reflective clothing does not dominate the semantic crop.
    focused_height = max(24.0, min(height, height * 0.58))
    focused_width = min(width, max(28.0, focused_height * 1.35))
    center_x = (x1 + x2) / 2.0
    fx1 = max(0.0, center_x - focused_width / 2.0)
    fx2 = min(float(image_width), center_x + focused_width / 2.0)
    fy1 = max(0.0, y1)
    fy2 = min(float(image_height), y1 + focused_height)
    if fx2 <= fx1 or fy2 <= fy1:
        return base
    return [fx1, fy1, fx2, fy2]


def _image_edge_options(enabled: bool, width: float | None, height: float | None) -> dict:
    if type(enabled) is not bool:
        raise ValueError('preserve_image_edge_heads must be a boolean')
    if not enabled:
        return {}
    for value in (width, height):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            raise ValueError('Image-edge preservation requires positive finite image dimensions')
    return {'preserve_image_edge_heads': True, 'image_width': width, 'image_height': height}


def add_mirrored_proposals(
    model: Any,
    image: Image.Image,
    proposals: Sequence[dict[str, Any]],
    device: str = 'cpu',
    imgsz: int = 640,
    confidence: float = .35,
    preserve_image_edge_heads: bool = False,
) -> list[dict[str, Any]]:
    """Opt-in horizontal-flip inference with genuine scores and inverse coordinates."""
    if (isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or
            not math.isfinite(confidence) or not 0 <= confidence <= 1):
        raise ValueError('confidence must be a finite probability')
    if isinstance(imgsz, bool) or not isinstance(imgsz, int) or imgsz <= 0:
        raise ValueError('imgsz must be a positive integer')
    if not isinstance(image, Image.Image) or image.width <= 0 or image.height <= 0:
        raise ValueError('image must be a nonempty PIL image')
    edge_options = _image_edge_options(preserve_image_edge_heads, image.width, image.height)
    predictions = model.predict(ImageOps.mirror(image), imgsz=imgsz, conf=confidence,
                                rect=False, iou=.7, max_det=MAX_HEAD_DETECTIONS, device=device, verbose=False)
    result = predictions[0] if isinstance(predictions, (list, tuple)) and predictions else predictions
    candidates = copy.deepcopy(list(proposals))
    for box, cls, score in _extract_predictions(result):
        if isinstance(cls, bool) or isinstance(score, bool):
            continue
        try:
            cls, score = float(cls), float(score)
            coords = [float(v) for v in box]
        except (TypeError, ValueError, OverflowError):
            continue
        if (cls not in (0, 1) or not math.isfinite(score) or
                not confidence <= score <= 1 or len(coords) != 4 or
                not all(math.isfinite(v) for v in coords)):
            continue
        x1, y1, x2, y2 = coords
        mapped = [max(0., image.width-x2), max(0., y1),
                  min(float(image.width), image.width-x1), min(float(image.height), y2)]
        if mapped[2] <= mapped[0] or mapped[3] <= mapped[1]:
            continue
        if not is_plausible_head_box(mapped, image.width, image.height,
                                     **({'preserve_image_edge_heads': True} if edge_options else {})):
            continue
        candidates.append({'box': mapped, 'classId': int(cls), 'rawClassId': int(cls),
                           'confidence': score, 'rawConfidence': score,
                           'label': 'hat' if cls == 0 else 'person',
                           'origin': {'method': 'horizontal_mirror', 'imgsz': imgsz,
                                      'mirrored_box': coords}})
    return merge_head_proposals(candidates, min_score=0., **edge_options)


def classify_proposals(
    image: Image.Image,
    proposals: Sequence[dict[str, Any]],
    encoder: Any,
    preprocess: Any,
    params: dict[str, Any],
    device: str = "cpu",
    batch_size: int = 32,
    context_expansions: Sequence[float] | None = None,
    raw_hat_context_rule: str | None = None,
) -> list[dict[str, Any]]:
    """Classify head proposals into 0=hat (hardhat) or 1=person (nonhardhat).

    Preserves detector objectness confidence and provenance. Drops invalid crops.
    When context_expansions is None, preserves exact legacy single-crop behavior.
    """
    if image is None or not hasattr(image, "width") or not hasattr(image, "height"):
        return []
    img_w, img_h = int(image.width), int(image.height)
    if img_w <= 0 or img_h <= 0 or not proposals:
        return []

    unique_expansions: list[float] | None = None
    if context_expansions is not None:
        if not isinstance(context_expansions, Sequence) or isinstance(context_expansions, (str, bytes)):
            raise ValueError("context_expansions must be a Sequence of numbers")
        if len(context_expansions) == 0:
            raise ValueError("context_expansions cannot be empty")
        parsed_expansions: list[float] = []
        for val in context_expansions:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"Invalid context expansion value: {val!r}")
            fval = float(val)
            if not (0.0 <= fval <= 0.75):
                raise ValueError(f"Context expansion out of range [0, 0.75]: {fval}")
            parsed_expansions.append(fval)
        unique_expansions = []
        for fval in parsed_expansions:
            if fval not in unique_expansions:
                unique_expansions.append(fval)
        if len(unique_expansions) == 0 or len(unique_expansions) > 6:
            raise ValueError(
                f"Number of unique context expansions must be between 1 and 6, got {len(unique_expansions)}"
            )

    weights = params.get("coefficients", params.get("weights"))
    if weights is None:
        raise ValueError("params must contain 'coefficients' or 'weights'")
    bias = float(params.get("bias", 0.0))
    threshold = float(params.get("threshold", 0.5))
    crop_exp = float(params.get("crop_expansion", 0.12))
    # Sampling excludes tiny training crops; inference must not silently discard detected heads.
    min_side = int(params.get("min_side", 1))
    method = str(params.get("method", "supervised_head"))

    raw_hat_rule = raw_hat_context_rule
    if raw_hat_rule is None:
        raw_hat_rule = params.get("raw_hat_context_rule", "minimum")
    if not isinstance(raw_hat_rule, str) or raw_hat_rule not in ("minimum", "majority"):
        raise ValueError(
            f"raw_hat_context_rule must be 'minimum' or 'majority', got {raw_hat_rule!r}"
        )

    # Legacy exact path when context_expansions is None
    if unique_expansions is None:
        valid_candidates: list[tuple[dict[str, Any], tuple[int, int, int, int], tuple[float, float, float, float]]] = []
        for prop in proposals:
            if not isinstance(prop, dict):
                continue
            original_box = prop.get("box")
            if not isinstance(original_box, (list, tuple)) or len(original_box) != 4:
                continue
            box = _classification_box(original_box, img_w, img_h, params) if _is_valid_box(original_box) else original_box
            crop_box = sanitize_box(box, img_w, img_h, min_side=min_side, crop_expansion=crop_exp)
            if crop_box is None:
                continue
            valid_candidates.append((prop, crop_box, tuple(float(v) for v in box)))

        if not valid_candidates:
            return []

        crops = []
        for _, crop_box, _ in valid_candidates:
            crop_img = image.crop(crop_box)
            if crop_img.mode != "RGB":
                crop_img = crop_img.convert("RGB")
            crops.append(crop_img)

        bs = max(1, int(batch_size))
        all_probs: list[float] = []
        with torch.no_grad():
            for i in range(0, len(crops), bs):
                chunk = crops[i : i + bs]
                tensors = torch.stack([preprocess(c) for c in chunk]).to(device)
                feats = encoder.encode_image(tensors).float()
                norms = feats.norm(dim=-1, keepdim=True)
                if not torch.isfinite(feats).all() or (norms <= 0).any():
                    raise ValueError("Invalid CLIP features; cannot classify proposals")
                feats_l2 = feats / norms
                all_probs.extend(predict_prob(feats_l2, weights, bias))

        classified: list[dict[str, Any]] = []
        for (prop, _, focused_box), p_hardhat in zip(valid_candidates, all_probs):
            item = copy.deepcopy(prop)
            raw_conf = prop.get("rawConfidence", prop.get("confidence", 0.0))
            raw_cls = prop.get("rawClassId", prop.get("classId", 0))
            is_hat = p_hardhat >= threshold
            cid = 0 if is_hat else 1
            label = "hat" if is_hat else "person"

            item["classId"] = cid
            item["label"] = label
            item["rawClassId"] = raw_cls
            item["rawConfidence"] = raw_conf
            item["confidence"] = raw_conf
            item["classProbability"] = float(p_hardhat if is_hat else (1.0 - p_hardhat))
            item["classification"] = {
                "pHardhat": float(p_hardhat),
                "threshold": threshold,
                "method": method,
                "predictedLabel": cid,
                "predictedName": label,
            }
            if params.get("crop_large_upper_body", False) and _is_valid_box(prop.get("box")):
                orig_coords = tuple(float(v) for v in prop["box"])
                if focused_box != orig_coords:
                    item["classification"]["cropStrategy"] = (
                        "large-upper-body-head-focus"
                        if list(focused_box) != list(extract_head_box(prop.get("box", focused_box)))
                        else "head-aspect-focus"
                    )
                    item["classification"]["sourceBox"] = list(orig_coords)
                    item["classification"]["focusedBox"] = list(focused_box)
                    if params.get("project_focused_box", False):
                        item["box"] = list(focused_box)
            classified.append(item)

        return _with_head_presence(image, classified, encoder, preprocess, params, device)

    # Multi-context conservative agreement path
    valid_multi_candidates: list[tuple[dict[str, Any], list[tuple[int, int, int, int]], tuple[float, float, float, float]]] = []
    for prop in proposals:
        if not isinstance(prop, dict):
            continue
        original_box = prop.get("box")
        if not isinstance(original_box, (list, tuple)) or len(original_box) != 4:
            continue
        box = _classification_box(original_box, img_w, img_h, params) if _is_valid_box(original_box) else original_box

        prop_crop_boxes: list[tuple[int, int, int, int]] = []
        has_invalid = False
        for exp in unique_expansions:
            cb = sanitize_box(box, img_w, img_h, min_side=min_side, crop_expansion=exp)
            if cb is None:
                has_invalid = True
                break
            prop_crop_boxes.append(cb)
        if has_invalid:
            continue
        valid_multi_candidates.append((prop, prop_crop_boxes, tuple(float(v) for v in box)))

    if not valid_multi_candidates:
        return []

    crops = []
    for _, prop_crop_boxes, _ in valid_multi_candidates:
        for cb in prop_crop_boxes:
            crop_img = image.crop(cb)
            if crop_img.mode != "RGB":
                crop_img = crop_img.convert("RGB")
            crops.append(crop_img)

    bs = max(1, int(batch_size))
    all_probs = []
    small_profile = params.get("small_head_profile")
    # A complete calibrated profile contains the native head parameters. A
    # digest-only value from legacy callers must behave like no profile.
    if not isinstance(small_profile, dict) or not isinstance(small_profile.get("head"), dict):
        small_profile = None
    native_probs = [] if small_profile else None
    with torch.no_grad():
        for i in range(0, len(crops), bs):
            chunk = crops[i : i + bs]
            tensors = torch.stack([preprocess(c) for c in chunk]).to(device)
            feats = encoder.encode_image(tensors).float()
            norms = feats.norm(dim=-1, keepdim=True)
            if not torch.isfinite(feats).all() or (norms <= 0).any():
                raise ValueError("Invalid CLIP features; cannot classify proposals")
            feats_l2 = feats / norms
            all_probs.extend(predict_prob(feats_l2, weights, bias))
            if small_profile:
                native_params = small_profile["head"]
                native_probs.extend(predict_prob(feats_l2, native_params["coefficients"], native_params["bias"]))

    num_scales = len(unique_expansions)
    classified = []
    # A person at the image edge may have the helmet clipped by the frame.
    # Keep a head-only crop for this case; the normal expanded full-person
    # views are contaminated by the edge and can under-score a real helmet.
    edge_auxiliary: dict[int, tuple[float, float, float, float]] = {}
    edge_crops = []
    for idx, (prop, _, _) in enumerate(valid_multi_candidates):
        box = prop.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        x1, y1, x2, y2 = (float(v) for v in box)
        edge_margin = max(2.0, img_w * 0.015)
        if x1 > edge_margin and x2 < img_w - edge_margin:
            continue
        head_box = (x1, y1, x2, y1 + (y2 - y1) * 0.55)
        crop_box = sanitize_box(head_box, img_w, img_h, min_side=min_side, crop_expansion=0.0)
        if crop_box is None:
            continue
        edge_auxiliary[idx] = crop_box
        crop_img = image.crop(crop_box)
        if crop_img.mode != "RGB":
            crop_img = crop_img.convert("RGB")
        edge_crops.append(crop_img)

    edge_probs: dict[int, float] = {}
    if edge_crops:
        with torch.no_grad():
            tensors = torch.stack([preprocess(c) for c in edge_crops]).to(device)
            feats = encoder.encode_image(tensors).float()
            norms = feats.norm(dim=-1, keepdim=True)
            if not torch.isfinite(feats).all() or (norms <= 0).any():
                raise ValueError("Invalid CLIP features; cannot classify edge proposals")
            edge_feats = feats / norms
            edge_values = predict_prob(edge_feats, weights, bias)
        for edge_idx, candidate_idx in enumerate(edge_auxiliary):
            edge_probs[candidate_idx] = float(edge_values[edge_idx])

    for idx, (prop, _, focused_box) in enumerate(valid_multi_candidates):
        item_probs = all_probs[idx * num_scales : (idx + 1) * num_scales]
        # Keep the calibrated fail-closed rule for ordinary proposals. Edge
        # crops are handled separately below because the frame can clip the
        # helmet and contaminate one of the expanded views.
        # Tiny distant heads are dominated by background in expanded crops. A
        # minimum across every context therefore turns real distant hardhats
        # into persons. For a small, detector-confirmed head use the strongest
        # calibrated context while retaining the raw detector class and score
        # as hard gates in association. Larger proposals keep the conservative
        # minimum rule that rejects clothing and partial-object artifacts.
        for p in item_probs:
            if (
                isinstance(p, bool)
                or not isinstance(p, (int, float))
                or not math.isfinite(p)
                or not (0.0 <= float(p) <= 1.0)
            ):
                raise ValueError(
                    f"Context hardhat probability must be a finite float in [0, 1], got {p!r}"
                )

        prop_box = prop.get("box")
        short_side = 0.0
        if isinstance(prop_box, (list, tuple)) and len(prop_box) == 4:
            try:
                short_side = min(float(prop_box[2]) - float(prop_box[0]), float(prop_box[3]) - float(prop_box[1]))
            except (TypeError, ValueError):
                short_side = 0.0
        raw_class = prop.get("rawClassId", prop.get("classId", 1))
        raw_conf_val = prop.get("rawConfidence", prop.get("confidence", 0.0))
        try:
            if isinstance(raw_conf_val, bool):
                raw_confidence = 0.0
                raw_conf_finite = False
            else:
                raw_confidence = float(raw_conf_val)
                raw_conf_finite = math.isfinite(raw_confidence)
        except (TypeError, ValueError, OverflowError):
            raw_confidence = 0.0
            raw_conf_finite = False
        has_calibrated_profile = bool(params.get("small_head_profile"))
        # The native verifier must also see medium-small detector hats. In
        # crowded frames a 40-72 px head is still a small crop after the
        # context expansion; falling back to the minimum context score here
        # demotes valid detector hats to `person` before the industrial gate.
        small_head_rule = (
            params.get("small_head_context_rule") == "maximum"
            and 0 < short_side <= 72.0
            and raw_class == 0
            and raw_conf_finite
            and raw_confidence >= 0.10
            and (has_calibrated_profile or raw_confidence >= 0.60)
        )
        majority_rule = (
            raw_hat_rule == "majority"
            and not small_head_rule
            and not isinstance(raw_class, bool)
            and raw_class == 0
            and raw_conf_finite
            and raw_confidence >= 0.35
            and len(unique_expansions) >= 3
        )
        if small_head_rule:
            p_hardhat = max(item_probs)
            p_by_context = {scale: float(p) for scale, p in zip(unique_expansions, item_probs)}
            context_rule = "small-head-maximum-hardhat-probability"
        elif majority_rule:
            sorted_probs = sorted(float(p) for p in item_probs)
            lower_median = sorted_probs[(len(sorted_probs) - 1) // 2]
            k_ge = sum(1 for p in sorted_probs if p >= threshold)
            half_plus_one = len(unique_expansions) // 2 + 1
            if k_ge < half_plus_one and lower_median >= threshold:
                lower_median = threshold - 1e-4
            p_hardhat = lower_median
            p_by_context = {scale: float(p) for scale, p in zip(unique_expansions, item_probs)}
            context_rule = "raw-hat-majority-hardhat-probability"
        else:
            p_hardhat = min(item_probs)
            p_by_context = {scale: float(p) for scale, p in zip(unique_expansions, item_probs)}
            context_rule = "minimum-hardhat-probability"
        use_native = (
            native_probs is not None
            and raw_class == 0
            and 8 <= short_side <= 72.0
            and math.isfinite(raw_confidence)
            and raw_confidence >= 0.35
            and has_calibrated_profile
        )
        if use_native:
            native_item_probs = native_probs[idx * num_scales:(idx + 1) * num_scales]
            p_hardhat = max(native_item_probs)
            p_by_context = {scale: float(p) for scale, p in zip(unique_expansions, native_item_probs)}
            context_rule = "native-small-head-maximum-context"
        edge_probability = edge_probs.get(idx)
        raw_confidence = float(prop.get("rawConfidence", prop.get("confidence", 0.0)))
        if (
            edge_probability is not None
            and p_hardhat < threshold
            # A frame-edge helmet is often clipped by the screenshot/camera
            # boundary, so its detector score can be slightly below the
            # ordinary 0.75 rescue floor. Keep the rescue conservative: it
            # still needs a strong edge-only semantic crop and a valid edge
            # proposal, but do not discard a measured 0.70+ helmet signal.
            and raw_confidence >= 0.65
            and edge_probability >= max(threshold + 0.02, 0.70)
        ):
            p_hardhat = edge_probability
            p_by_context["edgeHeadOnly"] = edge_probability
            context_rule = "edge-head-rescue"

        item = copy.deepcopy(prop)
        raw_conf = prop.get("rawConfidence", prop.get("confidence", 0.0))
        raw_cls = prop.get("rawClassId", prop.get("classId", 0))
        decision_threshold = threshold
        if use_native:
            # The native small-head classifier has its own calibrated cutoff.
            # Do not replace it with the generic serving floor: doing so
            # demotes valid distant hats before the industrial verifier sees
            # them. The verifier remains the final negative-category gate.
            decision_threshold = float(small_profile["head"]["threshold"])
        small_negative_threshold = params.get("small_head_negative_threshold")
        if (
            small_head_rule
            and isinstance(small_negative_threshold, (int, float))
            and not isinstance(small_negative_threshold, bool)
            and math.isfinite(small_negative_threshold)
            and small_negative_threshold >= threshold
        ):
            # A separately calibrated negative boundary permits the trained
            # detector to retain small hardhats unless crop evidence contradicts
            # it. This is an explicit opt-in late-fusion experiment.
            decision_threshold = float(small_negative_threshold)
            context_rule = "small-head-detector-semantic-veto"
        profile_positive_floor = None
        if use_native and isinstance(small_profile, dict):
            raw_floor = small_profile.get("positiveFloor")
            if raw_floor is None:
                raw_floor = small_profile.get("positive_floor")
            if raw_floor is None and isinstance(small_profile.get("head"), dict):
                raw_floor = small_profile["head"].get("positiveFloor")
                if raw_floor is None:
                    raw_floor = small_profile["head"].get("positive_floor")
            if (
                isinstance(raw_floor, (int, float))
                and not isinstance(raw_floor, bool)
                and math.isfinite(raw_floor)
            ):
                profile_positive_floor = float(raw_floor)

        # Fail-closed semantic classification: verifier candidates cannot be
        # promoted to hardhat below the calibrated decision threshold or positive floor.
        verifier_candidate = (
            use_native and math.isfinite(p_hardhat)
            and p_hardhat >= max(0.35, float(decision_threshold) * 0.60)
        )
        calibrated_floor = (
            max(decision_threshold, profile_positive_floor)
            if profile_positive_floor is not None
            else decision_threshold
        )
        is_hat = bool(math.isfinite(p_hardhat) and p_hardhat >= calibrated_floor)
        if verifier_candidate and p_hardhat < decision_threshold:
            context_rule = "small-head-verifier-candidate"
        cid = 0 if is_hat else 1
        label = "hat" if is_hat else "person"

        item["classId"] = cid
        item["label"] = label
        item["rawClassId"] = raw_cls
        item["rawConfidence"] = raw_conf
        item["confidence"] = raw_conf
        item["classProbability"] = float(p_hardhat if is_hat else (1.0 - p_hardhat))
        item["classification"] = {
            "pHardhat": float(p_hardhat),
            "threshold": decision_threshold,
            "method": method,
            "predictedLabel": cid,
            "predictedName": label,
            "contextExpansions": list(unique_expansions),
            "pHardhatByContext": p_by_context,
            "contextRule": context_rule,
            "rawHatContextRule": raw_hat_rule,
            **(
                {
                    "smallHeadProfileSha256": small_profile["sha256"],
                    "calibrationScope": "VAL crops",
                    **({"positiveFloor": profile_positive_floor} if profile_positive_floor is not None else {}),
                }
                if use_native
                else {}
            ),
        }
        if params.get("crop_large_upper_body", False) and focused_box != tuple(float(v) for v in prop.get("box", focused_box)):
            item["classification"]["cropStrategy"] = (
                "large-upper-body-head-focus"
                if list(focused_box) != list(extract_head_box(prop.get("box", focused_box)))
                else "head-aspect-focus"
            )
            item["classification"]["sourceBox"] = [float(v) for v in prop.get("box", focused_box)]
            if params.get("project_focused_box", False):
                item["box"] = [float(v) for v in focused_box]
        classified.append(item)

    return _with_head_presence(image, classified, encoder, preprocess, params, device)


def _parse_class_id(val: Any) -> int | None:
    """Robustly parse classId, accepting only valid 0 or 1.

    Rejects booleans, non-integral numbers, non-finite values, and malformed types.
    """
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val if val in (0, 1) else None
    if isinstance(val, float):
        if math.isfinite(val) and val.is_integer():
            ival = int(val)
            return ival if ival in (0, 1) else None
        return None
    if isinstance(val, str):
        try:
            f = float(val.strip())
            if math.isfinite(f) and f.is_integer():
                ival = int(f)
                return ival if ival in (0, 1) else None
        except (ValueError, TypeError, OverflowError):
            return None
    return None


def _boxes_exact_match(
    box1: Sequence[float],
    box2: Sequence[float],
    tol: float = 1e-3,
) -> bool:
    """Return True if two boxes have matching coordinates within float tolerance."""
    if not isinstance(box1, (list, tuple)) or not isinstance(box2, (list, tuple)):
        return False
    if len(box1) != 4 or len(box2) != 4:
        return False
    try:
        return all(
            math.isclose(float(a), float(b), abs_tol=tol, rel_tol=1e-5)
            for a, b in zip(box1, box2)
        )
    except (TypeError, ValueError, OverflowError):
        return False


def _is_valid_box(box: Any) -> bool:
    """Check if box is a valid 4-element sequence of finite floats with positive dimensions."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return False
    try:
        coords = [float(v) for v in box]
    except (TypeError, ValueError, OverflowError):
        return False
    return (
        all(math.isfinite(v) for v in coords)
        and coords[2] > coords[0]
        and coords[3] > coords[1]
    )


def _boxes_overlap(box1: Sequence[float], box2: Sequence[float]) -> bool:
    """Return True if box1 and box2 overlap with IoU >= 0.25 or close nested overlap."""
    if compute_iou(box1, box2) >= 0.25:
        return True
    if compute_ios(box1, box2) >= 0.85 and centers_sufficiently_close(box1, box2):
        return True
    return False


def _dedupe_selected_candidates(candidates: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the strongest candidate when two proposals describe the same head."""
    def _safe_sort_key(item: dict[str, Any]) -> tuple[float, tuple[float, ...]]:
        try:
            c = float(item.get("confidence", 0.0))
            if not math.isfinite(c):
                c = -1.0
        except (TypeError, ValueError, OverflowError):
            c = -1.0
        box = item.get("box")
        try:
            b_coords = tuple(float(v) for v in box) if isinstance(box, (list, tuple)) and len(box) == 4 else (0.0, 0.0, 0.0, 0.0)
            if not all(math.isfinite(v) for v in b_coords):
                b_coords = (0.0, 0.0, 0.0, 0.0)
        except (TypeError, ValueError):
            b_coords = (0.0, 0.0, 0.0, 0.0)
        return (-c, b_coords)

    ordered = sorted(
        (copy.deepcopy(item) for item in candidates if isinstance(item, dict)),
        key=_safe_sort_key,
    )
    kept: list[dict[str, Any]] = []
    for item in ordered:
        box = item.get("box")
        if not _is_valid_box(box):
            continue
        duplicate = any(
            compute_iou(box, other["box"]) >= 0.40
            or (
                compute_ios(box, other["box"]) >= 0.70
                and centers_sufficiently_close(box, other["box"], ratio=0.60)
            )
            for other in kept
        )
        if not duplicate:
            kept.append(item)
    return kept


def _is_genuine_large_body_anchor(item: dict[str, Any]) -> bool:
    """Return True if candidate has source conditions of a genuine large body anchor.

    Distinguishes genuine large body anchors (sourceBox + cropStrategy and material
    dimensions) from ordinary head-aspect-focus and obsolete labels on small sourceBox.
    """
    if not isinstance(item, dict):
        return False
    box = item.get("box")
    if not _is_valid_box(box):
        return False
    x1, y1, x2, y2 = (float(v) for v in box)
    side = min(x2 - x1, y2 - y1)

    classification = item.get("classification")
    if isinstance(classification, dict):
        crop_strat = classification.get("cropStrategy")
        source_box = classification.get("sourceBox")
        source_is_large = False
        if _is_valid_box(source_box):
            sx1, sy1, sx2, sy2 = (float(v) for v in source_box)
            source_is_large = min(sx2 - sx1, sy2 - sy1) >= 48.0

        if crop_strat == "head-aspect-focus":
            return False
        if crop_strat == "large-upper-body-head-focus":
            # Older proposals may omit sourceBox; preserve the legacy large-box
            # guard while rejecting stale labels attached to small crops.
            return source_is_large or (source_box is None and side >= 48.0)
        if source_box is not None:
            return source_is_large

    return side >= 48.0


def _suppress_lower_body_artifacts(candidates: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop small proposals directly below a larger confirmed head box.

    This targets detector artifacts where a reflective vest or lower-body/knee
    region is emitted as a second candidate (as a false hat or person) below the
    same worker. Geometry-only check against confirmed anchors; preserves genuine
    heads with weak horizontal overlap and confirmed hardhats.
    """
    items = [copy.deepcopy(c) for c in candidates if isinstance(c, dict)]
    anchors = []
    for item in items:
        box = item.get("box")
        try:
            anchor_class = item.get("classId", -1)
            class_valid = not isinstance(anchor_class, bool) and float(anchor_class) in (0.0, 1.0)
        except (TypeError, ValueError, OverflowError):
            class_valid = False
        if not _is_valid_box(box) or not class_valid:
            continue
        if _is_genuine_large_body_anchor(item):
            x1, y1, x2, y2 = (float(v) for v in box)
            classification = item.get("classification") if isinstance(item.get("classification"), dict) else {}
            sbox = classification.get("sourceBox")
            anchors.append((x1, y1, x2, y2, [float(v) for v in sbox] if _is_valid_box(sbox) else None))

    if not anchors:
        return items

    kept = []
    for item in items:
        box = item.get("box")
        if not _is_valid_box(box):
            kept.append(item)
            continue
        try:
            cid = int(item.get("classId", -1))
        except (TypeError, ValueError, OverflowError):
            kept.append(item)
            continue
        if cid not in (0, 1):
            kept.append(item)
            continue
        x1, y1, x2, y2 = (float(v) for v in box)
        side = min(x2 - x1, y2 - y1)
        if side >= 48.0:
            kept.append(item)
            continue
        width = x2 - x1
        classification = item.get("classification") if isinstance(item.get("classification"), dict) else {}
        try:
            p_hat = float(classification.get("pHardhat", 0.0))
        except (TypeError, ValueError, OverflowError):
            p_hat = 0.0
        head_presence = item.get("headPresence") if isinstance(item.get("headPresence"), dict) else {}

        # Protected head-presence categories must not be suppressed as artifacts
        is_protected_head = (
            (cid == 0 and head_presence.get("smallDetectorHatProtected") is True)
            or head_presence.get("smallPersonRescue") is True
            or head_presence.get("smallFramePersonRescue") is True
            or head_presence.get("smallDetectorRescue") is True
            or head_presence.get("smallRescueStrongSemantics") is True
        )
        if is_protected_head:
            kept.append(item)
            continue

        sims = head_presence.get("similarities", {}) if isinstance(head_presence, dict) else {}
        has_sims = isinstance(sims, dict) and bool(sims)
        try:
            head_sim = float(sims.get("head", 0.0))
            vest_sim = float(sims.get("vest", -1.0))
            limb_sim = float(sims.get("limb", -1.0))
            max_body_sim = max(vest_sim, limb_sim)
            hp_margin = float(head_presence.get("margin", 0.0))
        except (TypeError, ValueError, OverflowError):
            head_sim, max_body_sim, hp_margin = 0.0, -1.0, 0.0

        has_head_presence_affirmation = (
            has_sims
            and head_sim > max_body_sim
            and hp_margin >= 0.0
        )
        if has_head_presence_affirmation:
            kept.append(item)
            continue

        suppressed = False
        for ax1, ay1, ax2, ay2, a_source_box in anchors:
            if abs(x1 - ax1) < 1e-4 and abs(y1 - ay1) < 1e-4 and abs(x2 - ax2) < 1e-4 and abs(y2 - ay2) < 1e-4:
                continue
            overlap_x = max(0.0, min(x2, ax2) - max(x1, ax1))
            overlap_ratio = overlap_x / max(1.0, min(width, ax2 - ax1))
            parent_h = ay2 - ay1
            if overlap_ratio >= 0.45:
                # 1. Upper-body / reflective vest artifact directly below the head
                if y1 >= ay2 - 0.05 * parent_h and y1 <= ay2 + 0.35 * parent_h:
                    suppressed = True
                    break
                # 2. Lower-body / knee artifact further down on the body/legs
                if y1 > ay2 + 0.35 * parent_h and y1 <= ay2 + 4.0 * parent_h:
                    has_body_sim_evidence = has_sims and (max_body_sim >= head_sim - 0.01 or hp_margin <= 0.0)
                    inside_source_body = a_source_box is not None and y1 <= float(a_source_box[3])
                    if has_body_sim_evidence or inside_source_body or (a_source_box is None and (cid == 1 or p_hat < 0.53) and not is_plausible_head_box([x1, y1, x2, y2])):
                        suppressed = True
                        break
        if not suppressed:
            kept.append(item)
    return kept


def _suppress_large_lower_body_hats(
    candidates: Sequence[dict[str, Any]],
    baseline: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Reject a large tile ``hat`` box whose top starts below a person head.

    Tiled inference can classify a torso-sized crop as ``hat`` even though the
    full-frame detector has already localized the worker's head above it.  A
    genuine helmet candidate is expected to start near the upper part of the
    person box; this narrow geometry guard only removes the lower-body-shaped
    disagreement and leaves small-head rescue candidates untouched.
    """
    items = [copy.deepcopy(item) for item in candidates if isinstance(item, dict)]
    anchors = []
    for item in baseline:
        if not isinstance(item, dict):
            continue
        cid = _parse_class_id(item.get("classId"))
        if cid != 1:
            continue
        box = item.get("box")
        if _is_valid_box(box):
            anchors.append([float(v) for v in box])
    if not anchors:
        return items

    kept = []
    for item in items:
        box = item.get("box")
        raw_class = item.get("rawClassId", item.get("classId"))
        cid = _parse_class_id(item.get("classId"))
        raw_cid = _parse_class_id(raw_class)
        if cid != 0 or raw_cid != 0 or not _is_valid_box(box):
            kept.append(item)
            continue
        coords = [float(v) for v in box]
        x1, y1, x2, y2 = coords
        cand_w, cand_h = x2 - x1, y2 - y1
        cand_side = min(cand_w, cand_h)
        suppressed = False
        for ax1, ay1, ax2, ay2 in anchors:
            parent_w, parent_h = ax2 - ax1, ay2 - ay1
            overlap_x = max(0.0, min(x2, ax2) - max(x1, ax1))
            overlap_ratio = overlap_x / max(1.0, min(cand_w, parent_w))
            large_relative_to_head = cand_side >= max(96.0, parent_h * 1.35)
            starts_below_head = y1 > ay1 + parent_h * 0.35
            extends_below_head = y2 > ay2 + parent_h * 0.25
            if overlap_ratio >= 0.45 and large_relative_to_head and starts_below_head and extends_below_head:
                suppressed = True
                break
        if not suppressed:
            kept.append(item)
    return kept


def associate_with_baseline(
    baseline: Sequence[dict[str, Any]],
    candidates: Sequence[dict[str, Any]],
    candidate_confidence: float = 0.35,
    min_candidate_side: float = 48.0,
    semantic_threshold: float = 0.53,
    max_added: int = 64,
    prefer_candidates: bool = False,
    image_width: float | None = None,
    image_height: float | None = None,
    edge_margin_ratio: float = 0.04,
    weak_edge_confidence: float = 0.55,
    suppressed_boxes: Sequence[Sequence[float]] | None = None,
    preserve_image_edge_heads: bool = False,
) -> list[dict[str, Any]]:
    """Keep baseline detections stable and admit only supported candidate heads.

    When prefer_candidates=False (default), keeps legacy baseline geometry and
    attaches candidate classification metadata on semantic match.
    When prefer_candidates=True (robust serving opt-in), uses deduplicated
    classified candidates as authoritative geometries, collapses duplicate
    baseline detections, and admits only non-overlapping baseline boxes.
    """
    if (isinstance(candidate_confidence, bool) or not isinstance(candidate_confidence, (int, float))
            or not math.isfinite(candidate_confidence) or not 0 <= candidate_confidence <= 1):
        raise ValueError("candidate_confidence must be a finite probability")
    if (isinstance(min_candidate_side, bool) or not isinstance(min_candidate_side, (int, float))
            or not math.isfinite(min_candidate_side) or min_candidate_side < 0):
        raise ValueError("min_candidate_side must be finite and nonnegative")
    if (isinstance(semantic_threshold, bool) or not isinstance(semantic_threshold, (int, float))
            or not math.isfinite(semantic_threshold) or not 0 <= semantic_threshold <= 1):
        raise ValueError("semantic_threshold must be a finite probability")
    if isinstance(max_added, bool) or not isinstance(max_added, int) or max_added < 0:
        raise ValueError("max_added must be a nonnegative integer")
    if not isinstance(prefer_candidates, bool):
        raise ValueError("prefer_candidates must be a boolean")
    for name, value in (("image_width", image_width), ("image_height", image_height)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                  or not math.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be positive and finite when provided")
    if (isinstance(edge_margin_ratio, bool) or not isinstance(edge_margin_ratio, (int, float))
            or not math.isfinite(edge_margin_ratio) or not 0 <= edge_margin_ratio <= 0.25):
        raise ValueError("edge_margin_ratio must be a finite ratio in [0, 0.25]")
    if (isinstance(weak_edge_confidence, bool) or not isinstance(weak_edge_confidence, (int, float))
            or not math.isfinite(weak_edge_confidence) or not 0 <= weak_edge_confidence <= 1):
        raise ValueError("weak_edge_confidence must be a finite probability")

    edge_options = _image_edge_options(preserve_image_edge_heads, image_width, image_height)
    edge_flag = {'preserve_image_edge_heads': True} if edge_options else {}
    rejected_footprints: list[list[float]] = []
    if suppressed_boxes is not None:
        for raw_box in suppressed_boxes:
            if _is_valid_box(raw_box):
                rejected_footprints.append([float(v) for v in raw_box])

    if not isinstance(baseline, (list, tuple)):
        try:
            baseline = list(baseline)
        except TypeError:
            baseline = []
    if not isinstance(candidates, (list, tuple)):
        try:
            candidates = list(candidates)
        except TypeError:
            candidates = []

    if not prefer_candidates:
        result = copy.deepcopy(list(baseline))
        valid_baseline = [d for d in result if isinstance(d, dict) and _is_valid_box(d.get("box"))]
        additions: list[dict[str, Any]] = []
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            box = candidate.get("box")
            try:
                score = float(candidate.get("confidence"))
                coords = [float(v) for v in box]
                p_hat = float(candidate.get("classification", {}).get("pHardhat"))
                cid = int(candidate.get("classId"))
            except (TypeError, ValueError, OverflowError, AttributeError):
                continue
            rescue_origin = candidate.get("rescue") if isinstance(candidate.get("rescue"), dict) else candidate.get("origin")
            side = min(coords[2] - coords[0], coords[3] - coords[1]) if len(coords) == 4 else 0.0
            rescue_ok = (
                isinstance(rescue_origin, dict)
                and rescue_origin.get("method") in ("highres_corner", "small_head_rescue", "small_edge_rescue")
                and score >= 0.08
                # Rescue may recover weak proposals at the default serving
                # floor, but must never bypass a higher user threshold.
                and float(candidate_confidence) <= 0.35
                and side >= min(16.0, max(10.0, min_candidate_side))
            )
            raw_cls = candidate.get("rawClassId", candidate.get("classId"))
            head_pres = candidate.get("headPresence")
            has_valid_hp = (
                isinstance(head_pres, dict)
                and head_pres.get("rejection") is None
                and (head_pres.get("margin", 0.0) >= -0.01 or head_pres.get("smallDetectorRescue", False))
            )
            plausible_head = is_plausible_head_box(coords, image_width, image_height, **edge_flag)
            small_hat_evidence = (
                cid == 0 and raw_cls == 0
                and (p_hat >= max(0.53, semantic_threshold) or has_valid_hp)
            )
            small_person_evidence = (
                cid == 1 and raw_cls != 0
                and p_hat <= max(0.45, semantic_threshold - 0.20)
                and (has_valid_hp or plausible_head)
            )
            small_head_ok = (
                8.0 <= side < min_candidate_side
                and score >= candidate_confidence
                and plausible_head
                and (small_hat_evidence or small_person_evidence)
            )
            if (len(coords) != 4 or not all(math.isfinite(v) for v in coords) or coords[2] <= coords[0]
                    or coords[3] <= coords[1] or not math.isfinite(score)
                    or (score < candidate_confidence and not rescue_ok)
                    or cid not in (0, 1) or not math.isfinite(p_hat) or not 0 <= p_hat <= 1
                    or (side < min_candidate_side and not rescue_ok and not small_head_ok)):
                continue
            if cid == 0 and (raw_cls != 0 or p_hat < max(0.53, semantic_threshold)):
                continue

            valid_overlaps = []
            for d in valid_baseline + additions:
                d_box = d.get("box")
                if _is_valid_box(d_box):
                    valid_overlaps.append((compute_iou(coords, [float(x) for x in d_box]), d))
            best_iou, best = max(valid_overlaps, key=lambda item: item[0], default=(0.0, None))
            if best_iou >= 0.5:
                # A candidate may correct a baseline semantic label only when its crop
                # probability crosses the explicit threshold; geometry remains baseline.
                semantic_match = (
                    (cid == 0 and p_hat >= semantic_threshold)
                    or (cid == 1 and p_hat < semantic_threshold)
                )
                if best in valid_baseline and semantic_match:
                    old = best.get("classId")
                    raw_cls = candidate.get("rawClassId", candidate.get("classId"))
                    # A candidate may promote a baseline person only when the detector
                    # itself also saw a hardhat. Semantic crops may still demote hats.
                    may_promote = cid != 0 or raw_cls == 0
                    if old in (0, 1):
                        if old != cid and may_promote:
                            best["classId"] = cid
                            best["label"] = "hat" if cid == 0 else "person"
                            best["association"] = {"source": "candidate_semantics", "candidate": copy.deepcopy(candidate)}
                            if "classification" in candidate:
                                best["classification"] = copy.deepcopy(candidate["classification"])
                            if "classProbability" in candidate:
                                best["classProbability"] = candidate["classProbability"]
                        elif old == cid:
                            best["association"] = {"source": "candidate_semantics", "candidate": copy.deepcopy(candidate)}
                            if "classification" in candidate:
                                best["classification"] = copy.deepcopy(candidate["classification"])
                            if "classProbability" in candidate:
                                best["classProbability"] = candidate["classProbability"]
                continue

            if len(additions) < max_added:
                candidate_copy = copy.deepcopy(candidate)
                candidate_copy["association"] = {"source": "new_supported_candidate"}
                additions.append(candidate_copy)

        return result + additions

    # prefer_candidates=True branch
    # Continue through baseline eligibility even when no candidate exists so
    # callers that provide image dimensions can suppress weak frame-edge noise.
    if not candidates:
        candidates = []

    valid_candidates: list[dict[str, Any]] = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        box = candidate.get("box")
        try:
            score = float(candidate.get("confidence"))
            coords = [float(v) for v in box]
            p_hat = float(candidate.get("classification", {}).get("pHardhat"))
            cid = int(candidate.get("classId"))
        except (TypeError, ValueError, OverflowError, AttributeError):
            continue
        rescue_origin = candidate.get("rescue") if isinstance(candidate.get("rescue"), dict) else candidate.get("origin")
        side = min(coords[2] - coords[0], coords[3] - coords[1]) if len(coords) == 4 else 0.0
        rescue_ok = (
            isinstance(rescue_origin, dict)
            and rescue_origin.get("method") in ("highres_corner", "small_head_rescue")
            and score >= 0.08
            and float(candidate_confidence) <= 0.35
            and side >= 10.0
        )
        edge_zone = (
            coords[0] >= float(image_width) * 0.90
            or coords[2] <= float(image_width) * 0.10
            or coords[1] >= float(image_height) * 0.90
            or coords[3] <= float(image_height) * 0.10
        ) if (image_width is not None and image_height is not None) else False
        edge_shape_ok = (
            image_width is not None
            and image_height is not None
            and side >= 12.0
            and score >= 0.10
            and edge_zone
        )
        if (len(coords) != 4 or not all(math.isfinite(v) for v in coords) or coords[2] <= coords[0]
                or coords[3] <= coords[1] or not math.isfinite(score)
                or (score < candidate_confidence and not rescue_ok)
                or cid not in (0, 1) or not math.isfinite(p_hat) or not 0 <= p_hat <= 1
                or (side < min_candidate_side and not rescue_ok and not edge_shape_ok)):
            continue
        if rescue_ok and score < candidate_confidence:
            candidate = copy.deepcopy(candidate)
            res_method = rescue_origin.get("method", "small_head_rescue") if isinstance(rescue_origin, dict) else "small_head_rescue"
            candidate["rescue"] = {"method": res_method, "rawConfidence": score}
            # Preserve the measured detector score; rescue never raises confidence.
        edge_partial_hat_ok = False
        # Preserve small distant heads, but do not resurrect a weak partial
        # artifact clipped by the frame edge.
        if image_width is not None and image_height is not None:
            original_cid = cid
            raw_class_id = int(candidate.get("rawClassId", cid))
            side = min(coords[2] - coords[0], coords[3] - coords[1])
            margin_x = float(image_width) * float(edge_margin_ratio)
            margin_y = float(image_height) * float(edge_margin_ratio)
            touches_edge = (
                coords[0] <= margin_x or coords[1] <= margin_y
                or coords[2] >= float(image_width) - margin_x
                or coords[3] >= float(image_height) - margin_y
            )
            edge_small_hat_ok = (
                side < 48.0
                and touches_edge
                and cid == 0
                and score >= 0.10
                and p_hat >= semantic_threshold
                and edge_zone
            )
            edge_small_person_ok = (
                side < 48.0
                and touches_edge
                and cid == 1
                and raw_class_id != 0
                and score >= 0.10
                and p_hat <= max(0.45, semantic_threshold - 0.20)
                and edge_zone
            )
            edge_partial_hat_ok = (
                side < 52.0
                and touches_edge
                and cid == 1
                and int(candidate.get("rawClassId", cid)) == 0
                and score >= 0.50
                # A frame-edge location is not semantic evidence of a hardhat.
                # Require the calibrated head classifier to agree before a raw
                # person candidate can be promoted back to `hat`.
                and p_hat >= semantic_threshold
                and edge_zone
            )
            if side < 48.0 and touches_edge and score < max(weak_edge_confidence, 0.75) and not rescue_ok and not edge_small_hat_ok and not edge_small_person_ok:
                # A weak raw hat at the edge is safer as an explicit person
                # candidate than as a false hardhat. A candidate already
                # classified as person from a raw hat proposal is an
                # unconfirmed partial artifact and should be dropped.
                if original_cid == 0 and raw_class_id == 0 and p_hat < semantic_threshold:
                    candidate = copy.deepcopy(candidate)
                    candidate["classId"] = 1
                    candidate["label"] = "person"
                    candidate["classProbability"] = max(0.0, 1.0 - float(p_hat))
                    candidate["classification"] = copy.deepcopy(candidate.get("classification", {}))
                    candidate["classification"]["predictedLabel"] = 1
                    candidate["classification"]["predictedName"] = "person"
                    candidate["classification"]["contextRule"] = "edge-semantic-veto"
                    cid = 1
                elif original_cid == 1 and raw_class_id == 0 and p_hat < semantic_threshold:
                    continue
                else:
                    continue
            if (
                original_cid == 1
                and cid == 1
                and raw_class_id == 0
                and p_hat < semantic_threshold
                and touches_edge
                and edge_zone
                and not edge_partial_hat_ok
            ):
                # A raw hat detector hit that the semantic classifier rejects
                # at the frame edge is not a reliable person box either.
                continue
            if edge_partial_hat_ok:
                candidate = copy.deepcopy(candidate)
                candidate["classId"] = 0
                candidate["label"] = "hat"
                candidate["classProbability"] = max(float(p_hat), float(semantic_threshold))
                candidate["classification"] = copy.deepcopy(candidate.get("classification", {}))
                candidate["classification"]["predictedLabel"] = 0
                candidate["classification"]["predictedName"] = "hat"
                candidate["classification"]["contextRule"] = "edge-partial-detector-confirmed"
                candidate["rescue"] = {"method": "edge_partial_detector_confirmed", "rawConfidence": score}
                cid = 0
            elif edge_small_hat_ok or edge_small_person_ok:
                candidate = copy.deepcopy(candidate)
                candidate["rescue"] = {
                    "method": "semantic_edge_small_head",
                    "rawConfidence": score,
                }
        raw_cls = candidate.get("rawClassId", candidate.get("classId"))
        classification = candidate.get("classification", {})
        small_veto = classification.get("contextRule") == "small-head-detector-semantic-veto"
        negative_threshold = classification.get("threshold")
        small_veto_ok = (
            small_veto and raw_cls == 0 and 0 < side <= 72.0
            and score >= 0.35
            and isinstance(negative_threshold, (int, float))
            and not isinstance(negative_threshold, bool)
            and math.isfinite(negative_threshold)
            and 0 <= negative_threshold <= semantic_threshold
            and p_hat >= negative_threshold
        )
        pos_floor = classification.get("positiveFloor")
        if pos_floor is None:
            pos_floor = classification.get("positive_floor")
        has_pos_floor = (
            isinstance(pos_floor, (int, float))
            and not isinstance(pos_floor, bool)
            and math.isfinite(pos_floor)
        )
        native_small_ok = (
            classification.get("contextRule") in {
                "native-small-head-maximum-context",
                "small-head-verifier-candidate",
            }
            and isinstance(classification.get("smallHeadProfileSha256"), str)
            and len(classification["smallHeadProfileSha256"]) == 64
            and raw_cls == 0 and 8 <= side <= 72
            and isinstance(negative_threshold, (int, float)) and not isinstance(negative_threshold, bool)
            and math.isfinite(negative_threshold) and 0.5 <= negative_threshold <= 1.0
            # Fail-closed admission: small-head rescue requires the explicit
            # profile SHA and cannot admit candidates below the positive calibrated floor.
            and p_hat >= (
                max(float(negative_threshold), float(pos_floor))
                if has_pos_floor
                else float(negative_threshold)
            )
        )
        # A rescue path can recover a weak detector score, but it must not
        # change a detector-confirmed non-hardhat into a hardhat.
        if cid == 0 and ((raw_cls != 0 and not edge_partial_hat_ok) or (p_hat < max(0.53, semantic_threshold) and not edge_partial_hat_ok and not small_veto_ok and not native_small_ok)):
            continue

        raw_cls_val = candidate.get("rawClassId")
        raw_conf_val = candidate.get("rawConfidence", score)
        head_presence = candidate.get("headPresence")
        verification = candidate.get("verification")
        hp_margin = head_presence.get("margin") if isinstance(head_presence, dict) else None
        hp_has_no_rejection = (
            isinstance(head_presence, dict)
            and not head_presence.get("rejection")
            and head_presence.get("status") not in ("rejected", "uncertain")
        )
        hp_rescue_or_margin = (
            hp_has_no_rejection
            and type(hp_margin) in (int, float)
            and math.isfinite(hp_margin)
            and (
                (head_presence.get("smallDetectorRescue") is True and hp_margin >= -0.01)
                or hp_margin >= 0.0
            )
        )
        has_no_rejected_categories = (
            not isinstance(verification, dict)
            or (
                not bool(verification.get("rejectedCategories"))
                and verification.get("status") not in ("rejected", "uncertain")
            )
        )
        has_calibrated_thresh = (
            isinstance(negative_threshold, (int, float))
            and not isinstance(negative_threshold, bool)
            and math.isfinite(negative_threshold)
            and 0.5 <= negative_threshold <= 1.0
        )
        p_hat_ok = (
            has_calibrated_thresh
            and math.isfinite(p_hat)
            and p_hat >= max(0.35, float(negative_threshold) * 0.60)
        )
        try:
            raw_conf_float = float(raw_conf_val) if not isinstance(raw_conf_val, bool) else -1.0
        except (TypeError, ValueError, OverflowError):
            raw_conf_float = -1.0

        is_detector_preserved = (
            type(raw_cls_val) is int
            and raw_cls_val == 0
            and cid == 1
            and math.isfinite(raw_conf_float)
            and 0.55 <= raw_conf_float <= 1.0
            and raw_conf_float >= candidate_confidence
            and 8.0 <= side <= 72.0
            and classification.get("contextRule") in {
                "native-small-head-maximum-context",
                "small-head-verifier-candidate",
            }
            and isinstance(classification.get("smallHeadProfileSha256"), str)
            and len(classification["smallHeadProfileSha256"]) == 64
            and all(c in "0123456789abcdef" for c in classification["smallHeadProfileSha256"])
            and p_hat_ok
            and hp_rescue_or_margin
            and has_no_rejected_categories
            and candidate.get("rejected") is not True
            and candidate.get("status") not in ("rejected", "uncertain")
            and is_plausible_head_box(coords, image_width, image_height, **edge_flag)
        )
        if is_detector_preserved:
            candidate = copy.deepcopy(candidate)
            candidate["classId"] = 0
            candidate["label"] = "hat"
            candidate["classProbability"] = float(p_hat)
            if "classification" not in candidate or not isinstance(candidate["classification"], dict):
                candidate["classification"] = {}
            candidate["classification"]["contextRule"] = "detector-preserved-for-industrial-verifier"
            candidate["verificationRouting"] = {
                "method": "detector-preserved-for-industrial-verifier",
                "classifierClassId": 1,
                "classifierProbability": float(p_hat),
                "requiresIndustrialVerification": True,
            }
            candidate["classification"]["predictedLabel"] = 0
            candidate["classification"]["predictedName"] = "hat"
            cid = 0

        if cid == 1 and p_hat >= semantic_threshold:
            continue

        cand_copy = copy.deepcopy(candidate)
        cand_copy["box"] = coords
        cand_copy["confidence"] = score
        cand_copy["classId"] = cid
        cand_copy["label"] = "hat" if cid == 0 else "person"
        valid_candidates.append(cand_copy)

    valid_candidates = _suppress_lower_body_artifacts(valid_candidates)

    # A tiled torso-sized box can be classified as ``hat`` even when the
    # full-frame baseline already contains the worker head above it.  Remove
    # only this lower-body geometry before candidate merging.
    valid_candidates = _suppress_large_lower_body_hats(valid_candidates, baseline)

    merged_candidates = (
        merge_head_proposals(
            valid_candidates,
            min_score=0.0,
            max_det=max(MAX_HEAD_DETECTIONS, len(valid_candidates)),
        )
        if valid_candidates
        else []
    )

    valid_baseline_entries: list[tuple[dict[str, Any], list[float]]] = []
    for b in baseline:
        if not isinstance(b, dict):
            continue
        b_box = b.get("box")
        if not _is_valid_box(b_box):
            continue
        b_coords = [float(v) for v in b_box]
        valid_baseline_entries.append((b, b_coords))

    cand_matches: list[int | None] = []
    for cand in merged_candidates:
        c_box = cand["box"]
        best_b_idx = None
        best_metric = 0.0

        for b_idx, (b_dict, b_coords) in enumerate(valid_baseline_entries):
            if _boxes_overlap(c_box, b_coords):
                iou = compute_iou(c_box, b_coords)
                ios = compute_ios(c_box, b_coords)
                metric = max(iou, ios)
                if metric > best_metric:
                    best_metric = metric
                    best_b_idx = b_idx
        cand_matches.append(best_b_idx)

    # When multiple non-overlapping (spatially distinct, not nested/duplicates)
    # candidates match the SAME baseline, preserving their candidate boxes prevents
    # deduplication from discarding real heads covered by one broad baseline box.
    baseline_matched_cands: dict[int, list[int]] = {}
    for cand_idx, b_idx in enumerate(cand_matches):
        if b_idx is not None:
            baseline_matched_cands.setdefault(b_idx, []).append(cand_idx)

    multi_matched_baselines: set[int] = set()
    for b_idx, c_indices in baseline_matched_cands.items():
        if len(c_indices) > 1:
            distinct_boxes: list[list[float]] = []
            for c_idx in c_indices:
                cand_box = merged_candidates[c_idx]["box"]
                is_duplicate = any(
                    compute_iou(cand_box, dbox) >= 0.40
                    or (
                        compute_ios(cand_box, dbox) >= 0.70
                        and centers_sufficiently_close(cand_box, dbox, ratio=0.60)
                    )
                    for dbox in distinct_boxes
                )
                if not is_duplicate:
                    distinct_boxes.append(cand_box)
            if len(distinct_boxes) > 1:
                multi_matched_baselines.add(b_idx)

    use_baseline_geometry = (
        os.getenv("SHWD_ASSOC_BASELINE_GEOMETRY", "1").strip().lower()
        in {"1", "true", "yes", "on"}
    )

    selected_candidates: list[dict[str, Any]] = []
    num_new_added = 0

    for cand_idx, cand in enumerate(merged_candidates):
        b_idx = cand_matches[cand_idx]
        c_item = copy.deepcopy(cand)
        if b_idx is not None:
            matched_baseline_dict, _ = valid_baseline_entries[b_idx]
            # The full-frame detector is the stable source for geometry. Tile
            # rescues are valuable for finding tiny heads, but their box can be
            # shifted by a few pixels after remapping to the original frame.
            # Using the baseline geometry for an ordinary one-to-one localized head
            # keeps the rescue semantic decision while avoiding duplicate or
            # poorly aligned display boxes. When multiple distinct accepted candidates
            # match one broad baseline, separate candidate boxes are preserved.
            # The opt-out is retained for offline ablations that need raw candidate geometry.
            if use_baseline_geometry:
                if b_idx in multi_matched_baselines:
                    c_item["geometrySource"] = "candidate"
                else:
                    baseline_box = matched_baseline_dict.get("box")
                    if _is_valid_box(baseline_box):
                        c_item["box"] = [float(v) for v in baseline_box]
                        c_item["geometrySource"] = "full_frame_baseline"
            c_item["association"] = {
                "source": "refined_candidate",
                "baseline": copy.deepcopy(matched_baseline_dict),
            }
            selected_candidates.append(c_item)
        else:
            if num_new_added < max_added:
                if not isinstance(c_item.get("association"), dict):
                    c_item["association"] = {"source": "new_supported_candidate"}
                selected_candidates.append(c_item)
                num_new_added += 1

    # A refined candidate is authoritative for its baseline. Remove weaker
    # overlapping candidates before restoring unmatched baseline detections.
    selected_candidates = _dedupe_selected_candidates(selected_candidates)

    eligible_baseline: list[dict[str, Any]] = []
    for b_dict, b_coords in valid_baseline_entries:
        overlaps_selected = False
        covered_count = 0

        # A baseline box that was explicitly rejected by head-presence or
        # semantic filtering must not be resurrected as an unmatched artifact.
        # An exact matching rejected box suppresses a baseline person, but
        # overlapping-but-not-identical neighbor tiles must not erase an
        # independent detector person. Hats retain fail-closed overlap suppression.
        cid_val = _parse_class_id(b_dict.get("classId"))
        if cid_val == 1:
            if any(
                _boxes_exact_match(b_coords, rejected_box)
                for rejected_box in rejected_footprints
            ):
                continue
        else:
            if any(
                compute_iou(b_coords, rejected_box) >= 0.20
                or compute_ios(b_coords, rejected_box) >= 0.50
                or _boxes_overlap(b_coords, rejected_box)
                for rejected_box in rejected_footprints
            ):
                continue

        for cand in selected_candidates:
            c_box = cand["box"]
            if _boxes_overlap(b_coords, c_box):
                overlaps_selected = True
                break
            if compute_ios(b_coords, c_box) >= 0.70:
                covered_count += 1

        if overlaps_selected or covered_count >= 2:
            continue

        b_item = copy.deepcopy(b_dict)
        b_item["box"] = b_coords

        cid_int = _parse_class_id(b_item.get("classId"))
        if cid_int is None:
            continue
        try:
            conf = float(b_item.get("confidence"))
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(conf) or not 0 <= conf <= 1:
            continue
        if conf < candidate_confidence:
            continue
        if min(b_coords[2] - b_coords[0], b_coords[3] - b_coords[1]) < min_candidate_side:
            continue
        # Tiled proposals can leave weak detector boxes touching the frame. Keep
        # genuine high-confidence edge heads, but do not resurrect low-confidence
        # edge artifacts when no candidate supports them.
        if image_width is not None and image_height is not None and conf < weak_edge_confidence:
            margin_x = float(image_width) * float(edge_margin_ratio)
            margin_y = float(image_height) * float(edge_margin_ratio)
            touches_edge = (
                b_coords[0] <= margin_x or b_coords[1] <= margin_y
                or b_coords[2] >= float(image_width) - margin_x
                or b_coords[3] >= float(image_height) - margin_y
            )
            if touches_edge:
                continue
        b_item["classId"] = cid_int
        b_item["label"] = "hat" if cid_int == 0 else "person"

        b_item["confidence"] = conf

        eligible_baseline.append(b_item)

    deduped_baseline = (
        merge_head_proposals(
            eligible_baseline,
            min_score=0.0,
            max_det=max(MAX_HEAD_DETECTIONS, len(eligible_baseline)),
            **edge_options,
        )
        if eligible_baseline
        else []
    )

    return selected_candidates + deduped_baseline



def _touches_internal_tile_edge(
    box: Sequence[float],
    region_box: Sequence[float] | None,
    img_w: int,
    img_h: int,
    tol: float = 2.0,
) -> bool:
    """Check if box touches an internal tile boundary, excluding original image borders."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return False
    if not isinstance(region_box, (list, tuple)) or len(region_box) != 4:
        return False
    try:
        bx1, by1, bx2, by2 = map(float, box)
        rx1, ry1, rx2, ry2 = map(float, region_box)
    except (TypeError, ValueError):
        return False
    if not all(math.isfinite(v) for v in (bx1, by1, bx2, by2, rx1, ry1, rx2, ry2)):
        return False
    # An image-border contact must not hide a different edge clipped by a tile.

    # Left tile edge is internal if rx1 > tol
    if rx1 > tol and abs(bx1 - rx1) <= tol:
        return True
    # Top tile edge is internal if ry1 > tol
    if ry1 > tol and abs(by1 - ry1) <= tol:
        return True
    # Right tile edge is internal if rx2 < (img_w - tol)
    if rx2 < (img_w - tol) and abs(bx2 - rx2) <= tol:
        return True
    # Bottom tile edge is internal if ry2 < (img_h - tol)
    if ry2 < (img_h - tol) and abs(by2 - ry2) <= tol:
        return True

    return False


def refine_clipped_proposals(
    model: Any,
    image: Image.Image,
    proposals: Sequence[dict[str, Any]],
    device: str = "cpu",
    imgsz: int = 640,
    confidence: float = 0.35,
    expansion: float = 0.5,
    require_confirmation: bool = False,
    preserve_image_edge_heads: bool = False,
) -> list[dict[str, Any]]:
    """Refine candidate proposals clipped by internal tile boundaries using local ROI re-detection.

    Touching original image borders does not trigger refinement. By default unrefined
    candidates are preserved. Opt-in require_confirmation rejects internal-edge proposals
    with no compatible ROI detection. Deduplication merges redundant candidates while
    preserving adjacent non-overlapping heads.
    """
    if model is None:
        raise ValueError("model cannot be None")
    if not isinstance(require_confirmation, bool):
        raise ValueError('require_confirmation must be boolean')
    if image is None or not hasattr(image, "width") or not hasattr(image, "height"):
        raise ValueError("image must be a valid PIL Image")
    img_w, img_h = int(image.width), int(image.height)
    edge_options = _image_edge_options(preserve_image_edge_heads, img_w, img_h)
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"image dimensions must be positive, got ({img_w}, {img_h})")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isfinite(confidence)
        or not (0.0 <= float(confidence) <= 1.0)
    ):
        raise ValueError(f"confidence must be a float in [0.0, 1.0], got {confidence!r}")
    if (
        isinstance(imgsz, bool)
        or not isinstance(imgsz, int)
        or imgsz <= 0
    ):
        raise ValueError(f"imgsz must be a positive integer, got {imgsz!r}")
    if (
        isinstance(expansion, bool)
        or not isinstance(expansion, (int, float))
        or not math.isfinite(expansion)
        or not 0.0 <= float(expansion) <= 0.75
    ):
        raise ValueError(f"expansion must be in [0, 0.75], got {expansion!r}")
    if not isinstance(proposals, Sequence):
        raise ValueError("proposals must be a sequence of dicts")
    if not proposals:
        return []

    conf_thresh = float(confidence)
    candidates: list[dict[str, Any]] = []

    for prop in proposals:
        if not isinstance(prop, dict):
            continue
        box = prop.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue

        # The replacement threshold must not discard a valid original detection.
        cls = prop.get("classId", prop.get("rawClassId"))
        raw_cls = prop.get("rawClassId", cls)
        score = prop.get("confidence")
        raw_score = prop.get("rawConfidence", score)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or
               not math.isfinite(v) for v in (cls, raw_cls, score, raw_score)):
            continue
        if cls not in (0, 1) or raw_cls not in (0, 1) or not (
                0 <= score <= 1 and 0 <= raw_score <= 1):
            continue
        try:
            coords = [float(v) for v in box]
        except (TypeError, ValueError, OverflowError):
            continue
        if (not all(math.isfinite(v) for v in coords) or
                coords[2] <= coords[0] or coords[3] <= coords[1]):
            continue

        orig = prop.get("origin") if isinstance(prop.get("origin"), dict) else {}
        region_box = orig.get("region_box") or prop.get("region_box")

        if not _touches_internal_tile_edge(box, region_box, img_w, img_h):
            candidates.append(copy.deepcopy(prop))
            continue

        roi_box = sanitize_box(box, img_w, img_h, min_side=1, crop_expansion=expansion)
        if roi_box is None:
            fallback = copy.deepcopy(prop)
            if require_confirmation:
                fallback["refinement"] = {"method": "clipped_edge_refinement", "status": "unconfirmed", "reason": "invalid_roi"}
            candidates.append(fallback)
            continue

        roi_x1, roi_y1, roi_x2, roi_y2 = roi_box
        roi_img = image.crop(roi_box)
        if roi_img.mode != "RGB":
            roi_img = roi_img.convert("RGB")

        pred_res = model.predict(
            roi_img, conf=conf_thresh, imgsz=imgsz, rect=False, iou=0.7,
            max_det=MAX_HEAD_DETECTIONS, device=device, verbose=False, classes=[0, 1],
        )

        if isinstance(pred_res, (list, tuple)) and len(pred_res) > 0:
            pred = pred_res[0]
        else:
            pred = pred_res

        roi_detections: list[dict[str, Any]] = []
        for raw_box, raw_class, raw_score in _extract_predictions(pred):
            try:
                coords = [float(v) for v in raw_box]
                cid, score = float(raw_class), float(raw_score)
            except (TypeError, ValueError):
                continue
            if (len(coords) != 4 or cid not in (0, 1) or not math.isfinite(score)
                    or not conf_thresh <= score <= 1 or not all(math.isfinite(v) for v in coords)):
                continue
            lx1, ly1, lx2, ly2 = coords
            coords = [max(0., lx1), max(0., ly1), min(float(roi_img.width), lx2),
                      min(float(roi_img.height), ly2)]
            if coords[2] <= coords[0] or coords[3] <= coords[1]:
                continue
            roi_detections.append({'box': coords, 'classId': int(cid), 'confidence': score})

        if not roi_detections:
            fallback = copy.deepcopy(prop)
            if require_confirmation:
                fallback["refinement"] = {"method": "clipped_edge_refinement", "status": "unconfirmed", "reason": "no_compatible_roi_detection"}
            candidates.append(fallback)
            continue

        orig_box = [float(v) for v in box]
        ocx = (orig_box[0] + orig_box[2]) / 2.0
        ocy = (orig_box[1] + orig_box[3]) / 2.0
        ow = orig_box[2] - orig_box[0]
        oh = orig_box[3] - orig_box[1]

        best_refined: dict[str, Any] | None = None
        best_iou = 0.0

        for rd in roi_detections:
            lx1, ly1, lx2, ly2 = rd["box"]
            gx1 = max(0.0, min(float(img_w), lx1 + roi_x1))
            gy1 = max(0.0, min(float(img_h), ly1 + roi_y1))
            gx2 = max(0.0, min(float(img_w), lx2 + roi_x1))
            gy2 = max(0.0, min(float(img_h), ly2 + roi_y1))
            if gx2 <= gx1 or gy2 <= gy1:
                continue

            mapped_box = [gx1, gy1, gx2, gy2]
            iou = compute_iou(orig_box, mapped_box)
            if iou < 0.25:
                continue

            rcx = (gx1 + gx2) / 2.0
            rcy = (gy1 + gy2) / 2.0
            rw = gx2 - gx1
            rh = gy2 - gy1

            c_in_ref = (gx1 <= ocx <= gx2 and gy1 <= ocy <= gy2)
            c_in_orig = (orig_box[0] <= rcx <= orig_box[2] and orig_box[1] <= rcy <= orig_box[3])
            c_dist_close = (abs(ocx - rcx) <= max(ow, rw) * 0.6 and abs(ocy - rcy) <= max(oh, rh) * 0.6)

            if not (c_in_ref or c_in_orig or c_dist_close):
                continue

            if iou > best_iou:
                best_iou = iou
                best_refined = {
                    "box": mapped_box,
                    "classId": rd["classId"],
                    "confidence": rd["confidence"],
                }

        if best_refined is not None:
            refined_item = copy.deepcopy(prop)
            refined_item["box"] = [round(v, 2) for v in best_refined["box"]]
            refined_item["classId"] = best_refined["classId"]
            refined_item["rawClassId"] = best_refined["classId"]
            refined_item["confidence"] = best_refined["confidence"]
            refined_item["rawConfidence"] = best_refined["confidence"]
            refined_item["label"] = "hat" if best_refined["classId"] == 0 else "person"
            refined_item.pop("classification", None)
            refined_item.pop("classProbability", None)
            provenance = {
                "method": "clipped_edge_refinement",
                "roi_box": list(roi_box),
                "original_box": list(orig_box),
                "original_confidence": float(prop["confidence"]),
                "original_raw_class_id": int(raw_cls),
                "original_origin": copy.deepcopy(prop.get("origin")),
                "iou_with_original": round(best_iou, 4),
            }
            refined_item["origin"] = provenance
            refined_item["refinement"] = provenance
            refined_item["provenance"] = provenance
            candidates.append(refined_item)
        else:
            fallback = copy.deepcopy(prop)
            if require_confirmation:
                fallback["refinement"] = {"method": "clipped_edge_refinement", "status": "unconfirmed", "reason": "no_compatible_roi_match"}
            candidates.append(fallback)

    if not candidates:
        return []

    return merge_head_proposals(
        candidates,
        iou_threshold=0.5,
        ios_threshold=0.85,
        ios_center_ratio=0.5,
        min_score=0.0,
        max_det=MAX_HEAD_DETECTIONS,
        **edge_options,
    )


def _is_screenshot_bar_or_noise(image: Image.Image, box: Sequence[float]) -> bool:
    """Check if box crop is background noise, flat artifact, or screenshot letterbox bar."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return True
    try:
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    except (TypeError, ValueError):
        return True
    if not (math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)):
        return True
    w, h = x2 - x1, y2 - y1
    if w <= 1.0 or h <= 1.0:
        return True

    aspect = w / h
    if aspect < 0.35 or aspect > 2.8:
        return True

    img_w, img_h = int(image.width), int(image.height)
    cx1 = max(0, min(img_w, int(math.floor(x1))))
    cy1 = max(0, min(img_h, int(math.floor(y1))))
    cx2 = max(0, min(img_w, int(math.ceil(x2))))
    cy2 = max(0, min(img_h, int(math.ceil(y2))))
    if cx2 <= cx1 or cy2 <= cy1:
        return True

    crop = image.crop((cx1, cy1, cx2, cy2))
    stat = ImageStat.Stat(crop)
    if not stat.mean or not stat.stddev:
        return True

    mean_intensity = sum(stat.mean) / len(stat.mean)
    std_intensity = sum(stat.stddev) / len(stat.stddev)

    if std_intensity < 3.5:
        return True

    if mean_intensity < 14.0 and std_intensity < 7.5:
        return True

    return False


def rescue_small_heads(
    model: Any,
    image: Image.Image,
    proposals: Sequence[dict[str, Any]],
    device: str = "cpu",
    imgsz: int = 640,
    confidence: float = 0.05,
    target_confidence: float = 0.35,
    edge_margin_ratio: float = 0.18,
    min_side: float = 8.0,
    max_side: float = 48.0,
    scan_corners: bool = False,
    scan_interior: bool = True,
    preserve_image_edge_heads: bool = False,
) -> list[dict[str, Any]]:
    """Guard against missing distant heads in edge/corner regions via high-res ROI re-detection.

    Admits genuine small candidates confirmed by high-resolution evidence while
    rejecting screenshot bars, text, and background noise. Exposes provenance
    and ensures class-agnostic deduplication against existing proposals.
    """
    if model is None:
        raise ValueError("model cannot be None")
    if image is None or not hasattr(image, "width") or not hasattr(image, "height"):
        raise ValueError("image must be a valid PIL Image")
    img_w, img_h = int(image.width), int(image.height)
    edge_options = _image_edge_options(preserve_image_edge_heads, img_w, img_h)
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"image dimensions must be positive, got ({img_w}, {img_h})")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isfinite(confidence)
        or not (0.0 <= float(confidence) <= 1.0)
    ):
        raise ValueError(f"confidence must be a float in [0.0, 1.0], got {confidence!r}")
    if (
        isinstance(target_confidence, bool)
        or not isinstance(target_confidence, (int, float))
        or not math.isfinite(target_confidence)
        or not (0.0 <= float(target_confidence) <= 1.0)
    ):
        raise ValueError(f"target_confidence must be a float in [0.0, 1.0], got {target_confidence!r}")
    if (
        isinstance(imgsz, bool)
        or not isinstance(imgsz, int)
        or imgsz <= 0
    ):
        raise ValueError(f"imgsz must be a positive integer, got {imgsz!r}")
    if not isinstance(proposals, Sequence):
        raise ValueError("proposals must be a sequence of dicts")

    if img_w < 120 or img_h < 120:
        return list(proposals)

    margin_x = float(img_w) * float(edge_margin_ratio)
    margin_y = float(img_h) * float(edge_margin_ratio)

    def _is_edge_or_corner(bx1: float, by1: float, bx2: float, by2: float) -> bool:
        return (
            bx1 <= margin_x
            or by1 <= margin_y
            or bx2 >= float(img_w) - margin_x
            or by2 >= float(img_h) - margin_y
        )

    seeds: list[tuple[float, float, float, float]] = []
    existing_candidates = copy.deepcopy(list(proposals))

    for prop in proposals:
        if not isinstance(prop, dict):
            continue
        box = prop.get("box")
        if not _is_valid_box(box):
            continue
        score = prop.get("confidence")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            continue
        score = float(score)
        coords = [float(v) for v in box]
        bw = coords[2] - coords[0]
        bh = coords[3] - coords[1]
        side = min(bw, bh)

        if side <= max_side and _is_edge_or_corner(coords[0], coords[1], coords[2], coords[3]):
            if score >= float(confidence):
                seeds.append((coords[0], coords[1], coords[2], coords[3]))

    raw_rois: list[tuple[int, int, int, int]] = []
    if scan_interior:
        # Always cover the source frame when the full-frame detector has no
        # seed. Small distant heads in the middle of a wide CCTV image must not
        # depend on an already detected edge box to trigger the rescue pass.
        if min(img_w, img_h) >= 480:
            tile_w = max(160, min(img_w, int(math.ceil(img_w * 0.56))))
            tile_h = max(160, min(img_h, int(math.ceil(img_h * 0.56))))
            # Use the full 3x3 grid for every sufficiently large frame. The
            # previous five-window shortcut left uncovered edge corridors on
            # ordinary HD/16:9 inputs and caused distant workers to be missed.
            use_full_grid = True
            if use_full_grid:
                xs = sorted({0, max(0, (img_w - tile_w) // 2), max(0, img_w - tile_w)})
                ys = sorted({0, max(0, (img_h - tile_h) // 2), max(0, img_h - tile_h)})
                raw_rois.extend((x, y, min(img_w, x + tile_w), min(img_h, y + tile_h)) for y in ys for x in xs)
            else:
                center_x = max(0, (img_w - tile_w) // 2)
                center_y = max(0, (img_h - tile_h) // 2)
                raw_rois.extend([
                    (0, 0, tile_w, tile_h),
                    (max(0, img_w - tile_w), 0, img_w, tile_h),
                    (0, max(0, img_h - tile_h), tile_w, img_h),
                    (max(0, img_w - tile_w), max(0, img_h - tile_h), img_w, img_h),
                    (center_x, center_y, min(img_w, center_x + tile_w), min(img_h, center_y + tile_h)),
                ])
        else:
            tile_w = max(160, min(img_w, int(math.ceil(img_w * 0.68))))
            tile_h = max(160, min(img_h, int(math.ceil(img_h * 0.68))))
            raw_rois.extend([
                (0, 0, tile_w, tile_h),
                (max(0, img_w - tile_w), 0, img_w, tile_h),
                (0, max(0, img_h - tile_h), tile_w, img_h),
                (max(0, img_w - tile_w), max(0, img_h - tile_h), img_w, img_h),
                (max(0, (img_w - tile_w) // 2), max(0, (img_h - tile_h) // 2),
                 min(img_w, max(0, (img_w - tile_w) // 2) + tile_w),
                 min(img_h, max(0, (img_h - tile_h) // 2) + tile_h)),
            ])
    elif seeds:
        for sx1, sy1, sx2, sy2 in seeds:
            scx = (sx1 + sx2) / 2.0
            scy = (sy1 + sy2) / 2.0
            sw = sx2 - sx1
            sh = sy2 - sy1

            roi_side = max(160, min(int(min(img_w, img_h) * 0.60), int(max(sw, sh) * 5.0)))
            roi_w = min(img_w, roi_side)
            roi_h = min(img_h, roi_side)

            rx1 = max(0, min(img_w - roi_w, int(math.floor(scx - roi_w / 2.0))))
            ry1 = max(0, min(img_h - roi_h, int(math.floor(scy - roi_h / 2.0))))
            rx2 = min(img_w, rx1 + roi_w)
            ry2 = min(img_h, ry1 + roi_h)
            raw_rois.append((rx1, ry1, rx2, ry2))
    elif scan_corners:
        c_side = max(160, int(min(img_w, img_h) * 0.45))
        c_w = min(img_w, c_side)
        c_h = min(img_h, c_side)
        raw_rois.extend([
            (0, 0, c_w, c_h),
            (max(0, img_w - c_w), 0, img_w, c_h),
            (0, max(0, img_h - c_h), c_w, img_h),
            (max(0, img_w - c_w), max(0, img_h - c_h), img_w, img_h),
        ])
    else:
        return existing_candidates

    # Interior tiles are deliberately overlapping detection windows. Merging
    # them as seed ROIs expands the first tile until it becomes the whole frame,
    # which defeats the high resolution rescue pass for distant heads. Keep the
    # deterministic grid windows independent and only deduplicate exact windows.
    if scan_interior:
        merged_rois = []
        seen_rois: set[tuple[int, int, int, int]] = set()
        for roi in raw_rois:
            r_box = tuple(int(v) for v in roi)
            if r_box in seen_rois:
                continue
            seen_rois.add(r_box)
            merged_rois.append(list(r_box))
    else:
        merged_rois = []
        for roi in raw_rois:
            r_box = list(roi)
            merged_into = None
            for existing in merged_rois:
                iou = compute_iou(r_box, existing)
                ios = compute_ios(r_box, existing)
                if iou > 0.20 or ios > 0.60:
                    merged_into = existing
                    break
            if merged_into is not None:
                merged_into[0] = min(merged_into[0], r_box[0])
                merged_into[1] = min(merged_into[1], r_box[1])
                merged_into[2] = max(merged_into[2], r_box[2])
                merged_into[3] = max(merged_into[3], r_box[3])
            else:
                merged_rois.append(r_box)

    rescued_candidates: list[dict[str, Any]] = []

    for roi_box in merged_rois[:9]:
        rx1, ry1, rx2, ry2 = roi_box
        rw = rx2 - rx1
        rh = ry2 - ry1
        if rw <= 0 or rh <= 0:
            continue

        roi_img = image.crop((rx1, ry1, rx2, ry2))
        if roi_img.mode != "RGB":
            roi_img = roi_img.convert("RGB")

        # Preserve native tile detail for small heads. Ultralytics otherwise
        # downsamples a large rescue tile to 640 before inference.
        tile_imgsz = max(int(imgsz), int(math.ceil(max(rw, rh) / 32.0) * 32))
        pred_res = model.predict(
            roi_img,
            conf=float(confidence),
            imgsz=tile_imgsz,
            rect=False,
            iou=0.7,
            max_det=MAX_HEAD_DETECTIONS,
            device=device,
            verbose=False,
            classes=[0, 1],
        )
        if isinstance(pred_res, (list, tuple)) and len(pred_res) > 0:
            pred = pred_res[0]
        else:
            pred = pred_res

        raw_items = _extract_predictions(pred)
        for raw_box, raw_cls, raw_score in raw_items:
            try:
                cid = int(raw_cls)
                score = float(raw_score)
                coords = [float(v) for v in raw_box]
            except (TypeError, ValueError, OverflowError):
                continue
            if cid not in (0, 1) or not math.isfinite(score) or not (0.0 <= score <= 1.0):
                continue
            if len(coords) != 4 or not all(math.isfinite(v) for v in coords):
                continue
            if coords[2] <= coords[0] or coords[3] <= coords[1]:
                continue

            lx1, ly1, lx2, ly2 = coords
            gx1 = max(0.0, min(float(img_w), lx1 + rx1))
            gy1 = max(0.0, min(float(img_h), ly1 + ry1))
            gx2 = max(0.0, min(float(img_w), lx2 + rx1))
            gy2 = max(0.0, min(float(img_h), ly2 + ry1))
            if gx2 <= gx1 or gy2 <= gy1:
                continue

            dw = gx2 - gx1
            dh = gy2 - gy1
            if min(dw, dh) < min_side:
                continue

            mapped_box = [round(gx1, 2), round(gy1, 2), round(gx2, 2), round(gy2, 2)]

            if _is_screenshot_bar_or_noise(image, mapped_box):
                continue

            # Respect the caller's confidence threshold. Semantic head and
            # industrial-hardhat gates below remain responsible for rejecting
            # weak background/limb candidates; do not hide a second threshold
            # inside the rescue pass.
            if score < float(confidence):
                continue

            matching_existing = None
            is_duplicate_of_strong = False

            for existing in existing_candidates:
                e_box = existing.get("box")
                if not _is_valid_box(e_box):
                    continue
                iou = compute_iou(mapped_box, e_box)
                ios = compute_ios(mapped_box, e_box)
                e_conf = float(existing.get("confidence", 0.0))

                if iou >= 0.40 or (ios >= 0.70 and centers_sufficiently_close(mapped_box, e_box, ratio=0.60)):
                    if e_conf >= float(target_confidence):
                        if isinstance(existing.get("origin"), dict):
                            existing["origin"]["method"] = "small_head_rescue"
                        else:
                            existing["origin"] = {"method": "small_head_rescue"}
                        is_duplicate_of_strong = True
                        break
                    else:
                        matching_existing = existing
                        break

            if is_duplicate_of_strong:
                continue

            provenance = {
                "method": "small_head_rescue",
                "tile_imgsz": tile_imgsz,
                "roi_box": [rx1, ry1, rx2, ry2],
                "high_res_confidence": round(score, 4),
                "original_box": matching_existing.get("box") if matching_existing else None,
                "original_confidence": float(matching_existing.get("confidence")) if matching_existing else None,
                "original_raw_class_id": int(matching_existing.get("rawClassId", matching_existing.get("classId"))) if matching_existing else None,
                "rescued": True,
            }

            rescued_item = {
                "box": mapped_box,
                "classId": cid,
                "rawClassId": cid,
                "confidence": score,
                "rawConfidence": score,
                "label": "hat" if cid == 0 else "person",
                "origin": provenance,
                "provenance": provenance,
                "association": {"source": "small_head_rescue"},
            }

            if matching_existing is not None:
                matching_existing.update(rescued_item)
            else:
                rescued_candidates.append(rescued_item)

    all_candidates = existing_candidates + rescued_candidates
    return merge_head_proposals(
        all_candidates,
        iou_threshold=0.5,
        ios_threshold=0.85,
        ios_center_ratio=0.5,
        min_score=0.0,
        max_det=MAX_HEAD_DETECTIONS,
        **edge_options,
    )


def match_detections_to_ground_truth(
    detections: Sequence[dict[str, Any]],
    ground_truths: Sequence[dict[str, Any]],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Greedy unique matching of detections against case ground truth boxes at IoU threshold."""
    gt_list = [dict(gt) for gt in ground_truths]
    gt_count = len(gt_list)

    def _score(d: dict[str, Any]) -> float:
        c = d.get("confidence", d.get("rawConfidence", 0.0))
        try:
            val = float(c)
            return val if math.isfinite(val) else 0.0
        except (TypeError, ValueError):
            return 0.0

    sorted_indices = sorted(range(len(detections)), key=lambda i: -_score(detections[i]))
    matched_gt: set[int] = set()
    matches: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []

    for det_idx in sorted_indices:
        det = detections[det_idx]
        det_box = det.get("box", [])
        best_iou = 0.0
        best_gt_idx = -1

        for g_idx, gt in enumerate(gt_list):
            if g_idx in matched_gt:
                continue
            iou = compute_iou(det_box, gt.get("box", []))
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_gt_idx = g_idx

        det_cid = det.get("classId")
        if best_gt_idx >= 0:
            matched_gt.add(best_gt_idx)
            gt_cid = gt_list[best_gt_idx].get("classId")
            matches.append({
                "detection_index": det_idx,
                "gt_index": best_gt_idx,
                "iou": round(best_iou, 4),
                "detection_class": det_cid,
                "gt_class": gt_cid,
                "correct_label": (det_cid == gt_cid),
            })
        else:
            unmatched.append({
                "detection_index": det_idx,
                "detection_class": det_cid,
                "box": det_box,
            })

    matched_correct = sum(1 for m in matches if m["correct_label"])
    matched_by_det = {m["detection_index"]: m for m in matches}
    false_hardhat_count = sum(
        1
        for det_idx in sorted_indices
        if detections[det_idx].get("classId") == 0
        and (det_idx not in matched_by_det or matched_by_det[det_idx]["gt_class"] != 0)
    )

    return {
        "gt_count": gt_count,
        "detection_count": len(detections),
        "head_coverage": round(len(matched_gt) / gt_count, 4) if gt_count > 0 else 0.0,
        "matched_correct_labels": matched_correct,
        "matched_incorrect_labels": len(matches) - matched_correct,
        "unmatched_count": len(unmatched),
        "false_hardhat_count": false_hardhat_count,
        "counts": {
            "hat": sum(1 for d in detections if d.get("classId") == 0),
            "person": sum(1 for d in detections if d.get("classId") == 1),
        },
        "matches": matches,
    }
