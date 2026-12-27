"""Fail-closed semantic second-stage helmet verifier using CLIP.

Shared by YOLOv8 and YOLO11 detectors. Evaluates cropped hat detections against
prompt embeddings without modifying raw YOLO detection confidence.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
from PIL import Image

EXPECTED_VERSION = 1
EXPECTED_STATUS = "validated"
EXPECTED_SCORING_PROTOCOL = "clip-category-mean-v1"
EXPECTED_CLIP_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
EXPECTED_SOURCE_REVISION = "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
EXPECTED_CLIP_SIZE = 353976522
DEFAULT_CONFIG_REL = Path("backend") / "verifier" / "config.json"
DEFAULT_BATCH_SIZE = 16

_cache: dict[tuple[str, str, str, tuple[int, int]], HelmetVerifier] = {}
_cache_lock = threading.Lock()


def clear_verifier_cache() -> None:
    """Clear cached HelmetVerifier instances."""
    with _cache_lock:
        _cache.clear()


def stream_sha256(path: Path, chunk_size: int = 65536) -> str:
    """Stream file contents to compute SHA256 without large byte allocations."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _get_clip_module(root: Path) -> Any:
    """Import the official CLIP package bundled at ROOT/.runtime-verifier/clip."""
    runtime_dir = root / ".runtime-verifier"
    if runtime_dir.is_dir() and str(runtime_dir) not in sys.path:
        sys.path.insert(0, str(runtime_dir))
    try:
        import clip
        return clip
    except ImportError as exc:
        raise OSError(f"Failed to import CLIP module from {runtime_dir}: {exc}") from exc


def validate_config(config: dict[str, Any], root: Path) -> tuple[dict[str, Any], Path]:
    """Validate manifest schema and resolve bounded clipWeights path inside root."""
    if not isinstance(config, dict):
        raise ValueError("Config must be a JSON dictionary")

    version = config.get("version")
    if type(version) is not int or version != EXPECTED_VERSION:
        raise ValueError(f"Invalid config version: expected {EXPECTED_VERSION}, got {version!r}")

    status = config.get("status")
    if not isinstance(status, str) or status != EXPECTED_STATUS:
        raise ValueError(f"Invalid config status: expected {EXPECTED_STATUS!r}, got {status!r}")

    scoring_protocol = config.get("scoringProtocol")
    if not isinstance(scoring_protocol, str) or scoring_protocol != EXPECTED_SCORING_PROTOCOL:
        raise ValueError(
            f"Invalid scoringProtocol: expected {EXPECTED_SCORING_PROTOCOL!r}, got {scoring_protocol!r}"
        )

    source_rev = config.get("sourceRevision")
    if not isinstance(source_rev, str) or source_rev != EXPECTED_SOURCE_REVISION:
        raise ValueError(
            f"Invalid sourceRevision: expected {EXPECTED_SOURCE_REVISION!r}, got {source_rev!r}"
        )

    clip_sha = config.get("clipSha256")
    if not isinstance(clip_sha, str) or clip_sha.lower() != EXPECTED_CLIP_SHA256.lower():
        raise ValueError(
            f"Invalid clipSha256: expected {EXPECTED_CLIP_SHA256!r}, got {clip_sha!r}"
        )

    clip_weights = config.get("clipWeights")
    if not isinstance(clip_weights, str) or not clip_weights.strip():
        raise ValueError("clipWeights must be a non-empty relative path string")

    weights_rel = Path(clip_weights)
    if weights_rel.is_absolute():
        raise ValueError(f"clipWeights must be a relative path: {clip_weights}")

    resolved_root = root.resolve()
    resolved_weights = (root / weights_rel).resolve()
    try:
        resolved_weights.relative_to(resolved_root)
    except ValueError:
        raise ValueError(f"clipWeights path escapes root directory: {clip_weights}")

    positive_prompts = config.get("positivePrompts")
    if not isinstance(positive_prompts, list) or len(positive_prompts) == 0:
        raise ValueError("positivePrompts must be a non-empty list of strings")
    for idx, prompt in enumerate(positive_prompts):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"positivePrompts[{idx}] must be a non-empty string")

    negative_prompts = config.get("negativePrompts")
    if not isinstance(negative_prompts, dict) or len(negative_prompts) == 0:
        raise ValueError(
            "negativePrompts must be a non-empty dictionary mapping categories to prompt lists"
        )
    validated_negative: dict[str, list[str]] = {}
    for cat, prompts in negative_prompts.items():
        if not isinstance(cat, str) or not cat.strip():
            raise ValueError(
                f"negativePrompts category key must be a non-empty string, got {cat!r}"
            )
        if not isinstance(prompts, list) or len(prompts) == 0:
            raise ValueError(f"negativePrompts[{cat!r}] must be a non-empty list of strings")
        validated_cat_prompts: list[str] = []
        for idx, prompt in enumerate(prompts):
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"negativePrompts[{cat!r}][{idx}] must be a non-empty string")
            validated_cat_prompts.append(prompt)
        validated_negative[cat] = validated_cat_prompts

    category_thresholds = config.get("negativeCategoryThresholds", {})
    if not isinstance(category_thresholds, dict):
        raise ValueError("negativeCategoryThresholds must be a category-to-margin dictionary")
    validated_category_thresholds = {}
    for category, margin in category_thresholds.items():
        if category not in validated_negative:
            raise ValueError(f"Unknown negativeCategoryThresholds category: {category!r}")
        if type(margin) not in (int, float) or not math.isfinite(margin) or not -2 <= margin <= 2:
            raise ValueError("negativeCategoryThresholds values must be finite numbers in [-2, 2]")
        validated_category_thresholds[category] = float(margin)

    threshold = config.get("threshold")
    if (
        type(threshold) not in (int, float)
        or not math.isfinite(threshold)
        or not (-2.0 <= threshold <= 2.0)
    ):
        raise ValueError(f"threshold must be a finite float in [-2.0, 2.0], got {threshold!r}")

    crop_expansion = config.get("cropExpansion")
    if (
        type(crop_expansion) not in (int, float)
        or not math.isfinite(crop_expansion)
        or not (0.0 <= crop_expansion <= 0.5)
    ):
        raise ValueError(
            f"cropExpansion must be a finite float in [0.0, 0.5], got {crop_expansion!r}"
        )

    min_side = config.get("minSide")
    if type(min_side) is not int or min_side < 1:
        raise ValueError(f"minSide must be an integer >= 1, got {min_side!r}")

    min_pos_cos = config.get("minPositiveCosine")
    if min_pos_cos is not None:
        if (
            type(min_pos_cos) not in (int, float)
            or isinstance(min_pos_cos, bool)
            or not math.isfinite(min_pos_cos)
            or not (-1.0 <= float(min_pos_cos) <= 1.0)
        ):
            raise ValueError(
                f"minPositiveCosine must be a finite float in [-1.0, 1.0], got {min_pos_cos!r}"
            )
        validated_min_pos_cos: float | None = float(min_pos_cos)
    else:
        validated_min_pos_cos = None

    scene_gate = config.get("sceneGate")
    if scene_gate is not None:
        if not isinstance(scene_gate, dict):
            raise ValueError("sceneGate must be a dictionary")
        sg_cat = scene_gate.get("category")
        if not isinstance(sg_cat, str) or not sg_cat.strip():
            raise ValueError("sceneGate category must be a non-empty string")
        if sg_cat not in validated_negative:
            raise ValueError(f"Unknown sceneGate category: {sg_cat!r}")
        sg_thresh = scene_gate.get("threshold")
        if (
            type(sg_thresh) not in (int, float)
            or isinstance(sg_thresh, bool)
            or not math.isfinite(sg_thresh)
            or not (-2.0 <= float(sg_thresh) <= 2.0)
        ):
            raise ValueError(
                f"sceneGate threshold must be a finite float in [-2.0, 2.0], got {sg_thresh!r}"
            )
        sg_rationale = scene_gate.get("rationale")
        if sg_rationale is not None and not isinstance(sg_rationale, str):
            raise ValueError("sceneGate rationale must be a string")
        validated_scene_gate: dict[str, Any] | None = {
            "category": sg_cat,
            "threshold": float(sg_thresh),
        }
        if sg_rationale is not None:
            validated_scene_gate["rationale"] = sg_rationale
    else:
        validated_scene_gate = None

    validated = dict(config)
    validated["scoringProtocol"] = EXPECTED_SCORING_PROTOCOL
    validated["threshold"] = float(threshold)
    validated["cropExpansion"] = float(crop_expansion)
    validated["minSide"] = int(min_side)
    validated["positivePrompts"] = list(positive_prompts)
    validated["negativePrompts"] = validated_negative
    validated["negativeCategoryThresholds"] = validated_category_thresholds
    validated["minPositiveCosine"] = validated_min_pos_cos
    if validated_scene_gate is not None:
        validated["sceneGate"] = validated_scene_gate

    return validated, resolved_weights


class HelmetVerifier:
    """Semantic second-stage helmet verifier based on CLIP."""

    def __init__(
        self,
        model: Any,
        preprocess: Callable[[Image.Image], torch.Tensor],
        config: dict[str, Any],
        weights_sha256: str,
        device: str = "cpu",
        tokenize_fn: Callable[[Sequence[str]], torch.Tensor] | None = None,
    ) -> None:
        self._model = model
        self._preprocess = preprocess
        self._config = copy.deepcopy(config)
        self._weights_sha256 = str(weights_sha256)
        self._device = device
        self._lock = threading.Lock()

        self.threshold: float = float(config["threshold"])
        self.crop_expansion: float = float(config["cropExpansion"])
        self.min_side: int = int(config["minSide"])
        self.source_revision: str = str(config["sourceRevision"])
        self.clip_sha256: str = str(config["clipSha256"])
        self.scoring_protocol: str = str(
            config.get("scoringProtocol", EXPECTED_SCORING_PROTOCOL)
        )
        self.positive_prompts: list[str] = list(config["positivePrompts"])
        self.negative_prompts: dict[str, list[str]] = {
            cat: list(prompts) for cat, prompts in config["negativePrompts"].items()
        }
        self.negative_categories: list[str] = list(self.negative_prompts.keys())
        self.category_thresholds = dict(config.get("negativeCategoryThresholds", {}))
        min_pos_cos = config.get("minPositiveCosine")
        self.min_positive_cosine: float | None = (
            float(min_pos_cos) if min_pos_cos is not None else None
        )
        sg = config.get("sceneGate")
        self.scene_gate: dict[str, Any] | None = (
            copy.deepcopy(sg) if isinstance(sg, dict) else None
        )

        if tokenize_fn is None:
            import clip
            tokenize_fn = clip.tokenize
        self._tokenize_fn = tokenize_fn

        self._init_text_prototypes()

    def _init_text_prototypes(self) -> None:
        """Encode prompts once on initialization with normalization and category prototypes."""
        try:
            with torch.inference_mode():
                # Positive prompts: cast float, normalize each, compute mean vector, normalize mean vector
                pos_tokens = self._tokenize_fn(self.positive_prompts)
                if isinstance(pos_tokens, torch.Tensor):
                    pos_tokens = pos_tokens.to(self._device)
                pos_embeds = self._model.encode_text(pos_tokens).float()
                if not torch.all(torch.isfinite(pos_embeds)):
                    raise RuntimeError("CLIP text encoding produced non-finite features for positive prompts")

                pos_norms = pos_embeds.norm(dim=-1, keepdim=True)
                if torch.any(pos_norms == 0) or not torch.all(torch.isfinite(pos_norms)):
                    raise RuntimeError("Positive prompt embeddings have zero or non-finite norm")
                norm_pos = pos_embeds / pos_norms

                mean_pos = norm_pos.mean(dim=0, keepdim=True)
                mean_norm = mean_pos.norm(dim=-1, keepdim=True)
                if torch.any(mean_norm == 0) or not torch.all(torch.isfinite(mean_norm)):
                    raise RuntimeError("Positive prototype mean has zero or non-finite norm")
                self._prototype = (mean_pos / mean_norm).to(self._device)

                # Negative prompts: dict category -> list of prompts
                # Encode each negative prompt normalized, mean PER CATEGORY, normalize category mean
                neg_proto_list: list[torch.Tensor] = []
                for cat in self.negative_categories:
                    cat_prompts = self.negative_prompts[cat]
                    cat_tokens = self._tokenize_fn(cat_prompts)
                    if isinstance(cat_tokens, torch.Tensor):
                        cat_tokens = cat_tokens.to(self._device)
                    cat_embeds = self._model.encode_text(cat_tokens).float()
                    if not torch.all(torch.isfinite(cat_embeds)):
                        raise RuntimeError(
                            f"CLIP text encoding produced non-finite features for negative category '{cat}'"
                        )

                    cat_norms = cat_embeds.norm(dim=-1, keepdim=True)
                    if torch.any(cat_norms == 0) or not torch.all(torch.isfinite(cat_norms)):
                        raise RuntimeError(
                            f"Negative category '{cat}' prompt embeddings have zero or non-finite norm"
                        )
                    norm_cat = cat_embeds / cat_norms

                    mean_cat = norm_cat.mean(dim=0, keepdim=True)
                    mean_cat_norm = mean_cat.norm(dim=-1, keepdim=True)
                    if torch.any(mean_cat_norm == 0) or not torch.all(torch.isfinite(mean_cat_norm)):
                        raise RuntimeError(
                            f"Negative prototype mean for category '{cat}' has zero or non-finite norm"
                        )
                    proto_cat = mean_cat / mean_cat_norm
                    neg_proto_list.append(proto_cat)

                self._neg_prototypes = torch.cat(neg_proto_list, dim=0).to(self._device)
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Failed to encode text prompts: {exc}") from exc

    def verification_info(self) -> dict[str, Any]:
        """Expose lightweight status information without exposing paths or prompt secrets."""
        return {
            "method": "clip",
            "ready": True,
            "threshold": self.threshold,
            "minSide": self.min_side,
            "sourceRevision": self.source_revision,
            "weightsSha256": self.clip_sha256,
            "scoringProtocol": self.scoring_protocol,
            "decisionRule": (
                "margin-and-positive-floor-v1"
                if self.min_positive_cosine is not None
                else "margin-only-v1"
            ),
            "minPositiveCosine": self.min_positive_cosine,
            **({"negativeCategoryThresholds": dict(self.category_thresholds)} if self.category_thresholds else {}),
            **({"sceneGate": copy.deepcopy(self.scene_gate)} if self.scene_gate is not None else {}),
        }

    def scene_category_margin(self, picture: Image.Image, category: str) -> float:
        """Compute full-image positive prototype cosine minus selected negative category cosine.

        Encodes the full image once without mutating any detections or state.
        Fails closed with ValueError on invalid input or RuntimeError on encoder/math failure.
        """
        if picture is None or not hasattr(picture, "width") or not hasattr(picture, "height"):
            raise ValueError("picture must be a valid PIL Image")
        pic_w, pic_h = picture.width, picture.height
        if pic_w <= 0 or pic_h <= 0:
            raise ValueError("Image dimensions must be positive")
        if not isinstance(category, str) or not category.strip():
            raise ValueError("category must be a non-empty string")
        if category not in self.negative_categories:
            raise ValueError(f"Unknown negative category: {category!r}")

        cat_idx = self.negative_categories.index(category)
        crop_img = picture if picture.mode == "RGB" else picture.convert("RGB")

        try:
            with self._lock, torch.inference_mode():
                batch_tensor = torch.stack([self._preprocess(crop_img)]).to(self._device)
                feats = self._model.encode_image(batch_tensor).float()
                if not torch.all(torch.isfinite(feats)):
                    raise RuntimeError("CLIP image encoding produced non-finite features")

                norms = feats.norm(dim=-1, keepdim=True)
                if torch.any(norms == 0) or not torch.all(torch.isfinite(norms)):
                    raise RuntimeError("CLIP image feature norm is zero or non-finite")
                norm_feats = feats / norms
                if not torch.all(torch.isfinite(norm_feats)):
                    raise RuntimeError("Normalized CLIP image features contain non-finite values")

                pos_cos = torch.matmul(norm_feats, self._prototype.t()).squeeze(-1)
                cat_proto = self._neg_prototypes[cat_idx : cat_idx + 1]
                neg_cos = torch.matmul(norm_feats, cat_proto.t()).squeeze(-1)
                margin = pos_cos - neg_cos

                if not (
                    torch.all(torch.isfinite(pos_cos))
                    and torch.all(torch.isfinite(neg_cos))
                    and torch.all(torch.isfinite(margin))
                ):
                    raise RuntimeError("Cosine similarity computation yielded non-finite values")

                val = float(margin.item())
                if not math.isfinite(val):
                    raise RuntimeError("Computed scene margin is non-finite")
                return val
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"CLIP image encoding failed: {exc}") from exc

    def _make_uncertain(self, raw_det: dict[str, Any], reason: str) -> dict[str, Any]:
        """Construct rejected detection dict preserving raw confidence and box."""
        item = copy.deepcopy(raw_det)
        item["classId"] = 2
        item["label"] = "uncertain"
        item["rawClassId"] = 0
        item["verification"] = {
            "status": "uncertain",
            "reason": reason,
            "margin": None,
            "positiveCosine": None,
            "negativeCosine": None,
            "method": "clip",
            "threshold": self.threshold,
            "minPositiveCosine": self.min_positive_cosine,
        }
        return item

    def verify(
        self,
        picture: Image.Image,
        detections: list[dict[str, Any]],
        allow_small_heads: bool = False,
    ) -> list[dict[str, Any]]:
        """Verify helmet detections against CLIP prototype and negative prompts.

        Returns a brand new list and never mutates input detections.
        """
        if picture is None or not hasattr(picture, "width") or not hasattr(picture, "height"):
            raise ValueError("picture must be a valid PIL Image")
        if not isinstance(detections, list):
            raise ValueError("detections must be a list")

        pic_w, pic_h = picture.width, picture.height
        if pic_w <= 0 or pic_h <= 0:
            raise ValueError("Image dimensions must be positive")

        results: list[dict[str, Any] | None] = []
        valid_hat_indices: list[int] = []
        valid_hat_crops: list[Image.Image] = []
        raw_hat_dets: list[dict[str, Any]] = []

        for det in detections:
            if not isinstance(det, dict):
                raise ValueError("Each detection must be a dictionary")
            if "classId" not in det:
                raise ValueError("Detection missing required 'classId' field")

            raw_class_id = det["classId"]
            if raw_class_id not in (0, 1):
                raise ValueError(f"Unknown raw classId: {raw_class_id}")

            if raw_class_id == 1:
                # Person class 1: copy unchanged
                results.append(copy.deepcopy(det))
                continue

            # Hat class 0: validate coordinates and bounds
            box = det.get("box")
            if (
                not isinstance(box, (list, tuple))
                or len(box) != 4
                or not all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                    for v in box
                )
            ):
                results.append(self._make_uncertain(det, reason="invalid_box"))
                continue

            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            if x2 <= x1 or y2 <= y1:
                results.append(self._make_uncertain(det, reason="invalid_box"))
                continue

            # Original clipped box within picture bounds
            c_x1 = max(0.0, min(float(pic_w), x1))
            c_y1 = max(0.0, min(float(pic_h), y1))
            c_x2 = max(0.0, min(float(pic_w), x2))
            c_y2 = max(0.0, min(float(pic_h), y2))

            orig_w = c_x2 - c_x1
            orig_h = c_y2 - c_y1

            if orig_w <= 0.0 or orig_h <= 0.0:
                results.append(self._make_uncertain(det, reason="invalid_box"))
                continue

            # Shorter side check against minSide
            cand_side = min(orig_w, orig_h)
            eff_min_side = self.min_side
            if allow_small_heads:
                conf_val = det.get("confidence")
                if conf_val is None:
                    conf_val = det.get("rawConfidence")
                try:
                    conf_f = float(conf_val)
                except (TypeError, ValueError):
                    conf_f = float("-inf")
                raw_cls = det.get("rawClassId", det.get("classId"))
                has_origin_or_rescue = (
                    (isinstance(det.get("rescue"), dict) and bool(det["rescue"]))
                    or (isinstance(det.get("origin"), dict) and bool(det["origin"]))
                    or (
                        isinstance(det.get("classification"), dict)
                        and (
                            bool(det["classification"].get("smallHeadProfileSha256"))
                            or det["classification"].get("contextRule") in {
                                "native-small-head-maximum-context",
                                "small-head-verifier-candidate",
                                "small-head-maximum-hardhat-probability",
                                "small-head-detector-semantic-veto",
                            }
                        )
                    )
                    or (
                        isinstance(det.get("association"), dict)
                        and (
                            (isinstance(det["association"].get("rescue"), dict) and bool(det["association"]["rescue"]))
                            or (isinstance(det["association"].get("origin"), dict) and bool(det["association"]["origin"]))
                            or det["association"].get("source") == "small_head_rescue"
                            or (
                                isinstance(det["association"].get("candidate"), dict)
                                and (
                                    (isinstance(det["association"]["candidate"].get("rescue"), dict) and bool(det["association"]["candidate"]["rescue"]))
                                    or (isinstance(det["association"]["candidate"].get("origin"), dict) and bool(det["association"]["candidate"]["origin"]))
                                    or det["association"]["candidate"].get("association", {}).get("source") == "small_head_rescue"
                                )
                            )
                        )
                    )
                )
                is_small_candidate = (
                    det.get("classId") == 0
                    and raw_cls == 0
                    and math.isfinite(conf_f)
                    and conf_f >= 0.05
                    and has_origin_or_rescue
                    and 8.0 <= cand_side
                )
                if is_small_candidate:
                    eff_min_side = 8

            if orig_w < eff_min_side or orig_h < eff_min_side:
                results.append(self._make_uncertain(det, reason="small_region"))
                continue

            # Reuse the classifier's crop; do not focus an already focused head
            # again or alter the calibrated baseline crop policy.
            fc_box = [c_x1, c_y1, c_x2, c_y2]
            classification = det.get("classification")
            if isinstance(classification, dict) and classification.get("cropStrategy") == "large-upper-body-head-focus":
                focused = classification.get("focusedBox")
                if focused is None and isinstance(classification.get("sourceBox"), (list, tuple)):
                    from backend.head_cascade import _classification_box
                    focused = _classification_box(classification["sourceBox"], pic_w, pic_h, {"crop_large_upper_body": True})
                if isinstance(focused, (list, tuple)) and len(focused) == 4:
                    if all(type(v) in (int, float) and math.isfinite(v) for v in focused) and focused[2] > focused[0] and focused[3] > focused[1]:
                        fc_box = focused
            fc_x1, fc_y1, fc_x2, fc_y2 = float(fc_box[0]), float(fc_box[1]), float(fc_box[2]), float(fc_box[3])
            fc_w = max(0.0, fc_x2 - fc_x1)
            fc_h = max(0.0, fc_y2 - fc_y1)

            # Crop expansion on each side: floor left/top, ceil right/bottom, clamped to bounds
            expansion = self.crop_expansion
            origin = det.get("origin")
            if allow_small_heads and cand_side < self.min_side and isinstance(origin, dict) and origin.get("region"):
                expansion = max(expansion, 0.25)
            exp_w = expansion * fc_w
            exp_h = expansion * fc_h
            crop_x1 = max(0, int(math.floor(fc_x1 - exp_w)))
            crop_y1 = max(0, int(math.floor(fc_y1 - exp_h)))
            crop_x2 = min(pic_w, int(math.ceil(fc_x2 + exp_w)))
            crop_y2 = min(pic_h, int(math.ceil(fc_y2 + exp_h)))

            if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
                results.append(self._make_uncertain(det, reason="invalid_box"))
                continue

            crop_img = picture.crop((crop_x1, crop_y1, crop_x2, crop_y2))
            if crop_img.mode != "RGB":
                crop_img = crop_img.convert("RGB")

            results.append(None)
            valid_hat_indices.append(len(results) - 1)
            valid_hat_crops.append(crop_img)
            raw_hat_dets.append(det)

        if valid_hat_crops:
            all_feats: list[torch.Tensor] = []
            try:
                with self._lock, torch.inference_mode():
                    for chunk_start in range(0, len(valid_hat_crops), DEFAULT_BATCH_SIZE):
                        chunk = valid_hat_crops[chunk_start : chunk_start + DEFAULT_BATCH_SIZE]
                        batch_tensor = torch.stack([self._preprocess(c) for c in chunk]).to(
                            self._device
                        )
                        feats = self._model.encode_image(batch_tensor).float()
                        if not torch.all(torch.isfinite(feats)):
                            raise RuntimeError(
                                "CLIP image encoding produced non-finite features"
                            )
                        all_feats.append(feats)

                    cat_feats = torch.cat(all_feats, dim=0).float()
                    norms = cat_feats.norm(dim=-1, keepdim=True)
                    if torch.any(norms == 0) or not torch.all(torch.isfinite(norms)):
                        raise RuntimeError("CLIP image feature norm is zero or non-finite")
                    norm_feats = cat_feats / norms
                    if not torch.all(torch.isfinite(norm_feats)):
                        raise RuntimeError(
                            "Normalized CLIP image features contain non-finite values"
                        )

                    # Cosine similarities
                    pos_cos = torch.matmul(norm_feats, self._prototype.t()).squeeze(-1)
                    neg_cos_all = torch.matmul(norm_feats, self._neg_prototypes.t())
                    neg_cos, neg_indices = torch.max(neg_cos_all, dim=-1)
                    margins = pos_cos - neg_cos

                    if not (
                        torch.all(torch.isfinite(pos_cos))
                        and torch.all(torch.isfinite(neg_cos))
                        and torch.all(torch.isfinite(margins))
                    ):
                        raise RuntimeError(
                            "Cosine similarity computation yielded non-finite values"
                        )
            except RuntimeError:
                raise
            except Exception as exc:
                raise RuntimeError(f"CLIP image encoding failed: {exc}") from exc

            for idx in range(len(valid_hat_crops)):
                target_idx = valid_hat_indices[idx]
                raw_det = raw_hat_dets[idx]
                m_val = float(margins[idx].item())
                p_val = float(pos_cos[idx].item())
                n_val = float(neg_cos[idx].item())
                category_margins = {
                    category: p_val - float(neg_cos_all[idx, self.negative_categories.index(category)].item())
                    for category in self.category_thresholds
                }
                failed_categories = [
                    category for category, margin in category_margins.items()
                    if margin < self.category_thresholds[category]
                ]
                category_evidence = {
                    "negativeCategory": self.negative_categories[int(neg_indices[idx].item())],
                    "categoryMargins": category_margins,
                    "categoryThresholds": dict(self.category_thresholds),
                    "rejectedCategories": failed_categories,
                }

                is_verified = not failed_categories and (m_val >= self.threshold) and (
                    self.min_positive_cosine is None or p_val >= self.min_positive_cosine
                )

                if is_verified:
                    item = copy.deepcopy(raw_det)
                    item["classId"] = 0
                    item["label"] = "hat"
                    item["verification"] = {
                        "status": "verified",
                        "margin": m_val,
                        "positiveCosine": p_val,
                        "negativeCosine": n_val,
                        "method": "clip",
                        "threshold": self.threshold,
                        "minPositiveCosine": self.min_positive_cosine,
                        **category_evidence,
                    }
                    results[target_idx] = item
                else:
                    item = copy.deepcopy(raw_det)
                    item["classId"] = 2
                    item["label"] = "uncertain"
                    item["rawClassId"] = 0
                    reason = "non_industrial_helmet" if failed_categories else (
                        "insufficient_helmet_evidence"
                        if (self.min_positive_cosine is not None and p_val < self.min_positive_cosine)
                        else "non_helmet_or_ambiguous"
                    )
                    item["verification"] = {
                        "status": "uncertain",
                        "reason": reason,
                        "margin": m_val,
                        "positiveCosine": p_val,
                        "negativeCosine": n_val,
                        "method": "clip",
                        "threshold": self.threshold,
                        "minPositiveCosine": self.min_positive_cosine,
                        **category_evidence,
                    }
                    results[target_idx] = item

        return [r for r in results if r is not None]

    def verify_small_heads(
        self, picture: Image.Image, detections: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Verify helmet detections allowing small-head candidates in [8, 16) px."""
        return self.verify(picture, detections, allow_small_heads=True)


def load_verifier(
    root: Path,
    config_path: Path | None = None,
    *,
    _clip_loader: Any = None,
) -> HelmetVerifier:
    """Load and cache HelmetVerifier based on config bytes hash and weights stat.

    Raises clear ValueError or OSError if configuration or weights are missing,
    malformed, unvalidated, or have hash mismatches. Never falls back silently.
    """
    root = Path(root).resolve()
    if config_path is None:
        cfg_file = (root / DEFAULT_CONFIG_REL).resolve()
    else:
        cfg_file = Path(config_path)
        if not cfg_file.is_absolute():
            cfg_file = (root / cfg_file).resolve()
        else:
            cfg_file = cfg_file.resolve()

    if not cfg_file.is_file():
        raise OSError(f"Verifier config file not found: {cfg_file}")

    try:
        config_bytes = cfg_file.read_bytes()
    except OSError as exc:
        raise OSError(f"Failed to read verifier config file: {exc}") from exc

    config_hash = hashlib.sha256(config_bytes).hexdigest()

    try:
        config_dict = json.loads(config_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Malformed verifier config JSON in {cfg_file}: {exc}") from exc

    # Always validate the incoming config first so malformed or invalid configs
    # never return stale cached instances.
    validated_config, resolved_weights = validate_config(config_dict, root)

    if not resolved_weights.is_file():
        raise OSError(f"CLIP weights file not found: {resolved_weights}")

    weights_stat = resolved_weights.stat()
    weights_stat_key = (weights_stat.st_size, weights_stat.st_mtime_ns)
    cache_key = (str(cfg_file), config_hash, str(resolved_weights), weights_stat_key)

    with _cache_lock:
        if cache_key in _cache:
            return _cache[cache_key]

    if weights_stat.st_size != EXPECTED_CLIP_SIZE:
        raise ValueError(
            f"CLIP weights size mismatch: expected {EXPECTED_CLIP_SIZE} bytes, "
            f"got {weights_stat.st_size} bytes"
        )

    actual_sha = stream_sha256(resolved_weights)
    if actual_sha.lower() != EXPECTED_CLIP_SHA256.lower():
        raise ValueError(
            f"CLIP weights SHA256 mismatch: expected {EXPECTED_CLIP_SHA256}, got {actual_sha}"
        )

    if _clip_loader is not None:
        model, preprocess = _clip_loader(str(resolved_weights), device="cpu", jit=False)
        tokenize_fn = getattr(model, "tokenize", None)
    else:
        clip_module = _get_clip_module(root)
        model, preprocess = clip_module.load(str(resolved_weights), device="cpu", jit=False)
        tokenize_fn = clip_module.tokenize

    verifier = HelmetVerifier(
        model=model,
        preprocess=preprocess,
        config=validated_config,
        weights_sha256=actual_sha,
        device="cpu",
        tokenize_fn=tokenize_fn,
    )

    with _cache_lock:
        _cache[cache_key] = verifier

    return verifier
