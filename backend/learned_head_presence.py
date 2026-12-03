"""Validated head/background crop classifier; never changes detector confidence."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from PIL import Image

from backend.head_presence import normalize_features
from backend.supervised_head import predict_prob, sanitize_box

ROOT = Path(__file__).resolve().parents[1]
MAX_STATE_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB


def _is_valid_hex64(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, str) or len(val) != 64:
        return False
    return all(c in "0123456789abcdef" for c in val.lower())


def _load_context_profile(profile: dict[str, Any], path: Path, encoder_sha: str) -> dict[str, Any]:
    """Validate and load weights for opt-in protocol 'head-presence-context-mlp-clip-v1'."""
    prof_encoder = profile.get("encoderSha256")
    if not _is_valid_hex64(encoder_sha) or not _is_valid_hex64(prof_encoder) or prof_encoder.lower() != encoder_sha.lower():
        raise ValueError("Head-presence profile/encoder mismatch or invalid encoderSha256")

    # Manifest digests if present
    for m_key in ("manifestSha256", "cropManifestSha256"):
        m_val = profile.get(m_key)
        if not _is_valid_hex64(m_val):
            raise ValueError(f"Invalid {m_key} hex digest in profile")

    # Eligibility and threshold validation
    if profile.get("eligible") is not True:
        raise ValueError("Head-presence profile is not marked eligible")

    threshold = profile.get("threshold")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not (0.0 < float(threshold) < 1.0)
    ):
        raise ValueError(f"Invalid threshold in profile: {threshold!r}")

    # contextExpansion must be strictly 0.5
    ctx_exp = profile.get("contextExpansion")
    if (
        isinstance(ctx_exp, bool)
        or not isinstance(ctx_exp, (int, float))
        or not math.isfinite(ctx_exp)
        or float(ctx_exp) != 0.5
    ):
        raise ValueError(f"contextExpansion must be 0.5, got {ctx_exp!r}")

    # featurePolicy
    if profile.get("featurePolicy") != "unit-tight-unit-context-concat":
        raise ValueError(f"Invalid featurePolicy: {profile.get('featurePolicy')!r}")

    # architecture
    arch = profile.get("architecture")
    expected_arch = {"input": 1024, "hidden": 64, "output": 1}
    if (not isinstance(arch, dict) or arch != expected_arch
            or any(type(v) is not int for v in arch.values())):
        raise ValueError(f"architecture must be {expected_arch}, got {arch!r}")

    # candidateVal crop admission metrics
    c_val = profile.get("candidateVal")
    if not isinstance(c_val, dict):
        raise ValueError("Missing candidateVal metrics dict in profile")

    required_metric_keys = (
        "headRecall",
        "class0_precision",
        "class0_recall",
        "class1_precision",
        "class1_recall",
    )
    for mk in required_metric_keys:
        mv = c_val.get(mk)
        if (
            isinstance(mv, bool)
            or not isinstance(mv, (int, float))
            or not math.isfinite(mv)
            or not (0.0 <= float(mv) <= 1.0)
        ):
            raise ValueError(f"Invalid candidateVal metric '{mk}': {mv!r}")

    if float(c_val["headRecall"]) < 0.98:
        raise ValueError(f"headRecall {c_val['headRecall']} < 0.98 admission threshold")
    if c_val['headRecall'] != c_val['class0_recall']:
        raise ValueError('headRecall and class0_recall must agree')
    for mk in ("class0_precision", "class0_recall", "class1_precision", "class1_recall"):
        if float(c_val[mk]) < 0.93:
            raise ValueError(f"{mk} {c_val[mk]} < 0.93 admission threshold")

    # State file resolution relative to ROOT
    state_rel = profile.get("statePath")
    if not isinstance(state_rel, str) or not state_rel.strip():
        raise ValueError("Invalid statePath in profile")

    rel_p = Path(state_rel)
    if rel_p.is_absolute() or rel_p.drive or rel_p.root or ".." in rel_p.parts:
        raise ValueError("statePath must be a relative path without traversal")

    state_path = (ROOT / rel_p).resolve()
    try:
        state_path.relative_to(ROOT)
    except ValueError:
        raise ValueError("statePath escapes project ROOT")

    if not state_path.is_file():
        raise FileNotFoundError(f"Model state file not found: {state_path}")

    st_size = state_path.stat().st_size
    if st_size > MAX_STATE_FILE_BYTES:
        raise ValueError(f"State file exceeds {MAX_STATE_FILE_BYTES} bytes limit (size={st_size})")

    state_sha = profile.get("stateSha256")
    if not _is_valid_hex64(state_sha):
        raise ValueError("Invalid stateSha256 in profile")

    raw_state_bytes = state_path.read_bytes()
    if len(raw_state_bytes) > MAX_STATE_FILE_BYTES:
        raise ValueError('State file grew beyond the size limit')
    actual_state_sha = hashlib.sha256(raw_state_bytes).hexdigest().lower()
    if actual_state_sha != state_sha.lower():
        raise ValueError(f"State SHA mismatch: actual {actual_state_sha} != expected {state_sha}")

    try:
        loaded_state = torch.load(io.BytesIO(raw_state_bytes), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Failed to load state dict from {state_path}: {exc}") from exc
    if hashlib.sha256(state_path.read_bytes()).hexdigest() != actual_state_sha:
        raise ValueError('State file changed during loading')

    # Validate state keys and tensor shapes
    expected_shapes = {
        "net.0.weight": (64, 1024),
        "net.0.bias": (64,),
        "net.3.weight": (1, 64),
        "net.3.bias": (1,),
    }
    if not isinstance(loaded_state, dict) or set(loaded_state.keys()) != set(expected_shapes.keys()):
        raise ValueError(f"State dict keys mismatch: {list(loaded_state.keys()) if isinstance(loaded_state, dict) else type(loaded_state)}")

    clean_state: dict[str, torch.Tensor] = {}
    for sk, shape in expected_shapes.items():
        ten = loaded_state[sk]
        if not isinstance(ten, torch.Tensor):
            raise ValueError(f"State tensor '{sk}' must be torch.Tensor")
        if not ten.dtype.is_floating_point:
            raise ValueError(f"State tensor '{sk}' must be floating point, got {ten.dtype}")
        if tuple(ten.shape) != shape:
            raise ValueError(f"State tensor '{sk}' shape mismatch: got {tuple(ten.shape)}, expected {shape}")
        if not torch.all(torch.isfinite(ten)):
            raise ValueError(f"State tensor '{sk}' contains non-finite values")
        clean_state[sk] = ten.float().cpu()

    out_profile = copy.deepcopy(profile)
    out_profile["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    out_profile["loaded_state"] = clean_state
    return out_profile


def load_profile(path: Path | str, encoder_sha: str) -> dict[str, Any]:
    """Load and validate head-presence profile.

    Supports legacy logistic profile ('head-presence-logistic-clip-v1') and
    opt-in context MLP profile ('head-presence-context-mlp-clip-v1').
    """
    resolved_path = Path(path).resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Profile file not found: {resolved_path}")

    profile = json.loads(resolved_path.read_text(encoding="utf-8"))
    if not isinstance(profile, dict):
        raise ValueError("Profile content must be a JSON object")

    protocol = profile.get("protocol")
    if protocol == "head-presence-context-mlp-clip-v1":
        return _load_context_profile(profile, resolved_path, encoder_sha)

    # Legacy logistic protocol exact validation
    if protocol != "head-presence-logistic-clip-v1" or profile.get("encoderSha256") != encoder_sha:
        raise ValueError("Head-presence profile/encoder mismatch")
    weights = profile.get("coefficients")
    if not isinstance(weights, list) or len(weights) != 512:
        raise ValueError("Invalid head-presence feature dimensions")
    for value in weights + [profile.get("bias"), profile.get("threshold")]:
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Invalid head-presence coefficient or threshold")
    if not 0 < profile["threshold"] < 1 or profile.get("eligible") is not True:
        raise ValueError("Head-presence profile did not pass validation admission")
    profile["sha256"] = hashlib.sha256(resolved_path.read_bytes()).hexdigest()
    return profile


def _filter_context_regions(
    image: Image.Image,
    proposals: Sequence[dict[str, Any]],
    encoder: Any,
    preprocess: Any,
    profile: dict[str, Any],
    device: str = "cpu",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter candidate proposals using opt-in 1024D paired MLP context model."""
    img_w, img_h = image.width, image.height
    valid_entries: list[tuple[dict[str, Any], Any, Any]] = []

    for proposal in proposals:
        if not isinstance(proposal, dict):
            continue
        tight_box = sanitize_box(proposal.get("box"), img_w, img_h, min_side=1, crop_expansion=0)
        if tight_box is None:
            continue

        cx1, cy1, cx2, cy2 = (int(tight_box[0]), int(tight_box[1]), int(tight_box[2]), int(tight_box[3]))
        orig_w = cx2 - cx1
        orig_h = cy2 - cy1
        exp_w = int(math.ceil(0.50 * orig_w))
        exp_h = int(math.ceil(0.50 * orig_h))

        ctx_x1 = max(0, cx1 - exp_w)
        ctx_y1 = max(0, cy1 - exp_h)
        ctx_x2 = min(img_w, cx2 + exp_w)
        ctx_y2 = min(img_h, cy2 + exp_h)

        if ctx_x2 <= ctx_x1 or ctx_y2 <= ctx_y1:
            continue

        tight_crop = image.crop((cx1, cy1, cx2, cy2)).convert("RGB")
        ctx_crop = image.crop((ctx_x1, ctx_y1, ctx_x2, ctx_y2)).convert("RGB")

        valid_entries.append((
            proposal,
            preprocess(tight_crop),
            preprocess(ctx_crop),
        ))

    if not valid_entries:
        return [], []

    state = profile["loaded_state"]
    w0 = state["net.0.weight"].to(device=device, dtype=torch.float32)
    b0 = state["net.0.bias"].to(device=device, dtype=torch.float32)
    w3 = state["net.3.weight"].to(device=device, dtype=torch.float32)
    b3 = state["net.3.bias"].to(device=device, dtype=torch.float32)

    probabilities: list[float] = []

    # Bounded batching: at most 16 proposals per batch -> 32 view tensors
    batch_proposals = 16
    with torch.inference_mode():
        for start_idx in range(0, len(valid_entries), batch_proposals):
            chunk = valid_entries[start_idx : start_idx + batch_proposals]
            view_tensors: list[torch.Tensor] = []
            for _, t_ten, c_ten in chunk:
                view_tensors.append(t_ten)
                view_tensors.append(c_ten)

            stacked = torch.stack(view_tensors).to(device)
            raw_feats = encoder.encode_image(stacked).float()
            if tuple(raw_feats.shape) != (len(view_tensors), 512):
                raise ValueError('Context presence encoder must return one 512D vector per view')
            norm_feats = normalize_features(raw_feats)

            tight_feats = norm_feats[0::2]
            ctx_feats = norm_feats[1::2]
            paired = torch.cat([tight_feats, ctx_feats], dim=1)

            h = F.relu(F.linear(paired, w0, b0))
            logits = F.linear(h, w3, b3).squeeze(-1)
            probs = torch.sigmoid(logits)

            if probs.ndim == 0:
                probs_list = [float(probs.item())]
            else:
                probs_list = [float(v) for v in probs.cpu().tolist()]

            for p_val in probs_list:
                if not math.isfinite(p_val) or not (0.0 <= p_val <= 1.0):
                    raise ValueError(f"Non-finite or out-of-range probability: {p_val}")
            probabilities.extend(probs_list)

    threshold = float(profile["threshold"])
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for (proposal, _, _), probability in zip(valid_entries, probabilities):
        item = copy.deepcopy(proposal)
        hp_info = {
            "method": profile["protocol"],
            "pHead": probability,
            "threshold": threshold,
            "profileSha256": profile["sha256"],
            "stateSha256": profile["stateSha256"],
            "contextExpansion": 0.5,
            "featurePolicy": profile.get("featurePolicy", "unit-tight-unit-context-concat"),
            "calibrationScope": profile.get("calibrationScope", "Train/Val crops; not independent Test"),
        }

        if probability >= threshold:
            item["headPresence"] = hp_info
            accepted.append(item)
        else:
            hp_info["rejection"] = "learned_head_background"
            item["headPresence"] = hp_info
            rejected.append(item)

    return accepted, rejected


def filter_learned_regions(
    image: Image.Image,
    proposals: Sequence[dict[str, Any]],
    encoder: Any,
    preprocess: Any,
    profile: dict[str, Any],
    device: str = "cpu",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter proposals via learned classifier profile.

    Dispatches to _filter_context_regions for 'head-presence-context-mlp-clip-v1'.
    Otherwise executes exact legacy logistic classifier logic.
    """
    if profile.get("protocol") == "head-presence-context-mlp-clip-v1":
        return _filter_context_regions(image, proposals, encoder, preprocess, profile, device=device)

    # Legacy exact logic
    valid, crops = [], []
    for proposal in proposals:
        box = sanitize_box(proposal.get("box"), image.width, image.height, min_side=1, crop_expansion=0)
        if box is None:
            continue
        valid.append(proposal)
        crops.append(preprocess(image.crop(box).convert("RGB")))
    probabilities = []
    with torch.inference_mode():
        for offset in range(0, len(crops), 32):
            features = normalize_features(encoder.encode_image(torch.stack(crops[offset:offset+32]).to(device)).float())
            probabilities.extend(predict_prob(features, profile["coefficients"], profile["bias"]))
    accepted, rejected = [], []
    for proposal, probability in zip(valid, probabilities):
        item = copy.deepcopy(proposal)
        item["headPresence"] = {
            "method": profile["protocol"],
            "pHead": probability,
            "threshold": profile["threshold"],
            "profileSha256": profile["sha256"],
            "calibrationScope": "Train/Val crops; not independent Test",
        }
        (accepted if probability >= profile["threshold"] else rejected).append(item)
    return accepted, rejected
