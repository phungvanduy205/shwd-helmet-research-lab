"""Inactive small-frame tile probe; production serving never imports this module."""
from __future__ import annotations

import copy

from scripts.tiled_head_candidate import merge_candidates, predict_tiled


def make_tile_hook(original, *, tile_size=192, overlap=0.5, max_dimension=720):
    """Add bounded small-frame tiles while preserving every original proposal."""
    if not isinstance(tile_size, int) or tile_size < 128:
        raise ValueError("tile_size must be an integer >= 128")
    if not 0.0 <= float(overlap) < 1.0:
        raise ValueError("overlap must be in [0, 1)")
    if not isinstance(max_dimension, int) or max_dimension < tile_size:
        raise ValueError("max_dimension must cover tile_size")

    def tiled_proposals(model, image, confidence, device, baseline_detections=None, proposal_imgsz=960):
        result = copy.deepcopy(original(model, image, confidence, device,
                                       baseline_detections=baseline_detections,
                                       proposal_imgsz=proposal_imgsz))
        enabled = max(image.width, image.height) <= max_dimension
        if enabled:
            evidence = predict_tiled(
                model, image, tile_size=tile_size, tile_imgsz=640,
                full_imgsz=proposal_imgsz, overlap=overlap,
                # Keep the public threshold for tile candidates: weak tile
                # boxes are too noisy for the downstream semantic cascade.
                discovery_confidence=confidence, confidence=max(float(confidence), 0.35),
                device=device, max_det=400,
            )
            proposals = list(result.get("merged_detections", result.get("detections", [])))
            proposals.extend(evidence["proposals"])
            merged = merge_candidates(proposals, confidence=confidence, max_det=400)
            result["merged_detections"] = merged
            result["detections"] = merged
            result["fullFrameOnly"] = False
            result["supplemental_scans"] = {
                "enabled": True, "reason": "isolated_adaptive_small_frame_tiles",
                "fullFrameOnly": False, "tileSize": tile_size,
                "overlap": overlap, "passes": evidence["passes"],
            }
        result["adaptiveTileProbe"] = {
            "enabled": enabled, "tileSize": tile_size, "overlap": overlap,
            "maxDimension": max_dimension, "servingDefaultChanged": False,
        }
        return result

    return tiled_proposals


def create_app():
    import backend.app as backend

    backend._call_propose_heads = make_tile_hook(backend._call_propose_heads)
    original_infer = backend.infer

    def infer(raw, key, confidence, pipeline="baseline"):
        response = original_infer(raw, key, confidence, pipeline)
        if pipeline == "robust":
            response.setdefault("robustParameters", {})["adaptiveTileProbe"] = {
                "tileSize": 192, "overlap": 0.5, "maxDimension": 720,
                "servingDefaultChanged": False,
            }
        return response

    backend.infer = infer
    return backend.app
