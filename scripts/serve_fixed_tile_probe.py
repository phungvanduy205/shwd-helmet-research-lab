"""Opt-in evaluation server entrypoint. Not imported by production serving."""
from __future__ import annotations

import copy

from scripts.tiled_head_candidate import merge_candidates, predict_tiled


def make_tile_hook(original):
    def tiled_proposals(model, image, confidence, device, baseline_detections=None, proposal_imgsz=960):
        result = copy.deepcopy(original(model, image, confidence, device,
                                        baseline_detections=baseline_detections, proposal_imgsz=proposal_imgsz))
        evidence = predict_tiled(model, image, tile_size=320, tile_imgsz=960, full_imgsz=proposal_imgsz,
                                 overlap=.25, discovery_confidence=confidence, confidence=confidence,
                                 device=device, max_det=400)
        if evidence["passes"] > 1:
            proposals = list(result["merged_detections"]) + evidence["proposals"]
            result["merged_detections"] = merge_candidates(proposals, confidence=confidence, max_det=400)
            result["detections"] = result["merged_detections"]
            result["fullFrameOnly"] = False
            result["supplemental_scans"] = {"enabled": True, "reason": "isolated_fixed_tile_probe",
                                             "cornersActive": True, "edgeRegionsActive": True, "fullFrameOnly": False}
        result["fixedTileProbe"] = {"tileSize": 320, "tileImgsz": 960, "overlap": .25,
                                     "passes": evidence["passes"], "servingDefaultChanged": False}
        return result
    return tiled_proposals


def create_app():
    import backend.app as backend
    backend._call_propose_heads = make_tile_hook(backend._call_propose_heads)
    original_infer = backend.infer

    def infer(raw, key, confidence, pipeline="baseline"):
        response = original_infer(raw, key, confidence, pipeline)
        if pipeline == "robust":
            response.setdefault("robustParameters", {})["fixedTileProbe"] = {
                "tileSize": 320, "tileImgsz": 960, "overlap": .25, "servingDefaultChanged": False}
        return response

    backend.infer = infer
    return backend.app
