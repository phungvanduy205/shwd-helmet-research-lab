"""Experimental small-head verification using actual repeated semantic evidence."""
import copy
import math


def verify_small_heads(image, detections, verifier):
    """Require two context views to pass every configured verifier gate.

    This does not raise detector confidence or turn a raw person into a hardhat.
    Caller decides whether validation evidence permits using this experiment.
    """
    baseline = verifier.verify(image, detections)
    if len(baseline) != len(detections):
        raise ValueError("Verifier output does not align with its input")
    eligible, indices = [], []
    for index, det in enumerate(detections):
        box = det.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in box):
            continue
        side = min(box[2] - box[0], box[3] - box[1])
        if det.get("classId") == 0 and det.get("rawClassId", 0) == 0 and 5 <= side <= 40:
            eligible.append(copy.deepcopy(det))
            indices.append(index)
    if not eligible:
        return baseline
    views = []
    for expansion in (0.0, .25, .6):
        local = copy.copy(verifier)
        local.min_side = 1
        local.crop_expansion = expansion
        verified = local.verify(image, eligible)
        if len(verified) != len(eligible):
            raise ValueError("Small-head context output does not align with input")
        views.append(verified)
    for local_index, index in enumerate(indices):
        evidence = [view[local_index] for view in views]
        accepted = [row for row in evidence if row.get("classId") == 0 and row.get("verification", {}).get("status") == "verified"]
        if len(accepted) >= 2:
            item = copy.deepcopy(accepted[0])
            item["verification"]["smallHeadContextConsensus"] = {
                "required": 2, "accepted": len(accepted), "contexts": [0.0, .25, .6],
                "evidence": [row.get("verification") for row in evidence],
            }
            baseline[index] = item
        elif detections[index].get("classification", {}).get("contextRule") == "small-head-detector-semantic-veto":
            # Only explicit alternative-headwear evidence can veto a trained
            # small-head prediction. Low resolution alone is not evidence of
            # a bare head. Retain provenance without claiming CLIP verification.
            alternatives = {
                "motorcycle_helmet", "bicycle_sports_helmet", "bare_head",
                "ordinary_baseball_cap", "wool_hat", "hood", "turban",
                "cloth_garment", "book", "cardboard_box", "bag", "board",
                "object_over_head", "detached_helmet",
            }
            contrary = sum(
                row.get("verification", {}).get("negativeCategory") in alternatives
                and isinstance(row.get("verification", {}).get("margin"), (int, float))
                and row["verification"]["margin"] < -0.02
                for row in evidence
            )
            if contrary < 2:
                item = copy.deepcopy(detections[index])
                item["verification"] = {
                    "status": "detector_supported", "method": "small-head-semantic-veto",
                    "smallHeadContextConsensus": {
                        "contraryRequired": 2, "contrary": contrary,
                        "evidence": [row.get("verification") for row in evidence],
                    },
                }
                baseline[index] = item
    return baseline
