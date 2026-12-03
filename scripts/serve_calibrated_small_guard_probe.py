"""Isolated calibrated-guard experiment; production never imports this module."""
from __future__ import annotations

import copy
import math


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def agrees(item, profile):
    if not isinstance(profile, dict) or not isinstance(item, dict):
        return False
    classification = item.get("classification", {})
    verification = item.get("verification", {})
    presence = item.get("headPresence", {})
    calibration = profile["calibration"]
    threshold = profile["head"]["threshold"]
    box = item.get("box")
    if (item.get("classId") != 0 or item.get("rawClassId") != 0
            or not isinstance(classification, dict) or not isinstance(verification, dict)
            or not isinstance(presence, dict) or not isinstance(box, (list, tuple)) or len(box) != 4
            or not all(finite(v) for v in box) or min(box[2] - box[0], box[3] - box[1]) < 8
            or min(box[2] - box[0], box[3] - box[1]) > 40):
        return False
    identity = verification.get("smallHeadCalibration", {})
    contexts = classification.get("pHardhatByContext", {})
    if (not isinstance(identity, dict) or not isinstance(contexts, dict)
            or identity.get("headSha256") != profile["sha256"]
            or identity.get("protocol") != calibration["protocol"]
            or classification.get("smallHeadProfileSha256") != profile["sha256"]
            or classification.get("threshold") != threshold
            or verification.get("threshold") != calibration["marginThreshold"]
            or verification.get("minPositiveCosine") != calibration["positiveFloor"]
            or verification.get("categoryThresholds") != calibration["categoryThresholds"]
            or verification.get("status") != "verified" or verification.get("rejectedCategories")
            or not finite(presence.get("margin")) or presence["margin"] <= 0
            or presence.get("rejection")):
        return False
    values = [contexts.get(key, contexts.get(float(key))) for key in ("0.0", "0.12", "0.25")]
    if any(not finite(value) or value < threshold for value in values):
        return False
    margin, positive = verification.get("margin"), verification.get("positiveCosine")
    if (not finite(margin) or margin < calibration["marginThreshold"] + .01
            or not finite(positive) or positive < calibration["positiveFloor"]):
        return False
    categories = verification.get("categoryMargins", {})
    return isinstance(categories, dict) and all(finite(categories.get(name)) and categories[name] >= floor
        for name, floor in calibration["categoryThresholds"].items())


def make_guard(original, profile):
    def guard(detections, *args, **kwargs):
        result, downgraded = original(detections, *args, **kwargs)
        if len(result) != len(detections):
            raise ValueError("Guard changed detection alignment")
        for index, (source, candidate) in enumerate(zip(detections, result)):
            if (candidate.get("classId") != 1
                    or candidate.get("verification", {}).get("reason") != "low_confidence_helmet_ambiguity"
                    or not agrees(source, profile)):
                continue
            restored = copy.deepcopy(source)
            restored["verification"]["calibratedContextConsensus"] = {
                "contextsRequired": 3, "marginAboveCalibratedFloor": .01,
                "profileSha256": profile["sha256"], "candidateOnly": True}
            result[index] = restored
            downgraded -= 1
        return result, downgraded
    return guard


def create_app():
    import backend.app as backend
    head = backend.load_head_params()
    profile = backend.load_small_head_profile(backend.ROOT, head.get("encoder_sha256"))
    backend.apply_ambiguous_hat_guard = make_guard(backend.apply_ambiguous_hat_guard, profile)
    original = backend.infer

    def infer(raw, key, confidence, pipeline="baseline"):
        response = original(raw, key, confidence, pipeline)
        if pipeline == "robust":
            response.setdefault("robustParameters", {})["calibratedGuardProbe"] = {
                "contextsRequired": 3, "marginAboveCalibratedFloor": .01,
                "profileSha256": profile["sha256"] if profile else None,
                "servingDefaultChanged": False}
        return response

    backend.infer = infer
    return backend.app
