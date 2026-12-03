"""Validated small-crop candidate resources; never a claim of independent Test."""
import hashlib
import json
import math
from pathlib import Path

from backend.supervised_head import validate_head_params


def load_small_head_profile(root, encoder_sha):
    directory = Path(root) / "runs/native_small_head_20261029_retry1"
    head_path = directory / "head.json"
    calibration_path = directory / "small-verifier-calibration.json"
    if not head_path.is_file() or not calibration_path.is_file():
        return None
    raw = head_path.read_bytes()
    head = validate_head_params(json.loads(raw))
    if head["encoder_sha256"] != encoder_sha:
        return None
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(raw).hexdigest()
    if digest != calibration.get("headSha256"):
        raise ValueError("Small-head calibration does not match classifier")
    if calibration.get("protocol") != "val-hardhat-lower-quantile-0.01-v1":
        raise ValueError("Unsupported small-head calibration protocol")
    values = [calibration.get("positiveFloor"), calibration.get("marginThreshold")]
    categories = calibration.get("categoryThresholds")
    if not isinstance(categories, dict) or set(categories) != {"motorcycle_helmet", "bicycle_sports_helmet"}:
        raise ValueError("Incomplete small-head category calibration")
    values.extend(categories.values())
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not -1 <= v <= 1 for v in values):
        raise ValueError("Invalid small-head calibration values")
    if calibration.get("classifierThreshold") != head["threshold"]:
        raise ValueError("Small-head decision threshold does not match calibration")
    return {"head": head, "calibration": calibration, "sha256": digest}


def _route_small_head_candidates(detections, small_profile):
    """Let the industrial verifier resolve ambiguous detector-confirmed hats."""
    import copy

    candidates = copy.deepcopy(detections)
    if not isinstance(small_profile, dict) or not isinstance(small_profile.get("head"), dict):
        return candidates
    calibrated_threshold = small_profile["head"].get("threshold")
    if (type(calibrated_threshold) not in (int, float)
            or not math.isfinite(calibrated_threshold)
            or not .5 <= calibrated_threshold <= 1):
        return candidates
    for item in candidates:
        if (not isinstance(item, dict) or type(item.get("rawClassId")) is not int
                or item.get("rawClassId") != 0 or item.get("classId") != 1):
            continue
        classification = item.get("classification")
        presence = item.get("headPresence")
        verification = item.get("verification", {})
        box = item.get("box")
        if (not isinstance(classification, dict) or not isinstance(presence, dict)
                or not isinstance(verification, dict)
                or not isinstance(box, (list, tuple)) or len(box) != 4):
            continue
        if (classification.get("contextRule") != "small-head-verifier-candidate"
                or classification.get("smallHeadProfileSha256") != small_profile.get("sha256")
                or classification.get("threshold") != calibrated_threshold
                or presence.get("rejection") or verification.get("rejectedCategories")
                or verification.get("status") in {"rejected", "uncertain"}):
            continue
        values = [*box, item.get("rawConfidence", item.get("confidence")),
                  classification.get("pHardhat"), presence.get("margin")]
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
            continue
        x1, y1, x2, y2, raw_confidence, probability, head_margin = values
        if not (8 <= min(x2 - x1, y2 - y1) <= 72 and .35 <= raw_confidence <= 1
                and max(.35, calibrated_threshold * .60) <= probability < calibrated_threshold
                and head_margin > 0):
            continue
        # This is only an internal verifier input. It reaches the UI as a hat
        # only if the independent industrial/category checks accept it.
        item["classId"] = 0
        item["label"] = "hat"
        item["verificationRouting"] = {
            "method": "ambiguous-native-head-to-industrial-verifier",
            "classifierClassId": 1,
            "rawClassId": 0,
            "classifierProbability": probability,
            "classifierThreshold": calibrated_threshold,
            "requiresIndustrialVerification": True,
        }
    return candidates


def verify_serving_heads(verifier, image, detections, small_profile=None):
    """Check wider context and use the matching small-crop VAL calibration."""
    import copy

    detections = _route_small_head_candidates(detections, small_profile)
    baseline = verifier.verify(image, detections, allow_small_heads=True)
    if len(baseline) != len(detections):
        raise ValueError("Verifier result count does not match input")
    # A crop of only the dome can resemble a hardhat. A wider view includes
    # ear covers and chin straps without changing the detector box or score.
    large_indices = [i for i, d in enumerate(detections)
                     if d.get("classId") == 0 and min(d["box"][2]-d["box"][0], d["box"][3]-d["box"][1]) > 40]
    if large_indices:
        wider = copy.copy(verifier)
        wider.crop_expansion = .65
        results = wider.verify(image, [detections[i] for i in large_indices])
        if len(results) != len(large_indices):
            raise ValueError("Wider-context result count does not match input")
        for index, result in zip(large_indices, results):
            if result.get("classId") != 0:
                baseline[index] = result
            baseline[index].setdefault("verification", {})["contextCheck"] = {
                "expansion": .65, "status": result.get("verification", {}).get("status")}
    if small_profile:
        calibration = small_profile["calibration"]
        indices = [i for i, d in enumerate(detections)
                   if d.get("classId") == 0 and d.get("rawClassId") == 0
                   and d.get("classification", {}).get("smallHeadProfileSha256") == small_profile["sha256"]
                   and 8 <= min(d["box"][2]-d["box"][0], d["box"][3]-d["box"][1]) <= 40]
        if indices:
            local = copy.copy(verifier)
            local.min_side = 8
            local.min_positive_cosine = calibration["positiveFloor"]
            local.threshold = calibration["marginThreshold"]
            local.category_thresholds = dict(calibration["categoryThresholds"])
            results = local.verify(image, [detections[i] for i in indices])
            if len(results) != len(indices):
                raise ValueError("Small-context result count does not match input")
            for index, result in zip(indices, results):
                result.setdefault("verification", {})["smallHeadCalibration"] = {
                    "protocol": calibration["protocol"], "scope": "VAL crop calibration",
                    "headSha256": small_profile["sha256"]}
                baseline[index] = result
    # Tiny construction heads can fall just below the absolute CLIP positive
    # floor even when the detector and calibrated crop classifier agree. Apply
    # this narrow rescue after the small-profile verifier pass so that the
    # profile result cannot overwrite the consensus decision. Explicit
    # motorcycle/other negative evidence remains fail-closed.
    if small_profile:
        calibration = small_profile["calibration"]
        classifier_rescues = 0
        for source, result in zip(detections, baseline):
            if not isinstance(source, dict) or not isinstance(result, dict):
                continue
            box = source.get("box")
            classification = source.get("classification")
            verification = result.get("verification")
            if not isinstance(box, (list, tuple)) or len(box) != 4 or not isinstance(classification, dict) or not isinstance(verification, dict):
                continue
            try:
                short_side = min(float(box[2]) - float(box[0]), float(box[3]) - float(box[1]))
                raw_confidence = float(source.get("rawConfidence", source.get("confidence", 0.0)))
                p_hardhat = float(classification.get("pHardhat"))
            except (TypeError, ValueError):
                continue
            if classification.get("smallHeadProfileSha256") != small_profile["sha256"] or source.get("classId") != 0 or source.get("rawClassId") != 0:
                continue
            if not (8.0 <= short_side <= 40.0 and raw_confidence >= 0.70 and p_hardhat >= 0.82):
                continue
            if verification.get("status") not in {"rejected", "uncertain"} or verification.get("reason") not in {"insufficient_helmet_evidence", "non_helmet_or_ambiguous"} or verification.get("rejectedCategories"):
                continue
            category_margins = verification.get("categoryMargins")
            category_thresholds = calibration.get("categoryThresholds")
            if not isinstance(category_margins, dict) or not isinstance(category_thresholds, dict):
                continue
            if any(
                not isinstance(category_margins.get(name), (int, float))
                or not math.isfinite(float(category_margins.get(name)))
                or float(category_margins.get(name)) < float(category_thresholds.get(name, -1.0))
                for name in ("motorcycle_helmet", "bicycle_sports_helmet")
            ):
                continue
            result["classId"] = 0
            result["rawClassId"] = 0
            result["label"] = "hat"
            result["verification"] = {
                **verification,
                "status": "verified",
                "method": "small_head_classifier_consensus",
                "classifierConsensus": {
                    "rawDetectorConfidence": raw_confidence,
                    "pHardhat": p_hardhat,
                    "minRawDetectorConfidence": 0.70,
                    "minPHardhat": 0.82,
                    "calibration": calibration["protocol"],
                },
            }
            classifier_rescues += 1
        if classifier_rescues:
            for result in baseline:
                if isinstance(result, dict):
                    result.setdefault("verification", {}).setdefault("smallHeadClassifierRescues", classifier_rescues)
    return baseline
