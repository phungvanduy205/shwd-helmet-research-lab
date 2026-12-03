"""Local head/body evidence; similarity never replaces YOLO confidence."""
import copy
import math
import threading
import torch
from backend.supervised_head import sanitize_box
from backend.head_proposals import compute_box_area, compute_ios, extract_head_box
from backend.helmet_verifier import _get_clip_module

PROMPTS = {
    'head': [
        'a close up photo of a human head',
        'a human head wearing a hard hat',
        'a human face and head',
        'the back of a human head wearing a safety helmet',
        'a small distant head of a worker wearing a hard hat',
        'a distant construction worker head or helmet',
    ],
    'vest': [
        'a reflective safety vest on a torso',
        'the back of a high visibility orange work jacket',
        'a close up photo of clothing without a head',
    ],
    'background': [
        'construction site equipment and scaffolding without people',
        'a metal pipe and steel rebar',
        'empty background and ground without people',
        'a small blurry patch of construction background without people',
    ],
    'limb': [
        'a close up of a human hand or glove',
        'a bent knee and leg of a worker',
        'an elbow or arm without a head',
        'work pants, trousers, knee or boots of a worker',
        'a worker knee, leg, and trousers without a head',
        'lower body legs, knee, and pants of a worker without a head',
    ],
}
_cache = {}
_cache_lock = threading.Lock()


def normalize_features(features):
    norms = features.norm(dim=-1, keepdim=True)
    if not torch.isfinite(features).all() or not torch.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError('Invalid head-presence features')
    return features / norms


def _is_valid_box(box):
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


def _is_genuine_large_body_anchor(item_dict):
    """Return True if item_dict is a genuine large body anchor.

    Distinguishes genuine large body anchors (sourceBox + cropStrategy and material
    dimensions) from ordinary head-aspect-focus and obsolete labels on small sourceBox.
    """
    if not isinstance(item_dict, dict):
        return False
    box = item_dict.get('box')
    if not _is_valid_box(box):
        return False
    bx1, by1, bx2, by2 = (float(v) for v in box)
    b_side = min(bx2 - bx1, by2 - by1)

    classification = item_dict.get('classification')
    if isinstance(classification, dict):
        crop_strat = classification.get('cropStrategy')
        source_box = classification.get('sourceBox')
        source_is_large = False
        if _is_valid_box(source_box):
            sx1, sy1, sx2, sy2 = (float(v) for v in source_box)
            source_is_large = min(sx2 - sx1, sy2 - sy1) >= 48.0

        if crop_strat == 'head-aspect-focus':
            return False
        if crop_strat == 'large-upper-body-head-focus':
            # Older proposals may omit sourceBox; preserve the legacy large-box
            # guard while rejecting stale labels attached to small crops.
            return source_is_large or (source_box is None and b_side >= 48.0)
        if source_box is not None:
            return source_is_large

    return b_side >= 48.0


def select_head_regions(proposals, scores):
    if len(proposals) != len(scores):
        raise ValueError('One evidence row is required for every proposal')
    accepted, rejected = [], []
    for proposal, row in zip(proposals, scores):
        if len(row) != len(PROMPTS) or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in row):
            raise ValueError('Nonfinite or incomplete head-presence evidence')
        margin = float(row[0] - max(row[1:]))

        if not isinstance(proposal, dict):
            item = {'box': None, 'headPresence': {'method': 'clip-head-vs-body-background-v1', 'margin': margin, 'rejection': 'malformed_proposal'}}
            rejected.append(item)
            continue

        box = proposal.get('box')
        valid_geom = _is_valid_box(box)
        if valid_geom:
            x1, y1, x2, y2 = (float(v) for v in box)
            short_side = min(x2 - x1, y2 - y1)
        else:
            short_side = 0.0

        raw_class = proposal.get('rawClassId', proposal.get('classId', 1))
        valid_class = False
        raw_class_int = 1
        if raw_class is not None and not isinstance(raw_class, bool):
            try:
                raw_class_int = int(raw_class)
                valid_class = raw_class_int in (0, 1) and float(raw_class) == raw_class_int
                if 'classId' in proposal:
                    final_class = proposal['classId']
                    valid_class = valid_class and not isinstance(final_class, bool) and float(final_class) in (0.0, 1.0)
            except (TypeError, ValueError, OverflowError):
                valid_class = False

        raw_confidence = proposal.get('rawConfidence', proposal.get('confidence', 0.0))
        valid_conf = False
        try:
            if not isinstance(raw_confidence, bool):
                raw_confidence = float(raw_confidence)
                valid_conf = math.isfinite(raw_confidence) and raw_confidence >= 0.0
            else:
                raw_confidence = 0.0
        except (TypeError, ValueError, OverflowError):
            raw_confidence = 0.0
            valid_conf = False

        conf = proposal.get('confidence', raw_confidence)
        try:
            if not isinstance(conf, bool):
                conf_float = float(conf)
                if not (math.isfinite(conf_float) and conf_float >= 0.0):
                    valid_conf = False
            else:
                valid_conf = False
        except (TypeError, ValueError, OverflowError):
            valid_conf = False

        similarities = dict(zip(PROMPTS, map(float, row)))
        head_sim = similarities.get('head', 0.0)
        vest_sim = similarities.get('vest', -1.0)
        limb_sim = similarities.get('limb', -1.0)
        classification = proposal.get('classification')
        try:
            hardhat_probability = float(classification.get('pHardhat', -1.0)) if isinstance(classification, dict) else -1.0
        except (TypeError, ValueError, OverflowError):
            hardhat_probability = -1.0
        origin = proposal.get('origin') if isinstance(proposal.get('origin'), dict) else {}
        origin_method = origin.get('method')

        if not (valid_geom and valid_class and valid_conf):
            item = copy.deepcopy(proposal)
            item['headPresence'] = {
                'method': 'clip-head-vs-body-background-v1',
                'margin': margin,
                'similarities': similarities,
                'rejection': 'malformed_proposal',
            }
            rejected.append(item)
            continue

        small_detector_confirmed = (
            raw_class_int in (0, 1) and 8.0 <= short_side <= 36.0
            and raw_confidence >= 0.25
            and margin >= -0.01
            and max(vest_sim, limb_sim) <= head_sim + 0.005
        )
        # In crowded frames the detector often identifies a real non-hardhat
        # head with a weak CLIP margin. Keep that proposal when its geometry is
        # genuinely head-sized and the crop is not more consistent with a
        # torso/limb/background. This only preserves class ``person``; the
        # hardhat classifier and industrial verifier still gate every ``hat``.
        small_person_confirmed = (
            raw_class_int == 1
            and 8.0 <= short_side <= 48.0
            and raw_confidence >= 0.08
            and margin >= -0.03
            and head_sim >= max(vest_sim, limb_sim) - 0.02
            and similarities.get('background', -1.0) <= head_sim + 0.06
        )
        # In low-resolution crowded frames, a real non-hardhat head can occupy
        # a 40-72 px proposal and look slightly more like clothing than a
        # close-up head. Keep only detector-confirmed person proposals with
        # conservative head/background evidence; never promotes them to hat.
        small_frame_person_rescue = (
            raw_class_int == 1
            and 36.0 < short_side <= 72.0
            and raw_confidence >= 0.20
            and margin >= -0.02
            and hardhat_probability <= 0.50
            and limb_sim <= head_sim + 0.03
            and similarities.get('background', -1.0) <= head_sim + 0.07
        )
        # A high resolution rescue can be a few hundredths below the CLIP
        # head/background margin when the source head is only ~20 px wide.
        # Admit only the narrow, detector-confirmed hardhat case; clothing and
        # weak mirror proposals do not satisfy all of these bounds.
        small_rescue_with_strong_semantics = (
            raw_class_int == 0
            and origin_method == 'small_head_rescue'
            and 12.0 <= short_side <= 24.0
            and raw_confidence >= 0.20
            and math.isfinite(hardhat_probability) and hardhat_probability >= 0.60
            and -0.02 <= margin < -0.01
            and max(vest_sim, limb_sim) <= head_sim + 0.002
            and similarities.get('background', -1.0) <= head_sim + 0.02
        )
        small_detector_confirmed = small_detector_confirmed or small_rescue_with_strong_semantics
        detector_hat_semantic_protected = (
            raw_class_int == 0
            and raw_confidence >= 0.35
            and 12.0 <= short_side <= 72.0
            and math.isfinite(hardhat_probability)
            and hardhat_probability >= 0.55
            and head_sim >= max(vest_sim, limb_sim) - 0.02
        )
        # Keep a narrow detector-confirmed hat candidate alive when the generic
        # CLIP presence margin is slightly negative.  This is important for
        # tiny/distant hardhats: the crop is often dominated by construction
        # background, so presence evidence alone can reject a real detector box
        # before the industrial-helmet verifier gets a chance to inspect it.
        # The candidate remains class-gated and still must pass that verifier;
        # this does not turn an arbitrary background patch into a visible hat.
        detector_hat_head_rescue = (
            raw_class_int == 0
            and math.isfinite(hardhat_probability)
            and head_sim >= max(vest_sim, limb_sim) - 0.03
            and similarities.get('background', -1.0) <= head_sim + 0.04
            and (
                (
                    raw_confidence >= 0.42
                    and 10.0 <= short_side <= 48.0
                    and hardhat_probability >= 0.45
                    and margin >= -0.032
                )
                or (
                    raw_confidence >= 0.70
                    and short_side > 48.0
                    and hardhat_probability >= 0.60
                    and margin >= 0.005
                )
            )
        )
        body_clothing_artifact = (
            short_side > 24.0
            and margin <= 0.02
            and max(vest_sim, limb_sim) >= head_sim - 0.015
        )
        large_body_artifact = (
            short_side > 40.0
            and margin <= 0.03
            and max(vest_sim, limb_sim) >= head_sim - 0.02
        )
        # Genuine small hardhat proposals can yield a near-zero CLIP margin
        # on small crops (24-36 px) and trigger the body-clothing artifact guard
        # before reaching the industrial helmet verifier. Allow only detector raw
        # class 0 with bounded confidence and positive/near-zero head evidence
        # to pass the body-artifact guard so the downstream verifier can decide.
        try:
            # Only a detector-originated class-0 proposal may receive the
            # small-hat protection. Synthetic/rescue proposals that merely
            # inherit classId=0 must still pass the normal artifact guard.
            is_raw_hat = (
                'rawClassId' in proposal
                and raw_class_int == 0
            )
        except (TypeError, ValueError):
            is_raw_hat = False
        small_detector_hat_protected = (
            is_raw_hat
            and 8.0 <= short_side <= 36.0
            and 0.08 <= raw_confidence <= 0.35
            and margin >= -0.005
            and max(vest_sim, limb_sim) <= head_sim + 0.005
        )
        is_body_artifact = (
            (body_clothing_artifact or large_body_artifact)
            and not detector_hat_semantic_protected
            and not small_person_confirmed
            and not small_frame_person_rescue
            and not small_detector_hat_protected
            and not detector_hat_head_rescue
        )
        item = copy.deepcopy(proposal)
        item['headPresence'] = {
            'method':'clip-head-vs-body-background-v1',
            'margin':margin,
            'similarities': similarities,
            **({'rejection': 'large_body_artifact'} if is_body_artifact else {}),
            **({'smallDetectorRescue': True} if small_detector_confirmed else {}),
            **({'smallPersonRescue': True} if small_person_confirmed else {}),
            **({'smallFramePersonRescue': True} if small_frame_person_rescue else {}),
            **({'smallRescueStrongSemantics': True} if small_rescue_with_strong_semantics else {}),
            **({'smallDetectorHatProtected': True} if small_detector_hat_protected else {}),
            **({'detectorHatHeadRescue': True} if detector_hat_head_rescue else {}),
        }
        (
            accepted
            if (
                margin > 0
                or small_detector_confirmed
                or small_person_confirmed
                or small_frame_person_rescue
                or small_detector_hat_protected
                or detector_hat_head_rescue
            )
            and not is_body_artifact
            else rejected
        ).append(item)
    accepted.sort(key=lambda d: (-float(d.get('confidence', 0.0)), tuple(float(v) for v in d['box'])))
    kept = []
    for item in accepted:
        area = compute_box_area(item['box'])
        fragment = any(
            area < compute_box_area(p['box']) * .20
            and compute_ios(item['box'], p['box']) >= .80
            and float(p.get('confidence', 0.0)) > float(item.get('confidence', 0.0))
            for p in kept
        )

        # Check if item is a lower-body artifact (e.g. knee, leg, trousers) directly below
        # a confirmed head in accepted.
        lower_body_artifact = False
        ibox = item.get('box')
        if not fragment and _is_valid_box(ibox):
            ix1, iy1, ix2, iy2 = (float(v) for v in ibox)
            iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
            icx, icy = (ix1 + ix2) / 2.0, (iy1 + iy2) / 2.0
            sims = item['headPresence'].get('similarities', {})
            head_sim = sims.get('head', 0.0)
            limb_sim = sims.get('limb', -1.0)
            vest_sim = sims.get('vest', -1.0)
            classification = item.get('classification') if isinstance(item.get('classification'), dict) else {}
            try:
                protected_p_hat = float(classification.get('pHardhat', -1.0))
            except (TypeError, ValueError, OverflowError):
                protected_p_hat = -1.0
            protected_origin = item.get('origin') if isinstance(item.get('origin'), dict) else {}
            protected_small_hat = (
                int(item.get('classId', -1)) == 0
                and int(item.get('rawClassId', item.get('classId', -1))) == 0
                and 8.0 <= min(iw, ih) <= 24.0
                and math.isfinite(protected_p_hat) and protected_p_hat >= 0.72
                and float(item.get('confidence', 0.0)) >= 0.10
                and protected_origin.get('method') in ('small_head_rescue', 'highres_corner')
            )
            # A confident detector hat with positive head evidence is already a
            # valid head candidate.  Do not let a nearby weak proposal (often a
            # torso/leg fragment from a crowded frame) suppress it merely because
            # the boxes are vertically aligned.  The semantic body-artifact
            # checks above still reject clothing/background candidates first.
            try:
                raw_detector_conf = float(item.get('rawConfidence', item.get('confidence', 0.0)))
            except (TypeError, ValueError, OverflowError):
                raw_detector_conf = 0.0
            detector_hat_protected = (
                int(item.get('rawClassId', item.get('classId', -1))) == 0
                and math.isfinite(raw_detector_conf)
                and raw_detector_conf >= 0.35
                and min(iw, ih) <= 72.0
                and item['headPresence'].get('margin', -1.0) >= -0.005
                and head_sim > max(limb_sim, vest_sim)
                and protected_origin.get('method') in (
                    None,
                    'baseline_detector',
                    'small_head_rescue',
                    'highres_corner',
                )
            )
            has_body_evidence = (
                max(limb_sim, vest_sim) >= head_sim - 0.03
                or item['headPresence'].get('margin', 1.0) <= 0.03
            )
            origin = item.get('origin') if isinstance(item.get('origin'), dict) else item.get('rescue')
            rescue_protected = (
                isinstance(origin, dict)
                and origin.get('method') in ('highres_corner', 'small_head_rescue')
                and iw <= 24.0
                and ih <= 24.0
                and float(item.get('confidence', 0.0)) >= 0.45
                and item['headPresence'].get('margin', -1.0) >= -0.005
                and head_sim > max(limb_sim, vest_sim)
            )
            # Low-resolution crowded frames often produce a valid person head
            # box directly below another weak proposal. The first-stage gate
            # already marked these boxes as a detector-confirmed rescue; do not
            # discard them again as a lower-body fragment in the second pass.
            small_person_protected = (
                int(item.get('classId', -1)) == 1
                and int(item.get('rawClassId', item.get('classId', -1))) == 1
                and min(iw, ih) <= 72.0
                and (
                    item['headPresence'].get('smallPersonRescue') is True
                    or item['headPresence'].get('smallFramePersonRescue') is True
                )
            )
            # The first pass already established that this is a small detector
            # hat with positive head evidence. Preserve that decision during
            # the geometry pass; otherwise a nearby person box can discard a
            # genuine helmet as a lower-body fragment.
            small_detector_hat_protected_runtime = (
                int(item.get('classId', -1)) == 0
                and item['headPresence'].get('smallDetectorHatProtected') is True
            )
            for p in accepted:
                if p is item:
                    continue
                pbox = p.get('box')
                if not _is_valid_box(pbox):
                    continue
                px1, py1, px2, py2 = (float(v) for v in pbox)
                pw, ph = max(0.0, px2 - px1), max(0.0, py2 - py1)
                pcx = (px1 + px2) / 2.0
                p_is_above = py1 < iy1 and py2 <= iy2
                p_head_margin = p.get('headPresence', {}).get('margin', 0.0)
                is_below = iy1 >= py2 - 0.25 * ph and icy <= py2 + 4.0 * ph
                horiz_aligned = abs(icx - pcx) <= max(pw, iw) * 1.2
                parent_conf = float(p.get('confidence', 0.0))
                child_conf = float(item.get('confidence', 0.0))
                parent_side = min(pw, ph)
                # A lower-body artifact must be materially smaller than its
                # parent and the parent must be at least as credible as the
                # child. This avoids suppressing adjacent small heads in dense
                # rows where boxes are merely vertically close.
                size_relation = parent_side >= min(iw, ih) * 1.15
                credible_parent = parent_conf >= max(child_conf, 0.20)
                child_origin = item.get('origin') if isinstance(item.get('origin'), dict) else {}
                rescue_artifact_candidate = (
                    child_origin.get('method') == 'small_head_rescue'
                    and (
                        (limb_sim > head_sim + 0.001 and item['headPresence'].get('margin', 0.0) <= 0.0)
                        or (child_conf < 0.20 and has_body_evidence)
                    )
                )
                p_is_genuine_anchor = _is_genuine_large_body_anchor(p)
                valid_parent_condition = (
                    (p_is_genuine_anchor and size_relation and credible_parent)
                    or (rescue_artifact_candidate and (credible_parent or parent_conf >= 0.20))
                )
                if (
                    p_is_above
                    and p_head_margin > 0
                    and is_below
                    and horiz_aligned
                    and has_body_evidence
                    and valid_parent_condition
                    and not rescue_protected
                    and not small_person_protected
                    and not small_detector_hat_protected_runtime
                    and not protected_small_hat
                    and not detector_hat_protected
                ):
                    lower_body_artifact = True
                    break

        if lower_body_artifact and not (protected_small_hat or detector_hat_protected or small_person_protected or small_detector_hat_protected_runtime):
            item['headPresence']['rejection'] = 'lower_body_artifact'
            rejected.append(item)
        elif fragment:
            item['headPresence']['rejection'] = 'nested_fragment'
            rejected.append(item)
        else:
            kept.append(item)
    return kept, rejected

def filter_head_regions(image, proposals, encoder, preprocess, root, device='cpu'):
    if not proposals:
        return [], []
    key = (id(encoder), str(device))
    with _cache_lock:
        prototypes = _cache.get(key)
        if prototypes is None:
            clip = _get_clip_module(root)
            with torch.inference_mode():
                rows = []
                for texts in PROMPTS.values():
                    features = encoder.encode_text(clip.tokenize(texts).to(device)).float()
                    features = normalize_features(features)
                    mean = features.mean(0)
                    rows.append(normalize_features(mean))
                prototypes = torch.stack(rows)
            _cache[key] = prototypes
    valid, crops = [], []
    for proposal in proposals:
        original_box = sanitize_box(
            proposal.get('box'), image.width, image.height, min_side=1, crop_expansion=0
        )
        if original_box is None:
            continue
        # Keep presence scoring aligned with the supervised classifier and verifier:
        # tall and large upper-body detector boxes use the same head-focused crop.
        from backend.head_cascade import _classification_box
        focused_box = _classification_box(
            original_box, image.width, image.height, params={"crop_large_upper_body": True}
        )
        head_box = sanitize_box(
            focused_box, image.width, image.height, min_side=1, crop_expansion=0
        )
        if head_box is None:
            continue
        valid.append(proposal)
        crops.append(preprocess(image.crop(head_box).convert('RGB')))
    evidence = []
    with torch.inference_mode():
        for start in range(0,len(crops),32):
            features = encoder.encode_image(torch.stack(crops[start:start+32]).to(device)).float()
            features = normalize_features(features)
            evidence.extend((features @ prototypes.T).cpu().tolist())
    return select_head_regions(valid,evidence)
