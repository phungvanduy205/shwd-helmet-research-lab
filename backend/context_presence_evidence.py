"""Research-only learned admission with actual legacy semantic evidence."""
import copy
import math

from backend.head_presence import filter_head_regions
from backend.learned_head_presence import filter_learned_regions

PROTECTION_FLAGS = (
    'smallDetectorRescue', 'smallPersonRescue', 'smallFramePersonRescue',
    'smallRescueStrongSemantics', 'smallDetectorHatProtected',
)


def filter_context_with_evidence(image, proposals, encoder, preprocess, profile, root, device='cpu'):
    if not isinstance(proposals, (list, tuple)) or any(not isinstance(p, dict) for p in proposals):
        raise ValueError('Presence evidence requires dictionary proposals')
    marker = '_context_presence_join'
    while any(marker in p for p in proposals):
        marker += '_'
    indexed = copy.deepcopy(proposals)
    for index, item in enumerate(indexed):
        item[marker] = index
    legacy_kept, legacy_rejected = filter_head_regions(
        image, copy.deepcopy(indexed), encoder, preprocess, root, device=device)
    learned_kept, learned_rejected = filter_learned_regions(
        image, copy.deepcopy(indexed), encoder, preprocess, profile, device=device)
    legacy = {}
    for accepted, items in ((True, legacy_kept), (False, legacy_rejected)):
        if not isinstance(items, (list, tuple)):
            raise ValueError('Legacy filter output must be a sequence of items')
        for item in items:
            if not isinstance(item, dict):
                raise ValueError('Legacy filter item must be a dictionary')
            index = item.get(marker)
            if type(index) is not int or not 0 <= index < len(indexed) or index in legacy:
                raise ValueError('Ambiguous legacy semantic evidence index')
            legacy[index] = (accepted, item.get('headPresence'))
    if len(legacy) != len(indexed):
        raise ValueError('Legacy semantic evidence does not partition all proposals')
    seen = set()
    output = ([], [])
    for group, items in enumerate((learned_kept, learned_rejected)):
        if not isinstance(items, (list, tuple)):
            raise ValueError('Learned filter output must be a sequence of items')
        for source in items:
            if not isinstance(source, dict):
                raise ValueError('Learned filter item must be a dictionary')
            index = source.get(marker)
            if type(index) is not int or not 0 <= index < len(indexed) or index in seen or index not in legacy:
                raise ValueError('Learned result has missing or duplicate semantic evidence')
            seen.add(index)
            legacy_accepted, evidence = legacy[index]
            if not isinstance(evidence, dict):
                raise ValueError('Missing real legacy head-presence evidence')
            margin, similarities = evidence.get('margin'), evidence.get('similarities')
            if (type(margin) not in (int, float) or not math.isfinite(margin)
                    or not isinstance(similarities, dict) or not similarities
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in similarities.values())):
                raise ValueError('Invalid real legacy semantic evidence')
            item = copy.deepcopy(source)
            item.pop(marker)
            hp = item.get('headPresence')
            if not isinstance(hp, dict):
                raise ValueError('Missing learned head-presence decision')
            p_head = hp.get('pHead')
            if (
                isinstance(p_head, bool)
                or not isinstance(p_head, (int, float))
                or not math.isfinite(p_head)
                or not 0.0 <= float(p_head) <= 1.0
            ):
                raise ValueError('Invalid learned head-presence probability')
            learned_rejection = hp.get('rejection')
            hp['semanticEvidence'] = copy.deepcopy(evidence)
            hp['semanticEvidenceAccepted'] = legacy_accepted
            hp['evidenceMethod'] = evidence.get('method')
            hp['margin'] = margin
            hp['similarities'] = copy.deepcopy(similarities)
            if group == 0:
                hp.pop('rejection', None)
                if legacy_accepted:
                    for key in PROTECTION_FLAGS:
                        if evidence.get(key) is True:
                            hp[key] = True
            else:
                hp['rejection'] = learned_rejection or 'learned_head_background'
                for key in PROTECTION_FLAGS:
                    hp.pop(key, None)
            output[group].append(item)
    if len(seen) != len(indexed):
        raise ValueError('Learned filter does not partition all proposals')
    return output
