"""Persist coordinator-reviewed regions selected before capacity-candidate inference."""
import json
from pathlib import Path

from scripts.full_workflow import atomic_json
from scripts.prepare_p2_scene_check import blocked
from scripts.render_smallhead_expansion_review import sha

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / 'docs/model-quality/capacity-fresh-scenes-20261110'
APPROVED = {'roboflow_hardhats_v2_valid_' + suffix for suffix in ('3290', '2927', '1492')}


def main():
    destination = DIRECTORY / 'approved-regions.json'
    if destination.exists():
        raise FileExistsError(destination)
    packet = DIRECTORY / 'pending-source-records.json'
    records = json.loads(packet.read_text(encoding='utf-8'))['records']
    frozen_manifest = ROOT / 'datasets/shwd_reviewed_v11/manifest.json'
    refs = json.loads(frozen_manifest.read_text(encoding='utf-8'))
    cases, hashes = {}, {str(packet): sha(packet), str(frozen_manifest): sha(frozen_manifest)}
    for row in records:
        if row['id'] not in APPROVED:
            continue
        if row['source_split'] != 'valid' or blocked(row, refs):
            raise ValueError('Scene overlaps frozen dataset')
        image, label = Path(row['image']), Path(row['label'])
        if sha(image) != row['file_sha256'] or sha(label) != row['actual_label_sha256']:
            raise ValueError('Reviewed source bytes changed')
        objects = []
        for index, item in enumerate(row['mapped_boxes'], 1):
            cx, cy, width, height = item['bbox']
            objects.append({'id': f'head-{index}', 'classId': item['class_id'],
                'box': [(cx-width/2)*row['width'], (cy-height/2)*row['height'],
                        (cx+width/2)*row['width'], (cy+height/2)*row['height']]})
        cases[row['id']] = {'image': str(image.relative_to(ROOT)),
            'inputSha256': sha(image), 'objects': objects, 'negativeRegions': [],
            'exhaustive': False, 'sourceSplit': 'valid',
            'review': 'Coordinator inspected original and overlay. Source boxes retained only for reviewed regions; unlabelled regions unknown, not human certification.'}
        hashes[str(image)], hashes[str(label)] = sha(image), sha(label)
    if set(cases) != APPROVED:
        raise ValueError('Expected all visually approved scenes')
    atomic_json(destination, {'status': 'COORDINATOR_PARTIAL_REVIEW', 'humanReviewed': False,
        'keepOutsideTrainValTest': True, 'independentTest': False, 'sourceHashes': hashes,
        'selection': 'IDs selected by source hashes before YOLO11s inference; exact/group/pHash screening; visual approval before model comparison.',
        'scope': 'Three additional natural worksite scenes; partial regions only. Same public source, no proof of scene-level independence.',
        'excluded': {r['id']: ('Non-pristine composite/reflection source, posed inspection, or ambiguous headwear; excluded before candidate inference.') for r in records if r['id'] not in APPROVED},
        'cases': cases})
    print(json.dumps({'scenes': len(cases), 'reviewedObjects': sum(len(c['objects']) for c in cases.values())}))


if __name__ == '__main__':
    main()
