"""One-off visual review packet, frozen before V3 checkpoint evaluation."""
import json
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps
from scripts.prepare_p2_scene_check import blocked, IDS as OLD_IDS
from scripts.render_smallhead_expansion_review import sha

ROOT = Path(__file__).resolve().parents[1]
IDS = ('2319', '1861', '963', '1445', '3201', '2291', '436', '182',
       '2052', '359', '3861', '2900')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--finalize-reviewed-four', action='store_true')
    args = parser.parse_args()
    output = ROOT / 'docs/model-quality/scale-matched-v3-fresh-scenes-20261110'
    if args.finalize_reviewed_four:
        source = output / 'reviewed-regions.json'
        target = output / 'approved-regions.json'
        if target.exists():
            raise FileExistsError(target)
        data = json.loads(source.read_text(encoding='utf-8'))
        keep = {'roboflow_hardhats_v2_valid_' + suffix for suffix in ('2319', '1861', '963', '2052')}
        data['excludedBeforeInference'] = {name: 'Prominent source mirror/composite artifact; not used for real-scene gate'
                                          for name in data['cases'] if name not in keep}
        data['cases'] = {name: row for name, row in data['cases'].items() if name in keep}
        if len(data['cases']) != 4:
            raise ValueError('Expected all four visually selected cases')
        for row in data['cases'].values():
            row['review'] = 'Coordinator inspected original/overlay. Helmet source boxes retained for partial reviewed regions only. Unannotated people remain unscored.'
        data.update(status='COORDINATOR_PARTIAL_REVIEW', humanReviewed=False,
                    reviewLimit='All four contain visible worksite hats. Source 2319 has minor copied border content; no pristine-original or scene independence certification. All reviewed objects are class hat, not person.')
        target.write_text(json.dumps(data, indent=2), encoding='utf-8')
        print(json.dumps({'approvedScenes': len(data['cases']), 'excludedBeforeInference': 8,
                         'reviewedHatRegions': sum(len(c['objects']) for c in data['cases'].values())}))
        return
    if output.exists():
        raise FileExistsError(output)
    packet = ROOT / 'docs/model-quality/large-construction1000-review-20261109/records.json'
    records = json.loads(packet.read_text(encoding='utf-8'))
    paths = [packet, ROOT / 'backend/models/active.json',
             ROOT / 'datasets/shwd_reviewed_v13_corrected_candidate/manifest.json',
             ROOT / 'datasets/shwd_reviewed_v16_append40_candidate/manifest.json',
             ROOT / 'docs/model-quality/protected-image-index-with-development-20261108.json',
             ROOT / 'docs/model-quality/tiny-hat-intake-audit-20261107/base-image-index.json',
             ROOT / 'docs/model-quality/development-image-exclusions.json']
    paths.extend(sorted((ROOT / 'datasets').glob('shwd_reviewed_v11_smallhead*/manifest.json')))
    protected = {str(p): sha(p) for p in paths}
    references = [r for r in records if r['id'] in OLD_IDS]
    for path in paths[2:]:
        value = json.loads(path.read_text(encoding='utf-8'))
        references.extend(value if isinstance(value, list) else value['records'])
    cases, panels, selected = {}, [], []
    for suffix in IDS:
        item_id = 'roboflow_hardhats_v2_valid_' + suffix
        row = next(r for r in records if r['id'] == item_id)
        image, label = Path(row['image']), Path(row['label'])
        if (row['source_split'] != 'valid' or blocked(row, references + selected)
                or sha(image) != row['file_sha256'] or sha(label) != row['actual_label_sha256']):
            raise ValueError('Changed/overlapping source: ' + item_id)
        protected[str(image)], protected[str(label)] = sha(image), sha(label)
        with Image.open(image) as source:
            original = source.convert('RGB')
        overlay = original.copy()
        draw = ImageDraw.Draw(overlay)
        objects = []
        for index, annotation in enumerate(row['mapped_boxes'], 1):
            cx, cy, w, h = annotation['bbox']
            box = [(cx-w/2)*original.width, (cy-h/2)*original.height,
                   (cx+w/2)*original.width, (cy+h/2)*original.height]
            objects.append({'id': f'head-{index}', 'classId': annotation['class_id'], 'box': box})
            draw.rectangle(box, outline='lime' if annotation['class_id'] == 0 else 'red', width=2)
            draw.text((box[0], max(0, box[1]-12)), str(index), fill='yellow')
        cases[item_id] = {'image': str(image.relative_to(ROOT)), 'inputSha256': sha(image),
            'sourceSplit': 'valid', 'sourceFilenameGroup': row['source_filename_group'],
            'objects': objects, 'negativeRegions': [], 'exhaustive': False,
            'review': 'PENDING_VISUAL_REVIEW; source regions only, not exhaustive ground truth'}
        panel = Image.new('RGB', (1280, 670), '#151515')
        panel.paste(ImageOps.contain(original, (636, 636)), (0, 32))
        panel.paste(ImageOps.contain(overlay, (636, 636)), (640, 32))
        ImageDraw.Draw(panel).text((5, 7), item_id, fill='white')
        panels.append(panel)
        selected.append(row)
    output.mkdir()
    annotations = {'scope': 'New candidate-evaluation scenes, limited reviewed regions. Not independent Test or global P/R.',
        'status': 'PENDING_VISUAL_REVIEW', 'humanReviewed': False, 'keepOutsideTrainValTest': True,
        'selection': '12 IDs chosen before V3 checkpoint evaluation; source valid, 5-35 source heads, tiny hat<=24 projected px; hash ordering; exact/group/pHash<=6 exclusion.',
        'sourceHashes': protected, 'cases': cases}
    (output / 'reviewed-regions.json').write_text(json.dumps(annotations, indent=2), encoding='utf-8')
    for start in range(0, len(panels), 4):
        canvas = Image.new('RGB', (2560, 1340), '#151515')
        for i, panel in enumerate(panels[start:start+4]):
            canvas.paste(panel, ((i % 2)*1280, (i//2)*670))
        canvas.save(output / f'review-{start//4+1}.jpg', quality=93)
    for path, digest in protected.items():
        if sha(Path(path)) != digest:
            raise ValueError('Protected input changed: ' + path)
    print(json.dumps({'output': str(output), 'scenes': len(cases),
                     'sourceRegions': sum(len(c['objects']) for c in cases.values())}))


if __name__ == '__main__':
    main()
