"""Prepare reviewed GDUT-HWD additions; keep source scene groups together."""
from __future__ import annotations

import collections
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from scripts.build_expansion_v4 import DisjointSet, compute_fingerprint, parse_yolo_label

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'datasets/supplement_sources/gdut_hwd_official'
REVIEW = SOURCE / 'review'
OUT = SOURCE / 'prepared_v4'
MAP = {'red': 0, 'white': 0, 'yellow': 0, 'blue': 0, 'none': 1}


def main():
    if OUT.exists():
        raise FileExistsError(f'Refusing overwrite: {OUT}')
    novel = json.loads((REVIEW / 'novel.json').read_text())
    decisions = json.loads((REVIEW / 'visual-review.json').read_text())
    excluded = json.loads((REVIEW / 'excluded.json').read_text())
    signatures = {Path(x['path']).stem: x['phash'] for x in novel}
    for x in excluded:
        fp = compute_fingerprint(Path(x['path']))
        signatures[Path(x['path']).stem] = [fp['phash'], fp['phash_mirror']]
    scenes = DisjointSet()
    stems = sorted(signatures)
    for i, a in enumerate(stems):
        scenes.find(a)
        p, pm = signatures[a]
        for b in stems[:i]:
            q, qm = signatures[b]
            if min((p ^ q).bit_count(), (pm ^ q).bit_count(), (p ^ qm).bit_count()) <= 12:
                scenes.union(a, b)
    # Explicitly reviewed repeated inspection video and rooftop sequence.
    for start, end in [(1227, 1249), (633, 677)]:
        for idx in range(start + 1, end + 1):
            scenes.union(Path(novel[start]['path']).stem, Path(novel[idx]['path']).stem)
    tied = {scenes.find(Path(x['path']).stem) for x in excluded
            if x['reason'] == 'base_near_overlap'}
    OUT.mkdir()
    (OUT / 'labels').mkdir()
    records, rejected = [], []
    class_counts = collections.Counter()
    for idx in decisions['accepted_indices']:
        image_path = Path(novel[idx]['path'])
        stem = image_path.stem
        if scenes.find(stem) in tied:
            rejected.append({'index': idx, 'stem': stem, 'reason': 'scene_component_tied_to_base'})
            continue
        xml_path = SOURCE / 'extracted/Annotations' / f'{stem}.xml'
        xml = ET.parse(xml_path).getroot()
        with Image.open(image_path) as im:
            w, h = im.size
        if (int(xml.findtext('size/width')), int(xml.findtext('size/height'))) != (w, h):
            rejected.append({'index': idx, 'stem': stem, 'reason': 'xml_image_dimensions_mismatch'})
            continue
        lines = []
        try:
            for obj in xml.findall('object'):
                cls = MAP[obj.findtext('name')]
                coords = [float(obj.findtext(f'bndbox/{k}')) for k in ('xmin', 'ymin', 'xmax', 'ymax')]
                if not all(0 <= v <= lim for v, lim in zip(coords, [w, h, w, h])):
                    raise ValueError('source_box_outside_image')
                # VOC inclusive 1-based endpoints -> continuous zero-based edges.
                x1, y1, x2, y2 = max(0, coords[0]-1), max(0, coords[1]-1), coords[2], coords[3]
                if x2 <= x1 or y2 <= y1:
                    raise ValueError('source_degenerate_box')
                lines.append(f'{cls} {(x1+x2)/(2*w):.9f} {(y1+y2)/(2*h):.9f} {(x2-x1)/w:.9f} {(y2-y1)/h:.9f}')
            label = OUT / 'labels' / f'{stem}.txt'
            label.write_text('\n'.join(lines)+'\n', encoding='utf-8')
            boxes = parse_yolo_label(label)
        except (KeyError, TypeError, ValueError) as exc:
            rejected.append({'index': idx, 'stem': stem, 'reason': str(exc)})
            continue
        class_counts.update(b['class'] for b in boxes)
        records.append({
            'id': f'gdut_{stem}', 'image': image_path.resolve().as_posix(),
            'label': label.resolve().as_posix(), 'group': f'gdut_scene_{scenes.find(stem)}',
            'construction_site': True, 'review_status': 'accepted',
            'review_method': 'upstream_annotations_visual_ai', 'subtypes': [],
            'provenance': {
                'source_url': 'https://github.com/wujixiu/helmet-detection',
                'license': 'Standalone image dataset license not specified; repository code Apache-2.0; third-party image rights may apply. No redistribution.',
                'source_xml_sha256': hashlib.sha256(xml_path.read_bytes()).hexdigest(),
                'source_stem': stem, 'visual_review_index': idx,
                'label_mapping': MAP,
                'coordinate_conversion': 'VOC inclusive 1-based -> zero-based edges; source zero minima clamped at zero',
            },
        })
    (OUT / 'candidates.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    stats = {'source_images': len(stems), 'visually_accepted': len(decisions['accepted_indices']),
             'prepared': len(records), 'class_boxes': dict(class_counts), 'excluded': rejected,
             'scene_grouping': 'All 3174 source images: normal/mirror pHash distance <=12 components plus explicit video groups. Reject components tied to base. Heuristic, not a guarantee of scene identity.',
             'annotation_review': 'Upstream labels with automated geometry validation and AI visual samples; no independent human annotation review.'}
    (OUT / 'preparation.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    # Review both classes and head boxes before accepting the frozen merge.
    sample = records[::max(1, len(records)//64)][:64]
    for page in range((len(sample)+15)//16):
        sheet = Image.new('RGB', (1600, 1000), 'white')
        draw = ImageDraw.Draw(sheet)
        for k, record in enumerate(sample[page*16:(page+1)*16]):
            with Image.open(record['image']) as im:
                im = im.convert('RGB')
                pen = ImageDraw.Draw(im)
                for box in parse_yolo_label(Path(record['label'])):
                    x, y, bw, bh = box['bbox']
                    coords = ((x-bw/2)*im.width, (y-bh/2)*im.height, (x+bw/2)*im.width, (y+bh/2)*im.height)
                    pen.rectangle(coords, outline='lime' if box['class']==0 else 'red', width=3)
                im.thumbnail((396, 224))
                x, y = (k%4)*400, (k//4)*250
                sheet.paste(im, (x, y+23))
                draw.text((x+3, y+3), record['id']+' | green=hardhat red=no hardhat', fill='black')
        sheet.save(OUT / f'annotation-sample-{page}.jpg')
    print(json.dumps({k:v for k,v in stats.items() if k!='excluded'}, indent=2))
    print('Excluded:', len(rejected), flush=True)


if __name__ == '__main__':
    main()
