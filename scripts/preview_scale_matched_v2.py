"""Produce a deterministic, stratified visual audit of inherited crop labels."""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'datasets/shwd_scale_matched_no_classroom_crops_v2_20261110'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, default=DATA)
    parser.add_argument('--output-prefix', default='scale-matched-v2-audit')
    args = parser.parse_args()
    data = args.dataset.resolve()
    manifest = json.loads((data / 'manifest.json').read_text(encoding='utf-8'))
    groups = defaultdict(list)
    for row in manifest['records']:
        parent = row['parent_id']
        family = next((p for p in ('PartA_', 'PartB_', 'gdut_', 'shel5k_', 'part2_')
                       if parent.startswith(p)), 'other')
        groups[family].append(row)
    selected, distribution = [], {}
    for family, rows in sorted(groups.items()):
        distribution[family] = {'crops': len(rows), 'labels': dict(sum(
            (Counter(r['crop_label_counts']) for r in rows), Counter()))}
        ordered = sorted(rows, key=lambda r: r['target_crop_projected_min_side_at_960'])
        selected.extend(ordered[round(i * (len(ordered)-1)/7)] for i in range(min(8, len(ordered))))
    panels = []
    for row in selected:
        with Image.open(data / row['image']) as source:
            original = source.convert('RGB')
        overlay = original.copy()
        draw = ImageDraw.Draw(overlay)
        w, h = original.size
        for line in (data / row['label']).read_text().splitlines():
            cls, x, y, bw, bh = map(float, line.split())
            draw.rectangle(((x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h),
                           outline='lime' if cls == 0 else 'red', width=max(1, w//700))
        panel = Image.new('RGB', (960, 330), '#151515')
        panel.paste(ImageOps.contain(original, (476, 290)), (0, 35))
        panel.paste(ImageOps.contain(overlay, (476, 290)), (480, 35))
        ImageDraw.Draw(panel).text((6, 5), f"{row['id']} {row['parent_id']} target={row['target_class']} "
            f"{row['target_crop_projected_min_side_at_960']:.1f}px labels={row['crop_label_counts']}", fill='white')
        panels.append(panel)
    outputs = []
    for start in range(0, len(panels), 8):
        sheet = Image.new('RGB', (1920, 1320), '#151515')
        for index, panel in enumerate(panels[start:start+8]):
            sheet.paste(panel, ((index % 2)*960, (index//2)*330))
        path = ROOT / f'docs/reports/{args.output_prefix}-{start//8+1}-20261110.jpg'
        sheet.save(path, quality=92)
        outputs.append(str(path))
    sizes = {}
    for cls in (0, 1):
        values = sorted(r['target_crop_projected_min_side_at_960']
                        for r in manifest['records'] if r['target_class'] == cls)
        sizes[str(cls)] = {'count': len(values), 'below16': sum(v < 16 for v in values),
                           'atMost24': sum(v <= 24 for v in values),
                           'min': min(values), 'max': max(values),
                           'median': (values[(len(values)-1)//2] + values[len(values)//2])/2}
    stats = {'sourceDistribution': distribution, 'targetSizesAt960': sizes,
             'previewRecordIds': [r['id'] for r in selected],
             'previewPaths': outputs, 'scope': 'Stratified preview, not exhaustive semantic certification'}
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
