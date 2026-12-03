"""Render deterministic examples of cached per-head HTTP losses for visual review."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from scripts.render_smallhead_expansion_review import sha

ROOT = Path(__file__).resolve().parents[1]


def render(trace_path, catalog_path, output):
    if output.exists() or not output.resolve().is_relative_to(ROOT):
        raise ValueError('Use a new in-project review directory')
    trace = json.loads(trace_path.read_text(encoding='utf-8'))
    records = json.loads(catalog_path.read_text(encoding='utf-8'))
    sources = {Path(r['image']).name: r for r in records}
    output.mkdir()
    chosen = []
    for group, reason in enumerate(('final_classifier:person',
            'final_verification:non_industrial_helmet',
            'no_final_localization_stage_unknown'), 1):
        losses = sorted([r for r in trace['losses'] if r['class'] == 'hat'
                         and r['observedFinalReason'] == reason], key=lambda r: (r['file'], r['gtId']))
        indices = sorted({round(i * (len(losses)-1)/3) for i in range(4)})
        canvas = Image.new('RGB', (1200, len(indices)*320), '#f4f0e8')
        draw = ImageDraw.Draw(canvas)
        for row, index in enumerate(indices):
            loss = losses[index]
            record = sources[loss['file']]
            path = Path(record['image'])
            if sha(path) != record['sha256']:
                raise ValueError('Original image changed')
            original = Image.open(path).convert('RGB')
            x, y, width, height = loss['gtBoxXYWH']
            full = original.copy()
            ImageDraw.Draw(full).rectangle((x, y, x+width, y+height), outline='red', width=3)
            full = ImageOps.contain(full, (780, 282))
            canvas.paste(full, (10, row*320+30))
            margin = max(width, height)*.7
            crop = original.crop((max(0, int(x-margin)), max(0, int(y-margin)),
                                  min(original.width, int(x+width+margin+1)),
                                  min(original.height, int(y+height+margin+1))))
            crop = ImageOps.contain(crop, (360, 282))
            canvas.paste(crop, (820, row*320+30))
            draw.text((10, row*320+8), f"{loss['file']} | GT {loss['gtId']} | {reason}", fill='black')
            chosen.append({'sheet': group, 'row': row, **loss})
        canvas.save(output / f'review-{group}.jpg', quality=92)
    (output / 'selected.json').write_text(json.dumps({'traceSha256': sha(trace_path),
        'catalogSha256': sha(catalog_path), 'selection': 'Evenly spaced sorted loss rows, no manual best-case selection',
        'rows': chosen}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--catalog', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    render(args.trace, args.catalog, args.output)
