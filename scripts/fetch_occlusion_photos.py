"""Download a bounded set of construction head-cover candidates for visual review."""
import concurrent.futures
import io
import json
from pathlib import Path

import requests
from PIL import Image, ImageOps, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'datasets/supplement_sources/occlusion_real_v1'
IDS = [40097996, 40059289, 40059290, 14422688, 21832854, 30571028,
       14470702, 9762080, 35837136, 34668592, 11091154, 36096131,
       12243529, 9491882, 9227534, 9227531, 12327262, 9171716, 37556467]


def fetch(n):
    path = OUT / 'images' / f'pexels_{n}.jpg'
    url = f'https://images.pexels.com/photos/{n}/pexels-photo-{n}.jpeg?auto=compress&cs=tinysrgb&w=960'
    if not path.exists():
        response = requests.get(url, timeout=45)
        response.raise_for_status()
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(response.content))).convert('RGB')
        image = ImageOps.pad(image, (640, 640), color=(114, 114, 114))
        image.save(path, quality=95)
    return {'id': f'pexels_{n}', 'url': url, 'source_page': f'https://www.pexels.com/photo/{n}/',
            'license': 'Pexels License', 'image': path.relative_to(ROOT).as_posix(),
            'status': 'pending visual review'}


if __name__ == '__main__':
    (OUT / 'images').mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(fetch, IDS))
    (OUT / 'candidates.json').write_text(json.dumps(rows, indent=2)+'\n')
    for start in range(0, len(rows), 9):
        sheet = Image.new('RGB', (1440, 1500), 'white')
        for j, row in enumerate(rows[start:start+9]):
            image = Image.open(ROOT / row['image']).resize((480, 480))
            sheet.paste(image, (j%3*480, j//3*500+20))
            ImageDraw.Draw(sheet).text((j%3*480, j//3*500), f"{start+j}: {row['id']}", fill='black')
        sheet.save(OUT / f'page-{start//9}.jpg', quality=93)
    print(f'Downloaded {len(rows)} candidates; no labels accepted yet.')
