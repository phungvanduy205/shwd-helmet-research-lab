"""Audit copied expansion files, export browser inventory, freeze final metadata."""
from __future__ import annotations

import collections
import csv
import json
from pathlib import Path

from PIL import Image

from scripts.build_expansion_v4 import compute_fingerprint, parse_yolo_label
from scripts.train_expansion_v4 import sha256_file, validate_dataset

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'datasets/shwd_construction_v4'
EVIDENCE=ROOT/'docs/model-quality/expansion-v4-20261021'


def main():
    manifest_path=DATA/'manifest.json';summary_path=DATA/'summary.json'
    manifest=json.loads(manifest_path.read_text());summary=json.loads(summary_path.read_text())
    if (DATA/'audit.json').exists():raise FileExistsError('Audit/freeze already completed')
    if (ROOT/'runs/expansion_v4_20261021_status.json').exists():raise ValueError('Cannot alter metadata after training starts')
    references=json.loads((ROOT/'datasets/supplement_sources/gdut_hwd_official/review/base-signatures.json').read_text())
    groups=collections.defaultdict(set);new_fps=[];inventory=[]
    stats={s:dict(split=s,images=0,hat_objects=0,person_objects=0,total_objects=0,
                  images_with_hat=0,images_with_person=0,empty_images=0) for s in ('train','val','test')}
    for index,record in enumerate(manifest):
        image,label=DATA/record['image'],DATA/record['label']
        if sha256_file(image)!=record['sha256'] or sha256_file(Path(record['source_image']))!=record['sha256']:
            raise ValueError(f'Image copy/source mismatch: {image}')
        label_sha=sha256_file(label)
        if label_sha!=sha256_file(Path(record['source_label'])):raise ValueError(f'Label source mismatch: {label}')
        if record.get('label_sha256',label_sha)!=label_sha:raise ValueError('Label manifest mismatch')
        record['label_sha256']=label_sha
        boxes=parse_yolo_label(label,allow_empty=not record['is_new'])
        counts=collections.Counter(b['class'] for b in boxes)
        if record['class_counts']!={'0':counts[0],'1':counts[1]}:raise ValueError('Class count mismatch')
        with Image.open(image) as im:w,h=im.size
        record.update(width=w,height=h)
        inventory.append(dict(id=record['id'],width=w,height=h,hat_objects=counts[0],person_objects=counts[1]))
        s=stats[record['split']];s['images']+=1;s['hat_objects']+=counts[0];s['person_objects']+=counts[1]
        s['total_objects']+=len(boxes);s['images_with_hat']+=int(counts[0]>0);s['images_with_person']+=int(counts[1]>0);s['empty_images']+=int(not boxes)
        if record['is_new']:
            groups[record['group']].add(record['split'])
            fp=compute_fingerprint(image)
            if fp['rgb_hash']!=record['rgb_hash'] or hex(fp['phash'])!=record['phash']:raise ValueError('Fingerprint mismatch')
            for ref in references:
                p,pm=ref['phash']
                distance=min((p^fp['phash']).bit_count(),(pm^fp['phash']).bit_count(),(p^fp['phash_mirror']).bit_count())
                if distance<=8:raise ValueError(f'New image near base/heldout: {image}')
            for other in new_fps:
                distance=min((other['phash']^fp['phash']).bit_count(),(other['phash_mirror']^fp['phash']).bit_count(),(other['phash']^fp['phash_mirror']).bit_count())
                if distance<=8:raise ValueError(f'New images near duplicate: {image}')
            new_fps.append(fp)
        if (index+1)%1000==0:print(f'Audited {index+1}/{len(manifest)}',flush=True)
    if any(len(v)!=1 for v in groups.values()):raise ValueError('Scene group crosses splits')
    reports=DATA/'reports';reports.mkdir()
    with (reports/'image_inventory.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['id','width','height','hat_objects','person_objects']);writer.writeheader();writer.writerows(inventory)
    with (reports/'split_manifest.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['id','split','output_image','output_label']);writer.writeheader()
        writer.writerows(dict(id=r['id'],split=r['split'],output_image=r['image'],output_label=r['label']) for r in manifest)
    manifest_path.write_text(json.dumps(manifest,indent=2,ensure_ascii=True),encoding='utf-8')
    summary['manifest_digest']=sha256_file(manifest_path);summary['source_hashes']['manifest_digest']=summary['manifest_digest']
    summary_path.write_text(json.dumps(summary,indent=2),encoding='utf-8')
    meta=validate_dataset(DATA)
    audit={'state':'passed','manifestSha':meta['manifest_sha'],'totalImages':len(manifest),'newImages':len(new_fps),
           'newSceneGroups':len(groups),'splits':summary['splits'],'statistics':list(stats.values()),
           'checks':{'physical_copy_sha256':True,'source_image_and_label_sha256':True,'label_geometry_and_class_counts':True,
                     'new_vs_base_heldout_phash_mirror_min_distance_gt8':True,'new_pairwise_phash_mirror_min_distance_gt8':True,
                     'new_scene_groups_single_split':True},
           'limits':['pHash/scene heuristics cannot prove absence of every resized crop or same-site scene.',
                     'Historical base split scene leakage was not repaired; base files preserved.',
                     'Upstream labels have AI visual review samples, not a complete independent human audit.']}
    (DATA/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    (EVIDENCE/'dataset-audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    metadata={'source':'SHWD + construction supplements + GDUT-HWD v4','statistics':list(stats.values()),
              'mapping':{'0':'hat','1':'person'},'seed':42,'splitMode':'preserved-base-plus-grouped-expansion',
              'version':'v4','manifestSha':meta['manifest_sha'],'counts':summary['splits'],
              'notes':['Giữ nguyên 7.844 ảnh của bộ v3, gồm dữ liệu gốc và phần bổ sung trước đó.',
                       'Bổ sung 1.000 ảnh công trường thực từ GDUT-HWD; có ảnh mới trong train, val và test.',
                       '227 ảnh tổng hợp cũ chỉ nằm trong train; 1.000 ảnh v4 là ảnh thực, không phải augmentation.',
                       'Nhãn person chỉ vùng đầu không có mũ bảo hộ công trường, không phải toàn thân.',
                       'Test SHWD lịch sử được giữ nguyên; đánh giá ảnh mới phải báo cáo riêng.',
                       'Không có cam kết mọi vật che đầu đã được phân biệt đúng; độ phủ vật che đầu còn hạn chế.',
                       *audit['limits']]}
    (EVIDENCE/'dataset-metadata.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(audit,indent=2),flush=True)


if __name__=='__main__':main()
