"""Publish audited v6 browsing metadata without changing model results or weights."""
import hashlib
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'datasets/shwd_9000_v6'
EXPECTED={'train':6300,'val':1350,'test':1350}

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def publish(path, value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    os.replace(temporary,path)

def main():
    audit=read(ROOT/'docs/model-quality/exact9000-20261022/independent-audit.json')
    summary=read(DATA/'summary.json')
    digest=hashlib.sha256((DATA/'manifest.json').read_bytes()).hexdigest()
    if audit.get('state')!='passed' or audit.get('manifestSha')!=digest or summary.get('manifestSha')!=digest:
        raise ValueError('A matching independent audit is required')
    metadata=read(DATA/'metadata.json')
    metadata['statistics']=[r for r in metadata['statistics'] if r['split'] in EXPECTED]
    if {r['split']:r['images'] for r in metadata['statistics']}!=EXPECTED:
        raise ValueError('Exact split counts are required')
    metadata['notes']=[
        '9.000 ảnh: Train 6.300, Val 1.350, Test 1.350; seed 42.',
        'Bổ sung 156 ảnh thật có nhãn vào 8.844 ảnh cũ; có ảnh mới ở cả ba tập.',
        '227 ảnh tổng hợp cùng ảnh gốc chỉ nằm trong Train; Val và Test chỉ có ảnh thật.',
        'Các điểm mô hình hiện tại thuộc bộ chia trước; chưa có kết quả kiểm thử độc lập trên v6.',
    ]
    rows={r['id']:r for r in read(DATA/'manifest.json')}
    sample_path=ROOT/'frontend/public/data/samples.json'
    samples=read(sample_path)
    for sample in samples:
        row=rows[sample['id']]
        sample.update(split=row['split'],width=row['width'],height=row['height'])
        sample['boxes']=[[int(t[0]),*map(float,t[1:])] for line in (DATA/row['label']).read_text().splitlines() if (t:=line.split())]
        asset=ROOT/'frontend/public'/sample['src'].lstrip('/')
        if not asset.is_file() or hashlib.sha256(asset.read_bytes()).hexdigest()!=row['sha256']:
            sample['src']='/api/dataset/'+row['image']
    publish(ROOT/'frontend/public/data/dataset.json',metadata)
    publish(sample_path,samples)
    print('Published exact9000 metadata and',len(samples),'samples. Manifest:',digest)

if __name__=='__main__':main()
