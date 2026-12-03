"""Independent read-back of physical v6 files and cross-split relations."""
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
from PIL import Image, ImageOps

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'datasets/shwd_9000_v6'
OUT=ROOT/'docs/model-quality/exact9000-20261022/independent-audit.json'
TARGET={'train':6300,'val':1350,'test':1350}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    rows=json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))
    assert len(rows)==9000 and len({r['id'] for r in rows})==9000
    assert collections.Counter(r['split'] for r in rows)==TARGET
    byid={r['id']:r for r in rows}; groups={}; sources={}; counts={}
    assert len({r['sha256'] for r in rows})==9000
    assert len({r['rgb_hash'] for r in rows})==9000
    old=ROOT/'datasets/shwd_construction_v4/manifest.json'
    assert sha(old)=='70858f11beb5cf8bd7be14dbc89c23ca4524f73ea02bb27a4c69edf770ddf731'
    regression=ROOT/'docs/model-quality/food-caps-20261022/regression-original.png'
    assert sha(regression) not in {r['sha256'] for r in rows}
    for split,n in TARGET.items():
        selected=[r for r in rows if r['split']==split]
        assert {p.relative_to(DATA).as_posix() for p in (DATA/'images'/split).iterdir()}=={r['image'] for r in selected}
        assert {p.relative_to(DATA).as_posix() for p in (DATA/'labels'/split).iterdir()}=={r['label'] for r in selected}
        counts[split]={'images':n,'labels':n,'synthetic':sum(r['synthetic'] for r in selected),'new':sum(r['original_split'] is None for r in selected),'class_boxes':{'0':0,'1':0}}
    for i,r in enumerate(rows):
        split=r['split']; img=DATA/r['image']; label=DATA/r['label']
        assert img.stat().st_nlink==1 and label.stat().st_nlink==1
        assert sha(img)==r['sha256'] and sha(label)==r['label_sha256']
        with Image.open(img) as im:
            assert ImageOps.exif_transpose(im).size==(r['width'],r['height'])
        c=collections.Counter()
        for line in label.read_text(encoding='utf-8').splitlines():
            if not line.strip():continue
            tokens=line.split(); assert len(tokens)==5 and tokens[0] in ('0','1')
            x,y,w,h=map(float,tokens[1:]); assert all(map(math.isfinite,[x,y,w,h]))
            assert w>0 and h>0 and x-w/2>=-1e-6 and x+w/2<=1.000001 and y-h/2>=-1e-6 and y+h/2<=1.000001
            c[tokens[0]]+=1
        assert c and {'0':c['0'],'1':c['1']}==r['class_counts']
        for cls in ('0','1'):counts[split]['class_boxes'][cls]+=c[cls]
        for container,key in [(groups,'group'),(sources,'source_group')]:
            assert container.setdefault(r[key],split)==split
        if r['synthetic']:
            assert split=='train' and byid[r['parent_id']]['split']=='train'
            assert byid[r['parent_id']]['group']==r['group']
        if (i+1)%1500==0:print('AUDIT',i+1,flush=True)
    with (DATA/'reports/split_manifest.csv').open(encoding='utf-8') as f:
        exported=list(csv.DictReader(f)); assert len(exported)==9000
        assert {(r['id'],r['split'],r['output_image'],r['output_label']) for r in exported}=={(r['id'],r['split'],r['image'],r['label']) for r in rows}
    sig=[(int(r['phash'],16),int(r['phash_mirror'],16),r['split']) for r in rows]
    near_pairs=0
    for i,(p,pm,s) in enumerate(sig):
        for q,qm,t in sig[i+1:]:
            if min((p^q).bit_count(),(pm^q).bit_count(),(p^qm).bit_count(),(pm^qm).bit_count())<=8:
                near_pairs+=1; assert s==t
    report={'state':'passed','totalImages':9000,'counts':counts,'manifestSha':sha(DATA/'manifest.json'),
            'groups':len(groups),'sourceGroups':len(sources),'relatedPairs':near_pairs,'exactDuplicateFiles':0,
            'exactDuplicatePixels':0,'pixelDuplicateCheckSource':'Fresh decoded RGB fingerprints during builder preflight; independent audit confirms copied file hashes',
            'crossSplitRelatedPairs':0,'sourceV4ManifestUnchanged':True,'physicalCopiesNoHardlinks':True,
            'allLabelsParsed':True,'userFoodCapImageExcluded':True,'newIndependentModelScoresMeasured':False}
    OUT.write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2))

if __name__=='__main__':main()
