"""Prepare the locally reviewed, immutable inputs for the exact 9000 split."""
import collections
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_expansion_v4 import DisjointSet, compute_fingerprint, parse_yolo_label

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/model-quality/exact9000-20261022'
SOURCE = ROOT / 'datasets/supplement_sources/gdut_hwd_official'
BASE = ROOT / 'datasets/shwd_construction_v4'
# Visible building/civil works and infrastructure installation/maintenance only.
ACCEPTED = [1956,1957,1959,1963,1965,1966,1967,1968,1975,1976,1978,1980,
            1981,1983,1985,1988,1989,1990,1992,1993,1996,1997,1998,1999,
            2001,2002,2004,2005,2006,2007,2010,2012,2013,2014,2015,2016,
            2017,2018,2019,2020,2021,2023,2025,2028,2030,2033,2035,2036,
            2037,2039,2040,2042,2044,2045,2046,2049,2050,2054,2055,2059,
            2061,2063,2065,2068,2071,2072,2075,2077,2078,2079,2081,2082,
            2084,2085,2087,2091,2093,2094,2095]
MAP = {'red':0,'white':0,'yellow':0,'blue':0,'none':1}

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=True, indent=2), encoding='utf-8')

def main():
    if (OUT/'normalized.json').exists():
        raise FileExistsError('Inputs already frozen')
    base = read(BASE/'manifest.json')
    novel = read(SOURCE/'review/novel.json')
    excluded = read(SOURCE/'review/excluded.json')
    signatures = {Path(r['path']).stem:r['phash'] for r in novel}
    for r in excluded:
        fp=compute_fingerprint(Path(r['path']))
        signatures[Path(r['path']).stem]=[fp['phash'],fp['phash_mirror']]
    scene=DisjointSet(); stems=sorted(signatures)
    for i,a in enumerate(stems):
        scene.find(a); p,pm=signatures[a]
        for b in stems[:i]:
            q,qm=signatures[b]
            if min((p^q).bit_count(),(pm^q).bit_count(),(p^qm).bit_count())<=12:
                scene.union(a,b)
    for start,end in [(633,677),(1227,1249)]:
        for i in range(start+1,end+1):
            scene.union(Path(novel[start]['path']).stem,Path(novel[i]['path']).stem)
    tied={scene.find(Path(x['path']).stem) for x in excluded if x['reason']=='base_near_overlap'}
    provenance={r['id']:r for r in read(ROOT/'datasets/shwd_construction_occlusion_v3/provenance.json')}
    supplements={r['id']:r for r in read(ROOT/'datasets/shwd_construction_occlusion_v3/supplement-provenance.json')}
    cached={Path(r['path']).stem:r['phash'] for r in read(SOURCE/'review/base-signatures.json')}
    records=[]; hashes=[]
    for r in base:
        ident=r['id']; prov=provenance.get(ident,{})
        supplement=supplements.get(ident,{})
        if ident.startswith('gdut_'):
            group='gdut_scene_'+scene.find(ident[5:]); ph=signatures[ident[5:]]
        else:
            group=prov.get('source_group', supplement.get('group',r['group']))
            ph=cached.get(ident)
            if not ph or int(r['phash'],16)!=ph[0]:
                fp=compute_fingerprint(BASE/r['image']); ph=[fp['phash'],fp['phash_mirror']]
        record={'id':ident,'image':str((BASE/r['image']).resolve()),'label':str((BASE/r['label']).resolve()),
                'original_split':r['split'],'group':group,'synthetic':prov.get('synthetic',False),
                'parent_id':prov.get('parent_id'),'provenance':{**r['provenance'],'inherited_provenance':prov or supplement},
                'sha256':r['sha256'],'label_sha256':r['label_sha256'],'phash':ph[0],'phash_mirror':ph[1]}
        records.append(record); hashes.append(ph)
    ids={r['id'] for r in records}; shas={r['sha256'] for r in records}; rgbs={r['rgb_hash'] for r in base}
    prepared=[r for r in read(SOURCE/'prepared_v4/candidates.json') if r['id'] not in ids]
    label_dir=OUT/'new-labels'; label_dir.mkdir(exist_ok=True)
    rejected=[]; added=[]
    pool=prepared+[{'id':'gdut_'+Path(novel[i]['path']).stem,'image':novel[i]['path'],
                    'provenance':{'visual_review_index':i}} for i in ACCEPTED]
    for r in pool:
        if len(added)==156: break
        ident=r['id']; stem=ident[5:]
        if ident in ids: continue
        if scene.find(stem) in tied:
            rejected.append({'id':ident,'reason':'scene_tied_to_base'}); continue
        ph=signatures[stem]
        if any(min((ph[0]^q).bit_count(),(ph[1]^q).bit_count(),(ph[0]^qm).bit_count())<=8 for q,qm in hashes):
            rejected.append({'id':ident,'reason':'near_existing_or_selected'}); continue
        fp=compute_fingerprint(Path(r['image']))
        if fp['sha256'] in shas or fp['rgb_hash'] in rgbs:
            rejected.append({'id':ident,'reason':'exact_duplicate'}); continue
        xmlpath=SOURCE/'extracted/Annotations'/f'{stem}.xml'; xml=ET.parse(xmlpath).getroot()
        w,h=fp['width'],fp['height']
        if (int(xml.findtext('size/width')),int(xml.findtext('size/height')))!=(w,h):
            rejected.append({'id':ident,'reason':'dimensions'}); continue
        lines=[]
        for obj in xml.findall('object'):
            cls=MAP[obj.findtext('name')]
            x1,y1,x2,y2=[float(obj.findtext('bndbox/'+k)) for k in ('xmin','ymin','xmax','ymax')]
            if not (0<=x1<=w and 0<=x2<=w and 0<=y1<=h and 0<=y2<=h):
                raise ValueError('Out of bounds source: '+ident)
            x1=max(0,x1-1); y1=max(0,y1-1)
            lines.append(f'{cls} {(x1+x2)/(2*w):.9f} {(y1+y2)/(2*h):.9f} {(x2-x1)/w:.9f} {(y2-y1)/h:.9f}')
        label=label_dir/f'{ident}.txt'; label.write_text('\n'.join(lines)+'\n',encoding='utf-8')
        parse_yolo_label(label)
        prov={**r['provenance'],'source_url':'https://github.com/wujixiu/helmet-detection',
              'source_xml_sha256':hashlib.sha256(xmlpath.read_bytes()).hexdigest(),
              'review_method':'AI visual domain review; upstream annotation geometry validation; not human certification',
              'domain':'construction and civil/electrical infrastructure works',
              'license':'Image rights not established for redistribution; local research only',
              'label_mapping':MAP,'coordinate_conversion':'VOC inclusive 1-based to zero-based edges'}
        record={'id':ident,'image':str(Path(r['image']).resolve()),'label':str(label.resolve()),
                'original_split':None,'group':'gdut_scene_'+scene.find(stem),'synthetic':False,'parent_id':None,
                'provenance':prov,'sha256':fp['sha256'],'label_sha256':hashlib.sha256(label.read_bytes()).hexdigest(),
                'phash':fp['phash'],'phash_mirror':fp['phash_mirror']}
        added.append(record); ids.add(ident); shas.add(fp['sha256']); rgbs.add(fp['rgb_hash']); hashes.append(ph)
    write(OUT/'selection-review.json',{'additional_selected':len(added),'prepared_unused':len(prepared),
          'reviewed_new_indices':ACCEPTED,'rejected':rejected,'selected_ids':[r['id'] for r in added]})
    write(OUT/'additional-candidates.json',added)
    print('ADDITIONAL',len(added),'REJECTED',len(rejected),flush=True)
    if len(added)!=156: raise ValueError('Need more reviewed candidates before freezing9000')
    records+=added
    write(OUT/'normalized.json',records)
    print('FROZEN',len(records),'synthetic',sum(r['synthetic'] for r in records),flush=True)

if __name__=='__main__': main()
