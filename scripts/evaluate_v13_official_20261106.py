"""Official same-protocol Val/Test evaluation for the inactive V13 detector checkpoints."""
from __future__ import annotations
import hashlib, json, platform, time
from datetime import datetime, timezone
from pathlib import Path
import torch
from ultralytics import YOLO

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'datasets/shwd_reviewed_v13_corrected_candidate/data.yaml'
OUT=ROOT/'docs/reports/v13-official-evaluation-20261106-maxdet400.json'
if OUT.exists(): raise FileExistsError(OUT)
specs={
 'yolov8':ROOT/'runs/yolov8n_v13_mined_balance_5ep_20261105/weights/best-balanced.pt',
 'yolo11':ROOT/'runs/yolo11n_v13_mined_balance_5ep_20261105/weights/best-balanced.pt',
}
manifest=ROOT/'datasets/shwd_reviewed_v13_corrected_candidate/manifest.json'
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
report={'scope':'Official Ultralytics detector Val/Test evaluation; no candidate activation',
 'createdAt':datetime.now(timezone.utc).isoformat(),'dataset':str(DATA.parent),
 'manifestSha256':sha(manifest),'imgsz':960,'batch':1,'device':'0', 'confidenceForAP':.001,
 'iouForNms':.7,'classes':{'0':'hat','1':'person'},'models':{},'testPixelsRead':True}
for name,path in specs.items():
 model=YOLO(str(path)); item={'checkpoint':str(path.relative_to(ROOT)),'checkpointSha256':sha(path),'task':model.task,'names':model.names,'splits':{}}
 for split in ('val','test'):
  started=time.perf_counter(); metrics=model.val(data=str(DATA),split=split,imgsz=960,batch=1,device=0,workers=0,conf=.001,iou=.7,max_det=400,rect=False,plots=True,save_json=True,project=str(ROOT/'runs/official_eval_20261106_maxdet400'),name=f'{name}_{split}',exist_ok=False)
  per={}
  for pos,idx in enumerate(metrics.box.ap_class_index):
   p,r,ap50,ap=metrics.box.class_result(pos); per[('hat','person')[int(idx)]]={'precision':float(p),'recall':float(r),'map50':float(ap50),'map5095':float(ap)}
  item['splits'][split]={'perClass':per,'map50':float(metrics.box.map50),'map5095':float(metrics.box.map),'speedMs':{k:float(v) for k,v in metrics.speed.items()},'wallSeconds':round(time.perf_counter()-started,3),'saveDir':str(metrics.save_dir)}
  (OUT.parent/'v13-official-evaluation-20261106-progress.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 report['models'][name]=item
 OUT.write_text(json.dumps(report,indent=2),encoding='utf-8')
report['completedAt']=datetime.now(timezone.utc).isoformat(); report['hardware']=torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor(); OUT.write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
