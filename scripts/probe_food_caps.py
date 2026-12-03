"""CPU-only incident probe; does not alter active inference or training."""
import copy
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ['SHWD_INFERENCE_DEVICE']='cpu'
os.environ['SHWD_INFERENCE_THREADS']='4'
from PIL import Image
import torch
from backend.app import load_model, ROOT
from backend.helmet_verifier import load_verifier

OUT=ROOT/'docs/model-quality/food-caps-20261022'
PROMPTS=[
 'a photo of a food processing worker wearing a soft cloth sanitary cap with a mesh hair net',
 'a fabric food factory hygiene hat with a visor and mesh covering the hair',
 'a person wearing a soft textile kitchen uniform cap and a face mask',
 'a food service worker wearing a washable cloth work cap with a hairnet',
]

def main():
 torch.set_num_threads(4)
 im=Image.open(OUT/'regression-original.png').convert('RGB')
 v=load_verifier(ROOT)
 import clip
 with torch.inference_mode():
  features=v._model.encode_text(clip.tokenize(PROMPTS)).float()
  features=features/features.norm(dim=-1,keepdim=True)
  proto=features.mean(dim=0,keepdim=True); proto=proto/proto.norm(dim=-1,keepdim=True)
  v._neg_prototypes=torch.cat([v._neg_prototypes,proto],dim=0)
  v.negative_categories.append('food_hygiene_cap')
 outputs={}
 regions=[(0,0,480,640),(0,0,480,320),(0,160,288,448),(192,160,480,448),(0,320,288,640),(192,320,480,640)]
 for key in ['yolov8','yolo11']:
  model=load_model(key); cases=[]
  for size in [640,960]:
   for region in regions:
    x,y,x2,y2=region
    result=model.predict(im.crop(region),conf=.05,imgsz=size,rect=False,iou=.5,max_det=300,device='cpu',verbose=False)[0]
    dets=[{'classId':int(c),'label':['hat','person'][int(c)],'confidence':float(s),'box':[b[0]+x,b[1]+y,b[2]+x,b[3]+y]} for b,c,s in zip(result.boxes.xyxy.tolist(),result.boxes.cls.tolist(),result.boxes.conf.tolist())]
    checked=v.verify(im,dets)
    cases.append({'imgsz':size,'region':region,'detections':checked})
    print(key,size,region,[(d['label'],round(d['confidence'],3),[round(b) for b in d['box']],d.get('verification',{}).get('margin')) for d in checked],flush=True)
  outputs[key]=cases
 (OUT/'probe.json').write_text(json.dumps({'experimental_food_prompts':PROMPTS,'outputs':outputs},indent=2),encoding='utf-8')

if __name__=='__main__':main()
