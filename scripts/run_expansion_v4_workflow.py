"""Run paired v4 training, then independent evaluation and report export."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.train_expansion_v4 import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='0');p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--report-python',type=Path,required=True)
    p.add_argument('--name',default='expansion_v4_20261021')
    args=p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',args.name):p.error('Invalid experiment name')
    name=args.name;out=ROOT/'docs/model-quality'/name
    state=out/'workflow-status.json'
    if state.exists():raise FileExistsError('Workflow already started; inspect existing state')
    out.mkdir(parents=True,exist_ok=True)
    baseline8=ROOT/'runs/yolov8n_shwd_full_20261019/weights/best.pt'
    baseline11=ROOT/'runs/quality_yolo11_100_20261021/weights/best.pt'
    dataset=ROOT/'datasets/shwd_construction_v4'
    evaluation=ROOT/'runs'/f'{name}_evaluation'
    env={**os.environ,'PYTHONUTF8':'1','PYTHONUNBUFFERED':'1'}
    def execute(script,values,log):
        with log.open('wb') as f:
            subprocess.run([sys.executable,'-u','-X','utf8',str(ROOT/'scripts'/script),*map(str,values)],
                           cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    try:
        atomic_json(state,{'state':'training','dataset':'SHWD+GDUT-v4','autoactivation':False})
        execute('train_expansion_v4.py',['--dataset',dataset,'--name',name,'--epochs',args.epochs,'--device',args.device,
                '--batch',8,'--workers',0,'--threads',4,'--imgsz',640,'--v8-weights',baseline8,'--v11-weights',baseline11],out/'training.log')
        atomic_json(state,{'state':'evaluating','autoactivation':False})
        execute('evaluate_expansion_v4.py',['--dataset',dataset,'--name',name,'--v8-baseline',baseline8,
                '--v11-baseline',baseline11,'--device',args.device,'--output',evaluation],out/'evaluation.log')
        subprocess.run([str(args.report_python),'-X','utf8','-c',
            'import json,sys;from pathlib import Path;from scripts.evaluate_expansion_v4 import write_report;'
            'p=Path(sys.argv[1]);d=json.loads((p/"report.json").read_text(encoding="utf-8"));'
            'write_report(p,d["runs"],d["datasetManifestSha"])',str(evaluation)],cwd=ROOT,env=env,check=True)
        if not (evaluation/'report.docx').is_file():raise RuntimeError('Word report export missing')
        published=ROOT/'docs/reports'
        published.mkdir(parents=True,exist_ok=True)
        for ext in ('md','csv','json','docx'):
            source=evaluation/('metrics.csv' if ext=='csv' else f'report.{ext}')
            shutil.copy2(source,published/f'{name.replace("_","-")}-evaluation.{ext}')
        atomic_json(state,{'state':'completed','evaluation':str(evaluation),'autoactivation':False,
                           'targetMet':json.loads((evaluation/'status.json').read_text())['targetMet']})
    except BaseException as exc:
        atomic_json(state,{'state':'failed','error':str(exc),'autoactivation':False});raise


if __name__=='__main__':main()
