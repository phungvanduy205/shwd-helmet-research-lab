"""Train-only weighted tiny-head ablation using frozen contextual features."""
from __future__ import annotations
import copy, hashlib, json, time
from datetime import datetime, timezone
from pathlib import Path
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/hardhat_context_v13_20261105'
SEL = ROOT / 'runs/stratified_head_v13_20261105'
OUT = ROOT / 'runs/tiny_head_weighted_v13_20261106_retry'
if OUT.exists():
    raise FileExistsError(OUT)
started = time.perf_counter()
torch.set_num_threads(4)

rows = [json.loads(x) for x in (SEL / 'selected-crops.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
train_rows = [r for r in rows if r['split'] == 'train']
val_rows = [r for r in rows if r['split'] == 'val']
train_tight = torch.load(SEL / 'train-features.pt', map_location='cpu', weights_only=True)['features'].float()
val_tight = torch.load(SEL / 'val-features.pt', map_location='cpu', weights_only=True)['features'].float()
train_ctx = torch.load(RUN / 'train-context-features.pt', map_location='cpu', weights_only=True)['context_features'].float()
val_ctx = torch.load(RUN / 'val-context-features.pt', map_location='cpu', weights_only=True)['context_features'].float()
train_x = torch.cat([train_tight, train_ctx], 1)
val_x = torch.cat([val_tight, val_ctx], 1)
train_y = torch.tensor([1.0 if r['class_id'] == 0 else 0.0 for r in train_rows], dtype=torch.float32)
val_y = torch.tensor([1.0 if r['class_id'] == 0 else 0.0 for r in val_rows], dtype=torch.float32)

image_ids = sorted({str(r['image_id']) for r in train_rows})
fit_ids = {i for n, i in enumerate(image_ids) if int(hashlib.sha256(f'42:{i}'.encode()).hexdigest(), 16) % 10 < 8}
fit_idx = torch.tensor([i for i, r in enumerate(train_rows) if str(r['image_id']) in fit_ids])
stop_idx = torch.tensor([i for i, r in enumerate(train_rows) if str(r['image_id']) not in fit_ids])
tiny = torch.tensor([r['size_bin'] == '[5,16)' and r['class_id'] == 0 for r in train_rows])

class PairedMLP(nn.Module):
    def __init__(self):
        super().__init__(); self.net = nn.Sequential(nn.Linear(1024, 64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

def metrics(model, x, y, rows_):
    model.eval()
    with torch.inference_mode(): p = torch.sigmoid(model(x)).tolist()
    candidates = sorted(set([round(i/200, 6) for i in range(1,200)] + p))
    best = None
    for t in candidates:
        pred = [1 if q >= t else 0 for q in p]
        tp = sum(a == 1 and b == 1 for a,b in zip(y.tolist(), pred)); fp = sum(a == 0 and b == 1 for a,b in zip(y.tolist(), pred))
        tn = sum(a == 0 and b == 0 for a,b in zip(y.tolist(), pred)); fn = sum(a == 1 and b == 0 for a,b in zip(y.tolist(), pred))
        vals = [tp/(tp+fp) if tp+fp else 0, tp/(tp+fn) if tp+fn else 0, tn/(tn+fn) if tn+fn else 0, tn/(tn+fp) if tn+fp else 0]
        key = (min(vals), sum(vals)/4, -abs(t-.5))
        if best is None or key > best[0]: best = (key,t,(tp,fp,tn,fn),vals,p)
    _,t,(tp,fp,tn,fn),vals,p = best
    tiny_i = [i for i,r in enumerate(rows_) if r['size_bin']=='[5,16)' and r['class_id']==0]
    tiny_recall = sum(p[i] >= t for i in tiny_i)/len(tiny_i) if tiny_i else None
    return {'threshold':t,'rates':{'hardhatPrecision':vals[0],'hardhatRecall':vals[1],'nonhardhatPrecision':vals[2],'nonhardhatRecall':vals[3],'min4':min(vals)},'confusion':{'tp':tp,'fp':fp,'tn':tn,'fn':fn},'tinyHardhatRecall':tiny_recall}

OUT.mkdir()
result={'scope':'Train-only weighted tiny-head ablation on frozen paired features; not HTTP, AP or independent Test','createdAt':datetime.now(timezone.utc).isoformat(),'sourceRun':str(RUN.relative_to(ROOT)),'candidateInactive':True,'configs':[]}
for name, tiny_weight in [('tiny-weight-2',2.0),('tiny-weight-3',3.0),('tiny-weight-4',4.0)]:
    torch.manual_seed(42); model=PairedMLP(); opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01); loss_fn=nn.BCEWithLogitsLoss(reduction='none')
    w=torch.ones(len(train_rows)); w[tiny] = tiny_weight
    best_loss=float('inf'); best_state=None; best_step=0
    for step in range(1600):
        model.train(); opt.zero_grad(); loss=(loss_fn(model(train_x[fit_idx]),train_y[fit_idx]) * w[fit_idx]).mean(); loss.backward(); opt.step()
        model.eval(); stop_loss=loss_fn(model(train_x[stop_idx]),train_y[stop_idx]).mean().item()
        if stop_loss < best_loss: best_loss=stop_loss; best_state=copy.deepcopy(model.state_dict()); best_step=step
    model.load_state_dict(best_state)
    val=metrics(model,val_x,val_y,val_rows); state=OUT/(name+'.pt'); torch.save(model.state_dict(),state)
    row={'name':name,'tinyWeight':tiny_weight,'bestStep':best_step,'bestStopLoss':best_loss,'stateSha256':hashlib.sha256(state.read_bytes()).hexdigest(),'val':val}
    result['configs'].append(row); (OUT/'experiment.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
result['completedAt']=datetime.now(timezone.utc).isoformat(); result['wallSeconds']=round(time.perf_counter()-started, 3)
(OUT/'experiment.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
