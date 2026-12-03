"""Train a separate crop classifier with TRAIN-only resolution augmentation.

VAL selects the operating threshold. TEST and user regression images are never
opened by this script. Existing checkpoints and dataset files stay untouched.
"""
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    import torch
    from PIL import Image
    from backend.supervised_head import load_clip_encoder, predict_prob, compute_binary_metrics
    from scripts.train_supervised_head import train_logistic_head
    torch.set_num_threads(4)
    source = ROOT / 'runs/supervised_head_v6_20261022'
    dataset = ROOT / 'datasets/shwd_9000_v6'
    out = ROOT / 'runs/size_aware_head_20261029'
    out.mkdir(exist_ok=False)
    params = json.loads((source / 'head.json').read_text())
    if sha(dataset / 'manifest.json') != params['dataset_manifest_sha256']:
        raise ValueError('Dataset manifest differs from the original classifier source')
    encoder, preprocess, encoder_sha, _ = load_clip_encoder(ROOT, device='cpu')
    if encoder_sha != params['encoder_sha256']:
        raise ValueError('Encoder checksum mismatch')
    rows = [json.loads(line) for line in (source / 'crop-manifest.jsonl').read_text().splitlines() if line.strip()]
    data = {}
    journal = []
    for split, per_class in [('train', 1000), ('val', 500)]:
        split_rows = [r for r in rows if r['split'] == split]
        original_x = torch.load(source / f'cache/features_{split}.pt', weights_only=True)
        original_y = torch.load(source / f'cache/labels_{split}.pt', weights_only=True)
        if len(split_rows) != len(original_y) or original_y.tolist() != [r['class_id'] for r in split_rows]:
            raise ValueError('Source feature labels do not match source manifest order')
        chosen = []
        rng = random.Random(42)
        for cid in (0, 1):
            eligible = [r for r in split_rows if r['class_id'] == cid]
            chosen.extend(rng.sample(eligible, min(per_class, len(eligible))))
        features, labels, tensors = [], [], []
        for index, row in enumerate(chosen):
            path = (dataset / row['source_image']).resolve()
            if not path.is_relative_to(dataset.resolve() / 'images' / split):
                raise ValueError('Cross-split image access rejected')
            with Image.open(path) as im:
                crop = im.convert('RGB').crop(tuple(row['crop_box']))
            side = (8, 12, 20, 32)[index % 4]
            factor = side / min(crop.size)
            resized = crop.resize((max(1, round(crop.width*factor)), max(1, round(crop.height*factor))), Image.Resampling.BILINEAR)
            tensors.append(preprocess(resized))
            labels.append(row['class_id'])
            journal.append({'crop_id':row['crop_id'], 'image_id':row['image_id'], 'split':split, 'short_side':side})
            if len(tensors) >= 32 or index == len(chosen)-1:
                with torch.inference_mode():
                    f = encoder.encode_image(torch.stack(tensors)).float()
                    f = f / f.norm(dim=-1, keepdim=True)
                    if not torch.isfinite(f).all():
                        raise ValueError('Nonfinite features')
                    features.append(f)
                tensors.clear()
                print(split, index+1, '/',len(chosen),flush=True)
        augmented_x = torch.cat(features)
        augmented_y = torch.tensor(labels)
        data[split] = (original_x, original_y, augmented_x, augmented_y)
        torch.save({'x':augmented_x,'y':augmented_y},out / f'{split}-resolution-features.pt')
    train_x, train_y, train_aug_x, train_aug_y = data['train']
    weights, bias, elapsed = train_logistic_head(torch.cat([train_x,train_aug_x]),torch.cat([train_y,train_aug_y]),steps=1600,lr=.01)
    val_x,val_y,val_aug_x,val_aug_y = data['val']
    val_all_x,val_all_y = torch.cat([val_x,val_aug_x]),torch.cat([val_y,val_aug_y])
    probabilities = predict_prob(val_all_x,weights,bias)
    trials = []
    for threshold in [i/1000 for i in range(100,901,5)]:
        metrics = compute_binary_metrics(val_all_y.tolist(),[0 if p>=threshold else 1 for p in probabilities])
        trials.append((threshold,metrics))
    feasible = [(t,m) for t,m in trials if m['hardhat_recall'] >= .94]
    threshold,selected = min(feasible or trials,key=lambda tm:(tm[1]['nonhardhat_far'], -tm[1]['f1'])) if feasible else max(trials,key=lambda tm:tm[1]['f1'])
    candidate = {**params,'coefficients':weights,'bias':bias,'threshold':threshold,'method':'supervised_head_resolution_augmented','resolution_augmentation':{'train_only':True,'short_sides':[8,12,20,32]},'source_head_sha256':sha(source/'head.json')}
    metrics = {'purpose':'validation crop diagnostic; not detector mAP or independent test', 'threshold':threshold, 'selection':'recall >= .94 then minimum false hardhat rate; fallback maximum F1', 'train_original':len(train_y),'train_resolution_augmented':len(train_aug_y),'val_original':len(val_y),'val_resolution_augmented':len(val_aug_y),'test_opened':False,'user_images_used':False,'encoder_sha256':encoder_sha,'dataset_manifest_sha256':params['dataset_manifest_sha256'],'training_seconds':elapsed,'combined_val':selected}
    for label,x,y in [('original_val',val_x,val_y),('lowres_val',val_aug_x,val_aug_y)]:
        for version,w,b,t in [('before',params['coefficients'],params['bias'],params['threshold']),('candidate',weights,bias,threshold)]:
            p = predict_prob(x,w,b)
            metrics[f'{version}_{label}']=compute_binary_metrics(y.tolist(),[0 if q>=t else 1 for q in p])
    (out/'head.json').write_text(json.dumps(candidate,indent=2),encoding='utf-8')
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    (out/'augmentation-manifest.json').write_text(json.dumps(journal,indent=2),encoding='utf-8')
    print(json.dumps(metrics,indent=2),flush=True)

if __name__=='__main__':
    main()
