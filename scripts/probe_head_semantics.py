"""Local crop diagnosis; never independent test metrics."""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def main():
    import torch
    from PIL import Image, ImageDraw
    from backend.app import load_model, load_robust_resources
    from backend.head_proposals import propose_heads
    from backend.supervised_head import sanitize_box, predict_prob
    from backend.helmet_verifier import _get_clip_module
    torch.set_num_threads(4)
    params, encoder, preprocess = load_robust_resources('cpu')
    clip = _get_clip_module(ROOT)
    prompts = {
        'head': ['a close up photo of a human head', 'a human head wearing a hard hat', 'a human face and head', 'the back of a human head wearing a safety helmet'],
        'vest': ['a reflective safety vest on a torso', 'the back of a high visibility orange work jacket', 'a close up photo of clothing without a head'],
        'background': ['construction site equipment and scaffolding without people', 'a small blurry patch of background', 'a metal pipe and steel rebar'],
        'hardhat': ['a construction hardhat worn on a human head', 'an orange plastic industrial safety helmet', 'a white industrial safety hard hat worn by a worker'],
        'other': ['a person wearing a motorcycle helmet', 'a person wearing a baseball cap', 'a bare human head without a helmet', 'a person with a book on their head'],
    }
    with torch.inference_mode():
        prototypes = []
        for texts in prompts.values():
            f = encoder.encode_text(clip.tokenize(texts)).float()
            f = f / f.norm(dim=-1, keepdim=True)
            p = f.mean(0)
            prototypes.append(p / p.norm())
        prototypes = torch.stack(prototypes)
    directory = ROOT / 'docs/model-quality/construction-regression-20261029'
    report = []
    for name in ('two-white-hardhats', 'distant-workers'):
        image = Image.open(directory / (name+'.png')).convert('RGB')
        props = propose_heads(load_model('yolo11'), image, min_score=.15, highres_corners=True)['detections']
        canvas = Image.new('RGB', (800, max(1,((len(props)+7)//8))*120), 'white')
        draw = ImageDraw.Draw(canvas)
        for index, prop in enumerate(props):
            crops = [image.crop(sanitize_box(prop['box'], image.width, image.height, min_side=1, crop_expansion=exp)) for exp in (.0,.12,.3,.45,.6)]
            with torch.inference_mode():
                f = encoder.encode_image(torch.stack([preprocess(c) for c in crops])).float()
                f = f / f.norm(dim=-1, keepdim=True)
                cos = (f @ prototypes.T).tolist()
                prob = predict_prob(f, params['coefficients'], params['bias'])
            report.append({'image':name,'id':index,'proposal':prop,'cosines':cos,'pHardhat':prob,'categories':list(prompts)})
            x,y = (index%8)*100,(index//8)*120
            canvas.paste(crops[1].resize((96,96)),(x,y))
            draw.text((x,y+96),str(index)+' '+str(round(prop['confidence'],2)),fill='black')
        canvas.save(directory/(name+'-crops.png'))
    (directory/'crop-diagnosis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    for item in report:
        print(item['image'],item['id'],[round(x) for x in item['proposal']['box']],round(item['proposal']['confidence'],2), [[round(c,3) for c in row] for row in item['cosines']], [round(p,3) for p in item['pHardhat']],flush=True)

if __name__=='__main__':
    main()
