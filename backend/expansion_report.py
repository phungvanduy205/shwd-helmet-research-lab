"""Read-only, provenance-scoped view of the construction expansion experiment."""
import csv
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = 'expansion_v4_20261021_retry1'
router = APIRouter()
LIMITATIONS_VI = [
    'Test SHWD lịch sử đã từng được xem. Ảnh GDUT mới chưa thay thế được một tập camera công trường thu thập độc lập.',
    'Nhãn nguồn mới được kiểm tra hình học và duyệt mẫu; chưa có kiểm tra thủ công độc lập toàn bộ.',
    'Chưa chứng minh đủ mẫu vở, hộp, vải và mũ thường; chưa thể kết luận đã sửa hết lỗi vật che đầu.',
    'FPS tính toán là nghịch đảo độ trễ xử lý mô hình, không phải FPS đo từ camera thực tế.',
    'Tăng 5–10% là mục tiêu chưa đạt mặc định; tỷ lệ tối đa là 100%.',
]


def read_json(path, default):
    if not path.is_file():
        return default
    if path.stat().st_size > 12 * 1024 * 1024:
        raise ValueError('Expansion artifact exceeds size limit')
    return json.loads(path.read_text(encoding='utf-8'), parse_constant=lambda _: None)


def evaluation_folder(root):
    return root / 'runs' / f'{EXPERIMENT}_evaluation'


def build_expansion_report(root=ROOT):
    root = Path(root)
    audit = read_json(root / 'datasets/shwd_construction_v4/audit.json', {})
    folder = root / 'docs/model-quality' / EXPERIMENT
    workflow = read_json(folder / 'workflow-status.json', {'state':'missing'})
    paired = read_json(root / 'runs' / f'{EXPERIMENT}_status.json', {})
    evaluation = evaluation_folder(root)
    status = read_json(evaluation / 'status.json', {'state':'pending'})
    report = read_json(evaluation / 'report.json', {})
    manifest = audit.get('manifestSha')
    if report and (audit.get('state')!='passed' or not manifest or report.get('datasetManifestSha') != manifest):
        raise ValueError('Evaluation report does not match audited dataset')
    measured = []
    seen = set()
    for row in report.get('runs', []):
        identity = (row.get('model'), row.get('role'), row.get('split'))
        if (row.get('datasetManifestSha') != manifest or row.get('cohort') != 'v4-combined'
                or identity[0] not in ('YOLOv8','YOLO11') or identity[1] not in ('baseline','expanded')
                or identity[2] not in ('val','test') or identity in seen):
            raise ValueError('Invalid or repeated v4 evaluation cohort')
        seen.add(identity)
        keep = ('id','model','role','split','checkpointSha256','aggregate','perClass',
                'fixedMetrics','operatingPoint','smallObjects','confusion','cohorts')
        measured.append({**{k:row.get(k) for k in keep},
                         'assessment': {k:row.get('assessment',{}).get(k) for k in ('rows','summary')}})
    training = []
    for key, model in (('yolov8n','YOLOv8'), ('yolo11n','YOLO11')):
        run_name = f'{key}_{EXPERIMENT}'
        run = root / 'runs' / run_name
        config = read_json(run / 'shwd-run.json', {})
        history = []
        if (run / 'results.csv').is_file():
            with (run / 'results.csv').open(encoding='utf-8-sig', newline='') as handle:
                history = list(csv.DictReader(handle))
        complete = run_name in paired.get('completedRuns', [])
        training.append({'model':model, 'completedEpochs':len(history),
                         'plannedEpochs':config.get('epochs',30),
                         'state':'completed' if complete else 'active' if paired.get('currentRun')==run_name and paired.get('state')=='running' else 'failed' if paired.get('currentRun')==run_name and paired.get('state')=='failed' else 'queued',
                         'stoppedEarly':config.get('stoppedEarly'),
                         'lastValidation':history[-1] if history else None})
    # Only advertise complete report exports; intermediate reports remain partial measurements.
    downloads = []
    if workflow.get('state') == 'completed' and status.get('state') == 'completed' and len(measured)==8:
        for name, filename in (('docx','report.docx'),('csv','metrics.csv'),('json','report.json'),('md','report.md')):
            if (evaluation / filename).is_file():
                downloads.append({'label':name.upper(),'url':f'/api/expansion/reports/{name}'})
    return {'version':1,'experiment':EXPERIMENT,
            'dataset': {'version':'v4','manifestSha':manifest,'auditState':audit.get('state','missing'),
                        'totalImages':audit.get('totalImages'),'newImages':audit.get('newImages'),
                        'splits':audit.get('splits'), 'limits':[
                            'Lọc trùng bằng mã băm và pHash chưa bảo đảm phát hiện mọi ảnh cắt hoặc cùng bối cảnh.',
                            'Các split lịch sử được giữ nguyên; chưa xử lý hết nguy cơ trùng bối cảnh cũ.',
                            'Nhãn bổ sung chưa được kiểm tra thủ công độc lập toàn bộ.']},
            'workflow':{'state':workflow.get('state','missing'),'stage':paired.get('stage'),
                        'error':workflow.get('error') if workflow.get('state')=='failed' else None},
            'training':training,
            'evaluation':{'state':status.get('state','pending'),'model':status.get('model'),
                          'role':status.get('role'),'split':status.get('split'),
                          'completedRows':len(measured),'expectedRows':8,
                          'error':status.get('error') if status.get('state')=='failed' else None,
                          'targetMet':status.get('targetMet'),'stretchTargetMet':status.get('stretchTargetMet')},
            'generatedAt':report.get('generatedAt'),'runs':measured,
            'stretchTargets':report.get('stretchTargets',{}),
            'limitations': LIMITATIONS_VI,
            'reports':downloads,'servingChanged':False}


@router.get('/api/expansion')
def expansion_report():
    try:
        return build_expansion_report(ROOT)
    except (OSError, ValueError, TypeError, AttributeError):
        raise HTTPException(503, 'Bao cao v4 chua doc duoc hoac khong khop nguon du lieu.')


@router.get('/api/expansion/reports/{name}')
def expansion_download(name: str):
    files = {'docx':'report.docx','csv':'metrics.csv','json':'report.json','md':'report.md'}
    if name not in files:
        raise HTTPException(404,'Report not found')
    payload = expansion_report()
    if not any(r['url']==f'/api/expansion/reports/{name}' for r in payload['reports']):
        raise HTTPException(404,'Final report not ready')
    return FileResponse(evaluation_folder(ROOT) / files[name], filename=f'expansion-v4-{name}.{name}')
