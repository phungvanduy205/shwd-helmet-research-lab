"""Evaluate completed candidate runs and generate an evidence-based report locally."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from train_hard_examples import SOURCE_WEIGHTS, sha256_file, validate_inventory, verify_model_names
from full_workflow import atomic_json


def finite(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('Nonfinite measured metric')
    return value


def metrics(result):
    box = result.box
    aggregate = {k: finite(getattr(box, a)) for k, a in
                 [('precision', 'mp'), ('recall', 'mr'), ('mAP50', 'map50'), ('mAP50_95', 'map')]}
    per_class = {}
    for i, cid in enumerate(box.ap_class_index):
        name = result.names[int(cid)]
        per_class[name] = {'precision': finite(box.p[i]), 'recall': finite(box.r[i]),
                           'mAP50': finite(box.ap50[i]), 'mAP50_95': finite(box.ap[i].mean())}
    if set(per_class) != {'hat', 'person'}:
        raise ValueError('Incomplete measured class metrics')
    return {'aggregate': aggregate, 'per_class': per_class}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='0')
    args = parser.parse_args()
    out = args.out.resolve()
    out.relative_to(ROOT / 'docs/model-quality')
    if (out / 'evaluation.json').exists():
        raise FileExistsError('Refusing to overwrite completed evaluation')
    inv = json.loads((out / 'inventory.json').read_text(encoding='utf-8'))
    reports = {}
    for key in SOURCE_WEIGHTS:
        report = json.loads((out / f'train-{key}.json').read_text(encoding='utf-8'))
        if report['completed_epochs'] != 20 or not report['source_verified_unchanged']:
            raise ValueError('Both 20-epoch candidate runs must be complete')
        if report['source_sha256'] != inv['weights_hashes'][key]:
            raise ValueError('Unexpected source weights')
        if sha256_file(Path(report['best_weights'])) != report['best_sha256']:
            raise ValueError('Candidate weight hash mismatch')
        if report['strong_head_occlusion']['applied'] <= 0:
            raise ValueError('No measured strong head augmentation')
        reports[key] = report
    audit = json.loads((out / 'pipeline-audit/result.json').read_text(encoding='utf-8'))
    if audit['completed'] != 1:
        raise ValueError('Pipeline audit incomplete')
    validate_inventory(inv)
    previous = json.loads((ROOT / 'docs/model-quality/occlusion_20261021_cpu/result.json').read_text())
    originals = json.loads((ROOT / 'docs/model-quality/helmet-verifier-final/preserved-originals.json').read_text())
    for item in originals:
        if sha256_file(ROOT / item['path']) != item['sha256']:
            raise ValueError('Preserved original changed: ' + item['path'])
    os.environ['YOLO_CONFIG_DIR'] = str(ROOT / 'backend/ultralytics-settings')
    os.environ['OMP_NUM_THREADS'] = '2'
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    result = {'status': 'completed', 'models': {}, 'test_counts': inv['splits'],
              'limitations': ['Historical baselines differ: YOLOv8 100 epochs, YOLO11 70 epochs.',
                              'New candidates are separate 20-epoch finetunes with synthetic augmentation.',
                              'Regression and 64-image audit are reused; not fresh independent holdouts.',
                              'The new annotated wall incident lacks the exact raw camera frame.',
                              'No automatic serving activation; no universal fix claim.']}
    for key, report in reports.items():
        source_key = 'yolov8n' if key == 'yolov8' else 'yolo11n'
        old = previous['models'][source_key]
        if old['provenance']['best_sha256'] != inv['weights_hashes'][key]:
            raise ValueError('Previous measurement does not match source weights')
        model = YOLO(report['best_weights'])
        verify_model_names(model)
        measured = model.val(data=inv['config_path'], split='test', device=args.device,
                             batch=8, workers=0, imgsz=640, conf=0.001, iou=0.7,
                             plots=True, save_json=False, half=False, augment=False,
                             project=str(out / 'test-evaluation'), name=key, exist_ok=False)
        candidate_audit = next(v for v in audit['models'].values()
                               if v['detector_weights_sha256'] == report['best_sha256'])
        result['models'][key] = {'training': report, 'before_test': old['final_test'],
                                'after_test': metrics(measured), 'audit': candidate_audit}
    atomic_json(out / 'evaluation.json', result)
    lines = ['# Báo cáo học lại bằng dữ liệu hiện có', '',
             '## Dữ liệu và cách huấn luyện', '',
             f"Giữ nguyên các tập: train {inv['splits']['train']}, validation {inv['splits']['val']}, test {inv['splits']['test']} ảnh.",
             'Hai model dùng cùng danh sách ưu tiên. Ảnh che mạnh được tạo tổng hợp ngay lúc train, chỉ trên đầu có nhãn không mũ và tránh vùng mũ thật.',
             'Đây là lượt học bổ sung 20 epoch mỗi model; không phải hoàn thành lượt YOLO11 cũ từ 70 lên 100 epoch.', '',
             '## Kết quả test YOLO gốc', '',
             'Precision/recall dưới đây lấy từ bộ đánh giá Ultralytics; không phải số đo camera tại confidence 0,35.', '',
             '| Model / thời điểm | Precision | Recall | mAP50 | mAP50-95 |', '|---|---:|---:|---:|---:|']
    csv_rows = []
    for key, data in result['models'].items():
        for phase in ['before_test', 'after_test']:
            values = data[phase]['aggregate']
            lines.append('| ' + key + (' / trước' if phase == 'before_test' else ' / sau') + ' | '
                         + ' | '.join(f'{values[k]:.6f}' for k in ['precision', 'recall', 'mAP50', 'mAP50_95']) + ' |')
            csv_rows.append({'model': key, 'phase': phase, **values})
    lines += ['', '## Báo nhầm và giữ lại mũ thật', '',
              'Kiểm tra giới hạn ở confidence 0,35 và ghép IoU 0,5 trên 64 ảnh validation. Đây không phải mAP toàn tập.', '',
              '| Model | Mũ thật YOLO tìm / GT | Còn sau CLIP | Mũ báo sai gốc / sau CLIP trên 16 ảnh hồi quy |',
              '|---|---:|---:|---:|']
    augmentation_notes = []
    for key, data in result['models'].items():
        val = data['audit']['val_audit']
        reg = data['audit']['regression']['overall_summary']
        lines.append(f"| {key} | {val['matched_raw_true_hats']}/{val['GT_total']} | {val['retained_matched_true_hats']} | "
                     f"{reg['total_raw_detector_hats']} / {reg['total_verifier_accepted_hats']} |")
        aug = data['training']['strong_head_occlusion']
        augmentation_notes.append(f"{key}: đã áp dụng {aug['applied']} lần che tổng hợp; mức che trung bình đo được {aug['mean_head_coverage']:.4f}.")
    lines += [''] + augmentation_notes
    lines += ['', '## Giới hạn và trạng thái nghiệm thu', '',
              'Chưa tự động thay model phục vụ. Cần xem đồng thời báo nhầm và bỏ sót; không kết luận hết mọi lỗi từ bộ kiểm tra nhỏ.',
              'Ảnh lỗi khung xanh trên tường đã có nhãn vẽ sẵn, chưa có JPEG camera gốc để tái hiện chính xác.',
              'Các ảnh hồi quy và mẫu validation đã được quan sát ở các lượt trước; không được trình bày như một tập độc lập mới.',
              'Hai baseline lịch sử có thời lượng khác nhau (YOLOv8 100, YOLO11 70 epoch). So sánh trước/sau ở đây dùng chính trọng số nguồn của từng model.',
              'Không đo camera vật lý và không dùng FPS ảnh tĩnh thay cho FPS camera.', '',
              'Bằng chứng đầy đủ: evaluation.json, train-yolov8.json, train-yolo11.json, mining.json, pipeline-audit/result.json.']
    (out / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    with (out / 'metrics.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['model', 'phase', 'precision', 'recall', 'mAP50', 'mAP50_95'])
        writer.writeheader()
        writer.writerows(csv_rows)
    subprocess.run(['node', str(ROOT / 'scripts/report_hard_examples.cjs'), str(out)], check=True, cwd=ROOT)
    with zipfile.ZipFile(out / 'report.docx') as z:
        if z.testzip():
            raise ValueError('Word ZIP CRC failed')
        for name in z.namelist():
            if name.endswith('.xml'):
                ET.fromstring(z.read(name))
        text = ''.join(ET.fromstring(z.read('word/document.xml')).itertext())
        if '70' not in text or '64' not in text or '0,35' not in text:
            raise ValueError('Word readback missing required context')
    atomic_json(out / 'report-validation.json', {'passed': True, 'crc_and_xml': True,
                                               'visual_page_rendering': 'not verified',
                                               'docx_sha256': sha256_file(out / 'report.docx')})
    print('Completed real test evaluation and Word/Markdown/CSV report; no serving activation.')


if __name__ == '__main__':
    main()
