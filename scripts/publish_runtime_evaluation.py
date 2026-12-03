"""Publish measured quality snapshots, preserving annotation and timing scopes."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(rel):
    return json.loads((ROOT / rel).read_text(encoding='utf-8'))


def metrics(row):
    correct = row['tp_0'] + row['tp_1']
    return {
        'precision': correct / row['pred_count'] if row['pred_count'] else None,
        'recall': correct / row['gt_count'] if row['gt_count'] else None,
        'localizationPrecision': row.get('loc_precision'),
        'localizationRecall': row.get('loc_recall'),
        'hatPrecision': row.get('p_0'),
        'hatRecall': row.get('r_0'),
        'noHelmetPrecision': row.get('p_1'),
        'noHelmetRecall': row.get('r_1'),
        'matchedHeads': row.get('loc_matched'),
        'correctClasses': row.get('tp_0', 0) + row.get('tp_1', 0),
        'missedHeads': row.get('gt_count', 0) - row.get('loc_matched', 0),
        'falseHardhat': row.get('total_false_hardhat'),
        'latencyMs': None,
    }


def cases(rows, model):
    result = []
    for row in rows:
        if row.get('model') != model or row.get('confidence', 0.20) != 0.20:
            continue
        m = row.get('metrics', {})
        result.append({
            'id': row.get('id', str(len(result) + 1)),
            'label': row.get('id', 'Ảnh khó'),
            'heads': row.get('gtCount', 0),
            'matchedHeads': m.get('loc_matched', 0),
            'correctClasses': m.get('tp_0', 0) + m.get('tp_1', 0),
            'negativeHits': m.get('total_false_hardhat', 0),
        })
    return result[:16]


def make_cohort(cohort_id, label, report, aggregate, images, heads, note, keys):
    models = []
    for model, model_label in [('yolov8', 'YOLOv8'), ('yolo11', 'YOLO11')]:
        source = aggregate[keys[model]]
        models.append({
            'id': model,
            'label': model_label,
            'metrics': metrics(source),
            'cases': cases(report['rows'], model),
        })
    return {
        'id': cohort_id,
        'label': label,
        'scope': 'held-out-test-subset',
        'measuredAt': report['createdAt'],
        'images': images,
        'heads': heads,
        'confidence': 0.20,
        'annotationNote': note,
        'models': models,
    }


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--mixed', type=Path, default=Path('docs/reports/hard-crowded-user-mixed-20261104/results.json'))
parser.add_argument('--tiny', type=Path, default=Path('docs/reports/hard-crowded-user-test-20261104/results.json'))
parser.add_argument('--regression', type=Path, default=Path('docs/reports/regression-current-post-device-crop-20261104/results.json'))
args = parser.parse_args()
mixed = load(args.mixed)
tiny = load(args.tiny)
bench_path = Path('docs/reports/proposal-routing-benchmark-20261104.json')
bench = load(bench_path)

cohorts = [
    make_cohort(
        'mixed-crowded', 'Đông người · mũ và không mũ', mixed, mixed['aggregate'],
        16, mixed['aggregate']['yolov8']['gt_count'],
        'Tập TEST giữ lại; có cả hai lớp, không dùng tinh chỉnh hay chọn checkpoint.',
        {'yolov8': 'yolov8', 'yolo11': 'yolo11'},
    ),
    make_cohort(
        'tiny-heads', 'Đầu nhỏ · nhiều người', tiny, tiny['aggregate'],
        12, tiny['aggregate']['yolov8@0.20']['gt_count'],
        'Tập TEST giữ lại; cohort này chỉ có nhãn không mũ, nên chỉ số mũ để trống.',
        {'yolov8': 'yolov8@0.20', 'yolo11': 'yolo11@0.20'},
    ),
]

regression = load(args.regression)
for confidence in (0.20, 0.35):
    models = []
    image_counts = []
    head_counts = []
    for model, model_label in [('yolov8', 'YOLOv8'), ('yolo11', 'YOLO11')]:
        rows = [r for r in regression['rows'] if r['model'] == model and r['confidence'] == confidence]
        if not rows or any(r.get('status') != 200 or not r.get('confidencePreserved') for r in rows):
            raise ValueError('Regression source must contain successful threshold-preserving responses')
        reviewed = [r['reviewedRegions'] for r in rows]
        heads = sum(r['reviewedObjects'] for r in reviewed)
        found = sum(r['locatedReviewedObjects'] for r in reviewed)
        correct = sum(r['correctlyClassifiedReviewedObjects'] for r in reviewed)
        image_counts.append(len(rows))
        head_counts.append(heads)
        models.append({
            'id': model, 'label': model_label,
            'metrics': {
                'precision': None, 'recall': None,
                'hatPrecision': None, 'hatRecall': None,
                'noHelmetPrecision': None, 'noHelmetRecall': None,
                'matchedHeads': found, 'correctClasses': correct,
                'missedHeads': heads - found,
                'falseHardhat': None, 'latencyMs': None,
            },
            'cases': [{
                'id': row['case'],
                'label': {'two-white-hardhats': 'Hai mũ trắng', 'distant-workers': 'Công trường · đầu ở xa'}.get(row['case'], row['case']),
                'heads': row['reviewedRegions']['reviewedObjects'],
                'matchedHeads': row['reviewedRegions']['locatedReviewedObjects'],
                'correctClasses': row['reviewedRegions']['correctlyClassifiedReviewedObjects'],
                'negativeHits': len(row['reviewedRegions']['negativeRegionHits']),
            } for row in rows],
        })
    if len(set(image_counts)) != 1 or len(set(head_counts)) != 1:
        raise ValueError('Compared models must share identical reviewed image/head counts')
    cohorts.insert(0 if confidence == 0.20 else 1, {
        'id': f'known-conf{int(confidence * 100)}',
        'label': f'Ảnh lỗi cũ · conf {confidence:.2f}',
        'scope': 'known-regression-partial',
        'measuredAt': regression['createdAt'],
        'images': image_counts[0], 'heads': head_counts[0],
        'confidence': confidence,
        'annotationNote': 'Chấm các vùng đầu và vùng âm tính được đối chiếu thủ công, IoU ≥ 0,30; nhãn một phần, không tính Precision/Recall toàn ảnh. Ảnh không dùng train/val/test.',
        'models': models,
    })


def find(model, routing):
    row = next(r for r in bench['rows'] if r['model'] == model and r['routing'] == routing)
    return row['medianWallMs']


payload = {
    'version': 1,
    'publishedAt': datetime.now(timezone.utc).isoformat(),
    'target': 0.93,
    'cohorts': cohorts,
    'sources': {str(p).replace('\\', '/'): hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                for p in [args.mixed, args.tiny, args.regression, bench_path]},
    'speedCheck': {
        'scope': 'Một ảnh distant-workers; đo cục bộ, không phải FPS camera/HTTP',
        'images': 1,
        'models': [
            {'id': 'yolov8', 'label': 'YOLOv8', 'beforeMs': find('yolov8', 'old-forced-cpu'), 'afterMs': find('yolov8', 'resolved-device')},
            {'id': 'yolo11', 'label': 'YOLO11', 'beforeMs': find('yolo11', 'old-forced-cpu'), 'afterMs': find('yolo11', 'resolved-device')},
        ],
    },
}

(ROOT / 'frontend/public/data/runtime-evaluation.json').write_text(
    json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
)
(ROOT / 'docs/reports/runtime-evaluation-publish-20261104.md').write_text(
    '# Công bố kết quả kiểm thử lên giao diện\n\n'
    '- Dữ liệu lấy từ hai báo cáo kiểm thử held-out và benchmark định tuyến đã lưu trong `docs/reports`.\n'
    '- Không dùng cohort này để train, chọn checkpoint hoặc chỉnh confidence.\n'
    '- Cohort đông người có cả mũ/không mũ; cohort đầu nhỏ chỉ đánh giá định vị trên các vùng đã gán trong tập TEST.\n'
    '- Phép đo tốc độ là ablation cục bộ trên một ảnh, không phải FPS camera.\n'
    '- Chỉ số dưới 93% được hiển thị là chưa đạt; không suy diễn thành chứng nhận toàn hệ thống.\n',
    encoding='utf-8',
)
print('WROTE runtime-evaluation.json')
