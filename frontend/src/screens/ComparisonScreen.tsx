import React, { useEffect, useMemo, useState } from 'react';
import { Download } from 'lucide-react';
import { EvaluationTargets, EvaluationSplit } from '../components/EvaluationTargets';
import { CurrentTrainingState } from '../components/TrainingProgress';
import { ImportedRun } from '../types/experiments';
import { exportComparisonToCsv } from '../utils/export';
import { calculateF1 } from '../utils/metricDelta';

interface QualityMetricRow {
  id: string;
  value: number | null;
  unit?: string;
}

interface QualityRunLite {
  id: string;
  model: string;
  split: string;
  rows: QualityMetricRow[];
}

interface ComparisonScreenProps {
  importedRuns: ImportedRun[];
  onNavigateToExperiments?: () => void;
  training?: CurrentTrainingState | null;
  trainingError?: boolean;
}

const fmtPct = (val: number | null | undefined): string => {
  if (val == null || !Number.isFinite(val)) return '—';
  return `${(val * 100).toFixed(2)}%`;
};

const fmtNum = (val: number | null | undefined, suffix = ''): string => {
  if (val == null || !Number.isFinite(val)) return '—';
  return `${val.toFixed(1)}${suffix}`;
};

export const ComparisonScreen: React.FC<ComparisonScreenProps> = ({
  importedRuns,
}) => {
  const [split, setSplit] = useState<EvaluationSplit>('test');
  const [qualityRuns, setQualityRuns] = useState<QualityRunLite[]>([]);

  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/quality', { signal: controller.signal })
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data && Array.isArray(data.runs)) {
          setQualityRuns(data.runs);
        }
      })
      .catch(() => undefined);
    return () => controller.abort();
  }, []);

  const y8Run = useMemo(
    () => importedRuns.find((r) => r.model === 'YOLOv8' && r.split === split) ?? null,
    [importedRuns, split]
  );

  const y11Run = useMemo(
    () => importedRuns.find((r) => r.model === 'YOLO11' && r.split === split) ?? null,
    [importedRuns, split]
  );

  const qV8 = useMemo(
    () => qualityRuns.find((r) => r.model === 'YOLOv8' && r.split === split) ?? null,
    [qualityRuns, split]
  );
  const qV11 = useMemo(
    () => qualityRuns.find((r) => r.model === 'YOLO11' && r.split === split) ?? null,
    [qualityRuns, split]
  );
  const qVal = (run: QualityRunLite | null, id: string): number | null => {
    const row = run?.rows?.find((r) => r.id === id);
    return typeof row?.value === 'number' && Number.isFinite(row.value) ? row.value : null;
  };

  const y8F1 = useMemo(
    () => calculateF1(y8Run?.metrics.precision, y8Run?.metrics.recall),
    [y8Run]
  );
  const y11F1 = useMemo(
    () => calculateF1(y11Run?.metrics.precision, y11Run?.metrics.recall),
    [y11Run]
  );

  const renderDelta = (
    a: number | null | undefined,
    b: number | null | undefined,
    type: 'pct' | 'pp' | 'ms' | 'fps' = 'pct',
    higherBetter = true
  ) => {
    if (a == null || b == null || !Number.isFinite(a) || !Number.isFinite(b)) {
      return <span className="mono" style={{ color: '#94a3b8' }}>—</span>;
    }
    const rawDiff = type === 'pct' || type === 'pp' ? (b - a) * 100 : b - a;
    if (Math.abs(rawDiff) < 0.01) {
      return <span className="mono" style={{ color: '#64748b' }}>0.00</span>;
    }
    const isGood = higherBetter ? rawDiff > 0 : rawDiff < 0;
    const color = isGood ? '#047857' : '#b91c1c';
    const sign = rawDiff > 0 ? '+' : '';
    const unit = type === 'pct' || type === 'pp' ? ' đ%' : type === 'ms' ? ' ms' : ' FPS';
    return (
      <span className="mono" style={{ fontWeight: 700, color }}>
        {sign}{rawDiff.toFixed(type === 'pct' || type === 'pp' ? 2 : 1)}{unit}
      </span>
    );
  };

  const v8Cross = qVal(qV8, 'cross_confusion');
  const v11Cross = qVal(qV11, 'cross_confusion');
  const v8SmallAp = qVal(qV8, 'small_objects_ap');
  const v11SmallAp = qVal(qV11, 'small_objects_ap');
  const v8Gap = qVal(qV8, 'val_test_gap');
  const v11Gap = qVal(qV11, 'val_test_gap');
  const v8HatF1 = qVal(qV8, 'hardhat_f1');
  const v11HatF1 = qVal(qV11, 'hardhat_f1');
  const v8PersonF1 = qVal(qV8, 'nohelmet_f1');
  const v11PersonF1 = qVal(qV11, 'nohelmet_f1');

  const rows: {
    label: string;
    target: string;
    a: string;
    b: string;
    delta: React.ReactNode;
  }[] = [
    {
      label: 'Precision (Tổng hợp)',
      target: '≥ 90%',
      a: fmtPct(y8Run?.metrics.precision),
      b: fmtPct(y11Run?.metrics.precision),
      delta: renderDelta(y8Run?.metrics.precision, y11Run?.metrics.precision, 'pct', true),
    },
    {
      label: 'Recall (Tổng hợp)',
      target: '≥ 90%',
      a: fmtPct(y8Run?.metrics.recall),
      b: fmtPct(y11Run?.metrics.recall),
      delta: renderDelta(y8Run?.metrics.recall, y11Run?.metrics.recall, 'pct', true),
    },
    {
      label: 'F1-Score',
      target: '≥ 90%',
      a: fmtPct(y8F1),
      b: fmtPct(y11F1),
      delta: renderDelta(y8F1, y11F1, 'pct', true),
    },
    {
      label: 'mAP@50',
      target: '≥ 90%',
      a: fmtPct(y8Run?.metrics.map50),
      b: fmtPct(y11Run?.metrics.map50),
      delta: renderDelta(y8Run?.metrics.map50, y11Run?.metrics.map50, 'pct', true),
    },
    {
      label: 'mAP@50-95',
      target: '≥ 60%',
      a: fmtPct(y8Run?.metrics.map5095),
      b: fmtPct(y11Run?.metrics.map5095),
      delta: renderDelta(y8Run?.metrics.map5095, y11Run?.metrics.map5095, 'pct', true),
    },
    {
      label: 'Có mũ (hat) · Precision / Recall / F1',
      target: '≥ 90%',
      a: `${fmtPct(y8Run?.perClass?.hat?.precision)} / ${fmtPct(y8Run?.perClass?.hat?.recall)} / ${fmtPct(v8HatF1)}`,
      b: `${fmtPct(y11Run?.perClass?.hat?.precision)} / ${fmtPct(y11Run?.perClass?.hat?.recall)} / ${fmtPct(v11HatF1)}`,
      delta: renderDelta(v8HatF1, v11HatF1, 'pct', true),
    },
    {
      label: 'Không mũ (person) · Precision / Recall / F1',
      target: 'R ≥ 95%',
      a: `${fmtPct(y8Run?.perClass?.person?.precision)} / ${fmtPct(y8Run?.perClass?.person?.recall)} / ${fmtPct(v8PersonF1)}`,
      b: `${fmtPct(y11Run?.perClass?.person?.precision)} / ${fmtPct(y11Run?.perClass?.person?.recall)} / ${fmtPct(v11PersonF1)}`,
      delta: renderDelta(v8PersonF1, v11PersonF1, 'pct', true),
    },
    {
      label: 'Nhầm chéo Mũ ↔ Không mũ',
      target: '< 5%',
      a: fmtPct(v8Cross),
      b: fmtPct(v11Cross),
      delta: renderDelta(v8Cross, v11Cross, 'pct', false),
    },
    {
      label: 'AP vật thể nhỏ · COCO',
      target: '≥ 50%',
      a: fmtPct(v8SmallAp),
      b: fmtPct(v11SmallAp),
      delta: renderDelta(v8SmallAp, v11SmallAp, 'pct', true),
    },
    {
      label: 'Chênh lệch Val–Test',
      target: '≤ 3 đ%',
      a: v8Gap != null ? `${(v8Gap * 100).toFixed(2)} đ%` : '—',
      b: v11Gap != null ? `${(v11Gap * 100).toFixed(2)} đ%` : '—',
      delta: renderDelta(v8Gap, v11Gap, 'pp', false),
    },
    {
      label: 'Độ trễ suy luận',
      target: '< 30 ms',
      a: fmtNum(y8Run?.metrics.latencyMs, ' ms'),
      b: fmtNum(y11Run?.metrics.latencyMs, ' ms'),
      delta: renderDelta(y8Run?.metrics.latencyMs, y11Run?.metrics.latencyMs, 'ms', false),
    },
    {
      label: 'Tốc độ xử lý',
      target: '≥ 15 FPS',
      a: fmtNum(y8Run?.metrics.fps, ' FPS'),
      b: fmtNum(y11Run?.metrics.fps, ' FPS'),
      delta: renderDelta(y8Run?.metrics.fps, y11Run?.metrics.fps, 'fps', true),
    },
  ];

  return (
    <div className="rs-container comparison-screen" style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      {/* Clean Header + Split Switcher */}
      <header className="rs-header" style={{ marginBottom: 0 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 14 }}>
          <div>
            <h1 className="rs-title">So sánh YOLOv8n &amp; YOLO11n</h1>
            <p className="rs-subtitle">
              Đối chiếu trực tiếp độ chính xác từng lớp và tốc độ suy luận trên tập {split.toUpperCase()}.
            </p>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
            <div className="ws-source-segmented" role="group" aria-label="Chọn tập đánh giá">
              {(['test', 'val'] as const).map((s) => (
                <button
                  key={s}
                  type="button"
                  className={`ws-seg-btn ${split === s ? 'is-active' : ''}`}
                  onClick={() => setSplit(s)}
                  style={{ textTransform: 'uppercase' }}
                >
                  {s}
                </button>
              ))}
            </div>

            {(y8Run || y11Run) && (
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => exportComparisonToCsv(y8Run, y11Run, split, 'n')}
              >
                <Download size={14} aria-hidden="true" />
                <span>Xuất CSV</span>
              </button>
            )}
          </div>
        </div>
      </header>

      {/* 2 Summary Cards */}
      <div className="exp-summary-grid">
        <div className="card exp-summary-card is-v8">
          <div className="exp-summary-head">
            <div className="exp-summary-title">
              <span className="ws-model-dot is-v8" aria-hidden="true" />
              <strong>YOLOv8n</strong>
            </div>
            <span className="badge badge-amber mono">{split.toUpperCase()}</span>
          </div>
          <div className="aux-exp-stats">
            <div><span>mAP@50</span><strong className="mono">{fmtPct(y8Run?.metrics.map50)}</strong></div>
            <div><span>Precision</span><strong className="mono">{fmtPct(y8Run?.metrics.precision)}</strong></div>
            <div><span>Recall</span><strong className="mono">{fmtPct(y8Run?.metrics.recall)}</strong></div>
            <div><span>Tốc độ</span><strong className="mono">{fmtNum(y8Run?.metrics.fps, ' FPS')}</strong></div>
          </div>
        </div>

        <div className="card exp-summary-card is-v11">
          <div className="exp-summary-head">
            <div className="exp-summary-title">
              <span className="ws-model-dot is-v11" aria-hidden="true" />
              <strong>YOLO11n</strong>
            </div>
            <span className="badge mono">{split.toUpperCase()}</span>
          </div>
          <div className="aux-exp-stats">
            <div><span>mAP@50</span><strong className="mono">{fmtPct(y11Run?.metrics.map50)}</strong></div>
            <div><span>Precision</span><strong className="mono">{fmtPct(y11Run?.metrics.precision)}</strong></div>
            <div><span>Recall</span><strong className="mono">{fmtPct(y11Run?.metrics.recall)}</strong></div>
            <div><span>Tốc độ</span><strong className="mono">{fmtNum(y11Run?.metrics.fps, ' FPS')}</strong></div>
          </div>
        </div>
      </div>

      {/* Unified Comparison Table */}
      <section className="card">
        <div className="card-header">
          <div>
            <div className="card-title">Bảng đối chiếu chi tiết · Tập {split.toUpperCase()}</div>
            <div className="card-subtitle">
              Chênh lệch dương màu xanh là YOLO11n tốt hơn (riêng độ trễ càng thấp càng tốt)
            </div>
          </div>
        </div>

        <div className="data-table-container">
          <table className="data-table">
            <thead>
              <tr>
                <th>Chỉ số</th>
                <th>Mục tiêu</th>
                <th>YOLOv8n</th>
                <th>YOLO11n</th>
                <th>Chênh lệch (11n vs 8n)</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.label}>
                  <td><strong>{r.label}</strong></td>
                  <td className="mono" style={{ color: '#64748b' }}>{r.target}</td>
                  <td className="mono">{r.a}</td>
                  <td className="mono">{r.b}</td>
                  <td>{r.delta}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Confusion Matrix, Evaluation Curves & Report Downloads (Expanded by default) */}
      <details className="rs-collapsible" open>
        <summary>Ma trận nhầm lẫn, đồ thị đánh giá &amp; tải báo cáo ({split.toUpperCase()})</summary>
        <div className="rs-collapsible-content">
          <EvaluationTargets split={split} />
        </div>
      </details>
    </div>
  );
};

export default ComparisonScreen;
