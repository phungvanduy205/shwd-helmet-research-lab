import { useSessionState } from '../utils/useSessionState';
import React, { useMemo, useState, useEffect } from 'react';
import { ImportedRun } from '../types/experiments';
import { SplitType } from '../types/dataset';
import { Activity, AlertTriangle, CheckCircle2, Download, FileText } from 'lucide-react';
import { MetricDelta } from './MetricDelta';
import { calculateF1 } from '../utils/metricDelta';
import {
  TrainingProgress,
  CurrentTrainingState,
  EpochMetrics,
  ModelQueueItem,
  formatModelName,
  getPhaseLabel,
} from './TrainingProgress';
import { TrainingCurves } from './TrainingCurves';
import './research-display.css';

export type { CurrentTrainingState, EpochMetrics, ModelQueueItem };

const formatRate = (val: number | null | undefined): string => {
  if (val === null || val === undefined || isNaN(val)) return '—';
  return `${(val * 100).toFixed(2)}%`;
};

interface LocalRunsTableProps {
  runs: ImportedRun[];
  models?: {
    run: string;
    config: { model: string; epochsCompleted: number };
    analysis?: {
      benchmark: { meanMs: number; p95Ms: number; fps: number };
      worstCases: { image: string; errors: number; preview?: string }[];
    } | null;
  }[];
}

const LocalRunsTable: React.FC<LocalRunsTableProps> = ({ runs, models }) => {
  // Determine default split: default TEST if present, then VAL, then TRAIN
  const defaultSplit = useMemo<SplitType>(() => {
    if (runs.some((r) => r.split === 'test')) return 'test';
    if (runs.some((r) => r.split === 'val')) return 'val';
    if (runs.some((r) => r.split === 'train')) return 'train';
    return 'test';
  }, [runs]);

  const [selectedSplit, setSelectedSplit] = useState<SplitType>(defaultSplit);
  const [selectedModel, setSelectedModel] = useState<'YOLOv8' | 'YOLO11'>(runs[0]?.model || 'YOLOv8');
  const selectedVariant = 'n';
  const [selectedRunId, setSelectedRunId] = useState('');
  const [referenceRunId, setReferenceRunId] = useState<string>('');

  // Filter runs strictly by selected split and selected model family
  const filteredRuns = useMemo(() => {
    return runs.filter((r) => {
      const matchSplit = r.split.toLowerCase() === selectedSplit.toLowerCase();
      const matchModel = r.model.toLowerCase() === selectedModel.toLowerCase();
      return matchSplit && matchModel && r.variant === selectedVariant;
    });
  }, [runs, selectedSplit, selectedModel, selectedVariant]);

  const activeRun = filteredRuns.find(r => r.id === selectedRunId) || filteredRuns[0] || null;
  const visibleRuns = activeRun ? [activeRun] : [];

  // Reset stale reference run if filtering invalidates it
  useEffect(() => {
    if (referenceRunId && !filteredRuns.some((r) => r.id === referenceRunId)) {
      setReferenceRunId('');
    }
  }, [filteredRuns, referenceRunId]);

  const refRun = useMemo(
    () => filteredRuns.find((r) => r.id === referenceRunId) || null,
    [filteredRuns, referenceRunId]
  );

  const refF1 = useMemo(
    () => (refRun ? calculateF1(refRun.metrics.precision, refRun.metrics.recall) : null),
    [refRun]
  );

  // Filter models so YOLOv8 analysis is never shown under YOLO11 filter
  const filteredModels = useMemo(() => {
    if (!models || !Array.isArray(models)) return [];
    if (!activeRun) return [];
    return models.filter(m => m.run === activeRun.id.replace(/-(train|val|test)$/, ''));
  }, [models, activeRun]);

  // Keep the completed epoch evidence visible for both model families even
  // when the metric table is filtered to one model/split.  The published
  // result rows carry the full epoch history; the model metadata is only a
  // fallback for runs whose history is not embedded in the selected row.
  const epochSummary = useMemo(() => {
    return (['YOLOv8', 'YOLO11'] as const).map((model) => {
      const modelRuns = runs.filter((run) => run.model === model);
      const historyEpochs = modelRuns.reduce((max, run) => {
        const last = run.history?.reduce((value, point) => Math.max(value, point.epoch), 0) || 0;
        return Math.max(max, last);
      }, 0);
      const baseRun = modelRuns[modelRuns.length - 1];
      const baseName = baseRun?.id?.replace(/-(train|val|test)$/, '');
      const modelMeta = models?.find((item) => item.run === baseName);
      const completed = Math.max(historyEpochs, modelMeta?.config?.epochsCompleted || 0);
      return { model, completed, latest: baseRun?.history?.[baseRun.history.length - 1]?.epoch || null };
    });
  }, [runs, models]);

  return (
    <div className="local-runs-table-wrapper" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      {/* 1. Explicit Filter Controls: Model & Split */}
      <div
        className="rd-context-bar"
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 10,
          background: 'var(--rd-bg-surface, #f8fafc)',
          borderColor: 'var(--rd-border-light, #e2e8f0)',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 14, flexWrap: 'wrap' }}>
          {/* Split Controls */}
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <span style={{ fontSize: 12, fontWeight: 700, color: 'var(--rd-text-muted)' }}>Tập phân chia:</span>
            <div className="rd-segmented-bar" role="group" aria-label="Chọn tập phân chia dữ liệu">
              {(['test', 'val', 'train'] as const).map((s) => {
                const count = runs.filter(r => r.split === s && r.model === selectedModel && r.variant === selectedVariant).length;
                return (
                  <button
                    key={s}
                    type="button"
                    className={`rd-segmented-btn ${selectedSplit === s ? 'is-active' : ''}`}
                    aria-pressed={selectedSplit === s}
                    onClick={() => setSelectedSplit(s)}
                    style={{ textTransform: 'uppercase', minWidth: 62 }}
                  >
                    <span>{s}</span>
                    <span style={{ fontSize: 10.5, opacity: 0.8 }}>({count})</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Model Controls */}
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <span style={{ fontSize: 12, fontWeight: 700, color: 'var(--rd-text-muted)' }}>Mô hình:</span>
            <div className="rd-segmented-bar" role="group" aria-label="Lọc dòng mô hình">
              {(
                [
                  { id: 'YOLOv8', label: 'YOLOv8' },
                  { id: 'YOLO11', label: 'YOLO11' },
                ] as const
              ).map((m) => (
                <button
                  key={m.id}
                  type="button"
                  className={`rd-segmented-btn ${selectedModel === m.id ? 'is-active' : ''}`}
                  aria-pressed={selectedModel === m.id}
                  onClick={() => setSelectedModel(m.id)}
                >
                  <span>{m.label}</span>
                </button>
              ))}
            </div>
          </div>
        </div>

        <span className="rd-inline-filter">Checkpoint: <strong>n</strong></span>
        <label className="rd-inline-filter">Lượt đo
          <select className="rd-select" value={activeRun?.id || ''} onChange={e => setSelectedRunId(e.target.value)} aria-label="Chọn lượt đo cục bộ" disabled={!filteredRuns.length}>
            {!filteredRuns.length && <option value="">Chưa có dữ liệu</option>}
            {filteredRuns.map(r => <option key={r.id} value={r.id}>{r.id}</option>)}
          </select>
        </label>
        {/* Observed Source Label */}
        <div style={{ fontSize: 11.5, color: 'var(--rd-text-muted)' }}>
          <span>Nguồn: Kết quả đánh giá tại máy · {selectedModel}{selectedVariant} · {selectedSplit.toUpperCase()}</span>
        </div>
      </div>

      <div
        aria-label="Tóm tắt epoch của hai mô hình"
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))',
          gap: 8,
        }}
      >
        {epochSummary.map((item) => (
          <div key={item.model} className="rd-context-bar" style={{ margin: 0, padding: '8px 12px' }}>
            <strong>{item.model}n</strong>
            <span style={{ color: 'var(--rd-text-muted)', fontSize: 12 }}>
              {item.completed > 0 ? `${item.completed} epoch đã ghi nhận` : 'Chưa có dữ liệu epoch'}
              {item.latest && item.latest !== item.completed ? ` · mới nhất E${item.latest}` : ''}
            </span>
          </div>
        ))}
      </div>

      {/* 2. Scoped Reference Selector */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 10,
          padding: '8px 12px',
          background: 'var(--rd-amber-50, #fffbeb)',
          border: '1px solid var(--rd-amber-200, #fde68a)',
          borderRadius: 6,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <label htmlFor="local-ref-run-selector" style={{ fontSize: 12, fontWeight: 700, color: 'var(--rd-amber-900)' }}>
            Mốc đối chiếu tham chiếu:
          </label>
          <select
            id="local-ref-run-selector"
            className="rd-select"
            style={{ fontSize: 12, padding: '6px 10px', maxWidth: '100%', minHeight: 44 }}
            value={referenceRunId}
            onChange={(e) => setReferenceRunId(e.target.value)}
            aria-label="Chọn lượt đo trong tập hiện tại làm mốc tham chiếu đối chiếu"
          >
            <option value="">-- Không chọn mốc tham chiếu --</option>
            {filteredRuns.map((r) => (
              <option key={r.id} value={r.id}>
                {r.model}{r.variant} &middot; {r.id} ({r.hardware || 'CPU/GPU'})
              </option>
            ))}
          </select>
        </div>

        {refRun ? (
          <span style={{ fontSize: 11.5, color: 'var(--rd-amber-800)', fontWeight: 500 }}>
            Đang so sánh delta với <strong>{refRun.model}{refRun.variant}</strong> ({refRun.id}) trên tập <strong>{refRun.split.toUpperCase()}</strong>
          </span>
        ) : (
          <span style={{ fontSize: 11.5, color: 'var(--rd-text-muted)' }}>
            Chọn một mốc để xem chênh lệch delta ngay bên dưới từng chỉ số
          </span>
        )}
      </div>

      {/* 3. Compact Primary Table (7 Primary Columns, Delta Stacked Directly Under Metric) */}
      <div className="rd-table-container" tabIndex={0} aria-label="Bảng kết quả đo lường tại máy">
        <table className="rd-table">
          <thead>
            <tr>
              <th className="rd-sticky-col" style={{ width: '22%' }}>Mô hình &amp; Lượt chạy</th>
              <th style={{ width: '13%' }}>Precision</th>
              <th style={{ width: '13%' }}>Recall</th>
              <th style={{ width: '13%' }}>F1-Score</th>
              <th style={{ width: '13%' }}>mAP@50</th>
              <th style={{ width: '13%' }}>mAP@50-95</th>
              <th style={{ width: '13%' }}>Nguồn &amp; Tệp đo</th>
            </tr>
          </thead>
          <tbody>
            {visibleRuns.length > 0 ? (
              visibleRuns.map((run) => {
                const runF1 = calculateF1(run.metrics.precision, run.metrics.recall);
                const isRef = refRun && run.id === refRun.id;

                return (
                  <tr key={run.id}>
                    {/* Sticky Column: Model & Run Identity */}
                    <td className="rd-sticky-col">
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                          <span className="mono" style={{ fontWeight: 700, fontSize: 13, color: 'var(--rd-text-main)' }}>
                            {run.model}{run.variant}
                          </span>
                          <span className={`badge badge-${run.split}`} style={{ textTransform: 'uppercase', fontSize: 10 }}>
                            {run.split}
                          </span>
                          {isRef && (
                            <span className="badge" style={{ fontSize: 10, fontWeight: 700, backgroundColor: '#fef3c7', color: '#92400e' }}>
                              Mốc chuẩn
                            </span>
                          )}
                        </div>
                        <span className="mono" style={{ fontSize: 11, color: 'var(--rd-text-muted)' }}>
                          {run.id}
                        </span>
                      </div>
                    </td>

                    {/* Precision + Delta */}
                    <td>
                      <div className="rd-cell-stack">
                        <span className="rd-cell-val">{formatRate(run.metrics.precision)}</span>
                        {refRun && !isRef && (
                          <div className="rd-cell-delta">
                            <MetricDelta
                              current={run.metrics.precision}
                              previous={refRun.metrics.precision}
                              direction="higher"
                              unit="rate"
                              metricId="precision"
                              showLabel={false}
                              referenceLabel={`vs ${refRun.id}`}
                            />
                          </div>
                        )}
                      </div>
                    </td>

                    {/* Recall + Delta */}
                    <td>
                      <div className="rd-cell-stack">
                        <span className="rd-cell-val">{formatRate(run.metrics.recall)}</span>
                        {refRun && !isRef && (
                          <div className="rd-cell-delta">
                            <MetricDelta
                              current={run.metrics.recall}
                              previous={refRun.metrics.recall}
                              direction="higher"
                              unit="rate"
                              metricId="recall"
                              showLabel={false}
                              referenceLabel={`vs ${refRun.id}`}
                            />
                          </div>
                        )}
                      </div>
                    </td>

                    {/* F1-Score + Delta */}
                    <td>
                      <div className="rd-cell-stack">
                        <span className="rd-cell-val">{formatRate(runF1)}</span>
                        {refRun && !isRef && (
                          <div className="rd-cell-delta">
                            <MetricDelta
                              current={runF1}
                              previous={refF1}
                              direction="higher"
                              unit="rate"
                              metricId="f1"
                              showLabel={false}
                              referenceLabel={`vs ${refRun.id}`}
                            />
                          </div>
                        )}
                      </div>
                    </td>

                    {/* mAP@50 + Delta */}
                    <td>
                      <div className="rd-cell-stack">
                        <span className="rd-cell-val" style={{ fontWeight: 700 }}>
                          {formatRate(run.metrics.map50)}
                        </span>
                        {refRun && !isRef && (
                          <div className="rd-cell-delta">
                            <MetricDelta
                              current={run.metrics.map50}
                              previous={refRun.metrics.map50}
                              direction="higher"
                              unit="rate"
                              metricId="map50"
                              showLabel={false}
                              referenceLabel={`vs ${refRun.id}`}
                            />
                          </div>
                        )}
                      </div>
                    </td>

                    {/* mAP@50-95 + Delta */}
                    <td>
                      <div className="rd-cell-stack">
                        <span className="rd-cell-val" style={{ color: 'var(--rd-amber-800)', fontWeight: 600 }}>
                          {formatRate(run.metrics.map5095)}
                        </span>
                        {refRun && !isRef && (
                          <div className="rd-cell-delta">
                            <MetricDelta
                              current={run.metrics.map5095}
                              previous={refRun.metrics.map5095}
                              direction="higher"
                              unit="rate"
                              metricId="map5095"
                              showLabel={false}
                              referenceLabel={`vs ${refRun.id}`}
                            />
                          </div>
                        )}
                      </div>
                    </td>

                    {/* Source File & Specs */}
                    <td>
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                        <a
                          href={`/api/artifacts/${encodeURIComponent(run.id.replace(/-(train|val|test)$/, ''))}/metrics-${run.split}.json`}
                          target="_blank"
                          rel="noreferrer"
                          className="local-exp-json-link"
                          style={{ fontSize: 11.5 }}
                        >
                          metrics-{run.split}.json
                        </a>
                        <span style={{ fontSize: 10.5, color: 'var(--rd-text-muted)' }}>
                          {run.hardware || 'CPU/GPU'} &middot; {run.imgsz}px
                        </span>
                      </div>
                    </td>
                  </tr>
                );
              })
            ) : (
              <tr>
                <td colSpan={7} style={{ textAlign: 'center', padding: '24px 12px', color: 'var(--rd-text-muted)' }}>
                  Chưa có lượt đo {selectedModel}{selectedVariant} trên tập {selectedSplit.toUpperCase()}.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {/* 4. Model Analysis Collapsibles (Scoped to Selected Model - YOLOv8 analysis not displayed under YOLO11 filter) */}
      {filteredModels.map((item) => (
        <details
          key={item.run}
          className="rs-collapsible"
          style={{ marginTop: 8 }}
          open={Boolean(activeRun?.history?.length)}
        >
          <summary>
            {item.config.model === 'yolov8' ? 'YOLOv8n' : 'YOLO11n'} &middot; {item.config.epochsCompleted} epoch &middot; Biểu đồ và phân tích lỗi
          </summary>
          <div className="rs-collapsible-content">
            {activeRun?.history && activeRun.history.length > 0 && (
              <section
                aria-label={`Lịch sử ${activeRun.history.length} epoch`}
                style={{ marginBottom: 16 }}
              >
                <div style={{ fontSize: 12.5, fontWeight: 700, color: 'var(--text-main)', marginBottom: 6 }}>
                  Lịch sử từng epoch ({activeRun.history.length} epoch)
                </div>
                <div className="rd-table-container" style={{ maxHeight: 420, overflow: 'auto' }}>
                  <table className="rd-table" aria-label="Bảng lịch sử huấn luyện theo epoch">
                    <thead>
                      <tr>
                        <th>Epoch</th>
                        <th>Train loss</th>
                        <th>Val loss</th>
                        <th>mAP@50</th>
                      </tr>
                    </thead>
                    <tbody>
                      {activeRun.history.map((row) => (
                        <tr key={row.epoch}>
                          <td>{row.epoch}</td>
                          <td>{typeof row.trainLoss === 'number' ? row.trainLoss.toFixed(4) : '—'}</td>
                          <td>{typeof row.valLoss === 'number' ? row.valLoss.toFixed(4) : '—'}</td>
                          <td>{typeof row.map50 === 'number' ? `${(row.map50 * 100).toFixed(2)}%` : '—'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            )}
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 360px), 1fr))', gap: 16, marginBottom: 16 }}>
              <div>
                <div style={{ fontSize: 12.5, fontWeight: 600, color: 'var(--text-muted)', marginBottom: 6 }}>
                  Đường cong huấn luyện (Loss &amp; mAP)
                </div>
                <img
                  src={`/api/artifacts/${item.run}/results.png`}
                  alt={`Đường cong huấn luyện và validation ${item.config.model}`}
                  style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border-main)' }}
                  loading="lazy"
                />
              </div>
              {selectedSplit === 'test' && <div>
                <div style={{ fontSize: 12.5, fontWeight: 600, color: 'var(--text-muted)', marginBottom: 6 }}>
                  Ma trận nhầm lẫn · TEST (tệp của lượt huấn luyện này)
                </div>
                <img
                  src={`/api/artifacts/${item.run}/evaluation_test/confusion_matrix_normalized.png`}
                  alt={`Ma trận nhầm lẫn trên tập test ${item.config.model}`}
                  style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border-main)' }}
                  loading="lazy"
                />
              </div>}
            </div>

            {selectedSplit === 'test' && item.analysis && (
              <>
                <p style={{ fontSize: 13, color: 'var(--text-muted)', margin: '0 0 12px 0' }}>
                  Suy luận predict thực tế (batch=1): <strong>{item.analysis.benchmark.meanMs.toFixed(1)} ms/ảnh</strong>; p95{' '}
                  <strong>{item.analysis.benchmark.p95Ms.toFixed(1)} ms</strong> (~{item.analysis.benchmark.fps.toFixed(1)} ảnh/s). Không tính đọc ảnh và HTTP.
                </p>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 280px), 1fr))', gap: 12 }}>
                  {item.analysis.worstCases.filter((row) => row.preview).map((row) => (
                    <figure key={row.image} style={{ margin: 0, background: '#ffffff', border: '1px solid var(--border-main)', borderRadius: 8, padding: 8 }}>
                      <img
                        src={`/api/artifacts/${item.run}/error-analysis/${row.preview}`}
                        alt={`Ảnh ${row.image}: ground truth và dự đoán`}
                        style={{ width: '100%', borderRadius: 4, display: 'block' }}
                        loading="lazy"
                      />
                      <figcaption style={{ fontSize: 12, color: 'var(--text-muted)', marginTop: 6 }}>
                        Ảnh {row.image} &middot; {row.errors} lỗi lệch hộp hoặc phân lớp
                      </figcaption>
                    </figure>
                  ))}
                </div>
              </>
            )}
          </div>
        </details>
      ))}
    </div>
  );
};

export interface LocalExperimentState {
  workflow?: { state: string; stage?: string; error?: string; updatedAt?: string } | null;
  progress?: { name: string; model: string; state: string; epoch: number; epochs: number; error?: string }[];
  models?: { run: string; config: { model: string; epochsCompleted: number }; analysis?: {
    benchmark: { meanMs: number; p95Ms: number; fps: number };
    worstCases: { image: string; errors: number; preview?: string }[];
  } | null }[];
  training?: CurrentTrainingState | null;
}

export interface LocalExperimentsProps {
  state: LocalExperimentState | null;
  runs: ImportedRun[];
  error: string;
  detailed?: boolean;
  onShowDetails?: () => void;
  initialLoading?: boolean;
}

export const LocalExperiments: React.FC<LocalExperimentsProps> = ({
  state,
  runs,
  error,
  detailed = false,
  onShowDetails,
  initialLoading = false,
}) => {
  if (initialLoading && !state && !error) {
    return detailed ? <TrainingProgress mode="placeholder" /> : null;
  }

  if (!state && !error) return null;

  const workflow = state?.workflow;
  const labels: Record<string, string> = {
    training: 'Đang huấn luyện',
    evaluation: 'Đang đánh giá',
    analysis: 'Đang phân tích lỗi',
    registration: 'Đang tích hợp',
    report: 'Đang xuất báo cáo',
    verification: 'Kiểm tra nhận diện thực tế',
    completed: 'Thực nghiệm hoàn tất',
    audit: 'Kiểm tra dữ liệu',
  };

  // ===========================================================================
  // Quiet mode for Camera/Video screen
  // ===========================================================================
  if (!detailed) {
    // Priority: Truthful CURRENT training if available
    if (state?.training?.available) {
      const t = state.training;
      const isConnErr = Boolean(error);
      const isCompleted = t.state === 'completed';
      const isFailed = t.state === 'failed';
      const isTerminal = isCompleted || isFailed;
      const isStale = !isTerminal && (Boolean(t.stale) || (typeof t.ageSeconds === 'number' && Number.isFinite(t.ageSeconds) && t.ageSeconds > 120));

      const modelLabel = formatModelName(t.model);
      const phaseLabel = getPhaseLabel(t.phase);
      const epochText =
        typeof t.epoch === 'number' && Number.isFinite(t.epoch)
          ? `Epoch ${t.epoch}${typeof t.epochs === 'number' && Number.isFinite(t.epochs) ? `/${t.epochs}` : ''}`
          : '';

      const boundedQuietBatchPercent =
        typeof t.batchPercent === 'number' && Number.isFinite(t.batchPercent)
          ? Math.max(0, Math.min(100, Math.round(t.batchPercent)))
          : null;
      const batchPercentText = boundedQuietBatchPercent !== null ? `${boundedQuietBatchPercent}%` : '—%';

      const batchText =
        typeof t.batchIndex === 'number' && Number.isFinite(t.batchIndex) &&
        typeof t.batchTotal === 'number' && Number.isFinite(t.batchTotal)
          ? `Batch ${t.batchIndex}/${t.batchTotal} (${batchPercentText})`
          : '';

      const formatAge = (seconds: number): string => {
        if (seconds < 5) return 'vừa xong';
        if (seconds < 60) return `${Math.round(seconds)}s trước`;
        if (seconds < 3600) return `${Math.round(seconds / 60)} phút trước`;
        if (seconds < 86400) return `${Math.round(seconds / 3600)} giờ trước`;
        return `${Math.round(seconds / 86400)} ngày trước`;
      };

      const ageText =
        typeof t.ageSeconds === 'number' && Number.isFinite(t.ageSeconds) && t.ageSeconds >= 0
          ? formatAge(t.ageSeconds)
          : '';

      const dotClass = isConnErr
        ? 'error'
        : isFailed
        ? 'error'
        : isCompleted
        ? 'success'
        : isStale
        ? 'warning'
        : 'active';

      const statusPrefix = isConnErr
        ? 'Mất kết nối máy chủ · '
        : isFailed
        ? 'Thất bại · '
        : isCompleted
        ? 'Hoàn tất · '
        : isStale
        ? 'Chưa có nhịp mới · '
        : '';

      return (
        <div className={`local-exp-quiet-status ${isConnErr || isFailed ? 'error' : ''}`} aria-label="Tiến độ thực nghiệm tại máy">
          <span className={`quiet-dot ${dotClass}`} />
          <span className="quiet-text" role="status">
            {statusPrefix}
            {modelLabel} ({t.device === 'cpu' ? 'CPU' : t.device ? 'GPU ' + t.device : 'Chưa rõ thiết bị'}) · {phaseLabel}
            {epochText ? ` · ${epochText}` : ''}
            {batchText ? ` · ${batchText}` : ''}
            {ageText ? ` · ${ageText}` : ''}
          </span>
          {onShowDetails && (
            <button
              type="button"
              className="tp-quiet-btn"
              onClick={onShowDetails}
              aria-label="Xem chi tiết tiến trình thực nghiệm"
            >
              Chi tiết
            </button>
          )}
        </div>
      );
    }

    // Fallback: Legacy quiet status when training is unavailable
    if (error || workflow?.error) {
      return (
        <div className="local-exp-quiet-status error">
          <span className="quiet-dot" />
          <span className="quiet-text" role="status">
            {error ? 'Chưa kết nối được tiến độ huấn luyện.' : 'Huấn luyện bị gián đoạn. Xem chi tiết tại Thực nghiệm.'}
          </span>
        </div>
      );
    }
    const [stage, model, split] = workflow?.stage ? workflow.stage.split(':') : [];
    const current = state?.progress?.find(item => item.model === model);
    const modelLabel = model ? (model === 'yolov8' ? 'YOLOv8n' : model === 'yolo11' ? 'YOLO11n' : model) : 'YOLO';
    const stageLabel = labels[stage] || (workflow?.state === 'completed' ? 'Thực nghiệm hoàn tất' : 'Huấn luyện máy chủ');
    const epochInfo = current ? ` · Đã xong ${current.epoch}/${current.epochs} epoch` : '';
    const splitInfo = split ? ` · Tập ${split}` : '';
    return (
      <div className="local-exp-quiet-status" aria-label="Tiến độ thực nghiệm tại máy">
        <span className="quiet-dot" />
        <span className="quiet-text" role="status">
          {stageLabel} · {modelLabel}{epochInfo}{splitInfo} · {runs.length} tập đã đo
        </span>
      </div>
    );
  }

  // ===========================================================================
  // Detailed view inside ExperimentScreen (Report-matched 100-epoch baseline)
  // ===========================================================================
  const [epochModelTab, setEpochModelTab] = useSessionState<'YOLOv8' | 'YOLO11'>('epochs.model', 'YOLOv8', ['YOLOv8', 'YOLO11']);
  const hasCurrentTraining = Boolean(state?.training?.available);

  const v8Val = runs.find((r) => r.model === 'YOLOv8' && r.split === 'val') || null;
  const v8Test = runs.find((r) => r.model === 'YOLOv8' && r.split === 'test') || null;
  const v11Val = runs.find((r) => r.model === 'YOLO11' && r.split === 'val') || null;
  const v11Test = runs.find((r) => r.model === 'YOLO11' && r.split === 'test') || null;

  const v8History = v8Val?.history || v8Test?.history || [];
  const v11History = v11Val?.history || v11Test?.history || [];
  const activeEpochHistory = epochModelTab === 'YOLOv8' ? v8History : v11History;

  const renderTrainingCard = (
    title: string,
    dotClass: string,
    run: ImportedRun | null,
    history: ImportedRun['history'] = []
  ) => {
    const lastPt = history[history.length - 1];
    const bestPt = history.reduce((best, cur) => ((cur.map50 ?? -1) > (best?.map50 ?? -1) ? cur : best), history[0]);
    const epochCount = history.length;
    return (
      <div className={`card exp-summary-card ${dotClass}`}>
        <div className="exp-summary-head">
          <div className="exp-summary-title">
            <span className={`ws-model-dot ${dotClass}`} aria-hidden="true" />
            <strong>{title}</strong>
          </div>
          <span className="badge badge-amber mono">{epochCount ? `Đã xong ${epochCount} epoch` : 'Chưa có lịch sử'}</span>
        </div>

        <div className="exp-summary-meta">
          <span>{run?.imgsz || 640} px · batch {run?.batch || 8} · {run?.hardware || 'GPU'}</span>
        </div>

        <div className="aux-exp-stats">
          <div><span>Train Loss (e{epochCount})</span><strong className="mono">{lastPt?.trainLoss?.toFixed(4) ?? '—'}</strong></div>
          <div><span>Val Loss (e{epochCount})</span><strong className="mono">{lastPt?.valLoss?.toFixed(4) ?? '—'}</strong></div>
          <div><span>Best mAP@50</span><strong className="mono">{bestPt?.map50 != null ? `${(bestPt.map50 * 100).toFixed(2)}% (e${bestPt.epoch})` : '—'}</strong></div>
        </div>
      </div>
    );
  };

  if (runs.length > 0 || (hasCurrentTraining && state?.training)) {
    const isCompletedWorkflow = workflow?.state === 'completed';

    return (
      <div className="local-experiments-container" style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
        {runs.length > 0 && (
          <>
            {/* 1. Training Process Summary (100 Epochs) */}
            <div className="exp-summary-grid">
              {renderTrainingCard('YOLOv8n · ' + (v8Val || v8Test)?.id.replace(/^yolov8n_|_\d{8}-(val|test)$/g, ''), 'is-v8', v8Test || v8Val, v8History)}
              {renderTrainingCard('YOLO11n · ' + (v11Val || v11Test)?.id.replace('yolo11_', '').replace(/^yolo11n_|_\d{8}-(val|test)$/g, ''), 'is-v11', v11Test || v11Val, v11History)}
            </div>

            {/* 2. 100-Epoch Learning Curves */}
            <section className="card">
              <div className="card-header">
                <div>
                  <div className="card-title">Đường cong học ({Math.max(v8History.length, v11History.length)} epoch)</div>
                  <div className="card-subtitle">Diễn biến Loss và mAP@50 theo từng epoch huấn luyện</div>
                </div>
              </div>
              <TrainingCurves first={v8Val || v8Test} second={v11Val || v11Test} />
            </section>

            {/* 3. Full Epoch-by-Epoch Table (All 100 Epochs) */}
            <section className="card">
              <div className="card-header">
                <div>
                  <div className="card-title">Lịch sử từng epoch ({activeEpochHistory.length} epoch)</div>
                  <div className="card-subtitle">Hiển thị đầy đủ từ epoch 1 đến epoch {activeEpochHistory.length}</div>
                </div>
                <div className="ws-source-segmented" role="group" aria-label="Chọn mô hình xem lịch sử epoch">
                  <button
                    type="button"
                    className={`ws-seg-btn ${epochModelTab === 'YOLOv8' ? 'is-active' : ''}`}
                    onClick={() => setEpochModelTab('YOLOv8')}
                  >
                    YOLOv8n ({v8History.length})
                  </button>
                  <button
                    type="button"
                    className={`ws-seg-btn ${epochModelTab === 'YOLO11' ? 'is-active' : ''}`}
                    onClick={() => setEpochModelTab('YOLO11')}
                  >
                    YOLO11n ({v11History.length})
                  </button>
                </div>
              </div>

              <div className="exp-epoch-scroll data-table-container">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Epoch</th>
                      <th>Train Loss</th>
                      <th>Val Loss</th>
                      <th>mAP@50</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeEpochHistory.map((pt) => (
                      <tr key={pt.epoch}>
                        <td className="mono"><strong>{pt.epoch}</strong></td>
                        <td className="mono">{pt.trainLoss != null ? pt.trainLoss.toFixed(4) : '—'}</td>
                        <td className="mono">{pt.valLoss != null ? pt.valLoss.toFixed(4) : '—'}</td>
                        <td className="mono" style={{ fontWeight: 600 }}>
                          {pt.map50 != null ? `${(pt.map50 * 100).toFixed(2)}%` : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </>
        )}

        {isCompletedWorkflow && (
          <div className="local-exp-reports-bar">
            <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--text-main)', display: 'flex', alignItems: 'center', gap: 6 }}>
              <CheckCircle2 size={16} color="var(--accent-primary)" /> Báo cáo thực nghiệm sẵn sàng:
            </span>
            <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
              <a className="btn btn-sm" href="/api/artifacts/reports/bao-cao-thuc-nghiem.docx"><Download size={14} /><span>Tải báo cáo Word</span></a>
              <a className="btn btn-sm" href="/api/artifacts/reports/du-lieu-dien-docx.docx"><FileText size={14} /><span>Dữ liệu điền DOCX</span></a>
            </div>
          </div>
        )}
      </div>
    );
  }

  // ===========================================================================
  // Fallback: Legacy detailed view when training is absent / unavailable
  // ===========================================================================
  const [stage, model, split] = workflow?.stage ? workflow.stage.split(':') : [];
  const current = state?.progress?.find(item => item.model === model);
  const isFailed = workflow?.state === 'failed';
  const isCompleted = workflow?.state === 'completed';
  const progressPct = current && current.epochs > 0 ? Math.min(100, Math.round((current.epoch / current.epochs) * 100)) : 0;

  return (
    <section className="card local-exp-card" aria-label="Thực nghiệm tại máy">
      {/* Header bar */}
      <div className="local-exp-header">
        <div className="local-exp-header-left">
          <div className="local-exp-icon-pill">
            <Activity size={16} />
          </div>
          <div>
            <div className="local-exp-title">
              {isFailed ? 'Thực nghiệm cần xử lý' : (labels[stage] || 'Tiến trình thực nghiệm tại máy')}
              {model && ` · ${model === 'yolov8' ? 'YOLOv8n' : 'YOLO11n'}`}
              {split && ` (${split.toUpperCase()})`}
            </div>
            <div className="local-exp-subtitle" role="status">
              {isCompleted
                ? 'Đã hoàn tất đánh giá và trích xuất chỉ số kiểm định.'
                : isFailed
                ? 'Đã dừng do phát sinh lỗi trong quá trình thực thi.'
                : 'Mô hình đang được xử lý trực tiếp trên máy chủ nghiên cứu.'}
            </div>
          </div>
        </div>
        <span className="badge badge-amber">{runs.length} lượt đo tại máy</span>
      </div>

      {/* Styled Progress Bar (replaces native dark track) */}
      {current && stage === 'training' && (
        <div className="local-exp-progress-block">
          <div className="local-exp-progress-meta">
            <span>Tiến độ: Epoch {current.epoch} / {current.epochs}</span>
            <span className="mono">{progressPct}%</span>
          </div>
          <div
            className="local-exp-progress-track"
            role="progressbar"
            aria-valuenow={current.epoch}
            aria-valuemin={0}
            aria-valuemax={current.epochs}
            aria-label={`Tiến độ huấn luyện ${current.epoch} trên ${current.epochs} epoch`}
          >
            <div
              className="local-exp-progress-fill"
              style={{ width: `${progressPct}%` }}
            />
          </div>
          <span className="local-exp-progress-caption">
            Cơ chế Early Stopping tự kích hoạt nếu chỉ số validation không cải thiện sau ngưỡng quy định.
          </span>
        </div>
      )}

      {/* Error Announcement */}
      {(error || workflow?.error) && (
        <div className="local-exp-error-box">
          <div className="local-exp-error-title" role="alert">
            <AlertTriangle size={16} />
            <span>{error ? 'Chưa kết nối được tiến độ huấn luyện từ cổng 8000.' : 'Huấn luyện bị gián đoạn. Kết quả trước đó vẫn an toàn.'}</span>
          </div>
          <details className="local-exp-error-details">
            <summary>Xem chi tiết thông báo lỗi</summary>
            <pre>{error || workflow?.error}</pre>
          </details>
        </div>
      )}

      <p className="local-exp-helper-text">
        Kết quả tự động cập nhật sau khi mô hình hoàn thành đánh giá. Các tệp nhập thủ công được hiển thị ở bảng bên dưới.
      </p>

      {/* Runs Table with Model/Split Filter and Scoped Analysis */}
      <LocalRunsTable runs={runs} models={state?.models} />

      {/* Completed Reports */}
      {isCompleted && (
        <div className="local-exp-reports-bar">
          <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--text-main)', display: 'flex', alignItems: 'center', gap: 6 }}>
            <CheckCircle2 size={16} color="var(--accent-primary)" />
            Báo cáo thực nghiệm sẵn sàng:
          </span>
          <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
            <a className="btn btn-sm" href="/api/artifacts/reports/bao-cao-thuc-nghiem.docx">
              <Download size={14} />
              <span>Tải báo cáo Word</span>
            </a>
            <a className="btn btn-sm" href="/api/artifacts/reports/du-lieu-dien-docx.docx">
              <FileText size={14} />
              <span>Dữ liệu điền DOCX</span>
            </a>
          </div>
        </div>
      )}
    </section>
  );
};

