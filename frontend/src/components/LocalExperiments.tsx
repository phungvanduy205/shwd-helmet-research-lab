import React, { useMemo, useState } from 'react';
import { ImportedRun } from '../types/experiments';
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

export type { CurrentTrainingState, EpochMetrics, ModelQueueItem };

const formatRate = (val: number | null | undefined): string => {
  if (val === null || val === undefined || isNaN(val)) return '—';
  return `${(val * 100).toFixed(2)}%`;
};

interface LocalRunsTableProps {
  runs: ImportedRun[];
}

const LocalRunsTable: React.FC<LocalRunsTableProps> = ({ runs }) => {
  const [referenceRunId, setReferenceRunId] = useState<string>('');

  const refRun = useMemo(
    () => runs.find((r) => r.id === referenceRunId) || null,
    [runs, referenceRunId]
  );

  const refF1 = useMemo(
    () => (refRun ? calculateF1(refRun.metrics.precision, refRun.metrics.recall) : null),
    [refRun]
  );

  return (
    <div className="local-runs-table-wrapper" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      {/* Explicit Reference Selector for Same-Model/Split/Variant Delta Comparison */}
      <div
        className="et-same-model-controls"
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 10,
          padding: '8px 12px',
          background: 'var(--surface-secondary, #fffbeb)',
          border: '1px solid var(--border-light, #fde68a)',
          borderRadius: 6,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <label htmlFor="local-ref-run-selector" style={{ fontSize: 12.5, fontWeight: 700, color: 'var(--text-main)' }}>
            Mốc đối chiếu tham chiếu:
          </label>
          <select
            id="local-ref-run-selector"
            className="form-control"
            style={{ fontSize: 12, padding: '4px 8px', maxWidth: 360 }}
            value={referenceRunId}
            onChange={(e) => setReferenceRunId(e.target.value)}
            aria-label="Chọn lượt đo làm mốc tham chiếu đối chiếu"
          >
            <option value="">-- Không chọn mốc tham chiếu --</option>
            {runs.map((r) => (
              <option key={r.id} value={r.id}>
                {r.model}{r.variant} &middot; {r.split.toUpperCase()} &middot; {r.id}
              </option>
            ))}
          </select>
        </div>
        {refRun && (
          <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
            Đang so sánh các lượt đo cùng mô hình ({refRun.model}{refRun.variant}) &amp; tập ({refRun.split.toUpperCase()})
          </span>
        )}
      </div>

      <div className="data-table-container">
        <table className="data-table">
          <thead>
            <tr>
              <th>Mô hình</th>
              <th>Tập</th>
              <th>Precision</th>
              <th>Recall</th>
              <th>F1-Score</th>
              <th>mAP@50</th>
              <th>mAP@50-95</th>
              <th>Δ mAP@50</th>
              <th>Δ F1-Score</th>
              <th>Tệp gốc</th>
            </tr>
          </thead>
          <tbody>
            {runs.map((run) => {
              const runF1 = calculateF1(run.metrics.precision, run.metrics.recall);
              const isRef = refRun && run.id === refRun.id;
              const isCompatible =
                refRun &&
                run.model === refRun.model &&
                run.variant === refRun.variant &&
                run.split === refRun.split;

              return (
                <tr key={run.id}>
                  <td>
                    <span className="mono" style={{ fontWeight: 600 }}>
                      {run.model}{run.variant}
                    </span>
                  </td>
                  <td>
                    <span className={`badge badge-${run.split}`} style={{ textTransform: 'uppercase' }}>
                      {run.split}
                    </span>
                  </td>
                  <td className="mono">{formatRate(run.metrics.precision)}</td>
                  <td className="mono">{formatRate(run.metrics.recall)}</td>
                  <td className="mono">{formatRate(runF1)}</td>
                  <td className="mono" style={{ fontWeight: 600 }}>{formatRate(run.metrics.map50)}</td>
                  <td className="mono">{formatRate(run.metrics.map5095)}</td>
                  <td>
                    {!refRun ? (
                      <span className="em-dash" style={{ color: 'var(--text-faint)' }}>&mdash;</span>
                    ) : isRef ? (
                      <span className="badge" style={{ fontSize: 10.5, fontWeight: 700 }}>Mốc chuẩn</span>
                    ) : !isCompatible ? (
                      <span style={{ fontSize: 11, color: 'var(--text-muted)' }} title="Khác mô hình, biến thể hoặc tập phân chia">
                        Khác điều kiện
                      </span>
                    ) : (
                      <MetricDelta
                        current={run.metrics.map50}
                        previous={refRun.metrics.map50}
                        direction="higher"
                        unit="rate"
                        metricId="map50"
                        showLabel={false}
                        referenceLabel={`so với ${refRun.id}`}
                      />
                    )}
                  </td>
                  <td>
                    {!refRun ? (
                      <span className="em-dash" style={{ color: 'var(--text-faint)' }}>&mdash;</span>
                    ) : isRef ? (
                      <span className="badge" style={{ fontSize: 10.5, fontWeight: 700 }}>Mốc chuẩn</span>
                    ) : !isCompatible ? (
                      <span style={{ fontSize: 11, color: 'var(--text-muted)' }} title="Khác mô hình, biến thể hoặc tập phân chia">
                        Khác điều kiện
                      </span>
                    ) : (
                      <MetricDelta
                        current={runF1}
                        previous={refF1}
                        direction="higher"
                        unit="rate"
                        metricId="f1"
                        showLabel={false}
                        referenceLabel={`so với ${refRun.id}`}
                      />
                    )}
                  </td>
                  <td>
                    <a
                      href={`/api/artifacts/${encodeURIComponent(run.id.replace(/-(train|val|test)$/, ''))}/metrics-${run.split}.json`}
                      target="_blank"
                      rel="noreferrer"
                      className="local-exp-json-link"
                    >
                      metrics-{run.split}.json
                    </a>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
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

      const ageText =
        typeof t.ageSeconds === 'number' && Number.isFinite(t.ageSeconds) && t.ageSeconds >= 0
          ? t.ageSeconds < 5
            ? 'vừa xong'
            : `${Math.round(t.ageSeconds)}s trước`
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
  // Detailed view inside ExperimentScreen
  // ===========================================================================
  const hasCurrentTraining = Boolean(state?.training?.available);

  // When CURRENT training is available, render the dedicated TrainingProgress panel
  // and render earlier published artifact results below without stale workflow confusion.
  if (hasCurrentTraining && state?.training) {
    const isCompletedWorkflow = workflow?.state === 'completed';

    return (
      <div className="local-experiments-container">
        {/* Active CPU Training Monitor Panel */}
        <TrainingProgress
          training={state.training}
          isPollingError={Boolean(error)}
          mode="detailed"
        />

        {/* Published Artifacts and Historical Model Evaluations */}
        <section className="card local-exp-card" aria-label="Kết quả đo lường đã công bố tại máy">
          <div className="local-exp-header">
            <div className="local-exp-header-left">
              <div className="local-exp-icon-pill">
                <Activity size={16} />
              </div>
              <div>
                <div className="local-exp-title">Kết quả đo lường đã công bố tại máy</div>
                <div className="local-exp-subtitle" role="status">
                  Các chỉ số kiểm thử độc lập và phân tích lỗi từ các lượt thực nghiệm đã hoàn tất.
                </div>
              </div>
            </div>
            <span className="badge badge-amber">{runs.length} lượt đo tại máy</span>
          </div>

          <p className="local-exp-helper-text">
            Kết quả tự động cập nhật sau khi mô hình hoàn thành đánh giá. Các tệp nhập thủ công được hiển thị ở bảng bên dưới.
          </p>

          {/* Runs Table */}
          {runs.length > 0 && (
            <LocalRunsTable runs={runs} />
          )}

          {/* Model Analysis Collapsibles */}
          {state?.models?.map(item => (
            <details key={item.run} className="rs-collapsible" style={{ marginTop: 12 }}>
              <summary>
                {item.config.model === 'yolov8' ? 'YOLOv8n' : 'YOLO11n'} · {item.config.epochsCompleted} epoch · Biểu đồ và phân tích lỗi
              </summary>
              <div className="rs-collapsible-content">
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 360px), 1fr))', gap: 16, marginBottom: 16 }}>
                  <div>
                    <div style={{ fontSize: 12.5, fontWeight: 600, color: 'var(--text-muted)', marginBottom: 6 }}>
                      Đường cong huấn luyện (Loss & mAP)
                    </div>
                    <img
                      src={`/api/artifacts/${item.run}/results.png`}
                      alt="Đường cong huấn luyện và validation"
                      style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border-main)' }}
                      loading="lazy"
                    />
                  </div>
                  <div>
                    <div style={{ fontSize: 12.5, fontWeight: 600, color: 'var(--text-muted)', marginBottom: 6 }}>
                      Ma trận nhầm lẫn (Normalized Confusion Matrix)
                    </div>
                    <img
                      src={`/api/artifacts/${item.run}/evaluation_test/confusion_matrix_normalized.png`}
                      alt="Ma trận nhầm lẫn trên tập test"
                      style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border-main)' }}
                      loading="lazy"
                    />
                  </div>
                </div>

                {item.analysis && (
                  <>
                    <p style={{ fontSize: 13, color: 'var(--text-muted)', margin: '0 0 12px 0' }}>
                      Suy luận predict thực tế (batch=1): <strong>{item.analysis.benchmark.meanMs.toFixed(1)} ms/ảnh</strong>; p95{' '}
                      <strong>{item.analysis.benchmark.p95Ms.toFixed(1)} ms</strong> (~{item.analysis.benchmark.fps.toFixed(1)} ảnh/s). Không tính đọc ảnh và HTTP.
                    </p>
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 280px), 1fr))', gap: 12 }}>
                      {item.analysis.worstCases.filter(row => row.preview).map(row => (
                        <figure key={row.image} style={{ margin: 0, background: '#ffffff', border: '1px solid var(--border-main)', borderRadius: 8, padding: 8 }}>
                          <img
                            src={`/api/artifacts/${item.run}/error-analysis/${row.preview}`}
                            alt={`Ảnh ${row.image}: ground truth và dự đoán`}
                            style={{ width: '100%', borderRadius: 4, display: 'block' }}
                            loading="lazy"
                          />
                          <figcaption style={{ fontSize: 12, color: 'var(--text-muted)', marginTop: 6 }}>
                            Ảnh {row.image} · {row.errors} lỗi lệch hộp hoặc phân lớp
                          </figcaption>
                        </figure>
                      ))}
                    </div>
                  </>
                )}
              </div>
            </details>
          ))}

          {/* Completed Reports Bar */}
          {isCompletedWorkflow && (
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

      {/* Runs Table */}
      {runs.length > 0 && (
        <LocalRunsTable runs={runs} />
      )}

      {/* Model Analysis Collapsibles */}
      {state?.models?.map(item => (
        <details key={item.run} className="rs-collapsible" style={{ marginTop: 12 }}>
          <summary>
            {item.config.model === 'yolov8' ? 'YOLOv8n' : 'YOLO11n'} · {item.config.epochsCompleted} epoch · Biểu đồ và phân tích lỗi
          </summary>
          <div className="rs-collapsible-content">
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 360px), 1fr))', gap: 16, marginBottom: 16 }}>
              <div>
                <div style={{ fontSize: 12.5, fontWeight: 600, color: 'var(--text-muted)', marginBottom: 6 }}>
                  Đường cong huấn luyện (Loss & mAP)
                </div>
                <img
                  src={`/api/artifacts/${item.run}/results.png`}
                  alt="Đường cong huấn luyện và validation"
                  style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border-main)' }}
                  loading="lazy"
                />
              </div>
              <div>
                <div style={{ fontSize: 12.5, fontWeight: 600, color: 'var(--text-muted)', marginBottom: 6 }}>
                  Ma trận nhầm lẫn (Normalized Confusion Matrix)
                </div>
                <img
                  src={`/api/artifacts/${item.run}/evaluation_test/confusion_matrix_normalized.png`}
                  alt="Ma trận nhầm lẫn trên tập test"
                  style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border-main)' }}
                  loading="lazy"
                />
              </div>
            </div>

            {item.analysis && (
              <>
                <p style={{ fontSize: 13, color: 'var(--text-muted)', margin: '0 0 12px 0' }}>
                  Suy luận predict thực tế (batch=1): <strong>{item.analysis.benchmark.meanMs.toFixed(1)} ms/ảnh</strong>; p95{' '}
                  <strong>{item.analysis.benchmark.p95Ms.toFixed(1)} ms</strong> (~{item.analysis.benchmark.fps.toFixed(1)} ảnh/s). Không tính đọc ảnh và HTTP.
                </p>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 280px), 1fr))', gap: 12 }}>
                  {item.analysis.worstCases.filter(row => row.preview).map(row => (
                    <figure key={row.image} style={{ margin: 0, background: '#ffffff', border: '1px solid var(--border-main)', borderRadius: 8, padding: 8 }}>
                      <img
                        src={`/api/artifacts/${item.run}/error-analysis/${row.preview}`}
                        alt={`Ảnh ${row.image}: ground truth và dự đoán`}
                        style={{ width: '100%', borderRadius: 4, display: 'block' }}
                        loading="lazy"
                      />
                      <figcaption style={{ fontSize: 12, color: 'var(--text-muted)', marginTop: 6 }}>
                        Ảnh {row.image} · {row.errors} lỗi lệch hộp hoặc phân lớp
                      </figcaption>
                    </figure>
                  ))}
                </div>
              </>
            )}
          </div>
        </details>
      ))}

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

