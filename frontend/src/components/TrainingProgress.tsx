import React, { useState } from 'react';
import { AlertTriangle, ArrowRight, ChevronDown, Clock, Cpu, Layers, RefreshCw, WifiOff } from 'lucide-react';
import './training-progress.css';

export interface EpochMetrics {
  epoch: number;
  precision: number | null;
  recall: number | null;
  map50: number | null;
  map5095: number | null;
  trainBoxLoss: number | null;
  trainClsLoss: number | null;
  trainDflLoss: number | null;
  valBoxLoss: number | null;
  valClsLoss: number | null;
  valDflLoss: number | null;
  seconds: number | null;
}

export interface ModelQueueItem {
  id: string; // 'yolov8n' | 'yolo11n'
  completedEpochs: number;
  epochs: number | null;
  state: 'active' | 'queued' | 'completed' | 'evaluating';
}

export interface CurrentTrainingState {
  available: boolean;
  experiment: string;
  state: 'running' | 'stale' | 'completed' | 'failed' | 'unavailable';
  phase: string;
  model: string | null;
  device: string | null;
  epoch: number | null;
  epochs: number | null;
  completedEpochs: number;
  batchIndex: number | null;
  batchTotal: number | null;
  batchPercent: number | null;
  elapsedSeconds: number | null;
  etaSeconds: number | null;
  secondsPerBatch: number | null;
  losses: {
    box: number | null;
    cls: number | null;
    dfl: number | null;
  };
  updatedAt: string | null;
  ageSeconds: number | null;
  stale: boolean;
  latestMetrics: EpochMetrics | null;
  history: EpochMetrics[];
  models: ModelQueueItem[];
  error: string | null;
}

export interface TrainingProgressProps {
  training?: CurrentTrainingState | null;
  isPollingError?: boolean;
  mode?: 'detailed' | 'compact' | 'placeholder';
  onNavigateToExperiments?: () => void;
  className?: string;
}

export const PHASE_LABELS: Record<string, string> = {
  training: 'Huấn luyện (Train)',
  validation: 'Đánh giá kiểm định (Validation)',
  baseline_val: 'Đo kiểm baseline (Validation)',
  finetuned_val: 'Đo kiểm tinh chỉnh (Validation)',
  final_test: 'Đánh giá tập kiểm thử (Test)',
  challenge_post: 'Đánh giá thách thức ngoại suy',
  completed: 'Thực nghiệm hoàn tất',
  failed: 'Phát sinh lỗi',
};

export function getPhaseLabel(phase: string | null | undefined): string {
  if (!phase) return 'Chưa xác định';
  return PHASE_LABELS[phase] || `Giai đoạn: ${phase}`;
}

export function formatModelName(model: string | null | undefined): string {
  if (!model) return 'YOLO';
  const lower = model.toLowerCase();
  if (lower === 'yolov8' || lower === 'yolov8n') return 'YOLOv8n';
  if (lower === 'yolo11' || lower === 'yolo11n') return 'YOLO11n';
  return model;
}

export function formatNumber(val: number | null | undefined, decimals = 4): string {
  if (val === null || val === undefined || typeof val !== 'number' || !Number.isFinite(val)) return '—';
  return val.toFixed(decimals);
}

export function formatPercent(val: number | null | undefined, decimals = 2, isRatio = true): string {
  if (val === null || val === undefined || typeof val !== 'number' || !Number.isFinite(val)) return '—';
  const num = isRatio ? val * 100 : val;
  if (!Number.isFinite(num)) return '—';
  return `${num.toFixed(decimals)}%`;
}

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || typeof seconds !== 'number' || !Number.isFinite(seconds) || seconds < 0) return '—';
  const sec = Math.round(seconds);
  if (sec < 60) return `${sec}s`;
  if (sec < 3600) {
    const mins = Math.floor(sec / 60);
    const rem = sec % 60;
    return `${mins}m ${rem}s`;
  }
  const hours = Math.floor(sec / 3600);
  const mins = Math.floor((sec % 3600) / 60);
  return `${hours}h ${mins}m`;
}

export function formatAge(ageSeconds: number | null | undefined, updatedAt: string | null | undefined): string {
  if (typeof ageSeconds === 'number' && Number.isFinite(ageSeconds) && ageSeconds >= 0) {
    if (ageSeconds < 5) return 'vừa xong';
    if (ageSeconds < 60) return `${Math.round(ageSeconds)}s trước`;
    const mins = Math.floor(ageSeconds / 60);
    const remSec = Math.round(ageSeconds % 60);
    return `${mins}m ${remSec}s trước`;
  }
  if (updatedAt) {
    try {
      const d = new Date(updatedAt);
      if (Number.isFinite(d.getTime())) {
        return d.toLocaleTimeString('vi-VN');
      }
    } catch {
      // fallback
    }
    return updatedAt;
  }
  return '—';
}

export function sumLosses(
  a: number | null | undefined,
  b: number | null | undefined,
  c: number | null | undefined
): string {
  if (
    typeof a === 'number' && Number.isFinite(a) &&
    typeof b === 'number' && Number.isFinite(b) &&
    typeof c === 'number' && Number.isFinite(c)
  ) {
    const sum = a + b + c;
    return Number.isFinite(sum) ? sum.toFixed(4) : '—';
  }
  return '—';
}

export const TrainingProgress: React.FC<TrainingProgressProps> = ({
  training,
  isPollingError = false,
  mode = 'detailed',
  onNavigateToExperiments,
  className = '',
}) => {
  // Retain details open state across polling intervals so user inspection is never interrupted
  const [historyOpen, setHistoryOpen] = useState(false);

  // 1. Placeholder state during initial loading
  if (mode === 'placeholder') {
    return (
      <div className={`tp-compact-card tp-placeholder ${className}`} role="status">
        <span className="tp-placeholder-dot" />
        <span>Đang nạp tiến trình huấn luyện máy chủ...</span>
      </div>
    );
  }

  // If training data is not available or explicitly marked false, do not render
  if (!training || !training.available) {
    return null;
  }

  const modelDisplay = formatModelName(training.model);
  const phaseLabel = getPhaseLabel(training.phase);
  const isTrainingPhase = !training.phase || training.phase.toLowerCase() === 'training';
  const isValidation = training.phase.toLowerCase().includes('val');
  const isEvaluation = !isTrainingPhase && training.phase !== 'completed' && training.phase !== 'failed';
  const batchPhaseLabel = isTrainingPhase ? 'Training' : getPhaseLabel(training.phase);
  const ageLabel = formatAge(training.ageSeconds, training.updatedAt);

  // Bounded batch progress percentage (0..100) or null when unknown
  const boundedBatchPercent: number | null =
    typeof training.batchPercent === 'number' && Number.isFinite(training.batchPercent)
      ? Math.max(0, Math.min(100, Math.round(training.batchPercent)))
      : null;
  const batchPercentDisplay = boundedBatchPercent !== null ? `${boundedBatchPercent}%` : '—%';

  // Status computation (terminal state completed/failed overrides age-derived stale)
  const isCompleted = training.state === 'completed';
  const isFailed = training.state === 'failed';
  const isTerminal = isCompleted || isFailed;
  const isStale = !isTerminal && (Boolean(training.stale) || (typeof training.ageSeconds === 'number' && Number.isFinite(training.ageSeconds) && training.ageSeconds > 120));
  const isRunning = training.state === 'running' && !isStale && !isPollingError && !isTerminal;

  // ETA is truthfully hidden when stale, completed, failed, error, or unknown
  const showEta = isRunning && typeof training.etaSeconds === 'number' && Number.isFinite(training.etaSeconds) && training.etaSeconds > 0;

  // ===========================================================================
  // Mode: COMPACT (Overview Screen)
  // ===========================================================================
  if (mode === 'compact') {
    const dotClass = isPollingError || isFailed ? 'error' : isCompleted ? 'completed' : isStale ? 'stale' : 'running';

    return (
      <div className={`tp-compact-card ${className}`} role="region" aria-label="Tóm tắt tiến trình huấn luyện">
        <div className="tp-compact-left">
          <span className={`tp-compact-dot ${dotClass}`} aria-hidden="true" />
          <div className="tp-compact-info">
            <div className="tp-compact-title-row">
              <span className="tp-compact-model">{modelDisplay}</span>
              <span className="tp-badge tp-badge-cpu">{training.device === 'cpu' ? 'CPU' : training.device ? `GPU ${training.device}` : 'Chưa rõ thiết bị'}</span>
              <span className={`tp-badge ${isValidation || isEvaluation ? 'tp-badge-phase-val' : 'tp-badge-phase'}`}>
                {phaseLabel}
              </span>
              {isPollingError ? (
                <span className="tp-badge tp-badge-status-conn-lost">Mất kết nối máy chủ</span>
              ) : isFailed ? (
                <span className="tp-badge tp-badge-status-failed">Thất bại</span>
              ) : isCompleted ? (
                <span className="tp-badge tp-badge-status-completed">Hoàn tất</span>
              ) : isStale ? (
                <span className="tp-badge tp-badge-status-stale">Chưa có nhịp mới</span>
              ) : null}
            </div>
            <div className="tp-compact-meta-row">
              <span>
                Epoch <strong>{training.epoch ?? '—'}/{training.epochs ?? '—'}</strong>
                {training.completedEpochs > 0 && ` (${training.completedEpochs} epoch đã ghi nhận)`}
              </span>
              <span>·</span>
              <span>
                Batch {training.batchIndex ?? '—'}/{training.batchTotal ?? '—'} ({batchPercentDisplay})
              </span>
              <span>·</span>
              <span className="tp-freshness">
                <Clock size={11} aria-hidden="true" />
                {ageLabel}
              </span>
            </div>
          </div>
        </div>

        <div className="tp-compact-center">
          <div
            className={`tp-progress-track ${boundedBatchPercent === null ? 'is-indeterminate' : ''}`}
            role="progressbar"
            aria-valuenow={boundedBatchPercent !== null ? boundedBatchPercent : undefined}
            aria-valuemin={boundedBatchPercent !== null ? 0 : undefined}
            aria-valuemax={boundedBatchPercent !== null ? 100 : undefined}
            aria-label={`Tiến độ batch giai đoạn ${batchPhaseLabel}${boundedBatchPercent !== null ? `: ${boundedBatchPercent}%` : ''}`}
          >
            <div
              className={`tp-progress-fill ${isValidation || isEvaluation ? 'is-val' : ''}`}
              style={{ width: boundedBatchPercent !== null ? `${boundedBatchPercent}%` : '0%' }}
            />
          </div>
        </div>

        <div className="tp-compact-right">
          {onNavigateToExperiments && (
            <button
              type="button"
              className="tp-btn tp-btn-primary"
              onClick={onNavigateToExperiments}
              aria-label="Xem chi tiết tiến trình thực nghiệm"
            >
              <span>Xem tiến trình</span>
              <ArrowRight size={14} aria-hidden="true" />
            </button>
          )}
        </div>
      </div>
    );
  }

  // ===========================================================================
  // Mode: DETAILED (Experiments Screen)
  // ===========================================================================
  return (
    <section className={`tp-detailed-panel ${className}`} aria-label="Bảng theo dõi tiến trình thực nghiệm">
      {/* Header */}
      <div className="tp-header">
        <div className="tp-header-left">
          <div className="tp-header-icon" aria-hidden="true">
            <Cpu size={18} />
          </div>
          <div className="tp-title-wrap">
            <div className="tp-title-row">
              <span className="tp-model-title">{modelDisplay}</span>
              <div className="tp-badges">
                <span className="tp-badge tp-badge-cpu">{training.device === 'cpu' ? 'CPU' : training.device ? `GPU ${training.device}` : 'Chưa rõ thiết bị'}</span>
                <span className={`tp-badge ${isValidation || isEvaluation ? 'tp-badge-phase-val' : 'tp-badge-phase'}`}>
                  {phaseLabel}
                </span>
                {isPollingError ? (
                  <span className="tp-badge tp-badge-status-conn-lost">
                    <WifiOff size={11} aria-hidden="true" />
                    Mất kết nối
                  </span>
                ) : isFailed ? (
                  <span className="tp-badge tp-badge-status-failed">Thất bại</span>
                ) : isCompleted ? (
                  <span className="tp-badge tp-badge-status-completed">Hoàn tất</span>
                ) : isStale ? (
                  <span className="tp-badge tp-badge-status-stale">
                    <AlertTriangle size={11} aria-hidden="true" />
                    Chưa có nhịp mới (&gt;2p)
                  </span>
                ) : (
                  <span className="tp-badge tp-badge-status-running">Đang chạy</span>
                )}
              </div>
            </div>
            <div className="tp-experiment-name">
              {training.experiment || 'Thực nghiệm so sánh mô hình YOLO'}
            </div>
          </div>
        </div>

        <div className="tp-header-right">
          <div className="tp-freshness" title="Thời gian ghi nhận cập nhật gần nhất">
            <RefreshCw size={12} aria-hidden="true" />
            <span>Cập nhật: {ageLabel}</span>
          </div>
        </div>
      </div>

      {/* Network / Stale / Error Advisories */}
      {isPollingError && (
        <div className="tp-alert tp-alert-error" role="alert">
          <WifiOff size={15} className="tp-alert-icon" aria-hidden="true" />
          <div>
            <strong>Mất kết nối máy chủ (cổng 8000).</strong> Giao diện đang lưu giữ số liệu từ lần nhận gần nhất và tự động kết nối lại mỗi 3 giây.
          </div>
        </div>
      )}

      {isStale && !isPollingError && (
        <div className="tp-alert tp-alert-stale" role="status">
          <AlertTriangle size={15} className="tp-alert-icon" aria-hidden="true" />
          <div>
            <strong>Dữ liệu chưa có nhịp mới (&gt;2 phút).</strong> Tiến trình có thể đang tính toán batch lớn hoặc lưu checkpoint. Kiểm tra log trước khi ngắt tiến trình.
          </div>
        </div>
      )}

      {training.error && (
        <div className="tp-alert tp-alert-error" role="alert">
          <AlertTriangle size={15} className="tp-alert-icon" aria-hidden="true" />
          <div>
            <strong>Thông báo từ tiến trình:</strong> {training.error}
          </div>
        </div>
      )}

      {/* Primary Epoch & Batch Progress Section */}
      <div className="tp-progress-section">
        <div className="tp-stat-headline-grid">
          {/* Epoch Stat Box */}
          <div className="tp-stat-box">
            <div className="tp-stat-label">Tiến trình Epoch</div>
            <div className="tp-stat-value">
              {training.epoch !== null ? `Epoch ${training.epoch}` : 'Epoch —'}
              <span style={{ fontSize: 13, color: 'var(--text-muted, #64748b)', fontWeight: 400 }}>
                {training.epochs !== null ? ` / ${training.epochs}` : ''}
              </span>
            </div>
            <div className="tp-stat-sub">
              {training.completedEpochs} epoch đã ghi nhận
            </div>
          </div>

          {/* Batch Stat Box */}
          <div className="tp-stat-box">
            <div className="tp-stat-label">
              Batch hiện tại ({batchPhaseLabel})
            </div>
            <div className="tp-stat-value">
              {training.batchIndex !== null && training.batchTotal !== null
                ? `${training.batchIndex} / ${training.batchTotal}`
                : '—'}
              <span style={{ fontSize: 13, color: 'var(--text-muted, #64748b)', fontWeight: 400 }}>
                {` (${batchPercentDisplay})`}
              </span>
            </div>
            <div className="tp-stat-sub">
              {typeof training.secondsPerBatch === 'number' && Number.isFinite(training.secondsPerBatch)
                ? `Tốc độ: ${training.secondsPerBatch.toFixed(2)} s/batch`
                : 'Đang đo tốc độ batch'}
            </div>
          </div>
        </div>

        {/* Bounded Progress Bar */}
        <div className="tp-progress-bar-wrap">
          <div
            className={`tp-progress-track ${boundedBatchPercent === null ? 'is-indeterminate' : ''}`}
            role="progressbar"
            aria-valuenow={boundedBatchPercent !== null ? boundedBatchPercent : undefined}
            aria-valuemin={boundedBatchPercent !== null ? 0 : undefined}
            aria-valuemax={boundedBatchPercent !== null ? 100 : undefined}
            aria-label={`Tiến độ batch giai đoạn ${batchPhaseLabel}${boundedBatchPercent !== null ? `: ${boundedBatchPercent}%` : ''}`}
          >
            <div
              className={`tp-progress-fill ${isValidation || isEvaluation ? 'is-val' : ''}`}
              style={{ width: boundedBatchPercent !== null ? `${boundedBatchPercent}%` : '0%' }}
            />
          </div>
        </div>

        {/* Phase Timing Stats Row */}
        <div className="tp-timing-row">
          <div className="tp-timing-item">
            <Clock size={13} aria-hidden="true" />
            <span className="tp-timing-label">Thời gian giai đoạn:</span>
            <span className="tp-timing-value">{formatDuration(training.elapsedSeconds)}</span>
          </div>

          <div className="tp-timing-item">
            <span className="tp-timing-label">Còn lại giai đoạn (ước tính):</span>
            <span className="tp-timing-value" title="Ước tính thời gian còn lại của giai đoạn hiện tại, không phải toàn bộ thực nghiệm">
              {showEta ? formatDuration(training.etaSeconds) : '—'}
            </span>
          </div>

          {typeof training.secondsPerBatch === 'number' && Number.isFinite(training.secondsPerBatch) && (
            <div className="tp-timing-item">
              <span className="tp-timing-label">Tốc độ:</span>
              <span className="tp-timing-value">{training.secondsPerBatch.toFixed(2)} s/batch</span>
            </div>
          )}
        </div>
      </div>

      {/* Dual Cards: Rolling Train Losses & Validation Metrics */}
      <div className="tp-cards-grid">
        {/* Card A: Losses */}
        <div className="tp-metric-card">
          <div>
            <div className="tp-card-header">
              <span className="tp-card-title">Loss huấn luyện gần nhất</span>
              <span className="tp-card-subpill">Batch rolling</span>
            </div>
            <div className="tp-mini-grid-3">
              <div className="tp-mini-item">
                <div className="tp-mini-label">Box Loss</div>
                <div className="tp-mini-val">{formatNumber(training.losses.box, 4)}</div>
              </div>
              <div className="tp-mini-item">
                <div className="tp-mini-label">Cls Loss</div>
                <div className="tp-mini-val">{formatNumber(training.losses.cls, 4)}</div>
              </div>
              <div className="tp-mini-item">
                <div className="tp-mini-label">DFL Loss</div>
                <div className="tp-mini-val">{formatNumber(training.losses.dfl, 4)}</div>
              </div>
            </div>
          </div>
          <div className="tp-card-caption">
            Giá trị trượt từ batch huấn luyện gần nhất (ngay cả khi đang chạy validation).
          </div>
        </div>

        {/* Card B: Validation Metrics */}
        <div className="tp-metric-card">
          <div>
            <div className="tp-card-header">
              <span className="tp-card-title">
                Chỉ số validation gần nhất {training.latestMetrics ? `(Epoch ${training.latestMetrics.epoch})` : ''}
              </span>
              <span className="tp-card-subpill">Val set</span>
            </div>
            <div className="tp-mini-grid-4">
              <div className="tp-mini-item">
                <div className="tp-mini-label">Precision</div>
                <div className="tp-mini-val">{formatPercent(training.latestMetrics?.precision, 1)}</div>
              </div>
              <div className="tp-mini-item">
                <div className="tp-mini-label">Recall</div>
                <div className="tp-mini-val">{formatPercent(training.latestMetrics?.recall, 1)}</div>
              </div>
              <div className="tp-mini-item">
                <div className="tp-mini-label">mAP@50</div>
                <div className="tp-mini-val">{formatPercent(training.latestMetrics?.map50, 2)}</div>
              </div>
              <div className="tp-mini-item">
                <div className="tp-mini-label">mAP@50-95</div>
                <div className="tp-mini-val">{formatPercent(training.latestMetrics?.map5095, 2)}</div>
              </div>
            </div>
          </div>
          <div className="tp-card-caption">
            Chỉ số validation, chưa phải kết quả test cuối.
          </div>
        </div>
      </div>

      {/* Model Queue Row */}
      {training.models && training.models.length > 0 && (
        <div className="tp-queue-section">
          <div className="tp-queue-header">Hàng đợi mô hình thực nghiệm</div>
          <div className="tp-queue-grid">
            {training.models.map(m => {
              const name = formatModelName(m.id);
              const isActive = m.state === 'active';
              const isQueued = m.state === 'queued';
              const isDone = m.state === 'completed';
              const isEval = m.state === 'evaluating';

              return (
                <div key={m.id} className={`tp-queue-item ${isActive ? 'is-active' : ''}`}>
                  <div className="tp-queue-item-left">
                    <span className="tp-queue-model-name">{name}</span>
                    <span className="tp-queue-model-sub">
                      {isQueued
                        ? `${m.epochs ? `${m.epochs} epoch kế hoạch` : 'Chờ thực hiện'}`
                        : `${m.completedEpochs}${m.epochs ? `/${m.epochs}` : ''} epoch`}
                    </span>
                  </div>
                  <div>
                    {isActive && <span className="tp-queue-badge tp-queue-badge-active">Đang chạy</span>}
                    {isEval && <span className="tp-queue-badge tp-queue-badge-evaluating">Đang đánh giá</span>}
                    {isDone && <span className="tp-queue-badge tp-queue-badge-completed">Đã hoàn thành</span>}
                    {isQueued && <span className="tp-queue-badge tp-queue-badge-queued">Chờ thực hiện</span>}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Collapsible Section: Lịch sử từng epoch */}
      <details
        className="tp-history-details"
        open={historyOpen}
        onToggle={e => setHistoryOpen(e.currentTarget.open)}
      >
        <summary className="tp-history-summary">
          <div className="tp-history-summary-left">
            <Layers size={15} aria-hidden="true" />
            <span>Lịch sử từng epoch</span>
            <span className="tp-history-badge">
              {training.history?.length ?? 0} lượt đo
            </span>
          </div>
          <ChevronDown
            size={16}
            aria-hidden="true"
            style={{
              transform: historyOpen ? 'rotate(180deg)' : 'rotate(0deg)',
              transition: 'transform 150ms ease',
            }}
          />
        </summary>

        <div className="tp-history-body">
          <div className="tp-history-caption">
            <span>Cột giây (s) biểu thị thời gian tích lũy theo nhật ký CSV của Ultralytics.</span>
          </div>

          <div className="tp-table-scroll-container" tabIndex={0} aria-label="Bảng số liệu lịch sử từng epoch cuộn ngang">
            <table className="tp-table">
              <thead>
                <tr>
                  <th>Epoch</th>
                  <th>Tổng Loss Train</th>
                  <th>Tổng Loss Val</th>
                  <th>Val Precision</th>
                  <th>Val Recall</th>
                  <th>Val mAP@50</th>
                  <th>Val mAP@50-95</th>
                  <th>Thời gian tích lũy</th>
                </tr>
              </thead>
              <tbody>
                {training.history && training.history.length > 0 ? (
                  training.history.map(row => {
                    const totalTrainLoss = sumLosses(row.trainBoxLoss, row.trainClsLoss, row.trainDflLoss);
                    const totalValLoss = sumLosses(row.valBoxLoss, row.valClsLoss, row.valDflLoss);

                    return (
                      <tr key={row.epoch}>
                        <td className="tp-table-epoch-cell">#{row.epoch}</td>
                        <td>{totalTrainLoss}</td>
                        <td>{totalValLoss}</td>
                        <td>{formatPercent(row.precision, 1)}</td>
                        <td>{formatPercent(row.recall, 1)}</td>
                        <td>{formatPercent(row.map50, 2)}</td>
                        <td>{formatPercent(row.map5095, 2)}</td>
                        <td>{formatDuration(row.seconds)}</td>
                      </tr>
                    );
                  })
                ) : (
                  <tr>
                    <td colSpan={8} style={{ textAlign: 'center', padding: '16px 8px', color: 'var(--text-muted)' }}>
                      Chưa ghi nhận dữ liệu epoch nào. Dữ liệu sẽ xuất hiện khi epoch đầu tiên kết thúc.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </details>
    </section>
  );
};

export default TrainingProgress;
