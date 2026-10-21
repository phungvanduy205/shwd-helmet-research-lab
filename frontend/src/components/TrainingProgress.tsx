import React, { useState, useMemo } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  Award,
  ChevronDown,
  Clock,
  Cpu,
  Layers,
  RefreshCw,
  WifiOff,
} from 'lucide-react';
import { calculateF1, isSafeFinite } from '../utils/metricDelta';
import { MetricDelta } from './MetricDelta';
import { EpochHistory } from './EpochHistory';
import './training-progress.css';

export interface PerClassMetricEntry {
  precision: number | null;
  recall: number | null;
  f1?: number | null;
  map50?: number | null;
  map5095?: number | null;
  support?: number | null;
}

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
  // Optional new backend contract fields
  f1?: number | null;
  trainLoss?: number | null;
  valLoss?: number | null;
  valTrainLossGap?: number | null;
  epochSeconds?: number | null;
  learningRate?: number | null;
  perClass?: {
    hat?: PerClassMetricEntry;
    person?: PerClassMetricEntry;
    [key: string]: PerClassMetricEntry | undefined;
  } | null;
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
  if (!isSafeFinite(val)) return '—';
  return val.toFixed(decimals);
}

export function formatPercent(val: number | null | undefined, decimals = 2, isRatio = true): string {
  if (!isSafeFinite(val)) return '—';
  const num = isRatio ? val * 100 : val;
  if (!isSafeFinite(num)) return '—';
  return `${num.toFixed(decimals)}%`;
}

export function formatDuration(seconds: number | null | undefined): string {
  if (!isSafeFinite(seconds) || seconds < 0) return '—';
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

export function formatLR(val: number | null | undefined): string {
  if (!isSafeFinite(val)) return '—';
  if (val < 0.001) {
    return val.toExponential(2);
  }
  return val.toFixed(4);
}

/**
 * Derives F1 for an epoch metric row, falling back to harmonic mean of P and R.
 */
export function getEpochF1(row?: EpochMetrics | null): number | null {
  if (!row) return null;
  if (isSafeFinite(row.f1)) return row.f1;
  return calculateF1(row.precision, row.recall);
}

/**
 * Derives total train loss for an epoch metric row.
 */
export function getEpochTrainLoss(row?: EpochMetrics | null): number | null {
  if (!row) return null;
  if (isSafeFinite(row.trainLoss)) return row.trainLoss;
  if (isSafeFinite(row.trainBoxLoss) && isSafeFinite(row.trainClsLoss) && isSafeFinite(row.trainDflLoss)) {
    return row.trainBoxLoss + row.trainClsLoss + row.trainDflLoss;
  }
  return null;
}

/**
 * Derives total val loss for an epoch metric row.
 */
export function getEpochValLoss(row?: EpochMetrics | null): number | null {
  if (!row) return null;
  if (isSafeFinite(row.valLoss)) return row.valLoss;
  if (isSafeFinite(row.valBoxLoss) && isSafeFinite(row.valClsLoss) && isSafeFinite(row.valDflLoss)) {
    return row.valBoxLoss + row.valClsLoss + row.valDflLoss;
  }
  return null;
}

/**
 * Derives val - train loss gap for an epoch metric row.
 */
export function getEpochLossGap(row?: EpochMetrics | null): number | null {
  if (!row) return null;
  if (isSafeFinite(row.valTrainLossGap)) return row.valTrainLossGap;
  const v = getEpochValLoss(row);
  const t = getEpochTrainLoss(row);
  if (isSafeFinite(v) && isSafeFinite(t)) {
    return v - t;
  }
  return null;
}

export function sumLosses(
  a: number | null | undefined,
  b: number | null | undefined,
  c: number | null | undefined
): string {
  if (isSafeFinite(a) && isSafeFinite(b) && isSafeFinite(c)) {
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

  // Deduplicate and sort history by epoch ascending
  const sortedHistory = useMemo(() => {
    if (!training?.history || !Array.isArray(training.history)) return [];
    const map = new Map<number, EpochMetrics>();
    for (const item of training.history) {
      if (typeof item.epoch === 'number' && Number.isFinite(item.epoch)) {
        map.set(item.epoch, item);
      }
    }
    return Array.from(map.values()).sort((a, b) => a.epoch - b.epoch);
  }, [training?.history]);

  // Derive latest epoch metrics row (from latestMetrics or latest sorted history)
  const latestEpochRow = useMemo(() => {
    if (training?.latestMetrics) return training.latestMetrics;
    if (sortedHistory.length > 0) return sortedHistory[sortedHistory.length - 1];
    return null;
  }, [training?.latestMetrics, sortedHistory]);

  const latestEpochNum = latestEpochRow?.epoch ?? null;

  // Immediately preceding consecutive epoch in SAME training.history
  const precedingConsecutiveEpoch = useMemo(() => {
    if (latestEpochNum === null || sortedHistory.length === 0) return null;
    const direct = sortedHistory.find((r) => r.epoch === latestEpochNum - 1);
    if (direct) return direct;
    const prevCandidates = sortedHistory.filter((r) => r.epoch < latestEpochNum);
    return prevCandidates.length > 0 ? prevCandidates[prevCandidates.length - 1] : null;
  }, [sortedHistory, latestEpochNum]);

  // Best observed validation mAP50-95 in history
  const bestObservedMap5095 = useMemo(() => {
    if (sortedHistory.length === 0) return null;
    let best: { epoch: number; value: number } | null = null;
    for (const r of sortedHistory) {
      if (isSafeFinite(r.map5095)) {
        if (!best || r.map5095 > best.value) {
          best = { epoch: r.epoch, value: r.map5095 };
        }
      }
    }
    return best;
  }, [sortedHistory]);

  // Best observed validation F1 in history
  const bestObservedF1 = useMemo(() => {
    if (sortedHistory.length === 0) return null;
    let best: { epoch: number; f1: number; recall: number | null; precision: number | null } | null = null;
    for (const r of sortedHistory) {
      const f1 = getEpochF1(r);
      if (isSafeFinite(f1)) {
        if (!best || f1 > best.f1) {
          best = { epoch: r.epoch, f1, recall: r.recall, precision: r.precision };
        }
      }
    }
    return best;
  }, [sortedHistory]);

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

  // Latest epoch values for delta cards
  const latestTrainLoss = getEpochTrainLoss(latestEpochRow);
  const prevTrainLoss = getEpochTrainLoss(precedingConsecutiveEpoch);
  const latestValLoss = getEpochValLoss(latestEpochRow);
  const prevValLoss = getEpochValLoss(precedingConsecutiveEpoch);

  const latestF1 = getEpochF1(latestEpochRow);
  const prevF1 = getEpochF1(precedingConsecutiveEpoch);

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
                : isCompleted ? 'Đã kết thúc xử lý batch' : isFailed ? 'Đã dừng do lỗi' : 'Đang đo tốc độ batch'}
            </div>
          </div>
        </div>

        {/* Bounded Progress Bar */}
        <div className="tp-progress-bar-wrap">
          <div
            className={`tp-progress-track ${boundedBatchPercent === null && !isCompleted && !isFailed ? 'is-indeterminate' : ''}`}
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

      {/* Cards Grid: Losses + Latest Validation Metrics + Best Observed */}
      <div className="tp-cards-grid">
        {/* Card A: Losses */}
        <div className="tp-metric-card">
          <div>
            <div className="tp-card-header">
              <span className="tp-card-title">Loss huấn luyện & kiểm định</span>
              <span className="tp-card-subpill">Batch & Epoch</span>
            </div>
            <div className="tp-mini-grid-3" style={{ marginBottom: 10 }}>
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

            {/* Total Losses for latest epoch with delta vs previous consecutive epoch */}
            <div className="tp-epoch-loss-row">
              <div className="tp-loss-stat-item">
                <div className="tp-loss-stat-head">
                  <span className="tp-mini-label">Tổng Loss Train</span>
                  <span className="tp-loss-epoch-tag">{latestEpochNum ? `Epoch ${latestEpochNum}` : '—'}</span>
                </div>
                <div className="tp-loss-stat-body">
                  <span className="tp-mini-val">{formatNumber(latestTrainLoss, 4)}</span>
                  <MetricDelta
                    current={latestTrainLoss}
                    previous={prevTrainLoss}
                    direction="lower"
                    unit="number"
                    decimals={4}
                    referenceLabel={precedingConsecutiveEpoch ? `so với epoch ${precedingConsecutiveEpoch.epoch}` : undefined}
                  />
                </div>
              </div>

              <div className="tp-loss-stat-item">
                <div className="tp-loss-stat-head">
                  <span className="tp-mini-label">Tổng Loss Val</span>
                  <span className="tp-loss-epoch-tag">{latestEpochNum ? `Epoch ${latestEpochNum}` : '—'}</span>
                </div>
                <div className="tp-loss-stat-body">
                  <span className="tp-mini-val">{formatNumber(latestValLoss, 4)}</span>
                  <MetricDelta
                    current={latestValLoss}
                    previous={prevValLoss}
                    direction="lower"
                    unit="number"
                    decimals={4}
                    referenceLabel={precedingConsecutiveEpoch ? `so với epoch ${precedingConsecutiveEpoch.epoch}` : undefined}
                  />
                </div>
              </div>
            </div>
          </div>
          <div className="tp-card-caption">
            Box/Cls/DFL trượt theo batch; Tổng Loss đo lường ở cuối mỗi epoch (giá trị giảm là tốt hơn).
          </div>
        </div>

        {/* Card B: Latest Validation Metrics (P, R, mAP50, mAP50-95, F1) */}
        <div className="tp-metric-card">
          <div>
            <div className="tp-card-header">
              <span className="tp-card-title">
                Chỉ số validation gần nhất {latestEpochNum ? `(Epoch ${latestEpochNum})` : ''}
              </span>
              <span className="tp-card-subpill">Val set</span>
            </div>
            <div className="tp-mini-grid-5">
              <div className="tp-mini-item">
                <div className="tp-mini-label">Precision</div>
                <div className="tp-mini-val">{formatPercent(latestEpochRow?.precision, 2)}</div>
                <div className="tp-mini-delta">
                  <MetricDelta
                    current={latestEpochRow?.precision}
                    previous={precedingConsecutiveEpoch?.precision}
                    unit="rate"
                    referenceLabel={precedingConsecutiveEpoch ? `vs E${precedingConsecutiveEpoch.epoch}` : undefined}
                  />
                </div>
              </div>
              <div className="tp-mini-item">
                <div className="tp-mini-label">Recall</div>
                <div className="tp-mini-val">{formatPercent(latestEpochRow?.recall, 2)}</div>
                <div className="tp-mini-delta">
                  <MetricDelta
                    current={latestEpochRow?.recall}
                    previous={precedingConsecutiveEpoch?.recall}
                    unit="rate"
                    referenceLabel={precedingConsecutiveEpoch ? `vs E${precedingConsecutiveEpoch.epoch}` : undefined}
                  />
                </div>
              </div>
              <div className="tp-mini-item">
                <div className="tp-mini-label">F1-Score</div>
                <div className="tp-mini-val">{formatPercent(latestF1, 2)}</div>
                <div className="tp-mini-delta">
                  <MetricDelta
                    current={latestF1}
                    previous={prevF1}
                    unit="rate"
                    referenceLabel={precedingConsecutiveEpoch ? `vs E${precedingConsecutiveEpoch.epoch}` : undefined}
                  />
                </div>
              </div>
              <div className="tp-mini-item">
                <div className="tp-mini-label">mAP@50</div>
                <div className="tp-mini-val">{formatPercent(latestEpochRow?.map50, 2)}</div>
                <div className="tp-mini-delta">
                  <MetricDelta
                    current={latestEpochRow?.map50}
                    previous={precedingConsecutiveEpoch?.map50}
                    unit="rate"
                    referenceLabel={precedingConsecutiveEpoch ? `vs E${precedingConsecutiveEpoch.epoch}` : undefined}
                  />
                </div>
              </div>
              <div className="tp-mini-item">
                <div className="tp-mini-label">mAP@50-95</div>
                <div className="tp-mini-val">{formatPercent(latestEpochRow?.map5095, 2)}</div>
                <div className="tp-mini-delta">
                  <MetricDelta
                    current={latestEpochRow?.map5095}
                    previous={precedingConsecutiveEpoch?.map5095}
                    unit="rate"
                    referenceLabel={precedingConsecutiveEpoch ? `vs E${precedingConsecutiveEpoch.epoch}` : undefined}
                  />
                </div>
              </div>
            </div>
          </div>
          <div className="tp-card-caption">
            Chênh lệch (delta) so sánh với epoch liền kề trong cùng tiến trình huấn luyện.
          </div>
        </div>

        {/* Card C: Best Observed Metrics in History */}
        <div className="tp-metric-card tp-metric-card-best">
          <div>
            <div className="tp-card-header">
              <span className="tp-card-title">
                <Award size={14} style={{ color: 'var(--ochre-primary, #d97706)', verticalAlign: 'middle', marginRight: 4 }} />
                Quan sát tốt nhất theo lịch sử epoch
              </span>
              <span className="tp-card-subpill">Best Epoch</span>
            </div>
            <div className="tp-mini-grid-2">
              <div className="tp-mini-item tp-mini-item-best">
                <div className="tp-mini-label">mAP@50-95 tốt nhất</div>
                <div className="tp-mini-val" style={{ color: 'var(--ochre-primary, #d97706)' }}>
                  {formatPercent(bestObservedMap5095?.value, 2)}
                </div>
                <div className="tp-mini-tag">
                  {bestObservedMap5095 ? `Epoch #${bestObservedMap5095.epoch}` : '—'}
                </div>
              </div>
              <div className="tp-mini-item tp-mini-item-best">
                <div className="tp-mini-label">F1 tốt nhất (Val)</div>
                <div className="tp-mini-val" style={{ color: 'var(--ochre-primary, #d97706)' }}>
                  {formatPercent(bestObservedF1?.f1, 2)}
                </div>
                <div className="tp-mini-tag">
                  {bestObservedF1 ? `Epoch #${bestObservedF1.epoch} (Recall ${formatPercent(bestObservedF1.recall, 2)})` : '—'}
                </div>
              </div>
            </div>
          </div>
          <div className="tp-card-caption">
            Mốc quan sát từ chuỗi epoch thực nghiệm; đây không đại diện cho ID checkpoint tải xuống.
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
            <span>Lịch sử từng epoch & Chênh lệch tiến triển</span>
            <span className="tp-history-badge">
              {sortedHistory.length} epoch đã ghi nhận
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
          <EpochHistory
            key={`${training.model}:${training.experiment}`}
            history={sortedHistory}
            model={modelDisplay}
            experiment={training.experiment}
            phase={training.phase}
            device={training.device}
            latestMetrics={latestEpochRow}
          />
        </div>
      </details>
    </section>
  );
};

export default TrainingProgress;
