import React, { useState, useMemo } from 'react';
import {
  ArrowDownUp,
  Award,
  ChevronLeft,
  ChevronRight,
  Clock,
  Database,
  Layers,
  Sparkles,
  SlidersHorizontal,
} from 'lucide-react';
import { calculateF1, isSafeFinite } from '../utils/metricDelta';
import { MetricDelta } from './MetricDelta';
import './research-display.css';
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

export interface EpochHistoryProps {
  history: EpochMetrics[];
  model?: string | null;
  experiment?: string | null;
  phase?: string | null;
  device?: string | null;
  latestMetrics?: EpochMetrics | null;
  className?: string;
}

export type HistoryViewMode = 'quality' | 'loss' | 'timing';
export type HistorySortOrder = 'desc' | 'asc';

const PAGE_SIZE = 20;

function formatNumber(val: number | null | undefined, decimals = 4): string {
  if (!isSafeFinite(val)) return '—';
  return val.toFixed(decimals);
}

function formatPercent(val: number | null | undefined, decimals = 2, isRatio = true): string {
  if (!isSafeFinite(val)) return '—';
  const num = isRatio ? val * 100 : val;
  if (!isSafeFinite(num)) return '—';
  return `${num.toFixed(decimals)}%`;
}

function formatDuration(seconds: number | null | undefined): string {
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

function formatLR(val: number | null | undefined): string {
  if (!isSafeFinite(val)) return '—';
  if (val < 0.001) return val.toExponential(2);
  return val.toFixed(4);
}

function getEpochF1(row?: EpochMetrics | null): number | null {
  if (!row) return null;
  if (isSafeFinite(row.f1)) return row.f1;
  return calculateF1(row.precision, row.recall);
}

function getEpochTrainLoss(row?: EpochMetrics | null): number | null {
  if (!row) return null;
  if (isSafeFinite(row.trainLoss)) return row.trainLoss;
  if (isSafeFinite(row.trainBoxLoss) && isSafeFinite(row.trainClsLoss) && isSafeFinite(row.trainDflLoss)) {
    return row.trainBoxLoss + row.trainClsLoss + row.trainDflLoss;
  }
  return null;
}

function getEpochValLoss(row?: EpochMetrics | null): number | null {
  if (!row) return null;
  if (isSafeFinite(row.valLoss)) return row.valLoss;
  if (isSafeFinite(row.valBoxLoss) && isSafeFinite(row.valClsLoss) && isSafeFinite(row.valDflLoss)) {
    return row.valBoxLoss + row.valClsLoss + row.valDflLoss;
  }
  return null;
}

function getEpochLossGap(row?: EpochMetrics | null): number | null {
  if (!row) return null;
  if (isSafeFinite(row.valTrainLossGap)) return row.valTrainLossGap;
  const v = getEpochValLoss(row);
  const t = getEpochTrainLoss(row);
  if (isSafeFinite(v) && isSafeFinite(t)) {
    return v - t;
  }
  return null;
}

export const EpochHistory: React.FC<EpochHistoryProps> = ({
  history,
  model,
  experiment,
  phase,
  device,
  latestMetrics,
  className = '',
}) => {
  // 3 Selectable Views: 'quality' (default) | 'loss' | 'timing'
  const [viewMode, setViewMode] = useState<HistoryViewMode>('quality');
  // Sort order: default 'desc' (latest first)
  const [sortOrder, setSortOrder] = useState<HistorySortOrder>('desc');
  // Pagination
  const [page, setPage] = useState<number>(1);
  // Expandable loss component breakdown
  const [showLossComponents, setShowLossComponents] = useState<boolean>(false);
  // Expandable per-class breakdown
  const [showPerClass, setShowPerClass] = useState<boolean>(false);

  // 1. Deduplicate & sort ascending internally
  const sortedAscending = useMemo(() => {
    if (!history || !Array.isArray(history)) return [];
    const map = new Map<number, EpochMetrics>();
    for (const item of history) {
      if (typeof item.epoch === 'number' && Number.isFinite(item.epoch)) {
        map.set(item.epoch, item);
      }
    }
    return Array.from(map.values()).sort((a, b) => a.epoch - b.epoch);
  }, [history]);

  // 2. Full history map by exact epoch number for STRICT CONSECUTIVE COMPARISON
  const fullEpochMap = useMemo(() => {
    const map = new Map<number, EpochMetrics>();
    for (const item of sortedAscending) {
      map.set(item.epoch, item);
    }
    return map;
  }, [sortedAscending]);

  // 3. Best observed validation metrics
  const bestObserved = useMemo(() => {
    if (sortedAscending.length === 0) return null;
    let bestMap: { epoch: number; value: number } | null = null;
    for (const r of sortedAscending) {
      if (isSafeFinite(r.map5095)) {
        if (!bestMap || r.map5095 > bestMap.value) {
          bestMap = { epoch: r.epoch, value: r.map5095 };
        }
      }
    }
    return bestMap;
  }, [sortedAscending]);

  // 4. Latest epoch row (from latestMetrics or latest history)
  const latestRow = useMemo(() => {
    if (latestMetrics) return latestMetrics;
    if (sortedAscending.length > 0) return sortedAscending[sortedAscending.length - 1];
    return null;
  }, [latestMetrics, sortedAscending]);

  // Check if any row has per-class data
  const hasPerClassHistory = useMemo(() => {
    return sortedAscending.some((r) => r.perClass && (r.perClass.hat || r.perClass.person));
  }, [sortedAscending]);

  // 5. Ordered list for display (descending or ascending)
  const displayRows = useMemo(() => {
    const list = [...sortedAscending];
    if (sortOrder === 'desc') {
      list.reverse();
    }
    return list;
  }, [sortedAscending, sortOrder]);

  const totalEpochs = displayRows.length;
  const totalPages = Math.max(1, Math.ceil(totalEpochs / PAGE_SIZE));
  const activePage = Math.min(page, totalPages);

  // Paginated slice: 20 rows per page
  const paginatedRows = useMemo(() => {
    const start = (activePage - 1) * PAGE_SIZE;
    return displayRows.slice(start, start + PAGE_SIZE);
  }, [displayRows, activePage]);

  const startIdx = totalEpochs === 0 ? 0 : (activePage - 1) * PAGE_SIZE + 1;
  const endIdx = Math.min(activePage * PAGE_SIZE, totalEpochs);

  return (
    <div className={`rd-epoch-history-wrapper ${className}`} role="region" aria-label="Bảng theo dõi lịch sử từng epoch" title={phase ? `Giai đoạn: ${phase}` : undefined}>
      {experiment && <p className="rd-run-context">Lượt huấn luyện: <strong>{experiment}</strong> · CSV theo epoch, độc lập với đánh giá checkpoint.</p>}
      {/* 1. Context Banner & Distinction between Latest Log vs Frozen Best */}
      <div className="rd-context-bar" style={{ marginBottom: 12 }}>
        <div className="rd-context-tags">
          <span className="rd-tag rd-tag-dark">
            <Database size={12} aria-hidden="true" />
            {model || 'YOLO'}
          </span>
          {device && (
            <span className="rd-tag">
              {device === 'cpu' ? 'CPU' : `GPU ${device}`}
            </span>
          )}
          <span className="rd-tag" style={{ backgroundColor: '#fffbeb', borderColor: '#fde68a', color: '#b45309' }}>
            Tập kiểm định (Validation)
          </span>
          <span className="rd-tag">
            {totalEpochs} epoch đã ghi nhận
          </span>
        </div>

        {/* Shortened distinction: Latest training CSV vs Best evaluation */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 14, flexWrap: 'wrap', fontSize: 12 }}>
          {latestRow && (
            <div title="Số liệu ghi nhận ở epoch gần nhất từ log huấn luyện">
              <span style={{ color: 'var(--rd-text-muted)', marginRight: 4 }}>Mốc log gần nhất:</span>
              <strong style={{ color: 'var(--rd-text-main)' }}>Epoch #{latestRow.epoch}</strong>
            </div>
          )}
          {bestObserved && (
            <div title="Mốc có mAP@50-95 cao nhất trên tập validation trong toàn bộ lịch sử">
              <span style={{ color: 'var(--rd-amber-700)', marginRight: 4, display: 'inline-flex', alignItems: 'center', gap: 3 }}>
                <Award size={13} aria-hidden="true" />
                Mốc tối ưu (Val best):
              </span>
              <strong style={{ color: 'var(--rd-amber-900)' }}>
                Epoch #{bestObserved.epoch} ({formatPercent(bestObserved.value, 2)})
              </strong>
            </div>
          )}
        </div>
      </div>

      {/* 2. Primary View Switcher (Chất lượng / Loss / Thời gian) & Secondary Toggles */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 10, marginBottom: 12 }}>
        {/* 3 Selectable Views: quality, loss, timing */}
        <div className="rd-segmented-bar" role="group" aria-label="Chọn góc nhìn lịch sử epoch">
          <button
            type="button"
            className={`rd-segmented-btn ${viewMode === 'quality' ? 'is-active' : ''}`}
            aria-pressed={viewMode === 'quality'}
            onClick={() => setViewMode('quality')}
          >
            <Sparkles size={14} aria-hidden="true" />
            <span>Chất lượng</span>
          </button>

          <button
            type="button"
            className={`rd-segmented-btn ${viewMode === 'loss' ? 'is-active' : ''}`}
            aria-pressed={viewMode === 'loss'}
            onClick={() => setViewMode('loss')}
          >
            <Layers size={14} aria-hidden="true" />
            <span>Loss</span>
          </button>

          <button
            type="button"
            className={`rd-segmented-btn ${viewMode === 'timing' ? 'is-active' : ''}`}
            aria-pressed={viewMode === 'timing'}
            onClick={() => setViewMode('timing')}
          >
            <Clock size={14} aria-hidden="true" />
            <span>Thời gian</span>
          </button>
        </div>

        {/* View Options: Sort order toggle, Loss components toggle, Per-class toggle */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          {viewMode === 'loss' && (
            <button
              type="button"
              className={`rd-action-btn ${showLossComponents ? 'is-active' : ''}`}
              aria-pressed={showLossComponents}
              onClick={() => setShowLossComponents(!showLossComponents)}
              title="Mở rộng chi tiết thành phần Box, Cls, DFL"
            >
              <SlidersHorizontal size={13} aria-hidden="true" />
              <span>{showLossComponents ? 'Ẩn Box/Cls/DFL' : 'Xem Box/Cls/DFL'}</span>
            </button>
          )}

          {hasPerClassHistory && (
            <button
              type="button"
              className={`rd-action-btn ${showPerClass ? 'is-active' : ''}`}
              aria-pressed={showPerClass}
              onClick={() => setShowPerClass(!showPerClass)}
              title="Xem số liệu phân rã chi tiết cho từng lớp mũ (hat) và người (person)"
            >
              <span>{showPerClass ? 'Ẩn lớp hat/person' : 'Chi tiết hat/person'}</span>
            </button>
          )}

          <button
            type="button"
            className="rd-action-btn"
            onClick={() => setSortOrder(sortOrder === 'desc' ? 'asc' : 'desc')}
            title="Đổi chiều sắp xếp danh sách epoch"
            aria-label={`Sắp xếp: ${sortOrder === 'desc' ? 'Mới nhất trước' : 'Cũ nhất trước'}`}
          >
            <ArrowDownUp size={13} aria-hidden="true" />
            <span>{sortOrder === 'desc' ? 'Mới nhất trước' : 'Cũ nhất trước'}</span>
          </button>
        </div>
      </div>

      {/* 3. Primary Table (Max 7 Primary Columns per View, Sticky Header & Sticky Epoch Col) */}
      <div className="rd-table-container" tabIndex={0} aria-label="Bảng số liệu lịch sử epoch">
        <table className="rd-table">
          <thead>
            <tr>
              <th className="rd-sticky-col" style={{ width: 88, minWidth: 88 }}>Epoch</th>

              {/* View 1: Quality Columns (5 primary metric columns + Epoch = 6 cols <= 7) */}
              {viewMode === 'quality' && (
                <>
                  <th style={{ minWidth: 120 }}>Val Precision</th>
                  <th style={{ minWidth: 120 }}>Val Recall</th>
                  <th style={{ minWidth: 120 }}>Val F1-Score</th>
                  <th style={{ minWidth: 125 }}>Val mAP@50</th>
                  <th style={{ minWidth: 125 }}>Val mAP@50-95</th>
                </>
              )}

              {/* View 2: Loss Columns (3 primary metric columns + Epoch = 4 cols <= 7) */}
              {viewMode === 'loss' && (
                <>
                  <th style={{ minWidth: 140 }}>Tổng Loss Train</th>
                  <th style={{ minWidth: 140 }}>Tổng Loss Val</th>
                  <th style={{ minWidth: 130 }}>Độ lệch Val - Train</th>
                  {showLossComponents && (
                    <>
                      <th style={{ minWidth: 130, backgroundColor: '#fffbeb' }}>Train Box/Cls/DFL</th>
                      <th style={{ minWidth: 130, backgroundColor: '#fffbeb' }}>Val Box/Cls/DFL</th>
                    </>
                  )}
                </>
              )}

              {/* View 3: Timing Columns (3 metric columns + Epoch = 4 cols <= 7) */}
              {viewMode === 'timing' && (
                <>
                  <th style={{ minWidth: 140 }}>Thời gian / Epoch</th>
                  <th style={{ minWidth: 140 }}>Thời gian tích lũy</th>
                  <th style={{ minWidth: 120 }}>Tốc độ học (LR)</th>
                </>
              )}
            </tr>
          </thead>
          <tbody>
            {paginatedRows.length > 0 ? (
              paginatedRows.map((row) => {
                // CRUCIAL: Always compare strictly with CONSECUTIVE PREVIOUS epoch (row.epoch - 1) in full history!
                // If row.epoch - 1 is missing (gap or epoch 1), prevConsecutiveRow is undefined -> no delta shown.
                const prevConsecutiveRow = fullEpochMap.get(row.epoch - 1);

                // Derived values for Quality
                const f1 = getEpochF1(row);
                const prevF1 = getEpochF1(prevConsecutiveRow);

                // Derived values for Loss
                const trainLoss = getEpochTrainLoss(row);
                const prevTrainLoss = getEpochTrainLoss(prevConsecutiveRow);
                const valLoss = getEpochValLoss(row);
                const prevValLoss = getEpochValLoss(prevConsecutiveRow);
                const lossGap = getEpochLossGap(row);

                // Timing values
                const epochSec = isSafeFinite(row.epochSeconds)
                  ? row.epochSeconds
                  : isSafeFinite(row.seconds) && prevConsecutiveRow && isSafeFinite(prevConsecutiveRow.seconds) && row.seconds >= prevConsecutiveRow.seconds
                  ? row.seconds - prevConsecutiveRow.seconds
                  : null;

                const hasRowPerClass = row.perClass && (row.perClass.hat || row.perClass.person);

                return (
                  <React.Fragment key={row.epoch}>
                    <tr>
                      {/* Sticky Epoch Column */}
                      <td className="rd-sticky-col">
                        <span className="rd-tag" style={{ fontWeight: 700, backgroundColor: '#f8fafc' }}>
                          #{row.epoch}
                        </span>
                      </td>

                      {/* View 1: Quality */}
                      {viewMode === 'quality' && (
                        <>
                          <td>
                            <div className="rd-cell-stack">
                              <span className="rd-cell-val">{formatPercent(row.precision, 2)}</span>
                              <div className="rd-cell-delta">
                                <MetricDelta
                                  current={row.precision}
                                  previous={prevConsecutiveRow?.precision}
                                  unit="rate"
                                  direction="higher"
                                  referenceLabel={prevConsecutiveRow ? `so với E${prevConsecutiveRow.epoch}` : undefined}
                                  showLabel={false}
                                />
                              </div>
                            </div>
                          </td>

                          <td>
                            <div className="rd-cell-stack">
                              <span className="rd-cell-val">{formatPercent(row.recall, 2)}</span>
                              <div className="rd-cell-delta">
                                <MetricDelta
                                  current={row.recall}
                                  previous={prevConsecutiveRow?.recall}
                                  unit="rate"
                                  direction="higher"
                                  referenceLabel={prevConsecutiveRow ? `so với E${prevConsecutiveRow.epoch}` : undefined}
                                  showLabel={false}
                                />
                              </div>
                            </div>
                          </td>

                          <td>
                            <div className="rd-cell-stack">
                              <span className="rd-cell-val">{formatPercent(f1, 2)}</span>
                              <div className="rd-cell-delta">
                                <MetricDelta
                                  current={f1}
                                  previous={prevF1}
                                  unit="rate"
                                  direction="higher"
                                  referenceLabel={prevConsecutiveRow ? `so với E${prevConsecutiveRow.epoch}` : undefined}
                                  showLabel={false}
                                />
                              </div>
                            </div>
                          </td>

                          <td>
                            <div className="rd-cell-stack">
                              <span className="rd-cell-val" style={{ fontWeight: 700 }}>
                                {formatPercent(row.map50, 2)}
                              </span>
                              <div className="rd-cell-delta">
                                <MetricDelta
                                  current={row.map50}
                                  previous={prevConsecutiveRow?.map50}
                                  unit="rate"
                                  direction="higher"
                                  referenceLabel={prevConsecutiveRow ? `so với E${prevConsecutiveRow.epoch}` : undefined}
                                  showLabel={false}
                                />
                              </div>
                            </div>
                          </td>

                          <td>
                            <div className="rd-cell-stack">
                              <span className="rd-cell-val" style={{ fontWeight: 700, color: 'var(--rd-amber-800)' }}>
                                {formatPercent(row.map5095, 2)}
                              </span>
                              <div className="rd-cell-delta">
                                <MetricDelta
                                  current={row.map5095}
                                  previous={prevConsecutiveRow?.map5095}
                                  unit="rate"
                                  direction="higher"
                                  referenceLabel={prevConsecutiveRow ? `so với E${prevConsecutiveRow.epoch}` : undefined}
                                  showLabel={false}
                                />
                              </div>
                            </div>
                          </td>
                        </>
                      )}

                      {/* View 2: Loss */}
                      {viewMode === 'loss' && (
                        <>
                          <td>
                            <div className="rd-cell-stack">
                              <span className="rd-cell-val">{formatNumber(trainLoss, 4)}</span>
                              <div className="rd-cell-delta">
                                <MetricDelta
                                  current={trainLoss}
                                  previous={prevTrainLoss}
                                  unit="number"
                                  direction="lower"
                                  decimals={4}
                                  referenceLabel={prevConsecutiveRow ? `so với E${prevConsecutiveRow.epoch}` : undefined}
                                  showLabel={false}
                                />
                              </div>
                            </div>
                          </td>

                          <td>
                            <div className="rd-cell-stack">
                              <span className="rd-cell-val">{formatNumber(valLoss, 4)}</span>
                              <div className="rd-cell-delta">
                                <MetricDelta
                                  current={valLoss}
                                  previous={prevValLoss}
                                  unit="number"
                                  direction="lower"
                                  decimals={4}
                                  referenceLabel={prevConsecutiveRow ? `so với E${prevConsecutiveRow.epoch}` : undefined}
                                  showLabel={false}
                                />
                              </div>
                            </div>
                          </td>

                          <td>
                            <div className="rd-cell-stack">
                              <span className="rd-cell-val rd-num">
                                {isSafeFinite(lossGap) ? (lossGap >= 0 ? `+${lossGap.toFixed(4)}` : lossGap.toFixed(4)) : '—'}
                              </span>
                              <span style={{ fontSize: 11, color: 'var(--rd-text-muted)' }}>
                                {isSafeFinite(lossGap) ? (lossGap > 0 ? 'Val > Train' : 'Val ≤ Train') : '—'}
                              </span>
                            </div>
                          </td>

                          {showLossComponents && (
                            <>
                              <td style={{ fontSize: 11.5, fontFamily: 'var(--rd-font-mono)', backgroundColor: '#fffdf8' }}>
                                <div>B: {formatNumber(row.trainBoxLoss, 3)}</div>
                                <div>C: {formatNumber(row.trainClsLoss, 3)}</div>
                                <div>D: {formatNumber(row.trainDflLoss, 3)}</div>
                              </td>
                              <td style={{ fontSize: 11.5, fontFamily: 'var(--rd-font-mono)', backgroundColor: '#fffdf8' }}>
                                <div>B: {formatNumber(row.valBoxLoss, 3)}</div>
                                <div>C: {formatNumber(row.valClsLoss, 3)}</div>
                                <div>D: {formatNumber(row.valDflLoss, 3)}</div>
                              </td>
                            </>
                          )}
                        </>
                      )}

                      {/* View 3: Timing */}
                      {viewMode === 'timing' && (
                        <>
                          <td>
                            <div className="rd-cell-stack">
                              <span className="rd-cell-val">{formatDuration(epochSec)}</span>
                              <span style={{ fontSize: 11, color: 'var(--rd-text-muted)' }}>
                                {isSafeFinite(epochSec) ? `${epochSec.toFixed(1)}s / epoch` : '—'}
                              </span>
                            </div>
                          </td>

                          <td>
                            <div className="rd-cell-stack">
                              <span className="rd-cell-val">{formatDuration(row.seconds)}</span>
                              <span style={{ fontSize: 11, color: 'var(--rd-text-muted)' }}>
                                {isSafeFinite(row.seconds) ? `${Math.round(row.seconds)}s tổng` : '—'}
                              </span>
                            </div>
                          </td>

                          <td>
                            <div className="rd-cell-stack">
                              <span className="rd-cell-val rd-num">{formatLR(row.learningRate)}</span>
                              <span style={{ fontSize: 11, color: 'var(--rd-text-muted)' }}>Scheduler</span>
                            </div>
                          </td>
                        </>
                      )}
                    </tr>

                    {/* Optional per-class detailed sub-row if toggled */}
                    {showPerClass && hasRowPerClass && (
                      <tr className="rd-subrow">
                        <td colSpan={viewMode === 'loss' && showLossComponents ? 6 : viewMode === 'quality' ? 6 : 4}>
                          <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap', alignItems: 'center', fontSize: 12 }}>
                            {row.perClass?.hat && (
                              <div style={{ display: 'flex', alignItems: 'center', gap: 8, padding: '4px 8px', background: '#ffffff', borderRadius: 4, border: '1px solid #fde68a' }}>
                                <strong style={{ color: 'var(--rd-amber-800)' }}>Lớp hat:</strong>
                                <span>P: {formatPercent(row.perClass.hat.precision, 2)}</span>
                                <span>R: {formatPercent(row.perClass.hat.recall, 2)}</span>
                                <span>F1: {formatPercent(row.perClass.hat.f1 ?? calculateF1(row.perClass.hat.precision, row.perClass.hat.recall), 2)}</span>
                                <span>mAP50: {formatPercent(row.perClass.hat.map50, 2)}</span>
                              </div>
                            )}

                            {row.perClass?.person && (
                              <div style={{ display: 'flex', alignItems: 'center', gap: 8, padding: '4px 8px', background: '#ffffff', borderRadius: 4, border: '1px solid #cbd5e1' }}>
                                <strong style={{ color: '#334155' }}>Lớp person:</strong>
                                <span>P: {formatPercent(row.perClass.person.precision, 2)}</span>
                                <span>R: {formatPercent(row.perClass.person.recall, 2)}</span>
                                <span>F1: {formatPercent(row.perClass.person.f1 ?? calculateF1(row.perClass.person.precision, row.perClass.person.recall), 2)}</span>
                                <span>mAP50: {formatPercent(row.perClass.person.map50, 2)}</span>
                              </div>
                            )}
                          </div>
                        </td>
                      </tr>
                    )}
                  </React.Fragment>
                );
              })
            ) : (
              <tr>
                <td
                  colSpan={viewMode === 'loss' && showLossComponents ? 6 : viewMode === 'quality' ? 6 : 4}
                  style={{ textAlign: 'center', padding: '24px 12px', color: 'var(--rd-text-muted)' }}
                >
                  Chưa ghi nhận dữ liệu epoch nào từ máy chủ. Dữ liệu sẽ xuất hiện khi epoch đầu tiên hoàn thành.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {/* 4. Pagination Controls (20 rows/page, keyboard accessible) */}
      {totalEpochs > 0 && (
        <div className="rd-pagination-bar">
          <div className="rd-pagination-info">
            Hiển thị <strong>{startIdx}–{endIdx}</strong> trong tổng số <strong>{totalEpochs}</strong> epoch
            {sortOrder === 'desc' ? ' (mới nhất trước)' : ' (cũ nhất trước)'}
          </div>

          <div className="rd-pagination-controls">
            <button
              type="button"
              className="rd-pagination-btn"
              disabled={activePage <= 1}
              onClick={() => setPage(Math.max(1, activePage - 1))}
              aria-label="Trang trước"
            >
              <ChevronLeft size={14} aria-hidden="true" />
              <span>Trước</span>
            </button>

            <span style={{ fontSize: 12, fontWeight: 600, padding: '0 6px', color: 'var(--rd-text-main)' }}>
              Trang {activePage} / {totalPages}
            </span>

            <button
              type="button"
              className="rd-pagination-btn"
              disabled={activePage >= totalPages}
              onClick={() => setPage(Math.min(totalPages, activePage + 1))}
              aria-label="Trang sau"
            >
              <span>Sau</span>
              <ChevronRight size={14} aria-hidden="true" />
            </button>
          </div>
        </div>
      )}
    </div>
  );
};

export default EpochHistory;
