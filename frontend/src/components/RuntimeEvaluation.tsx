import React, { useState, useEffect, useId, useMemo } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  RefreshCw,
  ChevronDown,
  Download,
  Zap,
} from 'lucide-react';
import { calculateF1 } from '../utils/metricDelta';
import { reviewedRegionRate } from '../utils/modelComparison';
import { ComparisonVerdict, ModelComparisonTable, ComparisonRow } from './ModelComparisonTable';
import './runtime-evaluation.css';

export type CohortScope = 'held-out-test-subset' | 'known-regression-partial';

export interface CaseItem {
  id: string;
  label: string;
  heads: number | null;
  matchedHeads: number | null;
  correctClasses: number | null;
  negativeHits: number | null;
}

export interface ModelMetrics {
  precision: number | null;
  recall: number | null;
  hatPrecision: number | null;
  hatRecall: number | null;
  noHelmetPrecision: number | null;
  noHelmetRecall: number | null;
  matchedHeads: number | null;
  correctClasses: number | null;
  missedHeads: number | null;
  falseHardhat: number | null;
  latencyMs: number | null;
}

export interface ModelCohortResult {
  id: 'yolov8' | 'yolo11' | string;
  label: string;
  metrics: ModelMetrics;
  cases?: CaseItem[];
}

export interface Cohort {
  id: string;
  label: string;
  scope: CohortScope;
  measuredAt: string;
  images: number;
  heads: number;
  confidence: number;
  annotationNote: string;
  models: ModelCohortResult[];
}

export interface SpeedCheckModel {
  id: 'yolov8' | 'yolo11' | string;
  beforeMs: number;
  afterMs: number;
}

export interface SpeedCheck {
  scope: string;
  images: number;
  models: SpeedCheckModel[];
}

export interface RuntimeEvaluationPayload {
  version: number;
  publishedAt: string;
  target: number;
  cohorts: Cohort[];
  speedCheck: SpeedCheck | null;
}

function isFiniteNumber(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v) && !Number.isNaN(v);
}

function parseRateOrNull(v: unknown): number | null {
  return isFiniteNumber(v) && v >= 0 && v <= 1 ? v : null;
}

function parseCountOrNull(v: unknown): number | null {
  return typeof v === 'number' && Number.isInteger(v) && v >= 0 ? v : null;
}

function parseNonNegOrNull(v: unknown): number | null {
  return isFiniteNumber(v) && v >= 0 ? v : null;
}

export function validateRuntimeEvaluation(raw: unknown): RuntimeEvaluationPayload | null {
  if (!raw || typeof raw !== 'object') return null;
  const obj = raw as Partial<RuntimeEvaluationPayload>;

  if (obj.version !== 1) return null;
  if (typeof obj.publishedAt !== 'string' || !obj.publishedAt) return null;
  if (!isFiniteNumber(obj.target) || obj.target < 0 || obj.target > 1) return null;
  if (!Array.isArray(obj.cohorts) || obj.cohorts.length === 0) return null;

  const validCohorts: Cohort[] = [];
  const seenCohortIds = new Set<string>();

  for (const c of obj.cohorts) {
    if (!c || typeof c !== 'object') return null;
    if (typeof c.id !== 'string' || !c.id) return null;
    if (seenCohortIds.has(c.id)) return null;
    seenCohortIds.add(c.id);

    if (typeof c.label !== 'string') return null;
    if (c.scope !== 'held-out-test-subset' && c.scope !== 'known-regression-partial') {
      return null;
    }
    if (typeof c.images !== 'number' || !Number.isInteger(c.images) || c.images < 0) return null;
    if (typeof c.heads !== 'number' || !Number.isInteger(c.heads) || c.heads < 0) return null;
    if (!isFiniteNumber(c.confidence) || c.confidence < 0 || c.confidence > 1) return null;
    if (!Array.isArray(c.models) || c.models.length !== 2) return null;

    const modelIds = c.models.map((m) => m?.id);
    const hasV8 = modelIds.filter((id) => id === 'yolov8').length === 1;
    const hasY11 = modelIds.filter((id) => id === 'yolo11').length === 1;
    if (!hasV8 || !hasY11) return null;

    const validModels: ModelCohortResult[] = [];
    for (const m of c.models) {
      if (!m || typeof m !== 'object') return null;
      if (m.id !== 'yolov8' && m.id !== 'yolo11') return null;
      if (typeof m.label !== 'string') return null;
      if (!m.metrics || typeof m.metrics !== 'object') return null;

      const rawM = m.metrics;
      let matchedHeads = parseCountOrNull(rawM.matchedHeads);
      let correctClasses = parseCountOrNull(rawM.correctClasses);
      let missedHeads = parseCountOrNull(rawM.missedHeads);
      const falseHardhat = parseCountOrNull(rawM.falseHardhat);

      if (matchedHeads !== null && matchedHeads > c.heads) {
        matchedHeads = null;
      }
      if (correctClasses !== null && correctClasses > c.heads) {
        correctClasses = null;
      }
      if (missedHeads !== null && missedHeads > c.heads) {
        missedHeads = null;
      }
      if (matchedHeads !== null && correctClasses !== null && correctClasses > matchedHeads) {
        correctClasses = null;
      }

      const cleanMetrics: ModelMetrics = {
        precision: parseRateOrNull(rawM.precision),
        recall: parseRateOrNull(rawM.recall),
        hatPrecision: parseRateOrNull(rawM.hatPrecision),
        hatRecall: parseRateOrNull(rawM.hatRecall),
        noHelmetPrecision: parseRateOrNull(rawM.noHelmetPrecision),
        noHelmetRecall: parseRateOrNull(rawM.noHelmetRecall),
        matchedHeads,
        correctClasses,
        missedHeads,
        falseHardhat,
        latencyMs: parseNonNegOrNull(rawM.latencyMs),
      };

      const cleanCases: CaseItem[] = [];
      if (Array.isArray(m.cases)) {
        const seenCaseIds = new Set<string>();
        for (const cs of m.cases) {
          if (!cs || typeof cs !== 'object') continue;
          if (typeof cs.id !== 'string' || !cs.id || typeof cs.label !== 'string') continue;
          if (seenCaseIds.has(cs.id)) return null;
          seenCaseIds.add(cs.id);

          const cHeads = parseCountOrNull(cs.heads);
          let cMatched = parseCountOrNull(cs.matchedHeads);
          let cCorrect = parseCountOrNull(cs.correctClasses);
          const cNegative = parseCountOrNull(cs.negativeHits);

          if (cHeads !== null) {
            if (cMatched !== null && cMatched > cHeads) {
              cMatched = null;
            }
            if (cCorrect !== null && cCorrect > cHeads) {
              cCorrect = null;
            }
          }
          if (cMatched !== null && cCorrect !== null && cCorrect > cMatched) {
            cCorrect = null;
          }

          cleanCases.push({
            id: cs.id,
            label: cs.label,
            heads: cHeads,
            matchedHeads: cMatched,
            correctClasses: cCorrect,
            negativeHits: cNegative,
          });
        }
      }

      validModels.push({
        id: m.id,
        label: m.label,
        metrics: cleanMetrics,
        cases: cleanCases,
      });
    }

    validCohorts.push({
      id: c.id,
      label: c.label,
      scope: c.scope,
      measuredAt: typeof c.measuredAt === 'string' ? c.measuredAt : '',
      images: c.images,
      heads: c.heads,
      confidence: c.confidence,
      annotationNote: typeof c.annotationNote === 'string' ? c.annotationNote : '',
      models: validModels,
    });
  }

  let cleanSpeedCheck: SpeedCheck | null = null;
  if (obj.speedCheck && typeof obj.speedCheck === 'object') {
    const sc = obj.speedCheck;
    if (
      typeof sc.scope === 'string' &&
      typeof sc.images === 'number' &&
      Number.isInteger(sc.images) &&
      sc.images === 1 &&
      Array.isArray(sc.models) &&
      sc.models.length === 2
    ) {
      const seenSmIds = new Set<string>();
      const cleanScModels: SpeedCheckModel[] = [];
      for (const sm of sc.models) {
        if (!sm || typeof sm !== 'object') continue;
        if (sm.id !== 'yolov8' && sm.id !== 'yolo11') continue;
        if (seenSmIds.has(sm.id)) continue;
        seenSmIds.add(sm.id);
        if (
          isFiniteNumber(sm.beforeMs) &&
          sm.beforeMs >= 0 &&
          isFiniteNumber(sm.afterMs) &&
          sm.afterMs >= 0
        ) {
          cleanScModels.push({
            id: sm.id,
            beforeMs: sm.beforeMs,
            afterMs: sm.afterMs,
          });
        }
      }
      if (cleanScModels.length === 2 && seenSmIds.has('yolov8') && seenSmIds.has('yolo11')) {
        cleanSpeedCheck = {
          scope: sc.scope,
          images: sc.images,
          models: cleanScModels,
        };
      }
    }
  }

  return {
    version: obj.version,
    publishedAt: obj.publishedAt,
    target: obj.target,
    cohorts: validCohorts,
    speedCheck: cleanSpeedCheck,
  };
}

const fmtRate = (v?: number | null): string => {
  if (v == null || !isFiniteNumber(v) || v < 0 || v > 1) return '—';
  return `${(v * 100).toFixed(1).replace('.', ',')}%`;
};

const fmtCount = (v?: number | null): string => {
  if (v == null || !isFiniteNumber(v) || v < 0) return '—';
  return Math.round(v).toLocaleString('vi-VN');
};

const fmtDec = (v?: number | null, d = 2): string => {
  if (v == null || !isFiniteNumber(v)) return '—';
  return v.toFixed(d).replace('.', ',');
};

const fmtMs = (v?: number | null): string => {
  if (v == null || !isFiniteNumber(v) || v < 0) return '—';
  return `${v.toFixed(1).replace('.', ',')} ms`;
};

const fmtDate = (iso?: string): string => {
  if (!iso) return '—';
  try {
    const d = new Date(iso);
    if (isNaN(d.getTime())) return iso;
    return d.toLocaleDateString('vi-VN');
  } catch {
    return iso;
  }
};

const calcBarWidth = (v?: number | null): string | undefined => {
  if (v == null || !isFiniteNumber(v)) return undefined;
  const clamped = Math.min(100, Math.max(0, v * 100));
  return `${clamped.toFixed(2)}%`;
};

const COHORT_SHORT_LABELS: Record<string, string> = {
  'mixed-crowded': 'Công trường đông người',
  'tiny-heads': 'Đầu nhỏ ở xa',
  'known-conf20': 'Ảnh lỗi · 0,20',
  'known-conf35': 'Ảnh lỗi · 0,35',
};

export const RuntimeEvaluation: React.FC = () => {
  const [data, setData] = useState<RuntimeEvaluationPayload | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState<number>(0);
  const [selectedCohortId, setSelectedCohortId] = useState<string>('');
  const titleId = useId();

  useEffect(() => {
    const controller = new AbortController();
    let disposed = false;
    setLoading(true);
    setError(null);

    fetch('/data/runtime-evaluation.json', { cache: 'no-store', signal: controller.signal })
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((json: unknown) => {
        if (disposed) return;
        const valid = validateRuntimeEvaluation(json);
        if (!valid) {
          throw new Error('Dữ liệu kết quả thực tế không đúng định dạng chuẩn.');
        }
        setData(valid);
        setSelectedCohortId((prev) => {
          if (prev && valid.cohorts.some((c) => c.id === prev)) {
            return prev;
          }
          const mixedCrowdedCohort = valid.cohorts.find(
            (c) => c.id === 'mixed-crowded' && c.scope === 'held-out-test-subset'
          );
          if (mixedCrowdedCohort) return mixedCrowdedCohort.id;

          const firstHeldOut = valid.cohorts.find((c) => c.scope === 'held-out-test-subset');
          if (firstHeldOut) return firstHeldOut.id;

          return valid.cohorts[0].id;
        });
      })
      .catch((err) => {
        if (disposed || (err instanceof DOMException && err.name === 'AbortError')) return;
        setError(err instanceof Error ? err.message : 'Lỗi tải dữ liệu');
      })
      .finally(() => {
        if (!disposed) setLoading(false);
      });

    return () => {
      disposed = true;
      controller.abort();
    };
  }, [reloadKey]);

  const currentCohort = useMemo(() => {
    if (!data) return null;
    return data.cohorts.find((c) => c.id === selectedCohortId) || data.cohorts[0];
  }, [data, selectedCohortId]);

  const v8 = useMemo(() => {
    if (!currentCohort) return null;
    return currentCohort.models.find((m) => m.id === 'yolov8') || null;
  }, [currentCohort]);

  const y11 = useMemo(() => {
    if (!currentCohort) return null;
    return currentCohort.models.find((m) => m.id === 'yolo11') || null;
  }, [currentCohort]);

  const target = data?.target ?? null;
  const targetPct = fmtRate(target);

  const isPartial = currentCohort?.scope === 'known-regression-partial';
  const isHeldOut = currentCohort?.scope === 'held-out-test-subset';

  const belowTargetItems = useMemo(() => {
    if (!v8 || !y11 || target == null) return [];
    const metricsToCheck = [
      { key: 'precision' as const, label: 'Precision phân lớp' },
      { key: 'recall' as const, label: 'Recall phân lớp' },
      { key: 'hatPrecision' as const, label: 'Precision mũ bảo hộ' },
      { key: 'hatRecall' as const, label: 'Recall mũ bảo hộ' },
      { key: 'noHelmetPrecision' as const, label: 'Precision không mũ' },
      { key: 'noHelmetRecall' as const, label: 'Recall không mũ' },
    ];
    const items: { modelName: string; label: string; value: number }[] = [];
    const pair = [
      { name: 'YOLOv8', m: v8 },
      { name: 'YOLO11', m: y11 },
    ];
    for (const { name, m } of pair) {
      for (const mc of metricsToCheck) {
        const val = m.metrics[mc.key];
        if (val != null && val < target) {
          items.push({ modelName: name, label: mc.label, value: val });
        }
      }
    }
    return items;
  }, [v8, y11, target]);

  const renderDelta = (
    current: number | null | undefined,
    previous: number | null | undefined,
    options?: {
      direction?: 'higher' | 'lower';
      unit?: 'rate' | 'number';
      referenceLabel?: string;
    }
  ) => {
    return <ComparisonVerdict first={previous} second={current}
      unit={options?.unit === 'number' ? 'count' : 'rate'} direction={options?.direction} />;
  };

  if (loading) {
    return (
      <section className="re-container re-loading" aria-busy="true">
        <div className="re-spinner" />
        <p>Đang tải kết quả đánh giá thực tế...</p>
      </section>
    );
  }

  if (error || !data || !currentCohort || !v8 || !y11) {
    return (
      <section className="re-container re-error" role="alert">
        <AlertCircle size={28} className="re-error-icon" />
        <div className="re-error-content">
          <h4>Không thể tải kết quả kiểm thử</h4>
          <p>{error || 'Thiếu dữ liệu mô hình đối chiếu (yolov8, yolo11).'}</p>
        </div>
        <button
          type="button"
          onClick={() => setReloadKey((k) => k + 1)}
          className="re-btn re-retry-btn"
        >
          <RefreshCw size={16} /> Thử lại
        </button>
      </section>
    );
  }

  const caseIds = Array.from(
    new Set([
      ...(v8.cases?.map((c) => c.id) || []),
      ...(y11.cases?.map((c) => c.id) || []),
    ])
  );

  const primaryRateBars = [
    { key: 'precision' as const, label: 'Precision phân lớp' },
    { key: 'recall' as const, label: 'Recall phân lớp' },
  ].filter(({ key }) => v8.metrics[key] != null || y11.metrics[key] != null);

  const hasPerClassMetrics = [
    v8.metrics.hatPrecision,
    v8.metrics.hatRecall,
    v8.metrics.noHelmetPrecision,
    v8.metrics.noHelmetRecall,
    y11.metrics.hatPrecision,
    y11.metrics.hatRecall,
    y11.metrics.noHelmetPrecision,
    y11.metrics.noHelmetRecall,
  ].some((v) => v != null);

  const hasFalseHardhat = v8.metrics.falseHardhat != null || y11.metrics.falseHardhat != null;
  const summaryRows: ComparisonRow[] = isHeldOut ? [
    { id: 'precision', label: 'Precision phân lớp', first: v8.metrics.precision, second: y11.metrics.precision },
    { id: 'recall', label: 'Recall phân lớp', first: v8.metrics.recall, second: y11.metrics.recall },
    { id: 'f1', label: 'F1 từ P/R phân lớp', first: calculateF1(v8.metrics.precision, v8.metrics.recall), second: calculateF1(y11.metrics.precision, y11.metrics.recall) },
  ] : [];
  if (!isHeldOut) summaryRows.push(
    { id: 'matched', label: 'Khớp vị trí / đầu được rà', note: 'Tỷ lệ trên số đầu được gán nhãn trong nhóm này.', first: reviewedRegionRate(v8.metrics.matchedHeads, currentCohort.heads), second: reviewedRegionRate(y11.metrics.matchedHeads, currentCohort.heads) },
    { id: 'classes', label: 'Đúng lớp / đầu được rà', note: 'Không thay thế Precision hoặc Recall toàn ảnh.', first: reviewedRegionRate(v8.metrics.correctClasses, currentCohort.heads), second: reviewedRegionRate(y11.metrics.correctClasses, currentCohort.heads) }
  );

  return (
    <section className="re-container" aria-labelledby={titleId}>
      {/* Cohort selector and snapshot reload. */}
      <header className="re-header">
        <div className="re-title-group">
          <div className="re-title-row">
            <h3 id={titleId} className="re-title">
              So sánh hai mô hình · Ảnh khó
            </h3>
            <span className="re-status-badge">Snapshot đã đo</span>
          </div>

          <div className="re-cohort-picker">
            <label htmlFor="runtime-cohort-select">Tập ảnh</label>
            <select id="runtime-cohort-select" value={currentCohort.id} onChange={(event) => setSelectedCohortId(event.target.value)}>
              {data.cohorts.map((c) => (
                <option key={c.id} value={c.id}>
                  {(COHORT_SHORT_LABELS[c.id] ?? c.label)} · {c.scope === 'known-regression-partial' ? 'vùng đối chiếu' : 'TEST một phần'}
                </option>
              ))}
            </select>
          </div>
        </div>

        <button
          type="button"
          onClick={() => setReloadKey((k) => k + 1)}
          className="re-btn re-refresh-btn"
          title="Tải lại số liệu thực tế"
          aria-label="Tải lại số liệu thực tế"
        >
          <RefreshCw size={15} />
          <span>Tải lại</span>
        </button>
      </header>

      {/* 2. Single Line Context */}
      <div className="re-context-line" role="note">
        <div className="re-context-items">
          <span className="re-context-item">
            <strong>{fmtCount(currentCohort.images)}</strong> ảnh
          </span>
          <span className="re-bullet" aria-hidden="true">·</span>
          <span className="re-context-item">
            <strong>{fmtCount(currentCohort.heads)}</strong> đầu được rà soát
          </span>
          <span className="re-bullet" aria-hidden="true">·</span>
          <span className="re-context-item">
            Ngưỡng conf <strong>{fmtDec(currentCohort.confidence, 2)}</strong>
          </span>
          <span className="re-bullet" aria-hidden="true">·</span>
          <span className="re-context-item">
            Đo ngày <strong>{fmtDate(currentCohort.measuredAt)}</strong>
          </span>
        </div>
        <span className="re-scope-tag">
          {isPartial ? 'Vùng đối chiếu' : 'TEST · một phần'}
        </span>
      </div>

      {/* 3. Visible Below-Target Warning Banner */}
      {belowTargetItems.length > 0 && (
        <div className="re-warning-banner" role="status">
          <div className="re-warning-head">
            <AlertTriangle size={15} className="re-warning-icon" aria-hidden="true" />
            <strong>Chưa đạt mục tiêu ({targetPct})</strong>
          </div>
          <details className="re-warning-text">
            <summary>{belowTargetItems.length} chỉ số dưới mục tiêu · Xem chi tiết</summary>
            <ul>
              {belowTargetItems.map((b) => (
                <li key={`${b.modelName}-${b.label}`}>
                  {b.modelName} · {b.label}: {fmtRate(b.value)}
                </li>
              ))}
            </ul>
          </details>
        </div>
      )}

      <ModelComparisonTable rows={summaryRows} caption={`Tổng hợp ${fmtCount(currentCohort.images)} ảnh · ${currentCohort.label}`} />
      <p className="re-partial-note">Snapshot, chưa đối chiếu model đang dùng; không gộp với Validation. {isPartial ? 'Chỉ vùng đã rà, không phải P/R toàn ảnh.' : 'F1 tính từ P/R phân lớp.'}</p>
      <details className="re-details re-extra-details">
        <summary className="re-summary">Chi tiết và nguồn số liệu <ChevronDown size={16} aria-hidden="true" /></summary>
        <div className="re-extra-content">
      <details className="re-details"><summary className="re-summary">Số lượng đối tượng · Hai mô hình</summary>
      <div className="re-details-body"><ModelComparisonTable caption="Đối chiếu số lượng trên cùng nhóm ảnh" rows={[
        { id: 'matched', label: 'Khớp vị trí đầu', first: v8.metrics.matchedHeads, second: y11.metrics.matchedHeads, unit: 'count' },
        { id: 'classes', label: 'Đúng phân lớp', first: v8.metrics.correctClasses, second: y11.metrics.correctClasses, unit: 'count' },
        { id: 'missed', label: 'Bỏ sót đầu', first: v8.metrics.missedHeads, second: y11.metrics.missedHeads, unit: 'count', direction: 'lower' },
        ...(hasFalseHardhat ? [{ id: 'false', label: 'Báo nhầm mũ bảo hộ', first: v8.metrics.falseHardhat, second: y11.metrics.falseHardhat, unit: 'count' as const, direction: 'lower' as const }] : []),
      ]} /></div></details>
      {/* 6. Two Paired Horizontal Bars: Precision phân lớp & Recall phân lớp */}
      {isHeldOut && primaryRateBars.length > 0 && (
        <section className="re-bars-panel" aria-label="Biểu đồ tỷ lệ đối chứng">
          <div className="re-bars-head">
            <h4 className="re-bars-title">Precision &amp; Recall</h4>
            <div className="re-bars-legend" role="note" aria-label="Chú thích mô hình">
              <span className="re-legend-item">
                <span className="re-legend-box is-graphite" aria-hidden="true" />
                <span>YOLOv8</span>
              </span>
              <span className="re-legend-item">
                <span className="re-legend-box is-amber" aria-hidden="true" />
                <span>YOLO11</span>
              </span>
              <span className="re-legend-item">
                <span className="re-legend-line" aria-hidden="true" />
                <span>Mục tiêu {targetPct}</span>
              </span>
            </div>
          </div>

          <div className="re-bars-list">
            {primaryRateBars.map(({ key, label }) => {
              const v8Val = v8.metrics[key];
              const y11Val = y11.metrics[key];
              const w8 = calcBarWidth(v8Val);
              const w11 = calcBarWidth(y11Val);
              const targetMarkerLeft = `${(target! * 100).toFixed(1)}%`;

              return (
                <div key={key} className="re-bar-pair">
                  <div className="re-bar-metric-row">
                    <span className="re-bar-metric-name">{label}</span>
                    {renderDelta(y11Val, v8Val, {
                      unit: 'rate',
                      referenceLabel: 'so với YOLOv8',
                    })}
                  </div>

                  <div className="re-bar-tracks-wrap">
                    <div className="re-bar-row">
                      <span className="re-bar-label">YOLOv8</span>
                      <div className="re-track">
                        {w8 && <div className="re-fill is-graphite" style={{ width: w8 }} />}
                        <div
                          className="re-target-marker"
                          style={{ left: targetMarkerLeft }}
                          title={`Mục tiêu ${targetPct}`}
                          aria-hidden="true"
                        />
                      </div>
                      <span className="re-bar-val">{fmtRate(v8Val)}</span>
                    </div>

                    <div className="re-bar-row">
                      <span className="re-bar-label is-amber">YOLO11</span>
                      <div className="re-track">
                        {w11 && <div className="re-fill is-amber" style={{ width: w11 }} />}
                        <div
                          className="re-target-marker"
                          style={{ left: targetMarkerLeft }}
                          title={`Mục tiêu ${targetPct}`}
                          aria-hidden="true"
                        />
                      </div>
                      <span className="re-bar-val is-amber">{fmtRate(y11Val)}</span>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* 7. Per-class Details Breakdown (Collapsed) */}
      {isHeldOut && hasPerClassMetrics && (
        <details className="re-details">
          <summary className="re-summary">
            <span>Chỉ số phân rã theo lớp (mũ / không mũ)</span>
            <ChevronDown size={16} className="re-chevron" aria-hidden="true" />
          </summary>
          <div className="re-details-body">
            <div className="re-table-wrap">
              <table className="re-table" aria-label="Bảng chi tiết lớp">
                <thead>
                  <tr>
                    <th scope="col" style={{ width: '34%' }}>Chỉ số</th>
                    <th scope="col" style={{ width: '22%' }}>YOLOv8</th>
                    <th scope="col" style={{ width: '22%' }}>YOLO11</th>
                    <th scope="col" style={{ width: '22%' }}>Chênh lệch</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td className="re-cell-strong">Precision mũ bảo hộ</td>
                    <td>{fmtRate(v8.metrics.hatPrecision)}</td>
                    <td className="re-cell-amber">{fmtRate(y11.metrics.hatPrecision)}</td>
                    <td>{renderDelta(y11.metrics.hatPrecision, v8.metrics.hatPrecision, { unit: 'rate' })}</td>
                  </tr>
                  <tr>
                    <td className="re-cell-strong">Recall mũ bảo hộ</td>
                    <td>{fmtRate(v8.metrics.hatRecall)}</td>
                    <td className="re-cell-amber">{fmtRate(y11.metrics.hatRecall)}</td>
                    <td>{renderDelta(y11.metrics.hatRecall, v8.metrics.hatRecall, { unit: 'rate' })}</td>
                  </tr>
                  <tr>
                    <td className="re-cell-strong">Precision không mũ</td>
                    <td>{fmtRate(v8.metrics.noHelmetPrecision)}</td>
                    <td className="re-cell-amber">{fmtRate(y11.metrics.noHelmetPrecision)}</td>
                    <td>{renderDelta(y11.metrics.noHelmetPrecision, v8.metrics.noHelmetPrecision, { unit: 'rate' })}</td>
                  </tr>
                  <tr>
                    <td className="re-cell-strong">Recall không mũ</td>
                    <td>{fmtRate(v8.metrics.noHelmetRecall)}</td>
                    <td className="re-cell-amber">{fmtRate(y11.metrics.noHelmetRecall)}</td>
                    <td>{renderDelta(y11.metrics.noHelmetRecall, v8.metrics.noHelmetRecall, { unit: 'rate' })}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </details>
      )}

      {/* 8. Case-by-case Table (Collapsed) */}
      {caseIds.length > 0 && (
        <details className="re-details">
          <summary className="re-summary">
            <span>Kết quả từng ảnh ({caseIds.length})</span>
            <ChevronDown size={16} className="re-chevron" aria-hidden="true" />
          </summary>
          <div className="re-details-body">
            <div className="re-table-wrap">
              <table className="re-table" aria-label="Bảng so sánh chi tiết từng trường hợp">
                <thead>
                  <tr>
                    <th scope="col" style={{ width: '28%' }}>Trường hợp</th>
                    <th scope="col" style={{ width: '12%', textAlign: 'center' }}>Số đầu</th>
                    <th scope="col" style={{ width: '20%' }}>
                      YOLOv8
                      <span className="re-th-sub">Khớp / Đúng lớp</span>
                    </th>
                    <th scope="col" style={{ width: '20%' }}>
                      YOLO11
                      <span className="re-th-sub">Khớp / Đúng lớp</span>
                    </th>
                    <th scope="col" style={{ width: '20%' }}>
                      Chênh lệch
                      <span className="re-th-sub">Khớp vị trí</span>
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {caseIds.map((cid) => {
                    const c8 = v8.cases?.find((c) => c.id === cid);
                    const c11 = y11.cases?.find((c) => c.id === cid);
                    const label = c11?.label || c8?.label || cid;
                    const heads = c11?.heads ?? c8?.heads ?? null;
                    const m8 = c8?.matchedHeads ?? null;
                    const m11 = c11?.matchedHeads ?? null;
                    const cl8 = c8?.correctClasses ?? null;
                    const cl11 = c11?.correctClasses ?? null;

                    return (
                      <tr key={cid}>
                        <td className="re-cell-case">
                          <span className="re-case-id">{cid}</span>
                          <span className="re-case-label">{label}</span>
                        </td>
                        <td style={{ textAlign: 'center' }}>{fmtCount(heads)}</td>
                        <td>
                          <span className="re-case-counts">
                            <strong>{fmtCount(m8)}</strong> khớp · {fmtCount(cl8)} đúng
                          </span>
                        </td>
                        <td className="re-cell-amber">
                          <span className="re-case-counts">
                            <strong>{fmtCount(m11)}</strong> khớp · {fmtCount(cl11)} đúng
                          </span>
                        </td>
                        <td>
                          {renderDelta(m11, m8, {
                            unit: 'number',
                            referenceLabel: 'so với YOLOv8',
                          })}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </details>
      )}

      {/* 9. Speed Check: Collapsed by Default */}
      {data.speedCheck && (
        <details className="re-details">
          <summary className="re-summary">
            <span className="re-summary-title-wrap">
              <Zap size={15} className="re-speed-icon" aria-hidden="true" />
              <span>Tốc độ trước / sau · 1 ảnh</span>
            </span>
            <ChevronDown size={16} className="re-chevron" aria-hidden="true" />
          </summary>
          <div className="re-details-body">
            <div className="re-speed-grid">
              {data.speedCheck.models.map((sm) => {
                const deltaMs = sm.afterMs - sm.beforeMs;
                const roundedDelta = Number(deltaMs.toFixed(1));
                const isTie = Math.abs(roundedDelta) === 0;
                const isFaster = !isTie && roundedDelta < 0;
                const isY11 = sm.id === 'yolo11';

                const deltaBadgeClass = isTie
                  ? 'is-neutral'
                  : isFaster
                  ? 'is-faster'
                  : 'is-slower';

                const deltaText = isTie
                  ? 'Không đổi'
                  : isFaster
                  ? `Giảm ${Math.abs(roundedDelta).toFixed(1).replace('.', ',')} ms`
                  : `+${roundedDelta.toFixed(1).replace('.', ',')} ms`;

                return (
                  <div
                    key={sm.id}
                    className={`re-speed-model-card ${isY11 ? 'is-amber' : 'is-graphite'}`}
                  >
                    <div className="re-speed-model-head">
                      <span className="re-speed-model-name">
                        {isY11 ? 'YOLO11' : 'YOLOv8'}
                      </span>
                      <span className={`re-speed-delta-badge ${deltaBadgeClass}`}>
                        {deltaText}
                      </span>
                    </div>

                    <div className="re-speed-stats-row">
                      <div className="re-speed-stat">
                        <span className="re-speed-lbl">Trước:</span>
                        <span className="re-speed-val">{fmtMs(sm.beforeMs)}</span>
                      </div>
                      <span className="re-speed-arrow" aria-hidden="true">&rarr;</span>
                      <div className="re-speed-stat">
                        <span className="re-speed-lbl">Sau:</span>
                        <span className="re-speed-val is-after">{fmtMs(sm.afterMs)}</span>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>

            <p className="re-speed-disclaimer">
              * Phép đo cục bộ độc lập trên 1 ảnh tĩnh ({data.speedCheck.scope}). Không phản ánh camera FPS hoặc độ trễ mạng HTTP; không gộp vào tập đánh giá chất lượng.
            </p>
          </div>
        </details>
      )}

      {/* 10. Caveats & Metadata Details */}
      <details className="re-details">
        <summary className="re-summary">
          <span>Nguồn &amp; phạm vi đánh giá</span>
          <ChevronDown size={16} className="re-chevron" aria-hidden="true" />
        </summary>
        <div className="re-details-body">
          <div className="re-meta-grid">
            <div className="re-meta-item">
              <span className="re-meta-key">Thời điểm công bố:</span>
              <span className="re-meta-val">
                {data.publishedAt ? new Date(data.publishedAt).toLocaleString('vi-VN') : '—'}
              </span>
            </div>
            <div className="re-meta-item">
              <span className="re-meta-key">Mục tiêu:</span>
              <span className="re-meta-val">{targetPct} (không áp dụng ngoại suy cho vùng đối chiếu)</span>
            </div>
            <div className="re-meta-item re-meta-full">
              <span className="re-meta-key">Ghi chú dán nhãn:</span>
              <span className="re-meta-val">
                {currentCohort.annotationNote || 'Chưa có ghi chú bổ sung.'}
              </span>
            </div>
          </div>

          <div className="re-meta-footer">
            <span className="re-meta-hint">
              Dữ liệu ảnh chụp snapshot từ các lượt chạy kiểm thử thực tế.
            </span>
            <a
              href="/data/runtime-evaluation.json"
              download="runtime-evaluation.json"
              className="re-btn re-download-btn"
            >
              <Download size={14} />
              <span>Tải JSON kết quả</span>
            </a>
          </div>
        </div>
      </details>
        </div>
      </details>
    </section>
  );
};

export default RuntimeEvaluation;
