import React, { useState, useEffect, useId } from 'react';
import { AlertCircle, RefreshCw, ChevronDown, Download } from 'lucide-react';
import { computeMetricDelta } from '../utils/metricDelta';
import './latest-evaluation.css';

interface MetricItem {
  precision: number;
  recall: number;
  map50: number;
  map5095: number;
  latencyMs?: number;
  staticFps?: number;
}

interface EvalRes {
  imgsz: number;
  metrics: MetricItem;
  perClass?: Record<string, MetricItem>;
}

interface HardCohort {
  images: number;
  imgsz: number;
  confidence: number;
  heads: number;
  matchedHeads: number;
  localizationPrecision: number;
  localizationRecall: number;
  falseHardhat: number;
}

export interface WebComparisonVersion {
  label: string;
  localizationPrecision: number;
  localizationRecall: number;
  hatPrecision: number;
  hatRecall: number;
  noHelmetPrecision: number;
  noHelmetRecall: number;
  falseHardhat: number;
  matchedHeads: number;
}

export interface WebComparison {
  scope: 'test-subset-http';
  images: number;
  heads: number;
  confidence: number;
  capturedAt: string;
  baseline: WebComparisonVersion;
  candidate: WebComparisonVersion;
}

export interface EvaluationIntegrity {
  status: 'passed' | 'failed' | 'unverified';
  reason?: string;
  overlapCounts?: {
    val?: number;
    test?: number;
  };
  protocol?: string;
  scope?: string;
}

export interface FocusPayload {
  version: number;
  servingChanged: boolean;
  measuredAt: string;
  model: string;
  runId: string;
  checkpointSha256: string;
  testImages: number;
  epochsCompleted: number;
  epochsPlanned: number;
  stoppedEarly: boolean;
  precisionRecallTarget: number;
  evaluationIntegrity?: EvaluationIntegrity;
  evaluations: EvalRes[];
  hardCohort: HardCohort;
  webComparison?: WebComparison;
}

const fmtPct = (v?: number | null) => (v == null || !Number.isFinite(v) ? '—' : `${(v * 100).toFixed(2).replace('.', ',')}%`);
const fmtDec = (v?: number | null, d = 2) => (v == null || !Number.isFinite(v) ? '—' : v.toFixed(d).replace('.', ','));
const fmtCount = (v?: number | null) => (v == null || !Number.isFinite(v) ? '—' : v.toLocaleString('vi-VN'));
const barWidth = (v?: number | null) => (v == null || !Number.isFinite(v) ? undefined : `${Math.min(100, Math.max(0, v * 100))}%`);

const TEST_METRICS: Array<{ key: keyof MetricItem; label: string; hasTarget: boolean }> = [
  { key: 'precision', label: 'Precision', hasTarget: true },
  { key: 'recall', label: 'Recall', hasTarget: true },
  { key: 'map50', label: 'mAP50', hasTarget: false },
  { key: 'map5095', label: 'mAP50-95', hasTarget: false },
];

const WEB_METRICS: Array<{ key: keyof Pick<WebComparisonVersion, 'hatPrecision' | 'hatRecall' | 'noHelmetPrecision' | 'noHelmetRecall'>; label: string }> = [
  { key: 'hatPrecision', label: 'Precision mũ' },
  { key: 'hatRecall', label: 'Recall mũ' },
  { key: 'noHelmetPrecision', label: 'Precision không mũ' },
  { key: 'noHelmetRecall', label: 'Recall không mũ' },
];

const renderDeltaBadge = (
  current: number | null | undefined,
  previous: number | null | undefined,
  options?: {
    direction?: 'higher' | 'lower';
    unit?: 'rate' | 'number';
    showLabel?: boolean;
    referenceLabel?: string;
  }
) => {
  const isRate = options?.unit !== 'number';
  const res = computeMetricDelta(current, previous, {
    direction: options?.direction ?? 'higher',
    unit: isRate ? 'rate' : 'number',
    decimals: isRate ? 2 : 0,
    referenceLabel: options?.referenceLabel,
  });

  if (res.status === 'unavailable') {
    return (
      <span className="le-delta is-unavailable" title={res.title} aria-label={res.ariaLabel} role="status">
        <span className="le-delta-val">—</span>
      </span>
    );
  }

  const rawDeltaStr = res.formattedDelta.replace('.', ',');
  const displayVal = isRate ? rawDeltaStr.replace('%', ' đpt') : rawDeltaStr;

  return (
    <span
      className={`le-delta is-${res.status}`}
      title={res.title}
      aria-label={res.ariaLabel}
      role="status"
    >
      {res.arrow !== '—' && (
        <span className="le-delta-arrow" aria-hidden="true">{res.arrow}</span>
      )}
      <span className="le-delta-val">{displayVal}</span>
      {options?.showLabel && (
        <span className="le-delta-lbl">({res.labelVi})</span>
      )}
    </span>
  );
};

export const LatestEvaluation: React.FC = () => {
  const [data, setData] = useState<FocusPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);
  const [selectedRes, setSelectedRes] = useState<number>(1280);
  const [mode, setMode] = useState<'test' | 'web'>('test');
  const titleId = useId();

  useEffect(() => {
    const controller = new AbortController();
    let disposed = false;
    setLoading(true);
    setError(null);
    fetch('/data/focus-evaluation.json', { cache: 'no-store', signal: controller.signal })
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((json: FocusPayload) => {
        if (disposed) return;
        if (json.version !== 1 || !Array.isArray(json.evaluations) || !json.evaluations.length ||
          json.evaluations.some((e) => !e || !Number.isFinite(e.imgsz) || !e.metrics)) {
          throw new Error('Kết quả không đúng định dạng.');
        }
        setData(json);
        if (json.evaluations?.some((e) => e.imgsz === 1280)) setSelectedRes(1280);
        else if (json.evaluations?.length > 0) setSelectedRes(json.evaluations[0].imgsz);
      })
      .catch((err) => {
        if (disposed || (err instanceof DOMException && err.name === 'AbortError')) return;
        setError(err instanceof Error ? err.message : 'Lỗi tải dữ liệu');
      })
      .finally(() => { if (!disposed) setLoading(false); });
    return () => { disposed = true; controller.abort(); };
  }, [reloadKey]);

  if (loading) {
    return (
      <section className="le-container le-loading" aria-busy="true">
        <div className="le-spinner" />
        <p>Đang tải kết quả thử nghiệm...</p>
      </section>
    );
  }

  if (error || !data) {
    return (
      <section className="le-container le-error" role="alert">
        <AlertCircle size={28} className="le-error-icon" />
        <div className="le-error-content">
          <h4>Không thể tải kết quả đánh giá</h4>
          <p>{error || 'Thiếu dữ liệu công bố.'}</p>
        </div>
        <button type="button" onClick={() => setReloadKey((k) => k + 1)} className="le-btn le-retry-btn">
          <RefreshCw size={16} /> Thử lại
        </button>
      </section>
    );
  }

  if (data.evaluationIntegrity?.status !== 'passed') {
    const isFailed = data.evaluationIntegrity?.status === 'failed';
    const statusLabel = isFailed ? 'Không độc lập' : 'Chưa xác minh';
    const reasonText =
      data.evaluationIntegrity?.reason ||
      (isFailed
        ? 'Ảnh đánh giá trùng với tập train của model nguồn; kết quả không độc lập.'
        : 'Chưa xác minh được lịch sử phân chia dữ liệu.');
    const valOverlap = data.evaluationIntegrity?.overlapCounts?.val;
    const testOverlap = data.evaluationIntegrity?.overlapCounts?.test;
    const hasVal = typeof valOverlap === 'number' && Number.isFinite(valOverlap) && Number.isInteger(valOverlap) && valOverlap >= 0;
    const hasTest = typeof testOverlap === 'number' && Number.isFinite(testOverlap) && Number.isInteger(testOverlap) && testOverlap >= 0;
    const overlapParts = [
      hasVal ? `${fmtCount(valOverlap)} ảnh val` : null,
      hasTest ? `${fmtCount(testOverlap)} ảnh test` : null,
    ].filter(Boolean);

    return (
      <section className="le-container" aria-labelledby={titleId}>
        <header className="le-header">
          <div className="le-title-group">
            <div className="le-title-row">
              <h3 id={titleId} className="le-title">Kết quả cần xác minh</h3>
              <span className="le-status-pill">{statusLabel}</span>
            </div>
            <p className="le-meta">Chưa dùng kết quả này để nâng model phục vụ.</p>
          </div>
        </header>

        <div className="le-error-content">
          <p>{reasonText}</p>
          {overlapParts.length > 0 && (
            <p className="le-reference">Trùng lặp: {overlapParts.join(' · ')}</p>
          )}
        </div>

        <div className="le-meta-footer">
          <button
            type="button"
            onClick={() => setReloadKey((k) => k + 1)}
            className="le-btn le-retry-btn"
          >
            <RefreshCw size={16} /> Tải lại
          </button>
          <a
            href="/data/focus-evaluation.json"
            download="focus-evaluation.json"
            className="le-btn le-download-btn"
          >
            <Download size={15} /> Tải số liệu gốc
          </a>
        </div>
      </section>
    );
  }

  const activeMode = data.webComparison ? mode : 'test';
  const eval960 = data.evaluations?.find((e) => e.imgsz === 960);
  const eval1280 = data.evaluations?.find((e) => e.imgsz === 1280);
  const currentEval = data.evaluations.find((e) => e.imgsz === selectedRes);
  const otherEval = selectedRes === 960 ? eval1280 : eval960;
  const otherRes = selectedRes === 960 ? 1280 : 960;
  const target = data.precisionRecallTarget;
  const targetPct = fmtPct(target);

  const contextText = [
    `${fmtCount(data.testImages)} ảnh`,
    data.epochsCompleted != null && data.epochsPlanned != null ? `${data.epochsCompleted}/${data.epochsPlanned} epoch` : null,
    data.stoppedEarly ? 'Dừng sớm' : null,
  ].filter(Boolean).join(' · ');

  const rec = currentEval?.metrics.recall;
  const recallGap = rec != null && Number.isFinite(rec) && target != null && rec < target
    ? ((target - rec) * 100).toFixed(2).replace('.', ',') : null;

  const wc = data.webComparison;
  const baseLabel = wc?.baseline.label || 'Bản đang dùng';
  const candLabel = wc?.candidate.label || 'Bản thử nghiệm';

  return (
    <section className="le-container" aria-labelledby={titleId}>
      {/* Top Mode Switcher (when webComparison exists) */}
      {wc && (
        <div className="le-top-bar">
          <div className="le-mode-switch" role="group" aria-label="Chế độ đánh giá">
            <button
              type="button"
              aria-pressed={activeMode === 'test'}
              className={`le-mode-btn ${activeMode === 'test' ? 'is-active' : ''}`}
              onClick={() => setMode('test')}
            >
              Tập TEST
            </button>
            <button
              type="button"
              aria-pressed={activeMode === 'web'}
              className={`le-mode-btn ${activeMode === 'web' ? 'is-active' : ''}`}
              onClick={() => setMode('web')}
            >
              Thử qua API
            </button>
          </div>
        </div>
      )}

      {activeMode === 'test' ? (
        <>
          {/* Header TEST mode */}
          <header className="le-header">
            <div className="le-title-group">
              <div className="le-title-row">
                <h3 id={titleId} className="le-title">{data.model} · Kết quả TEST</h3>
                <span className="le-status-pill">
                  {data.servingChanged ? 'Đã cập nhật phục vụ' : 'Thử nghiệm · chưa áp dụng camera'}
                </span>
              </div>
              <p className="le-meta">
                {data.measuredAt ? new Date(data.measuredAt).toLocaleDateString('vi-VN') : '—'} · {contextText}
              </p>
            </div>
            <div className="le-res-switch" role="group" aria-label="Độ phân giải đánh giá">
              {[960, 1280].map((res) => (
                <button
                  key={res}
                  type="button"
                  aria-pressed={selectedRes === res}
                  disabled={!data.evaluations.some((e) => e.imgsz === res)}
                  className={`le-res-btn ${selectedRes === res ? 'is-active' : ''}`}
                  onClick={() => setSelectedRes(res)}
                >
                  {res} px
                </button>
              ))}
            </div>
          </header>

          {/* Target gap notice */}
          {recallGap && (
            <div className="le-target-banner">
              <span>Recall <strong>{fmtPct(rec)}</strong> / {targetPct}</span>
              <span className="le-gap-pill">Thiếu {recallGap} đpt</span>
            </div>
          )}
          <p className="le-reference">So với {otherRes} px · Cùng trọng số và tập TEST</p>

          {/* 4 Main Metric Cards */}
          <div className="le-grid">
            {TEST_METRICS.map(({ key, label, hasTarget }) => {
              const curVal = currentEval?.metrics[key];
              const othVal = otherEval?.metrics[key];
              const v960 = eval960?.metrics[key];
              const v1280 = eval1280?.metrics[key];
              const tag = !hasTarget ? null : (curVal == null || !Number.isFinite(curVal) || target == null)
                ? <span className="le-target-tag is-pending">Chưa đo</span>
                : curVal >= target ? <span className="le-target-tag is-pass">Đạt</span> : <span className="le-target-tag is-fail">Chưa đạt</span>;

              return (
                <div key={key} className="le-card">
                  <div className="le-card-header">
                    <span className="le-metric-name">{label}</span>
                    {tag}
                  </div>
                  <div className="le-card-main">
                    <span className="le-metric-val">{fmtPct(curVal)}</span>
                    {renderDeltaBadge(curVal, othVal, {
                      direction: 'higher',
                      unit: 'rate',
                      showLabel: true,
                      referenceLabel: `so với ${otherRes} px`,
                    })}
                  </div>
                  <div className="le-bars">
                    <div className="le-bar-row">
                      <span className="le-bar-tag">960 px</span>
                      <div className="le-bar-track">
                        {barWidth(v960) !== undefined && (
                          <div className={`le-bar-fill ${selectedRes === 960 ? 'is-selected' : ''}`} style={{ width: barWidth(v960) }} />
                        )}
                      </div>
                      <span className="le-bar-num">{fmtPct(v960)}</span>
                    </div>
                    <div className="le-bar-row">
                      <span className="le-bar-tag">1280 px</span>
                      <div className="le-bar-track">
                        {barWidth(v1280) !== undefined && (
                          <div className={`le-bar-fill ${selectedRes === 1280 ? 'is-selected' : ''}`} style={{ width: barWidth(v1280) }} />
                        )}
                      </div>
                      <span className="le-bar-num">{fmtPct(v1280)}</span>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>

          {/* Hard Cohort Panel */}
          {data.hardCohort && (
            <section className="le-cohort-panel" aria-label="Cảnh đông người / đầu nhỏ">
              <div className="le-cohort-header">
                <div>
                  <h4 className="le-cohort-title">Cảnh đông người / đầu nhỏ</h4>
                  <p className="le-cohort-score"><strong>{fmtCount(data.hardCohort.matchedHeads)} / {fmtCount(data.hardCohort.heads)}</strong> đầu khớp vị trí</p>
                  <p className="le-cohort-sub">
                    {data.hardCohort.images} ảnh TEST · {data.hardCohort.imgsz} px · conf {fmtDec(data.hardCohort.confidence, 2)} · Chỉ đo vị trí
                  </p>
                </div>
                <span className="le-cohort-note">{fmtCount(data.hardCohort.falseHardhat)} báo nhầm mũ bảo hộ</span>
              </div>
              <div className="le-cohort-stats">
                <div className="le-stat-box">
                  <span className="le-stat-val">{fmtPct(data.hardCohort.localizationPrecision)}</span>
                  <span className="le-stat-lbl">Precision định vị</span>
                </div>
                <div className="le-stat-box">
                  <span className="le-stat-val">{fmtPct(data.hardCohort.localizationRecall)}</span>
                  <span className="le-stat-lbl">Recall định vị</span>
                </div>
              </div>
            </section>
          )}

          {/* Details Collapsed TEST mode */}
          <details className="le-details">
            <summary className="le-summary">
              <span>Chi tiết phân lớp & tốc độ xử lý</span>
              <ChevronDown size={16} className="le-chevron" />
            </summary>
            <div className="le-details-body">
              {currentEval?.perClass && (
                <div className="le-table-wrap">
                  <table className="le-table">
                    <thead>
                      <tr>
                        <th>Lớp ({selectedRes} px)</th>
                        <th>Precision</th>
                        <th>Recall</th>
                        <th>mAP50</th>
                        <th>mAP50-95</th>
                      </tr>
                    </thead>
                    <tbody>
                      {([['hat', 'Đầu có mũ bảo hộ'], ['person', 'Đầu không mũ bảo hộ']] as const).map(([cls, name]) => (
                        <tr key={cls}>
                          <td className="le-cell-cls">{name}</td>
                          <td>{fmtPct(currentEval.perClass?.[cls]?.precision)}</td>
                          <td>{fmtPct(currentEval.perClass?.[cls]?.recall)}</td>
                          <td>{fmtPct(currentEval.perClass?.[cls]?.map50)}</td>
                          <td>{fmtPct(currentEval.perClass?.[cls]?.map5095)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              <div className="le-speed-box">
                <div className="le-speed-row">
                  <span className="le-speed-res">960 px:</span>
                  <span>{fmtDec(eval960?.metrics.latencyMs, 1)} ms / {fmtDec(eval960?.metrics.staticFps, 1)} FPS</span>
                </div>
                <div className="le-speed-row">
                  <span className="le-speed-res">1280 px:</span>
                  <span>{fmtDec(eval1280?.metrics.latencyMs, 1)} ms / {fmtDec(eval1280?.metrics.staticFps, 1)} FPS</span>
                </div>
                <p className="le-speed-caption">Đo trên ảnh tĩnh, không phải FPS camera</p>
              </div>

              <div className="le-meta-footer">
                <div className="le-meta-item">
                  <span className="le-meta-k">Run ID:</span>
                  <span className="le-meta-v">{data.runId || '—'}</span>
                </div>
                <div className="le-meta-item">
                  <span className="le-meta-k">Checkpoint SHA:</span>
                  <span className="le-meta-v">{data.checkpointSha256 ? data.checkpointSha256.slice(0, 12) : '—'}</span>
                </div>
                <a href="/data/focus-evaluation.json" download="focus-evaluation.json" className="le-btn le-download-btn">
                  <Download size={15} /> Tải JSON kết quả
                </a>
              </div>
            </div>
          </details>
        </>
      ) : wc ? (
        <>
          {/* Header WEB mode */}
          <header className="le-header">
            <div className="le-title-group">
              <div className="le-title-row">
                <h3 id={titleId} className="le-title">Thử qua API</h3>
                <span className="le-status-pill">
                  {data.servingChanged ? 'Đã cập nhật phục vụ' : 'Thử nghiệm · chưa áp dụng camera'}
                </span>
              </div>
              <p className="le-meta">
                {fmtCount(wc.images)} ảnh TEST · {fmtCount(wc.heads)} đầu · conf {fmtDec(wc.confidence, 2)}
              </p>
              <p className="le-reference">{candLabel} so với {baseLabel.toLocaleLowerCase('vi-VN')} · <span className="le-meta-preopt">Đo trước tối ưu</span></p>
            </div>
          </header>

          {/* 4 Concise Paired Bar Cards */}
          <div className="le-grid">
            {WEB_METRICS.map(({ key, label }) => {
              const baseVal = wc.baseline[key];
              const candVal = wc.candidate[key];

              return (
                <div key={key} className="le-card">
                  <div className="le-card-header">
                    <span className="le-metric-name">{label}</span>
                  </div>
                  <div className="le-card-main">
                    <span className="le-metric-val">{fmtPct(candVal)}</span>
                    {renderDeltaBadge(candVal, baseVal, {
                      direction: 'higher',
                      unit: 'rate',
                      showLabel: true,
                      referenceLabel: `so với ${baseLabel}`,
                    })}
                  </div>
                  <div className="le-bars">
                    <div className="le-bar-row">
                      <span className="le-bar-tag" title={baseLabel}>Phục vụ</span>
                      <div className="le-bar-track">
                        {barWidth(baseVal) !== undefined && (
                          <div className="le-bar-fill" style={{ width: barWidth(baseVal) }} />
                        )}
                      </div>
                      <span className="le-bar-num">{fmtPct(baseVal)}</span>
                    </div>
                    <div className="le-bar-row">
                      <span className="le-bar-tag" title={candLabel}>Thử nghiệm</span>
                      <div className="le-bar-track">
                        {barWidth(candVal) !== undefined && (
                          <div className="le-bar-fill is-selected" style={{ width: barWidth(candVal) }} />
                        )}
                      </div>
                      <span className="le-bar-num">{fmtPct(candVal)}</span>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>

          {/* Compact bottom pair for falseHardhat and matchedHeads */}
          <div className="le-web-secondary">
            <div className="le-sec-card is-warning">
              <div className="le-sec-header">
                <span className="le-sec-title">Báo nhầm mũ bảo hộ</span>
                <span className="le-sec-note">Càng thấp càng tốt</span>
              </div>
              <div className="le-sec-main">
                <div className="le-sec-versions">
                  <div className="le-sec-ver">
                    <span className="le-sec-ver-lbl">{baseLabel}:</span>
                    <span className="le-sec-ver-val">{fmtCount(wc.baseline.falseHardhat)}</span>
                  </div>
                  <div className="le-sec-ver is-cand">
                    <span className="le-sec-ver-lbl">{candLabel}:</span>
                    <span className="le-sec-ver-val">{fmtCount(wc.candidate.falseHardhat)}</span>
                  </div>
                </div>
                {renderDeltaBadge(wc.candidate.falseHardhat, wc.baseline.falseHardhat, {
                  direction: 'lower',
                  unit: 'number',
                  showLabel: true,
                  referenceLabel: `so với ${baseLabel}`,
                })}
              </div>
            </div>

            <div className="le-sec-card">
              <div className="le-sec-header">
                <span className="le-sec-title">Khớp vị trí đầu</span>
                <span className="le-sec-note">/{fmtCount(wc.heads)} đầu</span>
              </div>
              <div className="le-sec-main">
                <div className="le-sec-versions">
                  <div className="le-sec-ver">
                    <span className="le-sec-ver-lbl">{baseLabel}:</span>
                    <span className="le-sec-ver-val">{fmtCount(wc.baseline.matchedHeads)}</span>
                  </div>
                  <div className="le-sec-ver is-cand">
                    <span className="le-sec-ver-lbl">{candLabel}:</span>
                    <span className="le-sec-ver-val">{fmtCount(wc.candidate.matchedHeads)}</span>
                  </div>
                </div>
                {renderDeltaBadge(wc.candidate.matchedHeads, wc.baseline.matchedHeads, {
                  direction: 'higher',
                  unit: 'number',
                  showLabel: true,
                  referenceLabel: `so với ${baseLabel}`,
                })}
              </div>
            </div>
          </div>

          {/* Footer note for WEB mode */}
          <p className="le-reference">Cùng {fmtCount(wc.images)} ảnh TEST qua HTTP, cùng ngưỡng. Không phải ảnh ngoài tập test.</p>

          {/* Details Collapsed WEB mode */}
          <details className="le-details">
            <summary className="le-summary">
              <span>Chi tiết định vị & đối chiếu đầy đủ</span>
              <ChevronDown size={16} className="le-chevron" />
            </summary>
            <div className="le-details-body">
              <div className="le-table-wrap">
                <table className="le-table">
                  <thead>
                    <tr>
                      <th>Chỉ số</th>
                      <th>{baseLabel}</th>
                      <th>{candLabel}</th>
                      <th>Chênh lệch</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td className="le-cell-cls">Precision định vị đầu</td>
                      <td>{fmtPct(wc.baseline.localizationPrecision)}</td>
                      <td>{fmtPct(wc.candidate.localizationPrecision)}</td>
                      <td>{renderDeltaBadge(wc.candidate.localizationPrecision, wc.baseline.localizationPrecision, { direction: 'higher', unit: 'rate' })}</td>
                    </tr>
                    <tr>
                      <td className="le-cell-cls">Recall định vị đầu</td>
                      <td>{fmtPct(wc.baseline.localizationRecall)}</td>
                      <td>{fmtPct(wc.candidate.localizationRecall)}</td>
                      <td>{renderDeltaBadge(wc.candidate.localizationRecall, wc.baseline.localizationRecall, { direction: 'higher', unit: 'rate' })}</td>
                    </tr>
                    <tr>
                      <td className="le-cell-cls">Precision mũ bảo hộ</td>
                      <td>{fmtPct(wc.baseline.hatPrecision)}</td>
                      <td>{fmtPct(wc.candidate.hatPrecision)}</td>
                      <td>{renderDeltaBadge(wc.candidate.hatPrecision, wc.baseline.hatPrecision, { direction: 'higher', unit: 'rate' })}</td>
                    </tr>
                    <tr>
                      <td className="le-cell-cls">Recall mũ bảo hộ</td>
                      <td>{fmtPct(wc.baseline.hatRecall)}</td>
                      <td>{fmtPct(wc.candidate.hatRecall)}</td>
                      <td>{renderDeltaBadge(wc.candidate.hatRecall, wc.baseline.hatRecall, { direction: 'higher', unit: 'rate' })}</td>
                    </tr>
                    <tr>
                      <td className="le-cell-cls">Precision không mũ</td>
                      <td>{fmtPct(wc.baseline.noHelmetPrecision)}</td>
                      <td>{fmtPct(wc.candidate.noHelmetPrecision)}</td>
                      <td>{renderDeltaBadge(wc.candidate.noHelmetPrecision, wc.baseline.noHelmetPrecision, { direction: 'higher', unit: 'rate' })}</td>
                    </tr>
                    <tr>
                      <td className="le-cell-cls">Recall không mũ</td>
                      <td>{fmtPct(wc.baseline.noHelmetRecall)}</td>
                      <td>{fmtPct(wc.candidate.noHelmetRecall)}</td>
                      <td>{renderDeltaBadge(wc.candidate.noHelmetRecall, wc.baseline.noHelmetRecall, { direction: 'higher', unit: 'rate' })}</td>
                    </tr>
                    <tr>
                      <td className="le-cell-cls">Đầu phát hiện đúng</td>
                      <td>{fmtCount(wc.baseline.matchedHeads)}</td>
                      <td>{fmtCount(wc.candidate.matchedHeads)}</td>
                      <td>{renderDeltaBadge(wc.candidate.matchedHeads, wc.baseline.matchedHeads, { direction: 'higher', unit: 'number' })}</td>
                    </tr>
                    <tr>
                      <td className="le-cell-cls">Báo nhầm mũ bảo hộ</td>
                      <td>{fmtCount(wc.baseline.falseHardhat)}</td>
                      <td>{fmtCount(wc.candidate.falseHardhat)}</td>
                      <td>{renderDeltaBadge(wc.candidate.falseHardhat, wc.baseline.falseHardhat, { direction: 'lower', unit: 'number' })}</td>
                    </tr>
                  </tbody>
                </table>
              </div>

              {/* No speed numbers in WEB mode: conditions aren't certified fair */}

              <div className="le-meta-footer">
                <div className="le-meta-item">
                  <span className="le-meta-k">Run ID:</span>
                  <span className="le-meta-v">{data.runId || '—'}</span>
                </div>
                <div className="le-meta-item">
                  <span className="le-meta-k">Checkpoint SHA:</span>
                  <span className="le-meta-v">{data.checkpointSha256 ? data.checkpointSha256.slice(0, 12) : '—'}</span>
                </div>
                <a href="/data/focus-evaluation.json" download="focus-evaluation.json" className="le-btn le-download-btn">
                  <Download size={15} /> Tải JSON kết quả
                </a>
              </div>
            </div>
          </details>
        </>
      ) : null}
    </section>
  );
};

export default LatestEvaluation;



