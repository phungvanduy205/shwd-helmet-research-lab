import React, { useEffect, useRef, useState } from 'react';
import { Activity, AlertCircle, AlertTriangle, CheckCircle, Clock, Info, Lock, RefreshCw } from 'lucide-react';
import './head-research-progress.css';

export interface HeadModelMetrics {
  precision: number | null;
  recall: number | null;
  map50: number | null;
  map50_95: number | null;
}

export interface HeadModelProgress {
  id: string;
  name: string;
  state: string;
  completedEpochs: number | null;
  totalEpochs: number | null;
  currentEpoch: number | null;
  batchIndex: number | null;
  batchTotal: number | null;
  metrics: HeadModelMetrics | null;
  delta: HeadModelMetrics | null;
}

export interface HeadResearchPayload {
  protocol: string;
  servingActivated: boolean;
  state: string;
  activeModel: string | null;
  updatedAt: string | null;
  stale: boolean;
  dataset: { train: number; val: number; test: number; total: number; source: string };
  models: HeadModelProgress[];
  warnings: string[];
  reports?: {label: string; url: string}[];
}

function formatPercent(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return '—';
  return `${(v * 100).toFixed(1)}%`;
}

function renderDelta(d: number | null | undefined) {
  if (d == null || !Number.isFinite(d)) return null;
  const pct = (d * 100).toFixed(1);
  if (Number(pct) === 0) return <span className="hrp-delta hrp-delta-neutral">0.0%</span>;
  if (d > 0) {
    return <span className="hrp-delta hrp-delta-up" title={`Tăng ${pct}% so với epoch trước`}>&uarr; +{pct}%</span>;
  }
  if (d < -0.0001) {
    return <span className="hrp-delta hrp-delta-down" title={`Giảm ${pct}% so với epoch trước`}>&darr; {pct}%</span>;
  }
  return <span className="hrp-delta hrp-delta-neutral">0.0%</span>;
}

export const HeadResearchProgress: React.FC = () => {
  const [data, setData] = useState<HeadResearchPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [errorNotice, setErrorNotice] = useState<string | null>(null);
  const [refreshToken, setRefreshToken] = useState(0);
  const hasDataRef = useRef(false);

  useEffect(() => {
    let disposed = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let controller: AbortController | undefined;

    const fetchProgress = async (polling = false) => {
      controller = new AbortController();
      const timeout = setTimeout(() => controller?.abort(), 10000);
      if (!polling) {
        setLoading(!hasDataRef.current);
        setIsRefreshing(hasDataRef.current);
      }
      try {
        const res = await fetch('/api/head-research', { signal: controller.signal });
        if (!res.ok) throw new Error('Không thể đọc dữ liệu tiến độ nghiên cứu');
        const payload: HeadResearchPayload = await res.json();
        if (disposed) return;
        hasDataRef.current = true;
        setData(payload);
        setErrorNotice(null);
      } catch (err) {
        if (disposed) return;
        setErrorNotice(hasDataRef.current
          ? 'Chưa thể cập nhật tiến độ; đang hiển thị lần đọc trước.'
          : 'Chưa đọc được tiến độ. Có thể thử làm mới.');
      } finally {
        clearTimeout(timeout);
        if (!disposed) {
          setLoading(false);
          setIsRefreshing(false);
          timer = setTimeout(() => { void fetchProgress(true); }, 5000);
        }
      }
    };

    void fetchProgress();
    return () => {
      disposed = true;
      controller?.abort();
      if (timer) clearTimeout(timer);
    };
  }, [refreshToken]);

  if (loading && !data) {
    return (
      <div className="hrp-card hrp-loading-box">
        <div className="hrp-spinner" />
        <span>Đang nạp tiến độ nhận diện hai bước...</span>
      </div>
    );
  }

  const state = data?.state || 'unknown';
  const isStale = Boolean(data?.stale);

  return (
    <section className="hrp-container" aria-label="Tiến độ cải tiến nhận diện hai bước">
      <div className="hrp-header">
        <div className="hrp-title-group">
          <div className="hrp-title-row">
            <h2 className="hrp-title">Cải tiến nhận diện &bull; Hai bước</h2>
            {state === 'training' && (
              <span className="hrp-badge hrp-badge-training"><Activity size={12} /> Đang huấn luyện</span>
            )}
            {state === 'completed' && (
              <span className="hrp-badge hrp-badge-completed"><CheckCircle size={12} /> Hoàn tất huấn luyện</span>
            )}
            {(state === 'failed' || isStale) && (
              <span className="hrp-badge hrp-badge-alert"><AlertTriangle size={12} /> Cần kiểm tra</span>
            )}
            {state === 'unknown' && !isStale && (
              <span className="hrp-badge hrp-badge-neutral"><Clock size={12} /> Chưa có tiến độ</span>
            )}
            <span className="hrp-badge hrp-badge-serving"><Lock size={12} /> Chưa áp dụng cho camera</span>
          </div>
          <p className="hrp-subtitle">Học tìm vùng đầu trước, phân biệt mũ bảo hộ sau.</p>
        </div>

        <button
          type="button"
          className="hrp-btn-refresh"
          onClick={() => setRefreshToken((v) => v + 1)}
          disabled={isRefreshing}
          aria-label="Cập nhật tiến độ nghiên cứu"
          title="Làm mới tiến độ từ máy chủ"
        >
          <RefreshCw size={13} className={isRefreshing ? 'hrp-spinner' : ''} />
          <span>Làm mới</span>
        </button>
      </div>

      {isStale && (
        <div className="hrp-banner hrp-banner-warning" role="alert">
          <AlertTriangle size={15} style={{ flexShrink: 0 }} />
          <span>Dữ liệu tiến độ chưa cập nhật trong hơn 2 phút ({data?.updatedAt ? new Date(data.updatedAt).toLocaleTimeString('vi-VN') : '—'}).</span>
        </div>
      )}

      {errorNotice && (
        <div className="hrp-banner hrp-banner-error" role="alert">
          <AlertCircle size={15} style={{ flexShrink: 0 }} />
          <span>{errorNotice}</span>
        </div>
      )}

      <div className="hrp-grid">
        {(data?.models || []).map((m) => {
          const isTraining = m.state === 'training';
          const isCompleted = m.state === 'completed';
          const isQueued = m.state === 'queued';
          const knownBatch = m.batchTotal != null && m.batchTotal > 0 && m.batchIndex != null;
          const batchPct = isCompleted ? 100 : isTraining && knownBatch
            ? Math.max(0, Math.min(100, Math.round((m.batchIndex! / m.batchTotal!) * 100))) : null;

          return (
            <div key={m.id} className="hrp-tile">
              <div className="hrp-tile-header">
                <span className="hrp-tile-name">{m.name}</span>
                <span className={`hrp-tile-badge hrp-tile-badge-${m.state}`}>
                  {isTraining && 'Đang huấn luyện'}
                  {isCompleted && 'Hoàn tất'}
                  {isQueued && 'Đang chờ'}
                  {m.state === 'failed' && 'Gián đoạn'}
                  {m.state === 'unknown' && 'Chưa có dữ liệu'}
                </span>
              </div>

              <div className="hrp-tile-body">
                <div className="hrp-stat-row">
                  <span className="hrp-stat-label">Tiến độ epoch:</span>
                  <span className="hrp-stat-val">
                    {isTraining && m.currentEpoch != null ? `${m.currentEpoch} / ${m.totalEpochs ?? '—'}` : `${m.completedEpochs ?? '—'} / ${m.totalEpochs ?? '—'}`}
                    <small className="hrp-saved-note">({m.completedEpochs ?? '—'} epoch hoàn tất)</small>
                  </span>
                </div>

                <div className="hrp-batch-block">
                  <div className="hrp-batch-info">
                    <span>
                      {isTraining && m.batchIndex != null ? `${m.batchIndex} / ${m.batchTotal} batch` : isCompleted ? 'Hoàn tất toàn bộ batch' : isQueued ? 'Đang chờ lượt huấn luyện' : 'Chưa có thông tin batch'}
                    </span>
                    <span className="hrp-batch-pct">{batchPct == null ? '—' : `${batchPct}%`}</span>
                  </div>
                  <div
                    className="hrp-progress-track"
                    role="progressbar"
                    aria-valuenow={batchPct ?? undefined}
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-label={`Tiến độ ${m.name}`}
                  >
                    <div className="hrp-progress-fill" style={{ width: `${batchPct ?? 0}%` }} />
                  </div>
                </div>

                <details className="hrp-details">
                  <summary className="hrp-details-summary">
                    <span>Chỉ số tìm vùng đầu (1 lớp)</span>
                    <span className="hrp-details-tag">{m.metrics ? 'Xem P/R/AP' : 'Chưa có'}</span>
                  </summary>
                  <div className="hrp-details-content">
                    <p className="hrp-note">
                      <Info size={13} style={{ flexShrink: 0 }} />
                      <span>Không phải độ chính xác phân biệt mũ.</span>
                    </p>
                    <div className="hrp-metrics-grid">
                      <div className="hrp-m-item">
                        <span className="hrp-m-lbl">Precision</span>
                        <span className="hrp-m-num">{formatPercent(m.metrics?.precision)}</span>
                        {renderDelta(m.delta?.precision)}
                      </div>
                      <div className="hrp-m-item">
                        <span className="hrp-m-lbl">Recall</span>
                        <span className="hrp-m-num">{formatPercent(m.metrics?.recall)}</span>
                        {renderDelta(m.delta?.recall)}
                      </div>
                      <div className="hrp-m-item">
                        <span className="hrp-m-lbl">mAP@0.50</span>
                        <span className="hrp-m-num">{formatPercent(m.metrics?.map50)}</span>
                        {renderDelta(m.delta?.map50)}
                      </div>
                      <div className="hrp-m-item">
                        <span className="hrp-m-lbl">mAP@0.50:0.95</span>
                        <span className="hrp-m-num">{formatPercent(m.metrics?.map50_95)}</span>
                        {renderDelta(m.delta?.map50_95)}
                      </div>
                    </div>
                  </div>
                </details>
              </div>
            </div>
          );
        })}
      </div>

      <div className="hrp-footer-note">
        <span>Bộ dữ liệu dùng cho lượt này: 6.300 train &bull; 1.350 val &bull; 1.350 test.</span>
        {(data?.reports ?? []).map(report => <a key={report.url} className="hrp-report-link" href={report.url} download>{report.label}</a>)}
      </div>
    </section>
  );
};
