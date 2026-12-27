import { useState, useEffect, useMemo, useCallback } from 'react';
import './evaluation-targets.css';
import './research-display.css';

export type EvaluationSplit = 'train' | 'val' | 'test';

export interface EvaluationTargetsProps {
  split: EvaluationSplit;
}

export interface MetricRow {
  id: string;
  label: string;
  group: string;
  value: number | null;
  target: string;
  unit: 'percent' | 'pp' | 'ms' | 'fps';
  status: 'pass' | 'fail' | 'missing';
  detail: string;
}

export interface QualitySummary {
  pass: number;
  fail: number;
  missing: number;
  total: number;
  accepted: boolean;
}

export interface ConfusionMatrix {
  labels: string[];
  counts: number[][];
  axes: {
    rows: string;
    columns: string;
  };
  confidence: number;
  matchingIoU: number;
}

export interface QualityArtifact {
  label: string;
  url: string;
}

export interface QualityRun {
  id: string;
  model: string;
  split: string;
  checkpointSha256?: string;
  trainedEpochs?: number;
  metadata?: {
    scope?: string;
    hardware?: string;
  };
  rows: MetricRow[];
  summary: QualitySummary;
  confusion?: ConfusionMatrix;
  artifacts?: QualityArtifact[];
}

export interface QualityReport {
  label: string;
  url: string;
}

export interface QualityApiResponse {
  version: number;
  generatedAt?: string;
  targetNote?: string;
  limitations?: string[];
  runs: QualityRun[];
  reports?: QualityReport[];
}

export type EvaluationMode = 'two-models' | 'before-after';
export type MetricCategory = 'summary' | 'per_class' | 'operation' | 'all';

export function isSafeRelativeUrl(url: unknown): url is string {
  if (typeof url !== 'string') return false;
  const trimmed = url.trim();
  if (
    trimmed.startsWith('/api/artifacts/') ||
    trimmed.startsWith('/api/quality/reports/')
  ) {
    const lower = trimmed.toLowerCase();
    if (
      !lower.includes('javascript:') &&
      !lower.includes('data:') &&
      !lower.includes('vbscript:') &&
      !trimmed.includes('\\')
    ) {
      return true;
    }
  }
  return false;
}

function isImageUrl(url: string): boolean {
  const clean = url.split('?')[0].toLowerCase();
  return (
    clean.endsWith('.png') ||
    clean.endsWith('.jpg') ||
    clean.endsWith('.jpeg') ||
    clean.endsWith('.webp') ||
    clean.endsWith('.svg')
  );
}

function sanitizeRun(raw: any): QualityRun | null {
  if (
    !raw ||
    typeof raw !== 'object' ||
    typeof raw.id !== 'string' ||
    typeof raw.model !== 'string' ||
    typeof raw.split !== 'string'
  ) {
    return null;
  }

  const rows: MetricRow[] = Array.isArray(raw.rows)
    ? raw.rows
        .slice(0, 64)
        .filter((r: any) => r && typeof r === 'object' && typeof r.id === 'string')
        .map((r: any): MetricRow => ({
          id: String(r.id),
          label: typeof r.label === 'string' && r.label.trim() ? r.label : String(r.id),
          group: typeof r.group === 'string' && r.group.trim() ? r.group : 'Chung',
          value: typeof r.value === 'number' && Number.isFinite(r.value) ? r.value : null,
          target: typeof r.target === 'string' ? r.target : '—',
          unit: (['percent', 'pp', 'ms', 'fps'].includes(r.unit) ? r.unit : 'percent') as MetricRow['unit'],
          status: (typeof r.value === 'number' && Number.isFinite(r.value) && ['pass', 'fail', 'missing'].includes(r.status)
            ? r.status
            : 'missing') as MetricRow['status'],
          detail: typeof r.detail === 'string' ? r.detail : '',
        }))
    : [];

  const rawSum = raw.summary || {};
  const summary: QualitySummary = {
    pass: typeof rawSum.pass === 'number' && Number.isFinite(rawSum.pass) ? Math.max(0, rawSum.pass) : 0,
    fail: typeof rawSum.fail === 'number' && Number.isFinite(rawSum.fail) ? Math.max(0, rawSum.fail) : 0,
    missing: typeof rawSum.missing === 'number' && Number.isFinite(rawSum.missing) ? Math.max(0, rawSum.missing) : 0,
    total: typeof rawSum.total === 'number' && Number.isFinite(rawSum.total) ? Math.max(0, rawSum.total) : rows.length,
    accepted: Boolean(rawSum.accepted),
  };

  let confusion: ConfusionMatrix | undefined = undefined;
  if (
    raw.confusion &&
    typeof raw.confusion === 'object' &&
    Array.isArray(raw.confusion.labels) &&
    Array.isArray(raw.confusion.counts) &&
    raw.confusion.counts.length === 3 &&
    raw.confusion.labels.length === 3 &&
    raw.confusion.axes?.rows === 'predicted' &&
    raw.confusion.axes?.columns === 'true' &&
    typeof raw.confusion.confidence === 'number' &&
    Number.isFinite(raw.confusion.confidence) &&
    raw.confusion.confidence >= 0 &&
    raw.confusion.confidence <= 1 &&
    typeof raw.confusion.matchingIoU === 'number' &&
    Number.isFinite(raw.confusion.matchingIoU) &&
    raw.confusion.matchingIoU > 0 &&
    raw.confusion.matchingIoU <= 1
  ) {
    const countsValid = raw.confusion.counts.every(
      (row: any) => Array.isArray(row) && row.length === 3 && row.every((c: any) => Number.isSafeInteger(c) && c >= 0)
    );
    if (countsValid) {
      confusion = {
        labels: raw.confusion.labels.map(String),
        counts: raw.confusion.counts,
        axes: {
          rows: typeof raw.confusion.axes?.rows === 'string' ? raw.confusion.axes.rows : 'Dự đoán (Predicted)',
          columns: typeof raw.confusion.axes?.columns === 'string' ? raw.confusion.axes.columns : 'Thực tế (Ground Truth)',
        },
        confidence: raw.confusion.confidence,
        matchingIoU: raw.confusion.matchingIoU,
      };
    }
  }

  const artifacts: QualityArtifact[] = Array.isArray(raw.artifacts)
    ? raw.artifacts
        .filter((a: any) => a && typeof a === 'object' && typeof a.label === 'string' && isSafeRelativeUrl(a.url))
        .map((a: any) => ({
          label: String(a.label),
          url: String(a.url),
        }))
    : [];

  return {
    id: raw.id,
    model: raw.model,
    split: raw.split,
    checkpointSha256: typeof raw.checkpointSha256 === 'string' ? raw.checkpointSha256 : undefined,
    trainedEpochs:
      typeof raw.trainedEpochs === 'number' && Number.isFinite(raw.trainedEpochs) ? raw.trainedEpochs : undefined,
    metadata: {
      scope: typeof raw.metadata?.scope === 'string' ? raw.metadata.scope : undefined,
      hardware: typeof raw.metadata?.hardware === 'string' ? raw.metadata.hardware : undefined,
    },
    rows,
    summary,
    confusion,
    artifacts,
  };
}

export function formatMetricValue(value: number | null, unit: MetricRow['unit']): string {
  if (value === null || !Number.isFinite(value)) {
    return '—';
  }
  switch (unit) {
    case 'percent':
      return `${(value * 100).toFixed(2)}%`;
    case 'pp':
      return `${(value * 100).toFixed(2)} điểm %`;
    case 'ms':
      return `${value.toFixed(1)} ms`;
    case 'fps':
      return `${value.toFixed(1)} FPS`;
    default:
      return String(value);
  }
}

export function isNoHelmetRecall(id: string, label: string): boolean {
  const text = `${id} ${label}`.toLowerCase();
  return (
    text.includes('recall') &&
    (text.includes('nohelmet') ||
      text.includes('no_helmet') ||
      text.includes('không đội mũ') ||
      text.includes('khong doi mu') ||
      text.includes('person_recall') ||
      text.includes('recall_person'))
  );
}

export function isOperationMetric(id: string, label: string, group?: string, unit?: string): boolean {
  const g = (group || '').toLowerCase();
  const i = id.toLowerCase();
  const l = label.toLowerCase();
  const u = (unit || '').toLowerCase();
  return (
    g === 'operation' ||
    g.includes('vận hành') ||
    u === 'ms' ||
    u === 'fps' ||
    i.includes('latency') ||
    i.includes('fps') ||
    i.includes('speed') ||
    l.includes('độ trễ') ||
    l.includes('tốc độ') ||
    l.includes('thời gian') ||
    l.includes('suy luận')
  );
}

export function isPerClassMetric(id: string, label: string, group?: string): boolean {
  const g = (group || '').toLowerCase();
  const i = id.toLowerCase();
  const l = label.toLowerCase();
  return (
    g === 'per_class' ||
    g.includes('lớp') ||
    g.includes('class') ||
    i.includes('hat') ||
    i.includes('person') ||
    i.includes('no_helmet') ||
    i.includes('nohelmet') ||
    l.includes('lớp 0') ||
    l.includes('lớp 1') ||
    l.includes('mũ') ||
    l.includes('người')
  );
}

export function matchesCategory(
  id: string,
  label: string,
  group: string,
  unit: string,
  category: MetricCategory
): boolean {
  if (category === 'all') return true;

  const isOp = isOperationMetric(id, label, group, unit) || group === 'test';
  const isClass = isPerClassMetric(id, label, group);

  if (category === 'operation') {
    return isOp;
  }
  if (category === 'per_class') {
    return isClass;
  }
  if (category === 'summary') {
    if (isOp || isClass) return false;
    return true;
  }
  return true;
}

export function getRowPriority(id: string, label: string): number {
  if (isNoHelmetRecall(id, label)) return 0;
  const text = `${id} ${label}`.toLowerCase();
  if (text.includes('recall') || text.includes('thu hồi')) return 1;
  if (text.includes('precision') || text.includes('chính xác') || text.includes('map')) return 2;
  if (text.includes('fps') || text.includes('ms') || text.includes('latency') || text.includes('tốc độ')) return 3;
  return 4;
}

export function StatusBadge({ status }: { status: MetricRow['status'] }) {
  switch (status) {
    case 'pass':
      return (
        <span className="et-status-badge et-status-pass" title="Đạt mục tiêu">
          <svg className="et-icon" viewBox="0 0 20 20" fill="currentColor" aria-hidden="true">
            <path
              fillRule="evenodd"
              d="M16.707 5.293a1 1 0 010 1.414l-8 8a1 1 0 01-1.414 0l-4-4a1 1 0 011.414-1.414L8 12.586l7.293-7.293a1 1 0 011.414 0z"
              clipRule="evenodd"
            />
          </svg>
          <span>Đạt</span>
        </span>
      );
    case 'fail':
      return (
        <span className="et-status-badge et-status-fail" title="Cần tối ưu">
          <svg className="et-icon" viewBox="0 0 20 20" fill="currentColor" aria-hidden="true">
            <path
              fillRule="evenodd"
              d="M8.257 3.099c.765-1.36 2.722-1.36 3.486 0l5.58 9.92c.75 1.334-.213 2.98-1.742 2.98H4.42c-1.53 0-2.493-1.646-1.743-2.98l5.58-9.92zM11 13a1 1 0 11-2 0 1 1 0 012 0zm-1-8a1 1 0 00-1 1v3a1 1 0 002 0V6a1 1 0 00-1-1z"
              clipRule="evenodd"
            />
          </svg>
          <span>Cần tối ưu</span>
        </span>
      );
    case 'missing':
    default:
      return (
        <span className="et-status-badge et-status-missing" title="Chưa đo">
          <svg className="et-icon" viewBox="0 0 20 20" fill="currentColor" aria-hidden="true">
            <path fillRule="evenodd" d="M3 10a1 1 0 011-1h12a1 1 0 110 2H4a1 1 0 01-1-1z" clipRule="evenodd" />
          </svg>
          <span>Chưa đo</span>
        </span>
      );
  }
}

export function ConfusionMatrixView({
  run,
  modelLabel,
}: {
  run: QualityRun;
  modelLabel: string;
}) {
  if (!run.confusion) {
    return (
      <div className="et-confusion-box">
        <h4 className="et-confusion-title">
          Ma trận nhầm lẫn - {modelLabel} ({run.id})
        </h4>
        <p className="et-state-text">Chưa có dữ liệu ma trận nhầm lẫn cho lượt chạy này.</p>
      </div>
    );
  }

  const { labels, counts, axes, confidence, matchingIoU } = run.confusion;
  const maxCount = Math.max(1, ...counts.flat());

  return (
    <div className="et-confusion-box">
      <div className="et-confusion-header">
        <h4 className="et-confusion-title">
          Ma trận nhầm lẫn: {modelLabel} ({run.id})
        </h4>
        <div className="et-confusion-meta">
          <span>
            Confidence: <strong>{confidence.toFixed(3)}</strong>
          </span>
          {' | '}
          <span>
            IoU: <strong>{matchingIoU.toFixed(2)}</strong>
          </span>
        </div>
      </div>
      <div className="et-confusion-table-wrapper">
        <table className="et-confusion-table">
          <thead>
            <tr>
              <th scope="col" className="et-confusion-corner">
                {axes.rows} \ {axes.columns}
              </th>
              {labels.map((colLabel, cIdx) => (
                <th key={cIdx} scope="col">
                  {colLabel}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {counts.map((rowCounts, rIdx) => {
              const rowLabel = labels[rIdx] || `Lớp ${rIdx}`;
              return (
                <tr key={rIdx}>
                  <th scope="row">{rowLabel}</th>
                  {rowCounts.map((val, cIdx) => {
                    const ratio = val / maxCount;
                    const bgAlpha = Math.min(0.85, Math.max(0.04, ratio * 0.75));
                    const isDark = bgAlpha > 0.45;
                    return (
                      <td
                        key={cIdx}
                        className="et-confusion-cell"
                        style={{
                          backgroundColor: `rgba(217, 119, 6, ${bgAlpha.toFixed(2)})`,
                          color: isDark ? '#ffffff' : 'inherit',
                        }}
                        title={`Dự đoán: ${rowLabel}, Thực tế: ${labels[cIdx] || cIdx}: ${val}`}
                      >
                        {val.toLocaleString()}
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {run.artifacts && run.artifacts.length > 0 && (() => {
        const validArts = run.artifacts.filter((art) => isSafeRelativeUrl(art.url));
        const imgArts = validArts.filter((art) => isImageUrl(art.url)).map((art) => ({
          ...art,
          // Bypass cached responses from before the evaluation plots were published.
          url: art.url + (art.url.includes('?') ? '&' : '?') + 'v=report-v2',
        }));
        const fileArts = validArts.filter((art) => !isImageUrl(art.url));
        if (validArts.length === 0) return null;

        return (
          <div className="et-artifacts-section">
            <div className="et-artifacts-header">
              <h5 className="et-artifacts-title">Tệp kết quả & Đồ thị ({modelLabel})</h5>
              {fileArts.length > 0 && (
                <div className="et-artifact-files">
                  {fileArts.map((art, fIdx) => (
                    <a
                      key={fIdx}
                      href={art.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="et-artifact-file-pill"
                      title={`Mở ${art.label}`}
                    >
                      <span>{art.label}</span>
                      <span aria-hidden="true">↗</span>
                    </a>
                  ))}
                </div>
              )}
            </div>
            {imgArts.length > 0 && (
              <div className="et-artifacts-grid">
                {imgArts.map((art, aIdx) => (
                  <a
                    key={aIdx}
                    href={art.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="et-artifact-item"
                    title={`Mở ảnh gốc: ${art.label}`}
                  >
                    <img
                      src={art.url}
                      alt={art.label}
                      className="et-artifact-thumb"
                      loading="eager"
                    />
                    <span className="et-artifact-link">{art.label}</span>
                  </a>
                ))}
              </div>
            )}
          </div>
        );
      })()}
    </div>
  );
}

export function EvaluationTargets({ split }: EvaluationTargetsProps) {
  const [apiData, setApiData] = useState<QualityApiResponse | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [fetchCounter, setFetchCounter] = useState<number>(0);

  // Run selections
  const [selectedV8Id] = useState<string>('');
  const [selectedV11Id] = useState<string>('');

  const handleRetry = useCallback(() => {
    setFetchCounter((c) => c + 1);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;

    async function fetchData() {
      setIsLoading(true);
      setError(null);
      try {
        const response = await fetch('/api/quality', { signal, cache: 'no-store' });
        if (!response.ok) {
          throw new Error(`Máy chủ phản hồi mã lỗi HTTP ${response.status}`);
        }
        const json = await response.json();
        if (signal.aborted) return;

        if (!json || typeof json !== 'object' || !Array.isArray(json.runs)) {
          throw new Error('Cấu trúc dữ liệu API chất lượng không hợp lệ');
        }

        const reports: QualityReport[] = Array.isArray(json.reports)
          ? json.reports
              .filter(
                (rep: any) =>
                  rep &&
                  typeof rep === 'object' &&
                  typeof rep.label === 'string' &&
                  isSafeRelativeUrl(rep.url)
              )
              .map((rep: any) => ({
                label: String(rep.label),
                url: String(rep.url),
              }))
          : [];

        const sanitizedResponse: QualityApiResponse = {
          version: typeof json.version === 'number' ? json.version : 1,
          generatedAt: typeof json.generatedAt === 'string' ? json.generatedAt : undefined,
          targetNote: typeof json.targetNote === 'string' ? json.targetNote : undefined,
          limitations: Array.isArray(json.limitations)
            ? json.limitations.filter((l: any): l is string => typeof l === 'string')
            : [],
          runs: json.runs.slice(0, 100).map(sanitizeRun).filter((r: any): r is QualityRun => r !== null),
          reports,
        };

        setApiData(sanitizedResponse);
      } catch (err: any) {
        if (signal.aborted || err?.name === 'AbortError') {
          return;
        }
        setError(err?.message || 'Không thể tải dữ liệu đánh giá mục tiêu.');
      } finally {
        if (!signal.aborted) {
          setIsLoading(false);
        }
      }
    }

    fetchData();

    return () => {
      controller.abort();
    };
  }, [fetchCounter]);

  // Filter runs for the current split
  const splitRuns = useMemo(() => {
    if (!apiData || !Array.isArray(apiData.runs)) return [];
    return apiData.runs.filter((r) => r.split.toLowerCase() === split.toLowerCase());
  }, [apiData, split]);

  // Model categorization
  const { v8List, v11List, v8Label, v11Label } = useMemo(() => {
    const v8 = splitRuns.filter((r) => /yolo\s*v?8/i.test(r.model));
    const v11 = splitRuns.filter((r) => /yolo\s*v?11/i.test(r.model) || /yolo11/i.test(r.model));

    if (v8.length > 0 || v11.length > 0) {
      return {
        v8List: v8,
        v11List: v11,
        v8Label: 'YOLOv8',
        v11Label: 'YOLO11',
      };
    }

    const uniqueModels = Array.from(new Set(splitRuns.map((r) => r.model)));
    const m1 = uniqueModels[0] || 'YOLOv8';
    const m2 = uniqueModels[1] || 'YOLO11';
    return {
      v8List: splitRuns.filter((r) => r.model === m1),
      v11List: splitRuns.filter((r) => r.model === m2),
      v8Label: m1,
      v11Label: m2,
    };
  }, [splitRuns]);

  // Stably derive active runs
  const activeV8Run = useMemo(() => {
    if (v8List.length === 0) return null;
    return v8List.find((r) => r.id === selectedV8Id) || v8List[0];
  }, [v8List, selectedV8Id]);

  const activeV11Run = useMemo(() => {
    if (v11List.length === 0) return null;
    return v11List.find((r) => r.id === selectedV11Id) || v11List[0];
  }, [v11List, selectedV11Id]);

  // Same-model runs
  const safeReports = useMemo(() => {
    if (!apiData || !Array.isArray(apiData.reports)) return [];
    return apiData.reports.filter((r) => isSafeRelativeUrl(r.url));
  }, [apiData]);

  if (isLoading) {
    return (
      <div className="et-container">
        <div className="et-state-card" role="status" aria-live="polite">
          <div className="et-spinner" aria-hidden="true" />
          <p className="et-state-text">Đang tải dữ liệu đánh giá chất lượng chuẩn hóa...</p>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="et-container">
        <div className="et-error-box" role="alert">
          <svg className="et-icon" viewBox="0 0 20 20" fill="currentColor" aria-hidden="true">
            <path
              fillRule="evenodd"
              d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z"
              clipRule="evenodd"
            />
          </svg>
          <p className="et-state-text">{error}</p>
          <button type="button" className="et-button et-refresh-button" onClick={handleRetry} disabled={isLoading}>
            <span className={isLoading ? 'et-refresh-icon et-spin' : 'et-refresh-icon'} aria-hidden="true">↻</span> Thử lại
          </button>
        </div>
      </div>
    );
  }

  if (!apiData || splitRuns.length === 0) {
    return (
      <div className="et-container">
        <div className="et-header">
          <div className="et-header-left">
            <h2 className="et-title">Đánh giá chất lượng chuẩn hóa</h2>
            <span className="et-badge">Tập: {split.toUpperCase()}</span>
          </div>
          <button type="button" className="et-button et-refresh-button" onClick={handleRetry} disabled={isLoading}>
            <span className={isLoading ? 'et-refresh-icon et-spin' : 'et-refresh-icon'} aria-hidden="true">↻</span> Làm mới
          </button>
        </div>
        <div className="et-state-card">
          <p className="et-state-text">
            Không tìm thấy lượt chạy đánh giá chuẩn hóa nào cho tập dữ liệu <strong>{split}</strong>.
          </p>
          <button type="button" className="et-button et-refresh-button" onClick={handleRetry} disabled={isLoading}>
            <span className={isLoading ? 'et-refresh-icon et-spin' : 'et-refresh-icon'} aria-hidden="true">↻</span> Tải lại dữ liệu
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="et-container" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div className="et-confusion-grid">
        {activeV8Run && <ConfusionMatrixView run={activeV8Run} modelLabel={v8Label} />}
        {activeV11Run && <ConfusionMatrixView run={activeV11Run} modelLabel={v11Label} />}
      </div>

      {safeReports.length > 0 && (
        <div className="et-reports-section">
          <h3 className="et-reports-title">Tải báo cáo đánh giá</h3>
          <div className="et-reports-list">
            {safeReports.map((report, idx) => (
              <a
                key={idx}
                href={report.url}
                download
                className="et-report-button"
                title={`Tải xuống ${report.label}`}
              >
                <span>{report.label}</span>
              </a>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export default EvaluationTargets;
