import React, { useState, useEffect, useMemo, useCallback } from 'react';
import { getMetricDirection, canCompareSpeed } from '../utils/metricDelta';
import { MetricDelta } from './MetricDelta';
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

      {run.artifacts && run.artifacts.length > 0 && (
        <div className="et-artifacts-section">
          <h5 className="et-artifacts-title">Tệp kết quả & Đồ thị ({modelLabel})</h5>
          <div className="et-artifacts-grid">
            {run.artifacts.map((art, aIdx) => {
              if (!isSafeRelativeUrl(art.url)) return null;
              const isImg = isImageUrl(art.url);
              return (
                <div key={aIdx} className="et-artifact-item">
                  {isImg && (
                    <img
                      src={art.url}
                      alt={art.label}
                      className="et-artifact-thumb"
                      loading="lazy"
                    />
                  )}
                  <a
                    href={art.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="et-artifact-link"
                    title={`Xem ${art.label}`}
                  >
                    {art.label}
                  </a>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}

export function EvaluationTargets({ split }: EvaluationTargetsProps) {
  const [apiData, setApiData] = useState<QualityApiResponse | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [fetchCounter, setFetchCounter] = useState<number>(0);

  // Active comparison mode: 'two-models' (cross-model) vs 'before-after' (same-model)
  const [mode, setMode] = useState<EvaluationMode>('two-models');

  // Category filter: 'summary' (aggregate + nohelmet recall), 'per_class', 'operation', 'all'
  const [category, setCategory] = useState<MetricCategory>('summary');

  // Run selections
  const [selectedV8Id, setSelectedV8Id] = useState<string>('');
  const [selectedV11Id, setSelectedV11Id] = useState<string>('');
  const [expandedRows, setExpandedRows] = useState<Record<string, boolean>>({});

  // Same-model selections
  const [sameModelFamily, setSameModelFamily] = useState<'v8' | 'v11'>('v8');
  const [sameModelPriorId, setSameModelPriorId] = useState<string>('');
  const [sameModelCurrentId, setSameModelCurrentId] = useState<string>('');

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
  const sameModelRuns = useMemo(() => {
    return sameModelFamily === 'v8' ? v8List : v11List;
  }, [sameModelFamily, v8List, v11List]);

  const sameModelLabel = sameModelFamily === 'v8' ? v8Label : v11Label;

  const priorRun = useMemo(() => {
    if (sameModelRuns.length === 0) return null;
    if (sameModelPriorId) {
      return sameModelRuns.find((r) => r.id === sameModelPriorId) || sameModelRuns[0];
    }
    return sameModelRuns[0];
  }, [sameModelRuns, sameModelPriorId]);

  const currentRun = useMemo(() => {
    if (sameModelRuns.length === 0) return null;
    if (sameModelCurrentId) {
      return (
        sameModelRuns.find((r) => r.id === sameModelCurrentId) ||
        (sameModelRuns.length > 1 ? sameModelRuns[1] : sameModelRuns[0])
      );
    }
    return sameModelRuns.length > 1 ? sameModelRuns[1] : sameModelRuns[0];
  }, [sameModelRuns, sameModelCurrentId]);

  const sameModelHardwareMatch = useMemo(() => {
    return canCompareSpeed(priorRun?.metadata, currentRun?.metadata);
  }, [priorRun, currentRun]);

  const crossModelHardwareMatch = useMemo(() => {
    return canCompareSpeed(activeV8Run?.metadata, activeV11Run?.metadata);
  }, [activeV8Run, activeV11Run]);

  // Row matches for same-model before/after
  const sameModelMatchedRows = useMemo(() => {
    if (!priorRun && !currentRun) return [];
    const map = new Map<
      string,
      {
        id: string;
        label: string;
        group: string;
        target: string;
        unit: MetricRow['unit'];
        priorRow: MetricRow | null;
        currentRow: MetricRow | null;
      }
    >();

    if (priorRun?.rows) {
      for (const r of priorRun.rows) {
        map.set(r.id, {
          id: r.id,
          label: r.label,
          group: r.group,
          target: r.target,
          unit: r.unit,
          priorRow: r,
          currentRow: null,
        });
      }
    }

    if (currentRun?.rows) {
      for (const r of currentRun.rows) {
        const exist = map.get(r.id);
        if (exist) {
          exist.currentRow = r;
          if (!exist.target || exist.target === '—') exist.target = r.target;
        } else {
          map.set(r.id, {
            id: r.id,
            label: r.label,
            group: r.group,
            target: r.target,
            unit: r.unit,
            priorRow: null,
            currentRow: r,
          });
        }
      }
    }

    return Array.from(map.values())
      .filter((row) => matchesCategory(row.id, row.label, row.group, row.unit, category))
      .sort((a, b) => {
        const pA = getRowPriority(a.id, a.label);
        const pB = getRowPriority(b.id, b.label);
        if (pA !== pB) return pA - pB;
        return a.label.localeCompare(b.label, 'vi');
      });
  }, [priorRun, currentRun, category]);

  // Grouped rows for cross-model
  const groupedTableData = useMemo(() => {
    const rowMap = new Map<
      string,
      {
        id: string;
        label: string;
        group: string;
        target: string;
        unit: MetricRow['unit'];
        v8Row: MetricRow | null;
        v11Row: MetricRow | null;
      }
    >();

    if (activeV8Run?.rows) {
      for (const r of activeV8Run.rows) {
        rowMap.set(r.id, {
          id: r.id,
          label: r.label,
          group: r.group,
          target: r.target,
          unit: r.unit,
          v8Row: r,
          v11Row: null,
        });
      }
    }

    if (activeV11Run?.rows) {
      for (const r of activeV11Run.rows) {
        const existing = rowMap.get(r.id);
        if (existing) {
          existing.v11Row = r;
          if (!existing.target || existing.target === '—') existing.target = r.target;
          if (!existing.label) existing.label = r.label;
          if (r.unit) existing.unit = r.unit;
        } else {
          rowMap.set(r.id, {
            id: r.id,
            label: r.label,
            group: r.group,
            target: r.target,
            unit: r.unit,
            v8Row: null,
            v11Row: r,
          });
        }
      }
    }

    const filteredRows = Array.from(rowMap.values()).filter((r) =>
      matchesCategory(r.id, r.label, r.group, r.unit, category)
    );

    const groupMap = new Map<string, typeof filteredRows>();
    for (const r of filteredRows) {
      const gName = r.group || 'Chỉ số chung';
      if (!groupMap.has(gName)) {
        groupMap.set(gName, []);
      }
      groupMap.get(gName)!.push(r);
    }

    const groups: {
      name: string;
      hasPriority: boolean;
      rows: typeof filteredRows;
    }[] = [];

    const groupTitleMap: Record<string, string> = {
      per_class: 'Theo từng lớp',
      general: 'Tổng hợp',
      test: 'Kiểm thử',
      operation: 'Vận hành',
    };

    for (const [name, rows] of groupMap.entries()) {
      const sorted = [...rows].sort((a, b) => {
        const pA = getRowPriority(a.id, a.label);
        const pB = getRowPriority(b.id, b.label);
        if (pA !== pB) return pA - pB;
        return a.label.localeCompare(b.label, 'vi');
      });
      const hasPriority = sorted.some((r) => getRowPriority(r.id, r.label) === 0);
      groups.push({
        name: groupTitleMap[name] || name,
        rows: sorted,
        hasPriority,
      });
    }

    groups.sort((a, b) => {
      if (a.hasPriority && !b.hasPriority) return -1;
      if (!a.hasPriority && b.hasPriority) return 1;
      return a.name.localeCompare(b.name, 'vi');
    });

    return groups;
  }, [activeV8Run, activeV11Run, category]);

  const toggleRow = (id: string) => {
    setExpandedRows((prev) => ({
      ...prev,
      [id]: !prev[id],
    }));
  };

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
          <button type="button" className="et-button et-refresh-button" onClick={handleRetry}>
            Thử lại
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
          <button type="button" className="et-button et-refresh-button" onClick={handleRetry}>
            Làm mới
          </button>
        </div>
        <div className="et-state-card">
          <p className="et-state-text">
            Không tìm thấy lượt chạy đánh giá chuẩn hóa nào cho tập dữ liệu <strong>{split}</strong>.
          </p>
          <button type="button" className="et-button et-refresh-button" onClick={handleRetry}>
            Tải lại dữ liệu
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="et-container">
      {/* 1. Header with Mode Selector & Refresh */}
      <header className="et-header">
        <div className="et-header-left">
          <h2 className="et-title">Kết quả đánh giá</h2>
          <span className="et-badge">Tập: {split.toUpperCase()}</span>
          <span className="rd-tag">Biến thể Nano (n)</span>
        </div>
        <div className="et-header-right">
          {apiData.generatedAt && (
            <span className="et-generated-time" title={apiData.generatedAt}>
              Đo: {new Date(apiData.generatedAt).toLocaleTimeString('vi-VN', { hour: '2-digit', minute: '2-digit' })}
            </span>
          )}
          <button
            type="button"
            className="et-refresh-button"
            onClick={handleRetry}
            title="Tải lại dữ liệu mới nhất"
          >
            <svg className="et-icon" viewBox="0 0 20 20" fill="currentColor" aria-hidden="true">
              <path
                fillRule="evenodd"
                d="M4 2a1 1 0 011 1v2.101a7.002 7.002 0 0111.601 2.566 1 1 0 11-1.885.666A5.002 5.002 0 005.999 7H9a1 1 0 010 2H4a1 1 0 01-1-1V3a1 1 0 011-1zm.008 9.057a1 1 0 011.276.61A5.002 5.002 0 0014.001 13H11a1 1 0 110-2h5a1 1 0 011 1v5a1 1 0 11-2 0v-2.101a7.002 7.002 0 01-11.601-2.566 1 1 0 01.61-1.276z"
                clipRule="evenodd"
              />
            </svg>
            <span>Làm mới</span>
          </button>
        </div>
      </header>

      {/* 2. Controls Toolbar: Comparison Mode + Category Filter */}
      <div className="et-toolbar-card">
        <div className="et-toolbar-row">
          {/* Mode Buttons */}
          <div className="et-control-group">
            <span className="et-control-label">Chế độ đối chuẩn:</span>
            <div className="rd-segmented-bar" role="group" aria-label="Chọn chế độ đối chuẩn">
              <button
                type="button"
                className={`rd-segmented-btn ${mode === 'two-models' ? 'is-active' : ''}`}
                aria-pressed={mode === 'two-models'}
                onClick={() => setMode('two-models')}
              >
                Hai mô hình ({v11Label} vs {v8Label})
              </button>
              <button
                type="button"
                className={`rd-segmented-btn ${mode === 'before-after' ? 'is-active' : ''}`}
                aria-pressed={mode === 'before-after'}
                onClick={() => setMode('before-after')}
              >
                Trước / sau (Cùng mô hình)
              </button>
            </div>
          </div>

          {/* Metric Category Filter */}
          <div className="et-control-group">
            <span className="et-control-label">Nhóm chỉ số:</span>
            <div className="rd-segmented-bar" role="group" aria-label="Lọc nhóm chỉ số">
              {(
                [
                  { id: 'summary', label: 'Tổng quan' },
                  { id: 'per_class', label: 'Từng lớp' },
                  { id: 'operation', label: 'Vận hành & Kiểm thử' },
                  { id: 'all', label: 'Tất cả (21)' },
                ] as const
              ).map((cat) => (
                <button
                  key={cat.id}
                  type="button"
                  className={`rd-segmented-btn ${category === cat.id ? 'is-active' : ''}`}
                  aria-pressed={category === cat.id}
                  onClick={() => setCategory(cat.id)}
                >
                  {cat.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Mode-Specific Scope Bar */}
        {mode === 'two-models' ? (
          <div className="et-mode-scope-bar">
            <div className="et-scope-item">
              <span className="et-scope-label">{v8Label} (Mốc):</span>
              {v8List.length > 1 ? (
                <select
                  className="rd-select"
                  value={activeV8Run?.id || ''}
                  onChange={(e) => setSelectedV8Id(e.target.value)}
                  aria-label={`Chọn lượt chạy ${v8Label}`}
                >
                  {v8List.map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.id} ({r.model})
                    </option>
                  ))}
                </select>
              ) : (
                <span className="rd-tag">{activeV8Run ? activeV8Run.id : 'Chưa có'}</span>
              )}
              {activeV8Run && (
                <span className="et-mini-meta">
                  {activeV8Run.metadata?.hardware || 'Phần cứng —'} &middot; {activeV8Run.summary.pass}/{activeV8Run.summary.total} đạt
                </span>
              )}
            </div>

            <div className="et-scope-item">
              <span className="et-scope-label">{v11Label} (So sánh):</span>
              {v11List.length > 1 ? (
                <select
                  className="rd-select"
                  value={activeV11Run?.id || ''}
                  onChange={(e) => setSelectedV11Id(e.target.value)}
                  aria-label={`Chọn lượt chạy ${v11Label}`}
                >
                  {v11List.map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.id} ({r.model})
                    </option>
                  ))}
                </select>
              ) : (
                <span className="rd-tag">{activeV11Run ? activeV11Run.id : 'Chưa có'}</span>
              )}
              {activeV11Run && (
                <span className="et-mini-meta">
                  {activeV11Run.metadata?.hardware || 'Phần cứng —'} &middot; {activeV11Run.summary.pass}/{activeV11Run.summary.total} đạt
                </span>
              )}
            </div>

            {!crossModelHardwareMatch && (
              <div className="et-condition-note">
                <span className="md-badge md-suppressed">Khác điều kiện</span>
                <span>Phần cứng hoặc phương pháp đo khác nhau. Chỉ số tốc độ không tính chênh lệch trực tiếp.</span>
              </div>
            )}
          </div>
        ) : (
          /* Mode: Before / After */
          <div className="et-mode-scope-bar">
            <div className="et-scope-item">
              <span className="et-scope-label">Dòng mô hình:</span>
              <div className="rd-segmented-bar" role="group" aria-label="Chọn dòng mô hình">
                <button
                  type="button"
                  className={`rd-segmented-btn ${sameModelFamily === 'v8' ? 'is-active' : ''}`}
                  aria-pressed={sameModelFamily === 'v8'}
                  onClick={() => setSameModelFamily('v8')}
                >
                  {v8Label} ({v8List.length} run)
                </button>
                <button
                  type="button"
                  className={`rd-segmented-btn ${sameModelFamily === 'v11' ? 'is-active' : ''}`}
                  aria-pressed={sameModelFamily === 'v11'}
                  onClick={() => setSameModelFamily('v11')}
                >
                  {v11Label} ({v11List.length} run)
                </button>
              </div>
            </div>

            <div className="et-scope-item">
              <span className="et-scope-label">Trước · Mốc tham chiếu:</span>
              <select
                className="rd-select"
                value={priorRun?.id || ''}
                onChange={(e) => setSameModelPriorId(e.target.value)}
                aria-label="Chọn lượt đo Trước hoặc Baseline"
              >
                {sameModelRuns.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.id} ({r.trainedEpochs !== undefined ? `${r.trainedEpochs} ep` : 'ep —'}) &middot; {r.metadata?.hardware || 'Hardware —'}
                  </option>
                ))}
              </select>
            </div>

            <div className="et-scope-item">
              <span className="et-scope-label">Sau · Lượt đối chiếu:</span>
              <select
                className="rd-select"
                value={currentRun?.id || ''}
                onChange={(e) => setSameModelCurrentId(e.target.value)}
                aria-label="Chọn lượt đo Sau"
              >
                {sameModelRuns.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.id} ({r.trainedEpochs !== undefined ? `${r.trainedEpochs} ep` : 'ep —'}) &middot; {r.metadata?.hardware || 'Hardware —'}
                  </option>
                ))}
              </select>
            </div>

            <p className="et-sm-explainer">
              Đối chiếu hai lượt đo cùng dòng trên cùng tập dữ liệu. Số epoch học thêm không suy ra thứ tự thời gian.
            </p>

            {!sameModelHardwareMatch && (
              <div className="et-condition-note">
                <span className="md-badge md-suppressed">Khác điều kiện</span>
                <span>Phần cứng khác nhau ({priorRun?.metadata?.hardware || '—'} vs {currentRun?.metadata?.hardware || '—'}). Không so tốc độ trực tiếp.</span>
              </div>
            )}
          </div>
        )}
      </div>

      {/* 3. ONLY THE ACTIVE COMPARISON TABLE IS RENDERED */}
      {mode === 'two-models' ? (
        /* TABLE A: Cross-Model Comparison Table */
        <section className="rd-table-container" aria-label="Bảng đối chuẩn hai mô hình">
          <table className="rd-table et-styled-table">
            <thead>
              <tr>
                <th scope="col" className="rd-sticky-col et-col-metric">
                  Chỉ số & Nhóm đánh giá
                </th>
                <th scope="col" className="et-col-target">
                  Mục tiêu
                </th>
                <th scope="col" className="et-col-val" title={activeV8Run?.id}>
                  {v8Label}
                </th>
                <th scope="col" className="et-col-val" title={activeV11Run?.id}>
                  {v11Label}
                </th>
                <th scope="col" className="et-col-delta">
                  Chênh lệch ({v11Label} so với {v8Label})
                </th>
              </tr>
            </thead>
            <tbody>
              {groupedTableData.length === 0 ? (
                <tr>
                  <td colSpan={5} style={{ textAlign: 'center', padding: '2rem' }}>
                    Không có chỉ số nào phù hợp với bộ lọc &quot;{category}&quot; cho hai mô hình đã chọn.
                  </td>
                </tr>
              ) : (
                groupedTableData.map((group) => (
                  <React.Fragment key={group.name}>
                    {groupedTableData.length > 1 && (
                      <tr className="et-group-header-row">
                        <th scope="rowgroup" colSpan={5}>
                          {group.name}
                        </th>
                      </tr>
                    )}
                    {group.rows.map((item) => {
                      const isExpanded = Boolean(expandedRows[item.id]);
                      const isPriority = isNoHelmetRecall(item.id, item.label);
                      const v8Val = item.v8Row?.value ?? null;
                      const v11Val = item.v11Row?.value ?? null;
                      const unit = item.v11Row?.unit || item.v8Row?.unit || 'percent';
                      const isSpeed =
                        unit === 'ms' ||
                        unit === 'fps' ||
                        item.id.includes('latency') ||
                        item.id.includes('fps');
                      const dir = getMetricDirection(item.id);
                      const deltaUnit = unit === 'ms' ? 'ms' : unit === 'fps' ? 'fps' : 'rate';

                      return (
                        <React.Fragment key={item.id}>
                          <tr className="et-row">
                            <th scope="row" className="rd-sticky-col">
                              <div className="et-metric-cell">
                                <span className={`et-metric-name ${isPriority ? 'et-metric-priority' : ''}`}>
                                  {item.label}
                                  {isPriority && <span className="et-priority-badge">Ưu tiên an toàn</span>}
                                </span>
                                <button
                                  type="button"
                                  className="et-toggle-button"
                                  aria-expanded={isExpanded}
                                  aria-label={`Chi tiết chỉ số ${item.label}`}
                                  title={isExpanded ? 'Thu gọn chi tiết' : 'Xem chi tiết'}
                                  onClick={() => toggleRow(item.id)}
                                >
                                  <svg
                                    className="et-icon"
                                    viewBox="0 0 20 20"
                                    fill="currentColor"
                                    style={{
                                      transform: isExpanded ? 'rotate(180deg)' : 'rotate(0deg)',
                                    }}
                                    aria-hidden="true"
                                  >
                                    <path
                                      fillRule="evenodd"
                                      d="M5.293 7.293a1 1 0 011.414 0L10 10.586l3.293-3.293a1 1 0 111.414 1.414l-4 4a1 1 0 01-1.414 0l-4-4a1 1 0 010-1.414z"
                                      clipRule="evenodd"
                                    />
                                  </svg>
                                </button>
                              </div>
                            </th>
                            <td className="et-target-cell">{item.target}</td>
                            <td>
                              <div className="et-val-cell">
                                <span className="et-val-num">
                                  {formatMetricValue(v8Val, item.v8Row?.unit || 'percent')}
                                </span>
                                <StatusBadge status={item.v8Row ? item.v8Row.status : 'missing'} />
                              </div>
                            </td>
                            <td>
                              <div className="et-val-cell">
                                <span className="et-val-num">
                                  {formatMetricValue(v11Val, item.v11Row?.unit || 'percent')}
                                </span>
                                <StatusBadge status={item.v11Row ? item.v11Row.status : 'missing'} />
                              </div>
                            </td>
                            <td>
                              <div className="et-delta-cell">
                                <MetricDelta
                                  current={v11Val}
                                  previous={v8Val}
                                  direction={dir}
                                  unit={deltaUnit}
                                  metricId={item.id}
                                  suppressDelta={isSpeed && !crossModelHardwareMatch}
                                  suppressReason="khác/chưa rõ điều kiện, chỉ tham khảo"
                                  referenceLabel={`so với ${v8Label}`}
                                  showLabel={false}
                                />
                              </div>
                            </td>
                          </tr>
                          {isExpanded && (
                            <tr className="et-row-expanded">
                              <td colSpan={5}>
                                <div className="et-detail-content">
                                  {item.v8Row?.detail && (
                                    <div className="et-detail-item">
                                      <span className="et-detail-label">Ghi chú {v8Label}:</span>
                                      <span>{item.v8Row.detail}</span>
                                    </div>
                                  )}
                                  {item.v11Row?.detail && item.v11Row.detail !== item.v8Row?.detail && (
                                    <div className="et-detail-item">
                                      <span className="et-detail-label">Ghi chú {v11Label}:</span>
                                      <span>{item.v11Row.detail}</span>
                                    </div>
                                  )}
                                  {!item.v8Row?.detail && !item.v11Row?.detail && (
                                    <div className="et-detail-item">
                                      <span className="et-detail-label">Thông tin:</span>
                                      <span>Mục tiêu quy định: {item.target}. Không có ghi chú bổ sung.</span>
                                    </div>
                                  )}
                                </div>
                              </td>
                            </tr>
                          )}
                        </React.Fragment>
                      );
                    })}
                  </React.Fragment>
                ))
              )}
            </tbody>
          </table>
        </section>
      ) : !priorRun || !currentRun || priorRun.id === currentRun.id ? (
        <p className="rd-run-context" role="status">Cần chọn hai lượt đo khác nhau của cùng mô hình và cùng tập dữ liệu để so sánh trước/sau.</p>
      ) : (
        /* TABLE B: Same-Model Before/After Comparison Table */
        <section className="rd-table-container" aria-label="Bảng đối chuẩn trước/sau cùng mô hình">
          <table className="rd-table et-styled-table">
            <thead>
              <tr>
                <th scope="col" className="rd-sticky-col et-col-metric">
                  Chỉ số đo lường ({sameModelLabel})
                </th>
                <th scope="col" className="et-col-target">
                  Mục tiêu
                </th>
                <th scope="col" className="et-col-val">
                  Trước: {priorRun?.id ? priorRun.id : '—'}
                </th>
                <th scope="col" className="et-col-val">
                  Sau: {currentRun?.id ? currentRun.id : '—'}
                </th>
                <th scope="col" className="et-col-delta">
                  Chênh lệch (Sau so với Trước)
                </th>
              </tr>
            </thead>
            <tbody>
              {sameModelMatchedRows.length === 0 ? (
                <tr>
                  <td colSpan={5} style={{ textAlign: 'center', padding: '2rem' }}>
                    Chưa có đủ dữ liệu chỉ số cho cặp lượt chạy đã chọn trong nhóm &quot;{category}&quot;.
                  </td>
                </tr>
              ) : (
                sameModelMatchedRows.map((row) => {
                  const priorVal = row.priorRow?.value ?? null;
                  const currVal = row.currentRow?.value ?? null;
                  const unit = row.currentRow?.unit || row.priorRow?.unit || 'percent';
                  const isSpeed =
                    unit === 'ms' ||
                    unit === 'fps' ||
                    row.id.includes('latency') ||
                    row.id.includes('fps');
                  const dir = getMetricDirection(row.id);
                  const deltaUnit = unit === 'ms' ? 'ms' : unit === 'fps' ? 'fps' : 'rate';
                  const isPriority = isNoHelmetRecall(row.id, row.label);

                  return (
                    <tr key={row.id}>
                      <th scope="row" className="rd-sticky-col">
                        <span className={`et-metric-name ${isPriority ? 'et-metric-priority' : ''}`}>
                          {row.label}
                          {isPriority && <span className="et-priority-badge">Ưu tiên an toàn</span>}
                        </span>
                      </th>
                      <td className="et-target-cell">{row.target}</td>
                      <td>
                        <div className="et-val-cell">
                          <span className="et-val-num">{formatMetricValue(priorVal, unit)}</span>
                          <StatusBadge status={row.priorRow ? row.priorRow.status : 'missing'} />
                        </div>
                      </td>
                      <td>
                        <div className="et-val-cell">
                          <span className="et-val-num">{formatMetricValue(currVal, unit)}</span>
                          <StatusBadge status={row.currentRow ? row.currentRow.status : 'missing'} />
                        </div>
                      </td>
                      <td>
                        <div className="et-delta-cell">
                          <MetricDelta
                            current={currVal}
                            previous={priorVal}
                            direction={dir}
                            unit={deltaUnit}
                            metricId={row.id}
                            suppressDelta={isSpeed && !sameModelHardwareMatch}
                            suppressReason="khác/chưa rõ điều kiện, chỉ tham khảo"
                            referenceLabel="so với lượt trước"
                            showLabel={false}
                          />
                        </div>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </section>
      )}

      <details className="et-details-card">
        <summary className="et-details-summary">Thông tin lượt đo đang chọn</summary>
        <div className="et-details-body">
          {(mode === 'two-models' ? [activeV8Run, activeV11Run] : [priorRun, currentRun]).filter((run): run is QualityRun => Boolean(run)).map((run, index) => (
            <article key={`${run.id}-${index}`} className="rd-run-context">
              <strong>{run.model} · {run.split.toUpperCase()} · {run.id}</strong>
              <p>{run.trainedEpochs ?? '—'} epoch · {run.metadata?.scope || 'Chưa có thông tin phạm vi'}</p>
              <p>{run.metadata?.hardware || 'Chưa rõ phần cứng'}</p>
              <p>SHA-256: {run.checkpointSha256 || '—'}</p>
              <p>{run.summary.pass} đạt · {run.summary.fail} chưa đạt · {run.summary.missing} chưa đo · {run.summary.accepted ? 'Đạt toàn bộ mục tiêu' : 'Chưa đạt toàn bộ mục tiêu'}</p>
            </article>
          ))}
        </div>
      </details>
      {/* 4. Secondary Collapsible: Confusion Matrix & Visual Artifacts */}
      {((mode === 'two-models' && (activeV8Run?.confusion || activeV11Run?.confusion)) ||
        (mode === 'before-after' && (priorRun?.confusion || currentRun?.confusion))) && (
        <details className="et-details-card">
          <summary className="et-details-summary">
            <span>Ma trận nhầm lẫn (Confusion Matrix) & Đồ thị phân tích</span>
            <span style={{ fontSize: '0.8rem', color: 'var(--et-text-muted)' }}>
              (Nhấp để xem/thu gọn)
            </span>
          </summary>
          <div className="et-details-body">
            <div className="et-confusion-grid">
              {mode === 'two-models' ? (
                <>
                  {activeV8Run && <ConfusionMatrixView run={activeV8Run} modelLabel={v8Label} />}
                  {activeV11Run && <ConfusionMatrixView run={activeV11Run} modelLabel={v11Label} />}
                </>
              ) : (
                <>
                  {priorRun && <ConfusionMatrixView run={priorRun} modelLabel={`Trước (${priorRun.id})`} />}
                  {currentRun && <ConfusionMatrixView run={currentRun} modelLabel={`Sau (${currentRun.id})`} />}
                </>
              )}
            </div>
          </div>
        </details>
      )}

      {/* 5. Reports Section */}
      {safeReports.length > 0 && (
        <section className="et-reports-section" aria-labelledby="et-reports-title">
          <h3 id="et-reports-title" className="et-reports-title">
            Báo cáo đầy đủ · Tất cả lượt đo
          </h3>
          <div className="et-reports-list">
            {safeReports.map((report, idx) => (
              <a
                key={idx}
                href={report.url}
                download
                className="et-report-button"
                title={`Tải xuống ${report.label}`}
              >
                <svg
                  className="et-icon"
                  viewBox="0 0 20 20"
                  fill="currentColor"
                  aria-hidden="true"
                >
                  <path
                    fillRule="evenodd"
                    d="M3 17a1 1 0 011-1h12a1 1 0 110 2H4a1 1 0 01-1-1zm3.293-7.707a1 1 0 011.414 0L9 10.586V3a1 1 0 112 0v7.586l1.293-1.293a1 1 0 111.414 1.414l-3 3a1 1 0 01-1.414 0l-3-3a1 1 0 010-1.414z"
                    clipRule="evenodd"
                  />
                </svg>
                <span>{report.label}</span>
              </a>
            ))}
          </div>
        </section>
      )}

      {/* 6. Disclaimers & Notes Disclosure */}
      <details className="et-disclaimers-section">
        <summary className="et-disclaimer-title">Phương pháp đo và giới hạn nghiên cứu</summary>
        <p className="et-disclaimer-item">{apiData.targetNote}</p>
        <ul className="et-disclaimer-list">
          {(apiData.limitations || []).slice(0, 12).map((text, index) => (
            <li className="et-disclaimer-item" key={index}>
              {text}
            </li>
          ))}
        </ul>
      </details>
    </div>
  );
}

export default EvaluationTargets;
