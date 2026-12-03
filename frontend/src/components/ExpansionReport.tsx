import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  CheckCircle,
  Clock,
  Database,
  Download,
  FileText,
  HardHat,
  Info,
  Layers,
  Lock,
  RefreshCw,
  Scale,
  UserX,
  XCircle,
} from 'lucide-react';
import { MetricDelta } from './MetricDelta';
import { calculateF1 } from '../utils/metricDelta';
import './expansion-report.css';
import './research-display.css';

/* =============================================================================
   Types & API Contract
   ============================================================================= */

export interface SplitCounts {
  train: number;
  val: number;
  test: number;
}

export interface DatasetSplitsPayload {
  base: SplitCounts;
  new: SplitCounts;
  combined: SplitCounts;
}

export interface DatasetPayload {
  version: 'v4' | string;
  manifestSha: string | null;
  auditState: string;
  totalImages: number | null;
  newImages: number | null;
  splits: DatasetSplitsPayload | null;
  limits: string[];
}

export interface WorkflowPayload {
  state: 'training' | 'evaluating' | 'completed' | 'failed' | 'missing';
  stage: string | null;
  error: string | null;
}

export interface TrainingModelPayload {
  model: 'YOLOv8' | 'YOLO11';
  completedEpochs: number;
  plannedEpochs: number;
  state: 'active' | 'queued' | 'completed' | 'failed';
  stoppedEarly: boolean | null;
  lastValidation: Record<string, unknown> | null;
}

export interface EvaluationPayload {
  state: 'pending' | 'evaluating' | 'completed' | 'failed';
  model: string | null;
  role: 'baseline' | 'expanded' | null;
  split: string | null;
  completedRows: number;
  expectedRows: number;
  error: string | null;
  targetMet: boolean | null;
  stretchTargetMet: boolean | null;
}

export interface AssessmentRow {
  id: string;
  label: string;
  group: 'general' | 'per_class' | 'operation' | 'test' | string;
  value: number | null;
  target: string;
  unit: 'percent' | 'ms' | 'fps' | 'pp';
  status: 'pass' | 'fail' | 'missing';
  detail?: string;
}

export interface AssessmentSummary {
  pass: number;
  fail: number;
  missing: number;
  total: number;
  accepted: boolean;
}

export interface RunAssessment {
  rows: AssessmentRow[];
  summary: AssessmentSummary;
}

export interface CohortMetrics {
  images: number;
  coco: {
    ap50: number;
    ap50_95: number;
  };
  fixedMetrics: {
    macroPrecision: number;
    macroRecall: number;
    macroF1: number;
    perClass: {
      hat: { precision: number; recall: number; f1: number };
      person: { precision: number; recall: number; f1: number };
    };
  };
  operatingPoint: {
    confidence: number;
    source?: string;
    targetsMet?: boolean;
  };
  smallObjects: {
    ap: number | null;
  };
  confusion?: Record<string, unknown>;
  note?: string;
}

export interface RunPayload {
  id: string;
  model: 'YOLOv8' | 'YOLO11';
  role: 'baseline' | 'expanded';
  split: 'val' | 'test';
  checkpointSha256?: string;
  aggregate: {
    precision: number;
    recall: number;
    map50: number;
    map5095: number;
    latencyMs?: number;
    fps?: number;
  };
  perClass: {
    hat: { precision: number; recall: number; map50: number; map5095: number };
    person: { precision: number; recall: number; map50: number; map5095: number };
  };
  fixedMetrics: {
    macroPrecision: number;
    macroRecall: number;
    macroF1: number;
    perClass: {
      hat: { precision: number; recall: number; f1: number };
      person: { precision: number; recall: number; f1: number };
    };
  };
  operatingPoint: {
    confidence: number;
    source: string;
    targetsMet?: boolean;
  };
  smallObjects: {
    ap: number | null;
  };
  assessment?: RunAssessment;
  cohorts?: {
    historical: CohortMetrics;
    new: CohortMetrics;
  };
}

export interface ReportItem {
  label: string;
  url: string;
}

export interface ExpansionResponse {
  version: number;
  experiment: string;
  dataset: DatasetPayload;
  workflow: WorkflowPayload;
  training: TrainingModelPayload[];
  evaluation: EvaluationPayload;
  generatedAt: string | null;
  runs: RunPayload[];
  stretchTargets: Record<string, number>;
  limitations: string[];
  reports: ReportItem[];
  servingChanged: boolean;
}

export interface LiveTrainingPayload {
  experiment?: string;
  available?: boolean;
  model?: string | null;
  state?: string | null;
  epoch?: number | null;
  epochs?: number | null;
  completedEpochs?: number | null;
  batchIndex?: number | null;
  batchTotal?: number | null;
  phase?: string | null;
}

/* Strict relative download URL allowlist */
const REPORT_URL_ALLOWLIST = /^\/api\/expansion\/reports\/(docx|csv|json|md)$/;

/* Helper to format percentage values with 2 decimals, or em-dash */
function formatPercent(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) {
    return '—';
  }
  return `${(val * 100).toFixed(2)}%`;
}

function getBarPercent(val: number | null | undefined): number {
  if (val === null || val === undefined || !Number.isFinite(val)) {
    return 0;
  }
  return Math.min(100, Math.max(0, val * 100));
}

function getTrainingState(t: TrainingModelPayload | undefined): { label: string; badgeClass: string } {
  if (!t) return { label: '—', badgeClass: 'exp-badge-neutral' };
  if (t.stoppedEarly) return { label: 'Dừng sớm', badgeClass: 'exp-badge-neutral' };
  if (t.state === 'completed') return { label: 'Hoàn tất', badgeClass: 'exp-badge-pass' };
  if (t.state === 'active') return { label: 'Đang chạy', badgeClass: 'exp-badge-pending' };
  if (t.state === 'queued') return { label: 'Chờ', badgeClass: 'exp-badge-neutral' };
  if (t.state === 'failed') return { label: 'Lỗi', badgeClass: 'exp-badge-fail' };
  return { label: t.state || '—', badgeClass: 'exp-badge-neutral' };
}

function formatEpochFraction(t: TrainingModelPayload | undefined): string {
  if (!t || t.completedEpochs == null || t.plannedEpochs == null) return '—';
  return `${t.completedEpochs}/${t.plannedEpochs} epoch`;
}

function getEpochProgressPct(t: TrainingModelPayload | undefined): number {
  if (!t || !t.plannedEpochs || t.plannedEpochs <= 0) return 0;
  return Math.min(100, Math.max(0, (t.completedEpochs / t.plannedEpochs) * 100));
}

/* Helper to format number or count */
function formatCount(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) {
    return '—';
  }
  return val.toLocaleString('vi-VN');
}

/* Helper to format assessment values according to unit */
function formatAssessmentValue(val: number | null | undefined, unit: 'percent' | 'ms' | 'fps' | 'pp'): string {
  if (val === null || val === undefined || !Number.isFinite(val)) {
    return '—';
  }
  switch (unit) {
    case 'percent':
    case 'pp':
      return `${(val * 100).toFixed(2)}%`;
    case 'ms':
      return `${val.toFixed(2)} ms`;
    case 'fps':
      return `${val.toFixed(1)} FPS`;
    default:
      return `${val.toFixed(2)}`;
  }
}

function formatDeltaPp(current: number | null | undefined, previous: number | null | undefined): string {
  if (current == null || previous == null || !Number.isFinite(current) || !Number.isFinite(previous)) return '—';
  const delta = (current - previous) * 100;
  if (Math.abs(delta) < 0.005) return '→ 0.00%';
  return `${delta > 0 ? '↑' : '↓'} ${Math.abs(delta).toFixed(2)}%`;
}

interface ExpansionReportProps {
  liveTraining?: LiveTrainingPayload | null;
}

export const ExpansionReport: React.FC<ExpansionReportProps> = ({ liveTraining = null }) => {
  // State from API
  const [data, setData] = useState<ExpansionResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [isRefreshing, setIsRefreshing] = useState<boolean>(false);
  const [errorNotice, setErrorNotice] = useState<string | null>(null);

  // User Interactive Filter Selectors (persisted across polling)
  const [selectedModel, setSelectedModel] = useState<'YOLOv8' | 'YOLO11'>('YOLOv8');
  const [selectedSplit, setSelectedSplit] = useState<'test' | 'val'>('test');
  const [selectedCohort, setSelectedCohort] = useState<'combined' | 'new' | 'historical'>('combined');

  const [refreshToken, setRefreshToken] = useState(0);
  const hasDataRef = useRef(false);

  // Each effect owns its request and timer, including React StrictMode remounts.
  useEffect(() => {
    let disposed = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const controller = new AbortController();
    const load = async (polling = false) => {
      if (!polling) {
        setLoading(!hasDataRef.current);
        setIsRefreshing(hasDataRef.current);
      }
      try {
        const response = await fetch('/api/expansion', { signal: controller.signal });
        if (!response.ok) throw new Error('Expansion report unavailable');
        const payload: ExpansionResponse = await response.json();
        if (disposed) return;
        if (payload.version !== 1 || !Array.isArray(payload.runs)) throw new Error('Invalid report');
        hasDataRef.current = true;
        setData(payload);
        setErrorNotice(null);
      } catch (error) {
        if (disposed || (error as Error).name === 'AbortError') return;
        setErrorNotice('Chưa cập nhật được báo cáo. Số liệu đang giữ lần đọc gần nhất; hãy thử lại.');
      } finally {
        if (!disposed) {
          setLoading(false);
          setIsRefreshing(false);
          timer = setTimeout(() => { void load(true); }, 15000);
        }
      }
    };
    void load();
    return () => {
      disposed = true;
      controller.abort();
      if (timer) clearTimeout(timer);
    };
  }, [refreshToken]);

  // Derived baseline and expanded runs for current model & split
  const baselineRun = useMemo(() => {
    if (!data?.runs) return null;
    return (
      data.runs.find(
        (r) => r.model === selectedModel && r.split === selectedSplit && r.role === 'baseline'
      ) || null
    );
  }, [data?.runs, selectedModel, selectedSplit]);

  const expandedRun = useMemo(() => {
    if (!data?.runs) return null;
    return (
      data.runs.find(
        (r) => r.model === selectedModel && r.split === selectedSplit && r.role === 'expanded'
      ) || null
    );
  }, [data?.runs, selectedModel, selectedSplit]);

  const baselinePoint = selectedCohort === 'combined' ? baselineRun?.operatingPoint : baselineRun?.cohorts?.[selectedCohort]?.operatingPoint;
  const expandedPoint = selectedCohort === 'combined' ? expandedRun?.operatingPoint : expandedRun?.cohorts?.[selectedCohort]?.operatingPoint;

  // Aggregate or cohort-specific metrics for quick comparison
  const quickMetrics = useMemo(() => {
    if (selectedCohort === 'combined') {
      return [
        { label: 'Precision', base: baselineRun?.aggregate?.precision, current: expandedRun?.aggregate?.precision },
        { label: 'Recall', base: baselineRun?.aggregate?.recall, current: expandedRun?.aggregate?.recall },
        { label: 'mAP50', base: baselineRun?.aggregate?.map50, current: expandedRun?.aggregate?.map50 },
        { label: 'mAP50-95', base: baselineRun?.aggregate?.map5095, current: expandedRun?.aggregate?.map5095 },
      ];
    }
    const bCohort = baselineRun?.cohorts?.[selectedCohort];
    const eCohort = expandedRun?.cohorts?.[selectedCohort];
    return [
      { label: 'Precision', base: bCohort?.fixedMetrics?.macroPrecision, current: eCohort?.fixedMetrics?.macroPrecision },
      { label: 'Recall', base: bCohort?.fixedMetrics?.macroRecall, current: eCohort?.fixedMetrics?.macroRecall },
      { label: 'mAP50', base: bCohort?.coco?.ap50, current: eCohort?.coco?.ap50 },
      { label: 'mAP50-95', base: bCohort?.coco?.ap50_95, current: eCohort?.coco?.ap50_95 },
    ];
  }, [selectedCohort, baselineRun, expandedRun]);

  const quickVerdict = useMemo(() => {
    const measured = quickMetrics.filter((item) =>
      typeof item.base === 'number' && Number.isFinite(item.base) &&
      typeof item.current === 'number' && Number.isFinite(item.current)
    );
    const improved = measured.filter((item) => (item.current as number) > (item.base as number)).length;
    const regressed = measured.filter((item) => (item.current as number) < (item.base as number)).length;
    return { measured: measured.length, improved, regressed };
  }, [quickMetrics]);

  // Epoch progress info from training array
  const y8Training = useMemo(
    () => data?.training?.find((t) => t.model === 'YOLOv8'),
    [data?.training]
  );
  const y11Training = useMemo(
    () => data?.training?.find((t) => t.model === 'YOLO11'),
    [data?.training]
  );

  // The live telemetry is the source of truth while a run is active. The
  // expansion report may still contain the last completed snapshot.
  const liveModelName = String(liveTraining?.model || '').toLowerCase();
  const activeTraining = liveTraining?.available !== false &&
    liveTraining && liveTraining.experiment === data?.experiment &&
    liveModelName.includes('11')
    ? {
        model: 'YOLO11' as const,
        completedEpochs: Number(liveTraining.completedEpochs ?? Math.max(0, (liveTraining.epoch ?? 1) - 1)),
        plannedEpochs: Number(liveTraining.epochs ?? y11Training?.plannedEpochs ?? 0),
        state: liveTraining.state === 'failed' ? 'failed' as const : liveTraining.state === 'completed' ? 'completed' as const : 'active' as const,
        stoppedEarly: liveTraining.state === 'completed' && typeof liveTraining.epochs === 'number' && typeof liveTraining.completedEpochs === 'number' ? liveTraining.completedEpochs < liveTraining.epochs : null,
        lastValidation: null,
      }
    : null;
  const effectiveY11Training = activeTraining || y11Training;
  const liveIsRunning = Boolean(activeTraining && activeTraining.state === 'active');
  const effectiveWorkflowState = liveIsRunning ? 'training' : data?.workflow?.state;

  const y8State = useMemo(() => getTrainingState(y8Training), [y8Training]);
  const y11State = useMemo(() => getTrainingState(effectiveY11Training), [effectiveY11Training]);

  // Measured rows count out of 8 (2 models * 2 roles * 2 splits)
  const measuredRowsCount = useMemo(() => {
    if (data?.evaluation?.completedRows !== undefined && data.evaluation.completedRows !== null) {
      return data.evaluation.completedRows;
    }
    return data?.runs ? data.runs.length : 0;
  }, [data?.evaluation?.completedRows, data?.runs]);

  // Dynamic counts for dataset summary
  const datasetTotalImages = useMemo(() => {
    if (data?.dataset?.totalImages != null) return data.dataset.totalImages;
    if (data?.dataset?.splits?.combined) {
      return (
        (data.dataset.splits.combined.train || 0) +
        (data.dataset.splits.combined.val || 0) +
        (data.dataset.splits.combined.test || 0)
      );
    }
    return null;
  }, [data?.dataset?.totalImages, data?.dataset?.splits?.combined]);

  const datasetNewImages = useMemo(() => {
    if (data?.dataset?.newImages != null) return data.dataset.newImages;
    if (data?.dataset?.splits?.new) {
      return (
        (data.dataset.splits.new.train || 0) +
        (data.dataset.splits.new.val || 0) +
        (data.dataset.splits.new.test || 0)
      );
    }
    return null;
  }, [data?.dataset?.newImages, data?.dataset?.splits?.new]);

  // Actual new images for currently selected split (150 test / 150 val)
  const newSplitImages = useMemo(() => {
    const splitNew = data?.dataset?.splits?.new?.[selectedSplit];
    if (splitNew != null && splitNew > 0) return splitNew;
    return expandedRun?.cohorts?.new?.images ?? baselineRun?.cohorts?.new?.images ?? null;
  }, [data?.dataset?.splits?.new, selectedSplit, expandedRun?.cohorts?.new?.images, baselineRun?.cohorts?.new?.images]);

  // Cohort options with dynamic split-accurate count for 'new'
  const cohortOptions = useMemo(() => [
    { key: 'combined' as const, label: 'Toàn bộ' },
    {
      key: 'new' as const,
      label: newSplitImages != null ? `Mới (${formatCount(newSplitImages)})` : 'Mới',
    },
    { key: 'historical' as const, label: 'Lịch sử' },
  ], [newSplitImages]);

  // Check if expanded test measurement is still pending
  const isExpandedTestPending = useMemo(() => {
    if (selectedSplit !== 'test') return false;
    return !expandedRun;
  }, [selectedSplit, expandedRun]);

  // Filtered reports matching strict allowlist
  const validReports = useMemo(() => {
    if (!data?.reports || !Array.isArray(data.reports)) return [];
    return data.reports.filter((item) => REPORT_URL_ALLOWLIST.test(item.url.trim()));
  }, [data?.reports]);

  // Manual refresh handler
  const handleManualRefresh = () => setRefreshToken(value => value + 1);

  const v4Y8Run = useMemo(
    () => data?.runs.find(run => run.model === 'YOLOv8' && run.split === selectedSplit && run.role === 'expanded') || null,
    [data?.runs, selectedSplit]
  );
  const v4Y11Run = useMemo(
    () => data?.runs.find(run => run.model === 'YOLO11' && run.split === selectedSplit && run.role === 'expanded') || null,
    [data?.runs, selectedSplit]
  );

  const modelRows = useMemo(() => [
    { model: 'YOLOv8' as const, run: v4Y8Run },
    { model: 'YOLO11' as const, run: v4Y11Run },
  ], [v4Y8Run, v4Y11Run]);

  const v4ComparisonSummary = useMemo(() => {
    if (!v4Y8Run || !v4Y11Run) {
      return { isComparable: false, y8Wins: 0, y11Wins: 0, ties: 0, compared: 0, summaryLead: 'Chưa đủ số liệu' };
    }
    const metricsToCheck = [
      { key: 'precision', y8: v4Y8Run.aggregate.precision, y11: v4Y11Run.aggregate.precision },
      { key: 'recall', y8: v4Y8Run.aggregate.recall, y11: v4Y11Run.aggregate.recall },
      { key: 'map50', y8: v4Y8Run.aggregate.map50, y11: v4Y11Run.aggregate.map50 },
      { key: 'map5095', y8: v4Y8Run.aggregate.map5095, y11: v4Y11Run.aggregate.map5095 },
    ];
    let y8Wins = 0;
    let y11Wins = 0;
    let ties = 0;
    let compared = 0;
    for (const m of metricsToCheck) {
      if (!Number.isFinite(m.y8) || !Number.isFinite(m.y11)) continue;
      compared += 1;
      const diff = Number(((m.y11 - m.y8) * 100).toFixed(2));
      if (Math.abs(diff) === 0) ties += 1;
      else if (diff > 0) y11Wins += 1;
      else y8Wins += 1;
    }
    const isComparable = compared > 0;
    const summaryLead = !isComparable
      ? 'Chưa đủ số liệu'
      : y8Wins === y11Wins
        ? 'Cân bằng'
        : y8Wins > y11Wins
          ? 'YOLOv8n dẫn đầu'
          : 'YOLO11n dẫn đầu';
    return { isComparable, y8Wins, y11Wins, ties, compared, summaryLead };
  }, [v4Y8Run, v4Y11Run]);

  const isV4Y8Leader = v4ComparisonSummary.isComparable && v4ComparisonSummary.compared > 0 && v4ComparisonSummary.y8Wins > v4ComparisonSummary.y11Wins;
  const isV4Y11Leader = v4ComparisonSummary.isComparable && v4ComparisonSummary.compared > 0 && v4ComparisonSummary.y11Wins > v4ComparisonSummary.y8Wins;

  // ---------------------------------------------------------------------------
  // Loading State (Initial)
  // ---------------------------------------------------------------------------
  if (loading && !data) {
    return (
      <div className="exp-card" style={{ padding: '40px 20px', textAlign: 'center', alignItems: 'center' }}>
        <div className="exp-spinner" style={{ width: 28, height: 28, borderWidth: 3 }} />
        <p style={{ margin: '14px 0 0', fontSize: 13.5, color: 'var(--exp-slate-500)', fontWeight: 600 }}>
          Đang tải báo cáo v4...
        </p>
      </div>
    );
  }

  // ---------------------------------------------------------------------------
  // Error Fallback (when no data at all)
  // ---------------------------------------------------------------------------
  if (errorNotice && !data) {
    return (
      <div className="exp-error-card">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <AlertCircle size={20} color="var(--exp-fail-text)" />
          <h3 style={{ margin: 0, fontSize: 15, fontWeight: 700, color: 'var(--exp-fail-text)' }}>
            Chưa thể nạp báo cáo mở rộng v4
          </h3>
        </div>
        <p style={{ margin: 0, fontSize: 13, color: 'var(--exp-slate-700)', lineHeight: 1.5 }}>
          {errorNotice}
        </p>
        <button type="button" className="exp-action-btn" onClick={handleManualRefresh}>
          <RefreshCw size={14} />
          <span>Thử lại ngay</span>
        </button>
      </div>
    );
  }

  return (
    <div className="exp-container">
      <section className="le-container" aria-label="Đối chiếu hai mô hình v4">
        <header className="le-header">
          <div>
            <div className="le-title-row">
              <h2 className="le-title">YOLOv8n & YOLO11n</h2>
              <span className="le-status-pill">{data?.servingChanged ? 'Đã áp dụng' : 'Thử nghiệm · chưa áp dụng camera'}</span>
            </div>
            <p className="le-meta">Báo cáo v4 · {selectedSplit.toUpperCase()} · Toàn bộ tập đo · YOLO11n − YOLOv8n</p>
          </div>
          <div className="le-res-switch" role="group" aria-label="Tập đo hai mô hình">
            {(['test', 'val'] as const).map(split => <button key={split} type="button" className={`le-res-btn ${selectedSplit === split ? 'is-active' : ''}`} aria-pressed={selectedSplit === split} onClick={() => setSelectedSplit(split)}>{split.toUpperCase()}</button>)}
          </div>
        </header>

        {/* COMPACT LEAD STRIP: Winner/leader only when comparable + two model score cards */}
        <div className="cmp-summary-strip" aria-label="Tóm tắt mô hình dẫn đầu v4">
          {/* Lead Card */}
          <div className={`cmp-summary-lead ${isV4Y8Leader || isV4Y11Leader ? 'is-leading' : 'is-tied'}`}>
            <div className="cmp-lead-top">
              <span className="cmp-summary-kicker">Báo cáo v4 · {selectedSplit.toUpperCase()}</span>
              {v4ComparisonSummary.isComparable && (isV4Y8Leader || isV4Y11Leader) && (
                <span className="cmp-lead-badge">
                  <Scale size={11} /> Dẫn đầu
                </span>
              )}
            </div>
            <strong>{v4ComparisonSummary.summaryLead}</strong>
            <div className="cmp-lead-sub">
              {v4ComparisonSummary.compared > 0 ? (
                <>
                  <span>{v4ComparisonSummary.compared} chỉ số so sánh</span>
                  {v4ComparisonSummary.ties > 0 && <span>&middot; {v4ComparisonSummary.ties} hòa</span>}
                </>
              ) : (
                <span>Đang chờ số liệu đầy đủ 2 mô hình</span>
              )}
            </div>
          </div>

          {/* YOLOv8n Score Card */}
          <div className={`cmp-summary-model ${isV4Y8Leader ? 'is-leading' : 'is-graphite'}`}>
            <div className="cmp-model-card-head">
              <div className="cmp-model-identity">
                <span className="cmp-model-name">YOLOv8n</span>
                {isV4Y8Leader && <span className="cmp-leader-tag">Dẫn đầu</span>}
              </div>
              <span className="cmp-model-score">
                {v4ComparisonSummary.isComparable && v4ComparisonSummary.compared > 0
                  ? `${v4ComparisonSummary.y8Wins}/${v4ComparisonSummary.compared} hơn`
                  : '—'}
              </span>
            </div>
            <div className="cmp-model-headline-grid">
              <div className="cmp-headline-cell">
                <span className="cmp-headline-lbl">Precision</span>
                <span className="cmp-headline-val">{formatPercent(v4Y8Run?.aggregate.precision)}</span>
              </div>
              <div className="cmp-headline-cell">
                <span className="cmp-headline-lbl">Recall</span>
                <span className="cmp-headline-val">{formatPercent(v4Y8Run?.aggregate.recall)}</span>
              </div>
              <div className="cmp-headline-cell">
                <span className="cmp-headline-lbl">mAP50</span>
                <span className="cmp-headline-val">{formatPercent(v4Y8Run?.aggregate.map50)}</span>
              </div>
            </div>
          </div>

          {/* YOLO11n Score Card */}
          <div className={`cmp-summary-model ${isV4Y11Leader ? 'is-leading' : 'is-graphite'}`}>
            <div className="cmp-model-card-head">
              <div className="cmp-model-identity">
                <span className="cmp-model-name">YOLO11n</span>
                {isV4Y11Leader && <span className="cmp-leader-tag">Dẫn đầu</span>}
              </div>
              <span className="cmp-model-score">
                {v4ComparisonSummary.isComparable && v4ComparisonSummary.compared > 0
                  ? `${v4ComparisonSummary.y11Wins}/${v4ComparisonSummary.compared} hơn`
                  : '—'}
              </span>
            </div>
            <div className="cmp-model-headline-grid">
              <div className="cmp-headline-cell">
                <span className="cmp-headline-lbl">Precision</span>
                <span className="cmp-headline-val">{formatPercent(v4Y11Run?.aggregate.precision)}</span>
              </div>
              <div className="cmp-headline-cell">
                <span className="cmp-headline-lbl">Recall</span>
                <span className="cmp-headline-val">{formatPercent(v4Y11Run?.aggregate.recall)}</span>
              </div>
              <div className="cmp-headline-cell">
                <span className="cmp-headline-lbl">mAP50</span>
                <span className="cmp-headline-val">{formatPercent(v4Y11Run?.aggregate.map50)}</span>
              </div>
            </div>
          </div>
        </div>

        <div className="le-grid">
          {(['precision', 'recall', 'map50', 'map5095'] as const).map((key, index) => (
            <div className="le-card" key={key}>
              <div className="le-card-header">
                <span className="le-metric-name">{['Precision', 'Recall', 'mAP50', 'mAP50-95'][index]}</span>
                <MetricDelta current={modelRows[1].run?.aggregate[key]} previous={modelRows[0].run?.aggregate[key]} direction="higher" unit="rate" showLabel={true} referenceLabel="YOLO11n so với YOLOv8n, toàn bộ v4" />
              </div>
              <div className="le-bars">
                {modelRows.map(({model, run}) => {
                  const value = run?.aggregate[key];
                  return <div className="le-bar-row" key={model} style={{gridTemplateColumns:'64px minmax(0, 1fr) 54px'}}>
                    <span className="le-bar-tag">{model}n</span>
                    <div className="le-bar-track">{typeof value === 'number' && Number.isFinite(value) && <div className={`le-bar-fill ${model === 'YOLO11' ? 'is-selected' : ''}`} style={{width:`${Math.max(0, Math.min(100, value * 100))}%`}} />}</div>
                    <span className="le-bar-num">{formatPercent(value)}</span>
                  </div>;
                })}
              </div>
            </div>
          ))}
        </div>
      </section>
      {/* -----------------------------------------------------------------------
          LAYOUT 1: Compact State Banner
          Phase, compact live epochs, measured progress, dataset status,
          serving lock notice. No activation controls.
          ----------------------------------------------------------------------- */}
      <details className="exp-collapsible">
        <summary>Tiến trình & trạng thái đợt v4</summary>
      <section className="exp-banner" aria-label="Trạng thái thực nghiệm mở rộng dữ liệu">
        <div className="exp-banner-top">
          <div className="exp-banner-title-group">
            <h2 className="exp-banner-title">
              <Scale size={18} color="var(--exp-amber-600)" />
              <span>Đợt v4</span>
            </h2>

            {/* Workflow state badge */}
            {effectiveWorkflowState === 'completed' && (
              <span className="exp-badge exp-badge-pass">
                <CheckCircle size={12} /> Hoàn tất
              </span>
            )}
            {effectiveWorkflowState === 'training' && (
              <span className="exp-badge exp-badge-pending">
                <Activity size={12} /> Đang huấn luyện
              </span>
            )}
            {effectiveWorkflowState === 'evaluating' && (
              <span className="exp-badge exp-badge-pending">
                <Activity size={12} /> Đang đo đạc
              </span>
            )}
            {effectiveWorkflowState === 'failed' && (
              <span className="exp-badge exp-badge-fail">
                <XCircle size={12} /> Gián đoạn
              </span>
            )}
            {effectiveWorkflowState === 'missing' && (
              <span className="exp-badge exp-badge-neutral">
                <Clock size={12} /> Chưa chạy
              </span>
            )}
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span className="exp-banner-meta">
              <Clock size={13} />
              <span>{data?.generatedAt ? new Date(data.generatedAt).toLocaleTimeString('vi-VN') : '—'}</span>
            </span>
            <button
              type="button"
              className="exp-btn"
              onClick={handleManualRefresh}
              disabled={isRefreshing}
              title="Đồng bộ lại dữ liệu từ API"
              aria-label="Cập nhật dữ liệu từ máy chủ"
              style={{ minHeight: 44, minWidth: 44, padding: '4px 8px', fontSize: 12 }}
            >
              <RefreshCw size={13} className={isRefreshing ? 'exp-spinner' : ''} />
              <span>Làm mới</span>
            </button>
          </div>
        </div>

        {/* Banner Key Metrics Grid: Compact live epoch progress */}
        <div className="exp-banner-grid exp-progress-grid">
          {/* YOLOv8 Epochs */}
          <div className="exp-banner-cell">
            <div className="exp-banner-cell-header">
              <span className="exp-banner-cell-label">YOLOv8</span>
              <span className={`exp-cell-state ${y8State.badgeClass}`}>
                {y8State.label}
              </span>
            </div>
            <div className="exp-banner-cell-body">
              <span className="exp-banner-cell-value">
                {formatEpochFraction(y8Training)}
              </span>
            </div>
            <div className="exp-progress-track" aria-hidden="true">
              <span style={{ width: `${getEpochProgressPct(y8Training)}%` }} />
            </div>
          </div>

          {/* YOLO11 Epochs */}
          <div className="exp-banner-cell">
            <div className="exp-banner-cell-header">
              <span className="exp-banner-cell-label">YOLO11</span>
              <span className={`exp-cell-state ${y11State.badgeClass}`}>
                {y11State.label}
              </span>
            </div>
            <div className="exp-banner-cell-body">
              <span className="exp-banner-cell-value">
                {formatEpochFraction(effectiveY11Training)}
              </span>
            </div>
            <div className="exp-progress-track" aria-hidden="true">
              <span style={{ width: `${getEpochProgressPct(effectiveY11Training)}%` }} />
            </div>
            {activeTraining && liveTraining?.batchIndex != null && liveTraining?.batchTotal != null && (
              <div className="exp-banner-cell-sub">
                <span>Batch {liveTraining.batchIndex}/{liveTraining.batchTotal}</span>
              </div>
            )}
          </div>

          {/* Measured Rows */}
          <div className="exp-banner-cell">
            <div className="exp-banner-cell-header">
              <span className="exp-banner-cell-label">Tiến độ đo</span>
              <span className="exp-cell-state exp-badge-neutral">
                {measuredRowsCount >= (data?.evaluation?.expectedRows ?? 8) ? 'Đủ' : `${measuredRowsCount}/8`}
              </span>
            </div>
            <div className="exp-banner-cell-body">
              <span className="exp-banner-cell-value">
                {measuredRowsCount}/{data?.evaluation?.expectedRows ?? 8} cấu hình
              </span>
            </div>
            <div className="exp-progress-track" aria-hidden="true">
              <span
                style={{
                  width: `${Math.min(100, Math.max(0, (measuredRowsCount / (data?.evaluation?.expectedRows ?? 8)) * 100))}%`,
                }}
              />
            </div>
          </div>

          {/* Audit & Dataset Tag */}
          <div className="exp-banner-cell">
            <div className="exp-banner-cell-header">
              <span className="exp-banner-cell-label">Dataset v4</span>
              <span className="exp-cell-state exp-badge-neutral">
                {data?.dataset?.auditState || '—'}
              </span>
            </div>
            <div className="exp-banner-cell-body">
              <span className="exp-banner-cell-value">
                {data?.dataset?.totalImages != null ? `${formatCount(data.dataset.totalImages)} ảnh` : '—'}
              </span>
            </div>
            <div className="exp-banner-cell-sub">
              <span>+{formatCount(data?.dataset?.newImages)} mới</span>
            </div>
          </div>
        </div>

        {/* Serving notice & Pending alerts */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          {/* Explicit serving policy notice */}
          <div className="exp-serving-notice">
            <Lock size={14} style={{ flexShrink: 0 }} />
              <span>Live hiện tại · v4 để so sánh.</span>
          </div>

          {/* Notice when training is done but test rows are still pending */}
          {isExpandedTestPending && (
            <div className="exp-notice exp-notice-amber">
              <Clock size={14} style={{ flexShrink: 0, marginTop: 1 }} />
              <span>
                <strong>Đang chờ số đo {selectedModel} · {selectedSplit.toUpperCase()}</strong>
              </span>
            </div>
          )}

          {/* Soft polling error banner if fetch failed in background */}
          {errorNotice && (
            <div className="exp-notice exp-notice-fail">
              <AlertTriangle size={14} style={{ flexShrink: 0 }} />
              <span>{errorNotice}</span>
            </div>
          )}
        </div>
      </section>

      </details>
      {/* -----------------------------------------------------------------------
          LAYOUT 2: Dataset Splits Details (Closed by default, 1-click reachable)
          Summary shows dynamic total + new counts. Base labeled 'Trước bổ sung v4'.
          ----------------------------------------------------------------------- */}
      <details className="exp-collapsible" aria-label="Bảng phân bổ tập dữ liệu mở rộng">
        <summary>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
            <Database size={16} color="var(--exp-amber-600)" />
            <span>Phân bổ tập dữ liệu v4</span>
          </span>
          <span style={{ fontSize: 12, fontWeight: 600, color: 'var(--exp-slate-500)' }}>
            Tổng: {formatCount(datasetTotalImages)} ảnh &middot; Bổ sung: +{formatCount(datasetNewImages)} mới
          </span>
        </summary>
        <div className="exp-collapsible-content">
          <div className="exp-table-scroll" tabIndex={0} aria-label="Bảng phân vùng dữ liệu huấn luyện kiểm thử">
            <table className="exp-table">
              <thead>
                <tr>
                  <th style={{ width: '28%' }}>Phân vùng</th>
                  <th style={{ width: '18%' }} className="exp-align-right">Train</th>
                  <th style={{ width: '18%' }} className="exp-align-right">Val</th>
                  <th style={{ width: '18%' }} className="exp-align-right">Test</th>
                  <th style={{ width: '18%' }} className="exp-align-right">Tổng số ảnh</th>
                </tr>
              </thead>
              <tbody>
                {/* Row 1: Base / Trước bổ sung v4 */}
                <tr>
                  <td style={{ fontWeight: 600 }}>Trước bổ sung v4 (Base)</td>
                  <td className="exp-num exp-align-right">
                    {formatCount(data?.dataset?.splits?.base?.train)}
                  </td>
                  <td className="exp-num exp-align-right">
                    {formatCount(data?.dataset?.splits?.base?.val)}
                  </td>
                  <td className="exp-num exp-align-right">
                    {formatCount(data?.dataset?.splits?.base?.test)}
                  </td>
                  <td className="exp-num exp-align-right" style={{ fontWeight: 700 }}>
                    {data?.dataset?.splits?.base
                      ? formatCount(
                          (data.dataset.splits.base.train || 0) +
                            (data.dataset.splits.base.val || 0) +
                            (data.dataset.splits.base.test || 0)
                        )
                      : '—'}
                  </td>
                </tr>

                {/* Row 2: New / Bổ sung */}
                <tr>
                  <td style={{ fontWeight: 600 }}>Dữ liệu bổ sung mới (New)</td>
                  <td className="exp-num exp-align-right">
                    {formatCount(data?.dataset?.splits?.new?.train)}
                  </td>
                  <td className="exp-num exp-align-right">
                    {formatCount(data?.dataset?.splits?.new?.val)}
                  </td>
                  <td className="exp-num exp-align-right">
                    {formatCount(data?.dataset?.splits?.new?.test)}
                  </td>
                  <td className="exp-num exp-align-right" style={{ fontWeight: 700 }}>
                    {data?.dataset?.splits?.new
                      ? formatCount(
                          (data.dataset.splits.new.train || 0) +
                            (data.dataset.splits.new.val || 0) +
                            (data.dataset.splits.new.test || 0)
                        )
                      : '—'}
                  </td>
                </tr>

                {/* Row 3: Combined / Hợp nhất */}
                <tr style={{ backgroundColor: 'var(--exp-amber-50)' }}>
                  <td style={{ fontWeight: 700, color: 'var(--exp-amber-900)' }}>
                    Toàn bộ tập hợp nhất v4 (Combined)
                  </td>
                  <td className="exp-num exp-align-right" style={{ fontWeight: 700, color: 'var(--exp-amber-900)' }}>
                    {formatCount(data?.dataset?.splits?.combined?.train)}
                  </td>
                  <td className="exp-num exp-align-right" style={{ fontWeight: 700, color: 'var(--exp-amber-900)' }}>
                    {formatCount(data?.dataset?.splits?.combined?.val)}
                  </td>
                  <td className="exp-num exp-align-right" style={{ fontWeight: 700, color: 'var(--exp-amber-900)' }}>
                    {formatCount(data?.dataset?.splits?.combined?.test)}
                  </td>
                  <td className="exp-num exp-align-right" style={{ fontWeight: 800, color: 'var(--exp-amber-900)' }}>
                    {data?.dataset?.splits?.combined
                      ? formatCount(
                          (data.dataset.splits.combined.train || 0) +
                            (data.dataset.splits.combined.val || 0) +
                            (data.dataset.splits.combined.test || 0)
                        )
                      : '—'}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </details>

      {/* -----------------------------------------------------------------------
          LAYOUT 3: Selectors & Detailed Comparison Table
          Selectors: Model (YOLOv8 / YOLO11), Split (Test / Val), Cohort (combined / new / historical)
          Compare baseline vs expanded ONLY for SAME model / split / cohort.
          Rate values percent 2 decimals + existing MetricDelta. No visible word 'điểm'.
          ----------------------------------------------------------------------- */}
      <details className="exp-collapsible">
        <summary>Trước / sau · Gốc và v4</summary>
        <div className="exp-collapsible-content">
      <section className="exp-card" aria-label="Bảng đối chuẩn mở rộng mô hình">
        {/* Selectors Bar (44px min targets) */}
        <div className="exp-controls-bar">
          {/* Model Selector */}
          <div className="exp-filter-group">
                  <span className="exp-filter-label">Model</span>
            <div className="exp-segmented-bar" role="group" aria-label="Chọn mô hình thực nghiệm">
              {(['YOLOv8', 'YOLO11'] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  className={`exp-btn ${selectedModel === m ? 'is-active' : ''}`}
                  aria-pressed={selectedModel === m}
                  onClick={() => setSelectedModel(m)}
                >
                  <span>{m}</span>
                </button>
              ))}
            </div>
          </div>

          {/* Split Selector (Test default, Val) */}
          <div className="exp-filter-group">
                  <span className="exp-filter-label">Tập</span>
            <div className="exp-segmented-bar" role="group" aria-label="Chọn tập phân chia">
              {(['test', 'val'] as const).map((s) => (
                <button
                  key={s}
                  type="button"
                  className={`exp-btn ${selectedSplit === s ? 'is-active' : ''}`}
                  aria-pressed={selectedSplit === s}
                  onClick={() => setSelectedSplit(s)}
                >
                  <span>{s === 'test' ? 'Test' : 'Val'}</span>
                </button>
              ))}
            </div>
          </div>

          {/* Cohort Selector (combined default, new, historical) */}
          <div className="exp-filter-group">
                  <span className="exp-filter-label">Phạm vi</span>
            <div className="exp-segmented-bar" role="group" aria-label="Chọn phân vùng tập con đánh giá">
              {cohortOptions.map((c) => (
                <button
                  key={c.key}
                  type="button"
                  className={`exp-btn ${selectedCohort === c.key ? 'is-active' : ''}`}
                  aria-pressed={selectedCohort === c.key}
                  onClick={() => setSelectedCohort(c.key)}
                >
                  <span>{c.label}</span>
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Operating Point & Fairness Context Bar */}
        <div className="exp-notice exp-notice-info">
          <Info size={15} style={{ flexShrink: 0, marginTop: 2 }} />
          <div className="exp-op-context">
            <span>
              <strong>{selectedModel} · {selectedSplit.toUpperCase()}</strong> ({selectedCohort === 'combined' ? 'Toàn bộ' : selectedCohort === 'new' ? 'Ảnh mới' : 'Ảnh lịch sử'})
            </span>
            <div className="exp-op-thresholds">
              <span>
                Ngưỡng Gốc: <strong>{baselinePoint?.confidence != null ? `${(baselinePoint.confidence * 100).toFixed(1)}%` : '—'}</strong>
              </span>
              <span>
                Ngưỡng v4: <strong>{expandedPoint?.confidence != null ? `${(expandedPoint.confidence * 100).toFixed(1)}%` : '—'}</strong>
              </span>
            </div>
          </div>
        </div>

        {(baselinePoint?.source === 'diagnostic_unmet' || expandedPoint?.source === 'diagnostic_unmet') && (
          <div className="exp-notice exp-notice-amber" role="note">
            Ngưỡng confidence đang dùng để chẩn đoán: Val chưa tìm được ngưỡng đáp ứng đồng thời các mục tiêu. Chưa đủ điều kiện nghiệm thu.
          </div>
        )}

        {/* Sub-cohort notice when cohort is new or historical */}
        {selectedCohort !== 'combined' && (
          <div className="exp-notice exp-notice-amber">
            <AlertTriangle size={15} style={{ flexShrink: 0, marginTop: 1 }} />
            <span>
              <strong>Phân vùng:</strong> chỉ xem xu hướng, không dùng để nghiệm thu.
            </span>
          </div>
        )}

        {/* Quick Comparison: Baseline vs v4 horizontal comparison bars */}
        <div className="exp-quick-compare" aria-label="So sánh nhanh baseline và v4">
          <div className="exp-quick-compare-head">
            <div className="exp-qc-header-title">
              <Scale size={15} color="var(--exp-amber-600)" />
              <strong>So sánh nhanh</strong>
            </div>
            <span className={`exp-qc-verdict ${quickVerdict.improved >= quickVerdict.regressed ? 'is-positive' : 'is-negative'}`}>
              {quickVerdict.measured ? `v4 tốt hơn ${quickVerdict.improved}/${quickVerdict.measured}` : 'Chưa đủ số liệu'}
            </span>
          </div>

          <div className="exp-quick-compare-grid">
            {quickMetrics.map((item) => {
              const baseVal = typeof item.base === 'number' && Number.isFinite(item.base) ? item.base : null;
              const currentVal = typeof item.current === 'number' && Number.isFinite(item.current) ? item.current : null;
              const delta = baseVal != null && currentVal != null ? currentVal - baseVal : null;
              const deltaClass =
                delta == null
                  ? 'is-neutral'
                  : Math.abs(delta) < 0.00005
                  ? 'is-neutral'
                  : delta > 0
                  ? 'is-up'
                  : 'is-down';
              const formattedCurrent = formatPercent(currentVal);
              const formattedBase = formatPercent(baseVal);
              const basePct = getBarPercent(baseVal);
              const currentPct = getBarPercent(currentVal);

              return (
                <div
                  className="exp-quick-compare-card"
                  key={item.label}
                  aria-label={`${item.label}: Gốc ${formattedBase}, v4 ${formattedCurrent}, chênh lệch ${formatDeltaPp(currentVal, baseVal)}`}
                >
                  <div className="exp-qc-card-top">
                    <span className="exp-qc-metric-name">{item.label}</span>
                    <span className={`exp-quick-compare-delta ${deltaClass}`}>
                      {formatDeltaPp(currentVal, baseVal)}
                    </span>
                  </div>

                  <div className="exp-qc-value-pair" aria-label={`Gốc ${formattedBase}, v4 ${formattedCurrent}`}>
                    <div className="exp-qc-value-block">
                      <span className="exp-qc-value-label">Gốc</span>
                      <span className="exp-qc-value-base">{formattedBase}</span>
                    </div>
                    <span className="exp-qc-value-arrow" aria-hidden="true">→</span>
                    <div className="exp-qc-value-block is-v4">
                      <span className="exp-qc-value-label">v4</span>
                      <span className="exp-qc-value-current">{formattedCurrent}</span>
                    </div>
                  </div>

                  <div
                    className="exp-qc-bars"
                    role="group"
                    aria-label={`Thanh đối chuẩn ${item.label}`}
                  >
                    {/* Bar 1: Gốc */}
                    <div className="exp-qc-bar-row">
                      <span className="exp-qc-bar-role">Gốc</span>
                      <div className="exp-qc-bar-track" aria-hidden="true">
                        <div
                          className="exp-qc-bar-fill exp-qc-bar-fill-base"
                          style={{ width: `${basePct}%` }}
                        />
                      </div>
                      <span className="exp-sr-only">{formattedBase}</span>
                    </div>

                    {/* Bar 2: v4 */}
                    <div className="exp-qc-bar-row">
                      <span className="exp-qc-bar-role exp-qc-bar-role-v4">v4</span>
                      <div className="exp-qc-bar-track" aria-hidden="true">
                        <div
                          className="exp-qc-bar-fill exp-qc-bar-fill-v4"
                          style={{ width: `${currentPct}%` }}
                        />
                      </div>
                      <span className="exp-sr-only">{formattedCurrent}</span>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Detailed table stays available without competing with the visual comparison. */}
        <details className="exp-collapsible exp-detail-table">
          <summary>
            <span className="exp-detail-summary-title">Bảng chi tiết</span>
            <span className="exp-detail-summary-meta">Xem số liệu đầy đủ</span>
          </summary>
          <div className="exp-collapsible-content">
        <div className="exp-table-scroll" tabIndex={0} aria-label={`Bảng đối chuẩn ${selectedModel} ${selectedSplit}`}>
          <table className="exp-table">
            <thead>
              <tr>
                <th style={{ width: '36%' }}>Chỉ số</th>
                <th style={{ width: '17%' }} className="exp-align-right">
                  Gốc
                </th>
                <th style={{ width: '17%' }} className="exp-align-right">
                  v4
                </th>
                <th style={{ width: '18%' }} className="exp-align-right">
                  Chênh lệch
                </th>
                <th style={{ width: '16%' }} className="exp-align-right">
                  Mục tiêu
                </th>
              </tr>
            </thead>
            <tbody>
              {/* ===============================================================
                  CASE A: COMBINED COHORT (Toàn bộ tập hợp nhất)
                  Evaluator P/R/F1, mAP50, mAP5095 separated from Fixed Confidence
                  =============================================================== */}
              {selectedCohort === 'combined' && (
                <>
                  {/* Group 1: Evaluator Metrics */}
                  <tr>
                    <td colSpan={5} className="exp-table-group-header">
                      1. Chỉ số bộ đánh giá
                    </td>
                  </tr>

                  {/* Precision */}
                  <tr>
                    <td style={{ fontWeight: 600 }}>
                      Precision tổng hợp
                      <span className="exp-table-subnote">Chỉ số của bộ đánh giá</span>
                    </td>
                    <td className="exp-num exp-align-right">
                      {formatPercent(baselineRun?.aggregate?.precision)}
                    </td>
                    <td className="exp-num exp-align-right">
                      {formatPercent(expandedRun?.aggregate?.precision)}
                    </td>
                    <td className="exp-align-right">
                      <MetricDelta
                        current={expandedRun?.aggregate?.precision}
                        previous={baselineRun?.aggregate?.precision}
                        direction="higher"
                        unit="rate"
                        metricId="precision"
                        referenceLabel="so với Baseline"
                      />
                    </td>
                    <td className="exp-num exp-align-right" style={{ color: 'var(--exp-slate-500)' }}>
                      {data?.stretchTargets?.['precision'] !== undefined
                        ? `≥ ${formatPercent(data.stretchTargets['precision'])}`
                        : '—'}
                    </td>
                  </tr>

                  {/* Recall */}
                  <tr>
                    <td style={{ fontWeight: 600 }}>
                      Recall tổng hợp
                      <span className="exp-table-subnote">Chỉ số của bộ đánh giá</span>
                    </td>
                    <td className="exp-num exp-align-right">
                      {formatPercent(baselineRun?.aggregate?.recall)}
                    </td>
                    <td className="exp-num exp-align-right">
                      {formatPercent(expandedRun?.aggregate?.recall)}
                    </td>
                    <td className="exp-align-right">
                      <MetricDelta
                        current={expandedRun?.aggregate?.recall}
                        previous={baselineRun?.aggregate?.recall}
                        direction="higher"
                        unit="rate"
                        metricId="recall"
                        referenceLabel="so với Baseline"
                      />
                    </td>
                    <td className="exp-num exp-align-right" style={{ color: 'var(--exp-slate-500)' }}>
                      {data?.stretchTargets?.['recall'] !== undefined
                        ? `≥ ${formatPercent(data.stretchTargets['recall'])}`
                        : '—'}
                    </td>
                  </tr>

                  {/* F1 Harmonic from P/R */}
                  <tr>
                    <td style={{ fontWeight: 600 }}>
                      F1-Score (F1 từ P/R)
                      <span className="exp-table-subnote">Tính từ Precision và Recall của bộ đánh giá</span>
                    </td>
                    <td className="exp-num exp-align-right">
                      {formatPercent(
                        calculateF1(baselineRun?.aggregate?.precision, baselineRun?.aggregate?.recall)
                      )}
                    </td>
                    <td className="exp-num exp-align-right">
                      {formatPercent(
                        calculateF1(expandedRun?.aggregate?.precision, expandedRun?.aggregate?.recall)
                      )}
                    </td>
                    <td className="exp-align-right">
                      <MetricDelta
                        current={calculateF1(expandedRun?.aggregate?.precision, expandedRun?.aggregate?.recall)}
                        previous={calculateF1(baselineRun?.aggregate?.precision, baselineRun?.aggregate?.recall)}
                        direction="higher"
                        unit="rate"
                        metricId="f1_macro"
                        referenceLabel="so với Baseline"
                      />
                    </td>
                    <td className="exp-num exp-align-right" style={{ color: 'var(--exp-slate-500)' }}>
                      {data?.stretchTargets?.['f1_macro'] !== undefined
                        ? `≥ ${formatPercent(data.stretchTargets['f1_macro'])}`
                        : '—'}
                    </td>
                  </tr>

                  {/* mAP50 */}
                  <tr style={{ backgroundColor: 'rgba(217, 119, 6, 0.03)' }}>
                    <td style={{ fontWeight: 700 }}>
                      mAP@0.50 (IoU 0.50)
                      <span className="exp-table-subnote">Độ chuẩn xác trung bình IoU 0.50</span>
                    </td>
                    <td className="exp-num exp-align-right" style={{ fontWeight: 700 }}>
                      {formatPercent(baselineRun?.aggregate?.map50)}
                    </td>
                    <td className="exp-num exp-align-right" style={{ fontWeight: 700 }}>
                      {formatPercent(expandedRun?.aggregate?.map50)}
                    </td>
                    <td className="exp-align-right">
                      <MetricDelta
                        current={expandedRun?.aggregate?.map50}
                        previous={baselineRun?.aggregate?.map50}
                        direction="higher"
                        unit="rate"
                        metricId="map50"
                        referenceLabel="so với Baseline"
                      />
                    </td>
                    <td className="exp-num exp-align-right" style={{ fontWeight: 700, color: 'var(--exp-amber-900)' }}>
                      {data?.stretchTargets?.['map50'] !== undefined
                        ? `≥ ${formatPercent(data.stretchTargets['map50'])}`
                        : '—'}
                    </td>
                  </tr>

                  {/* mAP50:95 */}
                  <tr>
                    <td style={{ fontWeight: 600 }}>
                      mAP@0.50:0.95 (Tiêu chuẩn COCO)
                      <span className="exp-table-subnote">Trung bình IoU từ 0.50 đến 0.95</span>
                    </td>
                    <td className="exp-num exp-align-right">
                      {formatPercent(baselineRun?.aggregate?.map5095)}
                    </td>
                    <td className="exp-num exp-align-right">
                      {formatPercent(expandedRun?.aggregate?.map5095)}
                    </td>
                    <td className="exp-align-right">
                      <MetricDelta
                        current={expandedRun?.aggregate?.map5095}
                        previous={baselineRun?.aggregate?.map5095}
                        direction="higher"
                        unit="rate"
                        metricId="map5095"
                        referenceLabel="so với Baseline"
                      />
                    </td>
                    <td className="exp-num exp-align-right" style={{ color: 'var(--exp-slate-500)' }}>
                      {data?.stretchTargets?.['map5095'] !== undefined
                        ? `≥ ${formatPercent(data.stretchTargets['map5095'])}`
                        : '—'}
                    </td>
                  </tr>

                  {/* Group 2: Fixed Confidence Operating Point & Classes */}
                  <tr>
                    <td colSpan={5} className="exp-table-group-header">
                      2. Điểm vận hành cố định &amp; Từng lớp
                    </td>
                  </tr>

                  {/* Fixed Macro Precision */}
                  <tr>
                    <td style={{ fontWeight: 600 }}>
                      Macro Precision (Điểm vận hành)
                      <span className="exp-table-subnote">Độ chuẩn xác trung bình tại điểm vận hành</span>
                    </td>
                    <td className="exp-num exp-align-right">
                      {formatPercent(baselineRun?.fixedMetrics?.macroPrecision)}
                    </td>
                    <td className="exp-num exp-align-right">
                      {formatPercent(expandedRun?.fixedMetrics?.macroPrecision)}
                    </td>
                    <td className="exp-align-right">
                      <MetricDelta
                        current={expandedRun?.fixedMetrics?.macroPrecision}
                        previous={baselineRun?.fixedMetrics?.macroPrecision}
                        direction="higher"
                        unit="rate"
                        metricId="precision"
                        referenceLabel="so với Baseline"
                      />
                    </td>
                    <td className="exp-num exp-align-right" style={{ color: 'var(--exp-slate-500)' }}>—</td>
                  </tr>

                  {/* Fixed Macro Recall */}
                  <tr>
                    <td style={{ fontWeight: 600 }}>
                      Macro Recall (Điểm vận hành)
                      <span className="exp-table-subnote">Độ bao phủ trung bình tại điểm vận hành</span>
                    </td>
                    <td className="exp-num exp-align-right">
                      {formatPercent(baselineRun?.fixedMetrics?.macroRecall)}
                    </td>
                    <td className="exp-num exp-align-right">
                      {formatPercent(expandedRun?.fixedMetrics?.macroRecall)}
                    </td>
                    <td className="exp-align-right">
                      <MetricDelta
                        current={expandedRun?.fixedMetrics?.macroRecall}
                        previous={baselineRun?.fixedMetrics?.macroRecall}
                        direction="higher"
                        unit="rate"
                        metricId="recall"
                        referenceLabel="so với Baseline"
                      />
                    </td>
                    <td className="exp-num exp-align-right" style={{ color: 'var(--exp-slate-500)' }}>—</td>
                  </tr>

                  {/* Fixed Macro F1 */}
                  <tr>
                    <td style={{ fontWeight: 600 }}>
                      Macro F1-Score (Điểm vận hành)
                      <span className="exp-table-subnote">F1 trung bình tại điểm vận hành</span>
                    </td>
                    <td className="exp-num exp-align-right">
                      {formatPercent(baselineRun?.fixedMetrics?.macroF1)}
                    </td>
                    <td className="exp-num exp-align-right">
                      {formatPercent(expandedRun?.fixedMetrics?.macroF1)}
                    </td>
                    <td className="exp-align-right">
                      <MetricDelta
                        current={expandedRun?.fixedMetrics?.macroF1}
                        previous={baselineRun?.fixedMetrics?.macroF1}
                        direction="higher"
                        unit="rate"
                        metricId="f1_macro"
                        referenceLabel="so với Baseline"
                      />
                    </td>
                    <td className="exp-num exp-align-right" style={{ color: 'var(--exp-slate-500)' }}>—</td>
                  </tr>

                  {/* Class 0: Hat Precision */}
                  <tr>
                    <td style={{ fontWeight: 600 }}>
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                        <HardHat size={14} color="var(--exp-amber-600)" />
                        Lớp 0: hat &mdash; Precision
                      </span>
                      <span className="exp-table-subnote">Độ chuẩn xác mũ bảo hộ ở điểm vận hành</span>
                    </td>
                    <td className="exp-num exp-align-right">
                      {formatPercent(baselineRun?.fixedMetrics?.perClass?.hat?.precision)}
                    </td>
                    <td className="exp-num exp-align-right">
                      {formatPercent(expandedRun?.fixedMetrics?.perClass?.hat?.precision)}
                    </td>
                    <td className="exp-align-right">
                      <MetricDelta
                        current={expandedRun?.fixedMetrics?.perClass?.hat?.precision}
                        previous={baselineRun?.fixedMetrics?.perClass?.hat?.precision}
                        direction="higher"
                        unit="rate"
                        metricId="operating_hat_precision"
                        referenceLabel="so với Baseline"
                      />
                    </td>
                    <td className="exp-num exp-align-right" style={{ color: 'var(--exp-slate-500)' }}>
                      {data?.stretchTargets?.['operating_hat_precision'] !== undefined
                        ? `≥ ${formatPercent(data.stretchTargets['operating_hat_precision'])}`
                        : '—'}
                    </td>
                  </tr>

                  {/* Class 0: Hat Recall */}
                  <tr>
                    <td style={{ fontWeight: 600 }}>
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                        <HardHat size={14} color="var(--exp-amber-600)" />
                        Lớp 0: hat &mdash; Recall
                      </span>
                      <span className="exp-table-subnote">Độ bao phủ mũ bảo hộ ở điểm vận hành</span>
                    </td>
                    <td className="exp-num exp-align-right">
                      {formatPercent(baselineRun?.fixedMetrics?.perClass?.hat?.recall)}
                    </td>
                    <td className="exp-num exp-align-right">
                      {formatPercent(expandedRun?.fixedMetrics?.perClass?.hat?.recall)}
                    </td>
                    <td className="exp-align-right">
                      <MetricDelta
                        current={expandedRun?.fixedMetrics?.perClass?.hat?.recall}
                        previous={baselineRun?.fixedMetrics?.perClass?.hat?.recall}
                        direction="higher"
                        unit="rate"
                        metricId="recall"
                        referenceLabel="so với Baseline"
                      />
                    </td>
                    <td className="exp-num exp-align-right" style={{ color: 'var(--exp-slate-500)' }}>—</td>
                  </tr>

                  {/* Class 1: Person Precision */}
                  <tr>
                    <td style={{ fontWeight: 600 }}>
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                        <UserX size={14} color="var(--exp-slate-700)" />
                        Lớp 1: person &mdash; Precision
                      </span>
                      <span className="exp-table-subnote">Độ chuẩn xác người không mũ ở điểm vận hành</span>
                    </td>
                    <td className="exp-num exp-align-right">
                      {formatPercent(baselineRun?.fixedMetrics?.perClass?.person?.precision)}
                    </td>
                    <td className="exp-num exp-align-right">
                      {formatPercent(expandedRun?.fixedMetrics?.perClass?.person?.precision)}
                    </td>
                    <td className="exp-align-right">
                      <MetricDelta
                        current={expandedRun?.fixedMetrics?.perClass?.person?.precision}
                        previous={baselineRun?.fixedMetrics?.perClass?.person?.precision}
                        direction="higher"
                        unit="rate"
                        metricId="precision"
                        referenceLabel="so với Baseline"
                      />
                    </td>
                    <td className="exp-num exp-align-right" style={{ color: 'var(--exp-slate-500)' }}>—</td>
                  </tr>

                  {/* Class 1: Person Recall */}
                  <tr>
                    <td style={{ fontWeight: 600 }}>
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                        <UserX size={14} color="var(--exp-slate-700)" />
                        Lớp 1: person &mdash; Recall
                      </span>
                      <span className="exp-table-subnote">Độ bao phủ người không mũ ở điểm vận hành</span>
                    </td>
                    <td className="exp-num exp-align-right">
                      {formatPercent(baselineRun?.fixedMetrics?.perClass?.person?.recall)}
                    </td>
                    <td className="exp-num exp-align-right">
                      {formatPercent(expandedRun?.fixedMetrics?.perClass?.person?.recall)}
                    </td>
                    <td className="exp-align-right">
                      <MetricDelta
                        current={expandedRun?.fixedMetrics?.perClass?.person?.recall}
                        previous={baselineRun?.fixedMetrics?.perClass?.person?.recall}
                        direction="higher"
                        unit="rate"
                        metricId="operating_person_recall"
                        referenceLabel="so với Baseline"
                      />
                    </td>
                    <td className="exp-num exp-align-right" style={{ color: 'var(--exp-slate-500)' }}>
                      {data?.stretchTargets?.['operating_person_recall'] !== undefined
                        ? `≥ ${formatPercent(data.stretchTargets['operating_person_recall'])}`
                        : '—'}
                    </td>
                  </tr>

                  {/* Small Objects AP */}
                  <tr>
                    <td style={{ fontWeight: 600 }}>
                      AP Vật thể nhỏ (Small Objects AP)
                      <span className="exp-table-subnote">Diện tích gốc ≤ 32×32 pixel</span>
                    </td>
                    <td className="exp-num exp-align-right">
                      {formatPercent(baselineRun?.smallObjects?.ap)}
                    </td>
                    <td className="exp-num exp-align-right">
                      {formatPercent(expandedRun?.smallObjects?.ap)}
                    </td>
                    <td className="exp-align-right">
                      <MetricDelta
                        current={expandedRun?.smallObjects?.ap}
                        previous={baselineRun?.smallObjects?.ap}
                        direction="higher"
                        unit="rate"
                        metricId="small_objects_ap"
                        referenceLabel="so với Baseline"
                      />
                    </td>
                    <td className="exp-num exp-align-right" style={{ color: 'var(--exp-slate-500)' }}>
                      {data?.stretchTargets?.['small_objects_ap'] !== undefined
                        ? `≥ ${formatPercent(data.stretchTargets['small_objects_ap'])}`
                        : '—'}
                    </td>
                  </tr>
                </>
              )}

              {/* ===============================================================
                  CASE B: SUBSET COHORT (New hoặc Historical)
                  Rule: "Subset use ONLY cohort coco AP50/AP5095, fixedMetrics
                  macro P/R/F1, perClass P/R, small AP; never fallback combined.
                  Subset macro F1 not F1 derived macro P/R."
                  =============================================================== */}
              {selectedCohort !== 'combined' && (() => {
                const bCohort = baselineRun?.cohorts?.[selectedCohort];
                const eCohort = expandedRun?.cohorts?.[selectedCohort];

                return (
                  <>
                    <tr>
                      <td colSpan={5} className="exp-table-group-header">
                        Phân vùng: {selectedCohort === 'new' ? `Ảnh bổ sung mới (${formatCount(eCohort?.images ?? bCohort?.images ?? newSplitImages)} ảnh)` : `Ảnh lịch sử (${formatCount(eCohort?.images ?? bCohort?.images)} ảnh)`}
                      </td>
                    </tr>

                    {/* COCO mAP50 on subset */}
                    <tr>
                      <td style={{ fontWeight: 600 }}>
                        mAP@0.50 (Phân vùng {selectedCohort})
                        <span className="exp-table-subnote">IoU 0.50 trên phân vùng</span>
                      </td>
                      <td className="exp-num exp-align-right">{formatPercent(bCohort?.coco?.ap50)}</td>
                      <td className="exp-num exp-align-right">{formatPercent(eCohort?.coco?.ap50)}</td>
                      <td className="exp-align-right">
                        <MetricDelta
                          current={eCohort?.coco?.ap50}
                          previous={bCohort?.coco?.ap50}
                          direction="higher"
                          unit="rate"
                          metricId="map50"
                          referenceLabel="so với Baseline"
                        />
                      </td>
                      <td className="exp-num exp-align-right" style={{ color: 'var(--exp-slate-500)' }}>
                        —
                      </td>
                    </tr>

                    {/* COCO mAP50:95 on subset */}
                    <tr>
                      <td style={{ fontWeight: 600 }}>
                        mAP@0.50:0.95 (Phân vùng {selectedCohort})
                        <span className="exp-table-subnote">Chuẩn COCO trên phân vùng</span>
                      </td>
                      <td className="exp-num exp-align-right">{formatPercent(bCohort?.coco?.ap50_95)}</td>
                      <td className="exp-num exp-align-right">{formatPercent(eCohort?.coco?.ap50_95)}</td>
                      <td className="exp-align-right">
                        <MetricDelta
                          current={eCohort?.coco?.ap50_95}
                          previous={bCohort?.coco?.ap50_95}
                          direction="higher"
                          unit="rate"
                          metricId="map5095"
                          referenceLabel="so với Baseline"
                        />
                      </td>
                      <td className="exp-num exp-align-right" style={{ color: 'var(--exp-slate-500)' }}>
                        —
                      </td>
                    </tr>

                    {/* Fixed Macro Precision on subset */}
                    <tr>
                      <td style={{ fontWeight: 600 }}>
                        Macro Precision (Phân vùng {selectedCohort})
                        <span className="exp-table-subnote">Ở điểm vận hành</span>
                      </td>
                      <td className="exp-num exp-align-right">{formatPercent(bCohort?.fixedMetrics?.macroPrecision)}</td>
                      <td className="exp-num exp-align-right">{formatPercent(eCohort?.fixedMetrics?.macroPrecision)}</td>
                      <td className="exp-align-right">
                        <MetricDelta
                          current={eCohort?.fixedMetrics?.macroPrecision}
                          previous={bCohort?.fixedMetrics?.macroPrecision}
                          direction="higher"
                          unit="rate"
                          metricId="precision"
                          referenceLabel="so với Baseline"
                        />
                      </td>
                      <td className="exp-num exp-align-right" style={{ color: 'var(--exp-slate-500)' }}>
                        —
                      </td>
                    </tr>

                    {/* Fixed Macro Recall on subset */}
                    <tr>
                      <td style={{ fontWeight: 600 }}>
                        Macro Recall (Phân vùng {selectedCohort})
                        <span className="exp-table-subnote">Ở điểm vận hành</span>
                      </td>
                      <td className="exp-num exp-align-right">{formatPercent(bCohort?.fixedMetrics?.macroRecall)}</td>
                      <td className="exp-num exp-align-right">{formatPercent(eCohort?.fixedMetrics?.macroRecall)}</td>
                      <td className="exp-align-right">
                        <MetricDelta
                          current={eCohort?.fixedMetrics?.macroRecall}
                          previous={bCohort?.fixedMetrics?.macroRecall}
                          direction="higher"
                          unit="rate"
                          metricId="recall"
                          referenceLabel="so với Baseline"
                        />
                      </td>
                      <td className="exp-num exp-align-right" style={{ color: 'var(--exp-slate-500)' }}>
                        —
                      </td>
                    </tr>

                    {/* Fixed Macro F1 on subset (STRICT: NOT derived, use cohort.fixedMetrics.macroF1 directly) */}
                    <tr>
                      <td style={{ fontWeight: 600 }}>
                        Macro F1-Score (Phân vùng {selectedCohort})
                        <span className="exp-table-subnote">F1 ở điểm vận hành (không tính lại)</span>
                      </td>
                      <td className="exp-num exp-align-right">{formatPercent(bCohort?.fixedMetrics?.macroF1)}</td>
                      <td className="exp-num exp-align-right">{formatPercent(eCohort?.fixedMetrics?.macroF1)}</td>
                      <td className="exp-align-right">
                        <MetricDelta
                          current={eCohort?.fixedMetrics?.macroF1}
                          previous={bCohort?.fixedMetrics?.macroF1}
                          direction="higher"
                          unit="rate"
                          metricId="f1_macro"
                          referenceLabel="so với Baseline"
                        />
                      </td>
                      <td className="exp-num exp-align-right" style={{ color: 'var(--exp-slate-500)' }}>
                        —
                      </td>
                    </tr>

                    {/* Per-class Hat Precision on subset */}
                    <tr>
                      <td style={{ fontWeight: 600 }}>
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                          <HardHat size={14} color="var(--exp-amber-600)" />
                          Lớp 0: hat &mdash; Precision ({selectedCohort})
                        </span>
                        <span className="exp-table-subnote">Độ chuẩn xác mũ bảo hộ</span>
                      </td>
                      <td className="exp-num exp-align-right">{formatPercent(bCohort?.fixedMetrics?.perClass?.hat?.precision)}</td>
                      <td className="exp-num exp-align-right">{formatPercent(eCohort?.fixedMetrics?.perClass?.hat?.precision)}</td>
                      <td className="exp-align-right">
                        <MetricDelta
                          current={eCohort?.fixedMetrics?.perClass?.hat?.precision}
                          previous={bCohort?.fixedMetrics?.perClass?.hat?.precision}
                          direction="higher"
                          unit="rate"
                          metricId="operating_hat_precision"
                          referenceLabel="so với Baseline"
                        />
                      </td>
                      <td className="exp-num exp-align-right" style={{ color: 'var(--exp-slate-500)' }}>
                        —
                      </td>
                    </tr>

                    {/* Per-class Hat Recall on subset */}
                    <tr>
                      <td style={{ fontWeight: 600 }}>
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                          <HardHat size={14} color="var(--exp-amber-600)" />
                          Lớp 0: hat &mdash; Recall ({selectedCohort})
                        </span>
                        <span className="exp-table-subnote">Độ bao phủ mũ bảo hộ</span>
                      </td>
                      <td className="exp-num exp-align-right">{formatPercent(bCohort?.fixedMetrics?.perClass?.hat?.recall)}</td>
                      <td className="exp-num exp-align-right">{formatPercent(eCohort?.fixedMetrics?.perClass?.hat?.recall)}</td>
                      <td className="exp-align-right">
                        <MetricDelta
                          current={eCohort?.fixedMetrics?.perClass?.hat?.recall}
                          previous={bCohort?.fixedMetrics?.perClass?.hat?.recall}
                          direction="higher"
                          unit="rate"
                          metricId="recall"
                          referenceLabel="so với Baseline"
                        />
                      </td>
                      <td className="exp-num exp-align-right" style={{ color: 'var(--exp-slate-500)' }}>
                        —
                      </td>
                    </tr>

                    {/* Per-class Person Precision on subset */}
                    <tr>
                      <td style={{ fontWeight: 600 }}>
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                          <UserX size={14} color="var(--exp-slate-700)" />
                          Lớp 1: person &mdash; Precision ({selectedCohort})
                        </span>
                        <span className="exp-table-subnote">Độ chuẩn xác người không mũ</span>
                      </td>
                      <td className="exp-num exp-align-right">{formatPercent(bCohort?.fixedMetrics?.perClass?.person?.precision)}</td>
                      <td className="exp-num exp-align-right">{formatPercent(eCohort?.fixedMetrics?.perClass?.person?.precision)}</td>
                      <td className="exp-align-right">
                        <MetricDelta
                          current={eCohort?.fixedMetrics?.perClass?.person?.precision}
                          previous={bCohort?.fixedMetrics?.perClass?.person?.precision}
                          direction="higher"
                          unit="rate"
                          metricId="precision"
                          referenceLabel="so với Baseline"
                        />
                      </td>
                      <td className="exp-num exp-align-right" style={{ color: 'var(--exp-slate-500)' }}>
                        —
                      </td>
                    </tr>

                    {/* Per-class Person Recall on subset */}
                    <tr>
                      <td style={{ fontWeight: 600 }}>
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                          <UserX size={14} color="var(--exp-slate-700)" />
                          Lớp 1: person &mdash; Recall ({selectedCohort})
                        </span>
                        <span className="exp-table-subnote">Độ bao phủ người không mũ</span>
                      </td>
                      <td className="exp-num exp-align-right">{formatPercent(bCohort?.fixedMetrics?.perClass?.person?.recall)}</td>
                      <td className="exp-num exp-align-right">{formatPercent(eCohort?.fixedMetrics?.perClass?.person?.recall)}</td>
                      <td className="exp-align-right">
                        <MetricDelta
                          current={eCohort?.fixedMetrics?.perClass?.person?.recall}
                          previous={bCohort?.fixedMetrics?.perClass?.person?.recall}
                          direction="higher"
                          unit="rate"
                          metricId="operating_person_recall"
                          referenceLabel="so với Baseline"
                        />
                      </td>
                      <td className="exp-num exp-align-right" style={{ color: 'var(--exp-slate-500)' }}>
                        —
                      </td>
                    </tr>

                    {/* Small Objects AP on subset */}
                    <tr>
                      <td style={{ fontWeight: 600 }}>
                        AP Vật thể nhỏ ({selectedCohort})
                        <span className="exp-table-subnote">Diện tích gốc ≤ 32×32 pixel</span>
                      </td>
                      <td className="exp-num exp-align-right">{formatPercent(bCohort?.smallObjects?.ap)}</td>
                      <td className="exp-num exp-align-right">{formatPercent(eCohort?.smallObjects?.ap)}</td>
                      <td className="exp-align-right">
                        <MetricDelta
                          current={eCohort?.smallObjects?.ap}
                          previous={bCohort?.smallObjects?.ap}
                          direction="higher"
                          unit="rate"
                          metricId="small_objects_ap"
                          referenceLabel="so với Baseline"
                        />
                      </td>
                      <td className="exp-num exp-align-right" style={{ color: 'var(--exp-slate-500)' }}>
                        —
                      </td>
                    </tr>
                  </>
                );
              })()}
            </tbody>
          </table>
        </div>
          </div>
        </details>
      </section>

      {/* -----------------------------------------------------------------------
          LAYOUT 4: Collapsible Assessment (Combined only, CLOSED by default)
          Show all rows pass/fail/missing label + colors.
          Group semantics: general, per_class, operation, test.
          Full accepted only when test summary.accepted is true.
          Compute FPS/latency in details not physical camera FPS, no speed comparison.
          ----------------------------------------------------------------------- */}
      {selectedCohort === 'combined' ? (
        <details className="exp-collapsible">
          <summary>
            <span>
              Đánh giá Nghiệm thu Chỉ tiêu ({selectedModel} &middot; {selectedSplit.toUpperCase()})
            </span>
            {expandedRun?.assessment?.summary && (
              <span style={{ fontSize: 12, fontWeight: 600, color: 'var(--exp-slate-500)' }}>
                {expandedRun.assessment.summary.pass}/{expandedRun.assessment.summary.total} tiêu chí đạt
              </span>
            )}
          </summary>
          <div className="exp-collapsible-content">
            {expandedRun?.assessment ? (
              <>
                {/* Summary Status Bar */}
                <div className="exp-assessment-summary">
                  <div className="exp-assessment-stats">
                    <span className="exp-assessment-stat-item">
                      <strong>Tổng điều kiện:</strong> {expandedRun.assessment.summary.total}
                    </span>
                    <span className="exp-assessment-stat-item" style={{ color: 'var(--exp-pass-text)' }}>
                      <CheckCircle size={14} />
                      <strong>Đạt:</strong> {expandedRun.assessment.summary.pass}
                    </span>
                    <span className="exp-assessment-stat-item" style={{ color: 'var(--exp-fail-text)' }}>
                      <XCircle size={14} />
                      <strong>Chưa đạt:</strong> {expandedRun.assessment.summary.fail}
                    </span>
                    <span className="exp-assessment-stat-item" style={{ color: 'var(--exp-missing-text)' }}>
                      <Clock size={14} />
                      <strong>Thiếu/chờ:</strong> {expandedRun.assessment.summary.missing}
                    </span>
                  </div>

                  {/* Verdict badge (Full accepted only if test split and summary.accepted is true) */}
                  <div>
                    {selectedSplit === 'test' ? (
                      expandedRun.assessment.summary.accepted ? (
                        <span className="exp-badge exp-badge-pass" style={{ fontSize: 12.5, padding: '4px 10px' }}>
                          <CheckCircle size={14} />
                          <strong>ĐẠT NGHIỆM THU TẬP TEST</strong>
                        </span>
                      ) : (
                        <span className="exp-badge exp-badge-fail" style={{ fontSize: 12.5, padding: '4px 10px' }}>
                          <XCircle size={14} />
                          <strong>CHƯA ĐẠT NGHIỆM THU TẬP TEST</strong>
                        </span>
                      )
                    ) : (
                      <span className="exp-badge exp-badge-pending" style={{ fontSize: 12.5, padding: '4px 10px' }}>
                        <Info size={14} />
                        <strong>ĐÁNH GIÁ TẬP VAL (Hiệu chuẩn nội bộ)</strong>
                      </span>
                    )}
                  </div>
                </div>

                {/* Split notice note */}
                <p style={{ margin: 0, fontSize: 12, color: 'var(--exp-slate-500)' }}>
                  {selectedSplit === 'test'
                    ? '* Kết luận nghiệm thu chính thức căn cứ trên tập Test toàn bộ (Combined Test).'
                    : '* Tập Val dùng để theo dõi quá trình huấn luyện và chọn ngưỡng tin cậy; quyết định nghiệm thu mô hình dựa trên tập Test.'}
                </p>

                {/* Grouped Assessment Rows */}
                <div className="exp-table-scroll" tabIndex={0} aria-label="Bảng chi tiết các tiêu chí nghiệm thu">
                  <table className="exp-table">
                    <thead>
                      <tr>
                        <th style={{ width: '30%' }}>Tiêu chí nghiệm thu</th>
                        <th style={{ width: '16%' }} className="exp-align-right">Giá trị đo đạc</th>
                        <th style={{ width: '16%' }} className="exp-align-right">Mục tiêu yêu cầu</th>
                        <th style={{ width: '14%' }} className="exp-align-center">Trạng thái</th>
                        <th style={{ width: '24%' }}>Chi tiết kỹ thuật</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(['general', 'per_class', 'operation', 'test'] as const).map((groupKey) => {
                        const rows = expandedRun.assessment?.rows.filter((r) => r.group === groupKey) || [];
                        if (rows.length === 0) return null;

                        const groupLabels: Record<string, string> = {
                          general: 'Tiêu chí chung',
                          per_class: 'Tiêu chí theo lớp',
                          operation: 'Điểm vận hành',
                          test: 'Nghiệm thu tập Test',
                        };

                        return (
                          <React.Fragment key={groupKey}>
                            <tr>
                              <td colSpan={5} className="exp-table-group-header">
                                {groupLabels[groupKey] || groupKey}
                              </td>
                            </tr>
                            {rows.map((row) => (
                              <tr key={row.id}>
                                <td style={{ fontWeight: 600 }}>{row.label}</td>
                                <td className="exp-num exp-align-right">
                                  {formatAssessmentValue(row.value, row.unit)}
                                </td>
                                <td className="exp-num exp-align-right" style={{ color: 'var(--exp-slate-500)' }}>
                                  {row.target}
                                </td>
                                <td className="exp-align-center">
                                  {row.status === 'pass' && (
                                    <span className="exp-badge exp-badge-pass">
                                      <CheckCircle size={11} /> Đạt
                                    </span>
                                  )}
                                  {row.status === 'fail' && (
                                    <span className="exp-badge exp-badge-fail">
                                      <XCircle size={11} /> Chưa đạt
                                    </span>
                                  )}
                                  {row.status === 'missing' && (
                                    <span className="exp-badge exp-badge-neutral">
                                      <Clock size={11} /> Thiếu số liệu
                                    </span>
                                  )}
                                </td>
                                <td style={{ fontSize: 12, color: 'var(--exp-slate-700)' }}>
                                  {row.detail || '—'}
                                </td>
                              </tr>
                            ))}
                          </React.Fragment>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </>
            ) : (
              <div className="exp-notice exp-notice-amber">
                <Clock size={16} style={{ flexShrink: 0 }} />
                <span>
                  Chưa ghi nhận bảng đánh giá chi tiết (assessment) cho lượt chạy {selectedModel} ({selectedSplit}).
                  Hệ thống giữ trạng thái chờ đo kiểm, không tự ý suy diễn hoặc kết luận mô hình không đạt.
                </span>
              </div>
            )}

            {/* Inference Latency & Compute FPS Details (Explicit: Compute only, not camera FPS) */}
            <div style={{ marginTop: 4, padding: '12px 14px', backgroundColor: 'var(--exp-slate-50)', border: '1px solid var(--exp-slate-200)', borderLeft: '4px solid var(--exp-amber-600)', borderRadius: 6 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 6 }}>
                <Activity size={15} color="var(--exp-amber-600)" />
                <strong style={{ fontSize: 13, color: 'var(--exp-slate-900)' }}>
                  Thông số suy luận máy chủ (Compute Benchmark Latency &amp; FPS)
                </strong>
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 200px), 1fr))', gap: 10, fontSize: 12.5 }}>
                <div>
                  <span style={{ color: 'var(--exp-slate-500)', display: 'block' }}>Baseline Latency / FPS:</span>
                  <span className="exp-num" style={{ fontWeight: 700 }}>
                    {baselineRun?.aggregate?.latencyMs ? `${baselineRun.aggregate.latencyMs.toFixed(1)} ms` : '—'} &middot;{' '}
                    {baselineRun?.aggregate?.fps ? `${baselineRun.aggregate.fps.toFixed(1)} FPS` : '—'}
                  </span>
                </div>
                <div>
                  <span style={{ color: 'var(--exp-slate-500)', display: 'block' }}>Expanded Latency / FPS:</span>
                  <span className="exp-num" style={{ fontWeight: 700 }}>
                    {expandedRun?.aggregate?.latencyMs ? `${expandedRun.aggregate.latencyMs.toFixed(1)} ms` : '—'} &middot;{' '}
                    {expandedRun?.aggregate?.fps ? `${expandedRun.aggregate.fps.toFixed(1)} FPS` : '—'}
                  </span>
                </div>
              </div>
              <p style={{ margin: '6px 0 0', fontSize: 11.5, color: 'var(--exp-slate-500)', lineHeight: 1.4 }}>
                <strong>Lưu ý:</strong> Tốc độ suy luận trong môi trường benchmark máy chủ, không phải FPS luồng camera vật lý.
              </p>
            </div>
          </div>
        </details>
      ) : (
        <div className="exp-notice exp-notice-info">
          <Layers size={16} style={{ flexShrink: 0 }} />
          <span>
            Bảng đánh giá nghiệm thu chi tiết chỉ áp dụng trên toàn bộ tập hợp nhất v4 (Combined).
            Để xem trạng thái nghiệm thu, vui lòng chọn phân vùng <strong>Tập hợp nhất v4</strong>.
          </span>
        </div>
      )}

        </div>
      </details>

      {/* -----------------------------------------------------------------------
          LAYOUT 5: Limitations, Provenance Manifest, Checkpoint Hashes & Report Downloads
          Strict allowlist /^\/api\/expansion\/reports\/(docx|csv|json|md)$/
          Explain '+1000 ảnh chưa đồng nghĩa đạt mục tiêu'.
          Hashes & Limitations in keyboard-accessible details closed by default.
          Download links kept directly outside collapsed area.
          ----------------------------------------------------------------------- */}
      <section className="exp-card" aria-label="Nguồn gốc dữ liệu, giới hạn và báo cáo xuất bản">
        <div className="exp-card-header">
          <div className="exp-card-title-group">
            <h3 className="exp-card-title">
              <FileText size={16} color="var(--exp-amber-600)" />
              <span>Nguồn gốc thực nghiệm &amp; Báo cáo</span>
            </h3>
          </div>
        </div>

        {/* Provenance Hashes & Limitations in Collapsible Details (closed by default) */}
        <details className="exp-collapsible" aria-label="Mã băm kiểm toán và giới hạn thực nghiệm">
          <summary>
            <span>Mã băm kiểm toán (Provenance) &amp; Giới hạn kỹ thuật</span>
            <span style={{ fontSize: 12, fontWeight: 600, color: 'var(--exp-slate-500)' }}>
              {data?.dataset?.auditState || 'Xem chi tiết'}
            </span>
          </summary>
          <div className="exp-collapsible-content">
            {/* Provenance & Hashes Grid */}
            <div className="exp-provenance-grid">
              {/* Manifest SHA */}
              <div className="exp-provenance-card">
                <span className="exp-provenance-title">Mã băm Manifest dữ liệu (v4)</span>
                <span className="exp-provenance-val">
                  {data?.dataset?.manifestSha || 'Chưa ghi nhận'}
                </span>
              </div>

              {/* Audit State */}
              <div className="exp-provenance-card">
                <span className="exp-provenance-title">Trạng thái kiểm toán</span>
                <span className="exp-provenance-val" style={{ fontWeight: 600 }}>
                  {data?.dataset?.auditState || 'Chưa kiểm toán'}
                </span>
              </div>

              {/* Baseline Checkpoint SHA */}
              <div className="exp-provenance-card">
                <span className="exp-provenance-title">Checkpoint Baseline ({selectedModel})</span>
                <span className="exp-provenance-val">
                  {baselineRun?.checkpointSha256 || 'Chưa có thông tin'}
                </span>
              </div>

              {/* Expanded Checkpoint SHA */}
              <div className="exp-provenance-card">
                <span className="exp-provenance-title">Checkpoint Expanded ({selectedModel})</span>
                <span className="exp-provenance-val">
                  {expandedRun?.checkpointSha256 || 'Chưa có thông tin'}
                </span>
              </div>
            </div>

            {/* Dataset & Experiment Limitations */}
            <div>
              <h4 style={{ fontSize: 13, fontWeight: 700, margin: '0 0 8px', color: 'var(--exp-slate-900)' }}>
                Giới hạn thực nghiệm &amp; Lưu ý kỹ thuật:
              </h4>
              <ul className="exp-limits-list">
                <li>
                  <strong>Bổ sung ảnh mới chưa đồng nghĩa đạt mục tiêu:</strong> Dữ liệu thực tế bao phủ thêm bối cảnh phức tạp
                  nhưng có thể làm tăng độ khó kiểm thử. Mọi kết luận chất lượng căn cứ trên kết quả đo đạc thực tế tập Test.
                </li>
                {data?.limitations?.map((item, idx) => (
                  <li key={`lim-${idx}`}>{item}</li>
                ))}
                {data?.dataset?.limits?.map((item, idx) => (
                  <li key={`dlim-${idx}`}>{item}</li>
                ))}
              </ul>
            </div>
          </div>
        </details>

        {/* Download Reports (Strict relative allowlist - outside collapsed area) */}
        <div>
          <h4 style={{ fontSize: 13, fontWeight: 700, margin: '0 0 8px', color: 'var(--exp-slate-900)' }}>
            Tải báo cáo kiểm chuẩn xuất bản:
          </h4>
          {validReports.length > 0 ? (
            <div className="exp-downloads-bar">
              {validReports.map((report) => (
                <a
                  key={report.url}
                  href={report.url}
                  download
                  className="exp-link-btn"
                  title={`Tải xuống ${report.label}`}
                >
                  <Download size={14} />
                  <span>{report.label}</span>
                </a>
              ))}
            </div>
          ) : (
            <p style={{ margin: 0, fontSize: 12.5, color: 'var(--exp-slate-500)' }}>
              Chưa có báo cáo xuất bản sẵn sàng để tải xuống từ máy chủ (chờ hoàn tất nghiệm thu).
            </p>
          )}
        </div>
      </section>
    </div>
  );
};

export default ExpansionReport;
