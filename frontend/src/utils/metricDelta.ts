/**
 * Metric Delta & Evaluation Pure Helpers
 *
 * Provides unambiguous, accessible comparison utilities across training epochs,
 * experimental runs, and model benchmarks.
 *
 * Rules:
 * - Green (#15803d) for improvement, Red (#b91c1c) for regression, Neutral (#64748b) for tie/missing.
 * - Rate difference is percentage points (x100), not relative percent.
 * - At least 2 decimals for pp, avoiding pseudo-improvements with +0.00 (rounded-zero neutral).
 * - Vietnamese labels: 'Tốt hơn', 'Kém hơn', 'Không đổi', 'Chưa có mốc so'.
 * - Safe against null, undefined, NaN, Infinite, zero division.
 */

export type DeltaUnit = 'rate' | 'number' | 'ms' | 'fps' | 'pp' | 'percent';

export type MetricDirection = 'higher' | 'lower';

export type DeltaStatus = 'better' | 'worse' | 'neutral' | 'unavailable';

export interface ComputeMetricDeltaOptions {
  direction?: MetricDirection;
  unit?: DeltaUnit;
  decimals?: number;
  metricId?: string;
  referenceLabel?: string;
}

export interface MetricDeltaResult {
  status: DeltaStatus;
  delta: number | null;
  rawDelta: number | null;
  formattedDelta: string;
  arrow: string;
  sign: string;
  labelVi: string;
  colorHex: string;
  ariaLabel: string;
  title: string;
}

/**
 * Checks if a value is a valid, finite number (not null, undefined, NaN, Infinity).
 */
export function isSafeFinite(val: unknown): val is number {
  return typeof val === 'number' && Number.isFinite(val) && !Number.isNaN(val);
}

/**
 * Missing-safe harmonic mean F1 calculator from Precision and Recall.
 * Returns null if inputs are missing, invalid, or negative.
 * Returns 0 if precision + recall is 0 (safely avoiding 0/0 division).
 */
export function calculateF1(
  precision: number | null | undefined,
  recall: number | null | undefined
): number | null {
  if (!isSafeFinite(precision) || !isSafeFinite(recall)) {
    return null;
  }
  if (precision < 0 || recall < 0 || precision > 1 || recall > 1) {
    return null;
  }
  const sum = precision + recall;
  if (sum <= 0) {
    return 0;
  }
  const f1 = (2 * precision * recall) / sum;
  return isSafeFinite(f1) ? f1 : null;
}

/**
 * Returns the intended optimization direction for known metric IDs.
 * Lower is better: latency, loss, cross_confusion, val_test_gap.
 * Higher is better: precision, recall, f1, mAP, fps.
 * Unknown metric ID: returns undefined (no guessed direction).
 */
export function getMetricDirection(metricId?: string | null): MetricDirection | undefined {
  if (!metricId || typeof metricId !== 'string') return undefined;
  const clean = metricId.trim().toLowerCase();
  if (clean === 'valtrainlossgap' || clean === 'val_train_loss_gap' || clean === 'support') return undefined;

  const lower = new Set(['latency', 'latencyms', 'trainloss', 'valloss', 'train_box_loss', 'val_box_loss', 'cross_confusion', 'val_test_gap']);
  const higher = new Set([
    'precision', 'recall', 'f1', 'f1_macro', 'map50', 'map5095', 'fps', 'compute_fps', 'camera_fps', 'small_objects_ap',
    'hardhat_precision', 'hardhat_recall', 'hardhat_f1', 'nohelmet_precision', 'nohelmet_recall', 'nohelmet_f1',
    'operating_person_recall', 'operating_person_precision', 'operating_hat_recall', 'operating_hat_precision',
  ]);
  if (lower.has(clean)) return 'lower';
  if (higher.has(clean)) return 'higher';

  return undefined;
}

/**
 * Formats a delta number into a signed string with the appropriate unit.
 * Uses at least 2 decimal places for percentage points (pp).
 */
export function formatDelta(
  delta: number | null | undefined,
  unit: DeltaUnit = 'rate',
  decimals: number = 2
): string {
  if (!isSafeFinite(delta)) {
    return '—';
  }

  const isRate = unit === 'rate' || unit === 'pp' || unit === 'percent';
  const effectiveDecimals = isRate ? Math.max(2, decimals) : decimals;

  const rounded = Number(delta.toFixed(effectiveDecimals));
  const isZero = Math.abs(rounded) === 0;

  let unitSuffix = '';
  switch (unit) {
    case 'rate':
    case 'pp':
    case 'percent':
      unitSuffix = '%';
      break;
    case 'ms':
      unitSuffix = ' ms';
      break;
    case 'fps':
      unitSuffix = ' FPS';
      break;
    case 'number':
    default:
      unitSuffix = '';
      break;
  }

  if (isZero) {
    return `0.${'0'.repeat(effectiveDecimals)}${unitSuffix}`;
  }

  const sign = rounded > 0 ? '+' : '';
  return `${sign}${rounded.toFixed(effectiveDecimals)}${unitSuffix}`;
}

/**
 * Pure computation of metric delta, status, color, and accessibility metadata.
 */
export function computeMetricDelta(
  current: number | null | undefined,
  previous: number | null | undefined,
  options?: ComputeMetricDeltaOptions
): MetricDeltaResult {
  const isCurrentValid = isSafeFinite(current);
  const isPreviousValid = isSafeFinite(previous);
  const unknownDirection = Boolean(options?.metricId && !options.direction && !getMetricDirection(options.metricId));

  // When either value is missing, return unavailable result
  if (!isCurrentValid || !isPreviousValid || unknownDirection) {
    return {
      status: 'unavailable',
      delta: null,
      rawDelta: null,
      formattedDelta: '—',
      arrow: '—',
      sign: '',
      labelVi: 'Chưa có mốc so',
      colorHex: '#64748b',
      ariaLabel: 'Chưa có mốc so sánh',
      title: 'Chưa có mốc đo đối chứng phù hợp',
    };
  }

  const unit: DeltaUnit = options?.unit ?? 'rate';
  const isRate = unit === 'rate' || unit === 'pp' || unit === 'percent';
  const effectiveDecimals = isRate
    ? Math.max(2, options?.decimals ?? 2)
    : (options?.decimals ?? 2);

  // Percentage points diff (x100) for rate/percent, otherwise raw delta
  const rawDiff = current - previous;
  const deltaValue = isRate ? rawDiff * 100 : rawDiff;

  // Rounding threshold to avoid +0.00 pseudo-improvements
  const threshold = Math.pow(10, -effectiveDecimals) / 2;
  const roundedVal = Number(deltaValue.toFixed(effectiveDecimals));
  const isZero = Math.abs(deltaValue) < threshold || Math.abs(roundedVal) === 0;

  const formatted = formatDelta(deltaValue, unit, effectiveDecimals);
  const refText = options?.referenceLabel ? ` ${options.referenceLabel}` : '';

  if (isZero) {
    return {
      status: 'neutral',
      delta: 0,
      rawDelta: 0,
      formattedDelta: formatted,
      arrow: '→',
      sign: '',
      labelVi: 'Không đổi',
      colorHex: '#64748b',
      ariaLabel: `Không đổi${refText} (${formatted})`,
      title: `Hiện tại: ${current.toFixed(effectiveDecimals)}, Trước: ${previous.toFixed(effectiveDecimals)}. Không đổi (${formatted})${isRate ? "; chênh lệch tính theo điểm phần trăm" : ""}`,
    };
  }

  // Determine direction
  const direction: MetricDirection =
    options?.direction ??
    (options?.metricId ? getMetricDirection(options.metricId) : undefined) ??
    'higher';

  const isPositive = deltaValue > 0;
  const arrow = isPositive ? '↑' : '↓';
  const sign = isPositive ? '+' : '-';

  // Evaluate whether change is better or worse
  let isBetter = false;
  if (direction === 'higher') {
    isBetter = isPositive;
  } else {
    // direction === 'lower'
    isBetter = !isPositive;
  }

  const status: DeltaStatus = isBetter ? 'better' : 'worse';
  const labelVi = isBetter ? 'Tốt hơn' : 'Kém hơn';
  const colorHex = isBetter ? '#15803d' : '#b91c1c';

  const actionText = isPositive ? 'Tăng' : 'Giảm';
  const unitName = isRate ? 'điểm phần trăm' : unit === 'ms' ? 'mili-giây' : unit === 'fps' ? 'khung hình/giây' : 'đơn vị';
  const ariaLabel = `${actionText} ${Math.abs(deltaValue).toFixed(effectiveDecimals)} ${unitName}, ${labelVi}${refText}`;
  const title = `Hiện tại: ${current}, Trước: ${previous}. ${actionText} ${formatted} (${labelVi}${refText})${isRate ? "; chênh lệch tính theo điểm phần trăm" : ""}`;

  return {
    status,
    delta: deltaValue,
    rawDelta: rawDiff,
    formattedDelta: formatted,
    arrow,
    sign,
    labelVi,
    colorHex,
    ariaLabel,
    title,
  };
}

/**
 * Checks whether hardware environment and timing methods match closely enough
 * to permit fair inference speed (FPS / Latency) comparison.
 */
export function canCompareSpeed(
  envA?: { hardware?: string; timingMethod?: string; imgsz?: number; batch?: number } | null,
  envB?: { hardware?: string; timingMethod?: string; imgsz?: number; batch?: number } | null
): boolean {
  if (!envA || !envB) return false;
  if (!envA.hardware || !envB.hardware) return false;

  const hwA = envA.hardware.trim().toLowerCase();
  const hwB = envB.hardware.trim().toLowerCase();
  if (hwA !== hwB) return false;

  if (!envA.timingMethod?.trim() || !envB.timingMethod?.trim()) return false;
  if (envA.timingMethod && envB.timingMethod) {
    const tmA = envA.timingMethod.trim().toLowerCase();
    const tmB = envB.timingMethod.trim().toLowerCase();
    if (tmA !== tmB) return false;
  }

  if (envA.imgsz !== undefined && envB.imgsz !== undefined && envA.imgsz !== envB.imgsz) {
    return false;
  }

  if (envA.batch !== undefined && envB.batch !== undefined && envA.batch !== envB.batch) {
    return false;
  }

  return true;
}

/**
 * Quick status helper for external probes.
 */
export function getDeltaStatus(
  current: number | null | undefined,
  previous: number | null | undefined,
  direction: MetricDirection = 'higher',
  unit: DeltaUnit = 'rate',
  decimals: number = 2
): DeltaStatus {
  return computeMetricDelta(current, previous, { direction, unit, decimals }).status;
}
