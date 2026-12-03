import React from 'react';
import {
  computeMetricDelta,
  isSafeFinite,
  DeltaUnit,
  MetricDirection,
} from '../utils/metricDelta';
import './metric-delta.css';

export interface MetricDeltaProps {
  current: number | null | undefined;
  previous?: number | null | undefined;
  direction?: MetricDirection;
  unit?: DeltaUnit;
  metricId?: string;
  showLabel?: boolean;
  showArrow?: boolean;
  decimals?: number;
  referenceLabel?: string;
  suppressDelta?: boolean;
  suppressReason?: string;
  compactSuppress?: boolean;
  hideUnavailable?: boolean;
  className?: string;
}

export const MetricDelta: React.FC<MetricDeltaProps> = ({
  current,
  previous,
  direction,
  unit = 'rate',
  metricId,
  showLabel = false,
  showArrow = true,
  decimals = 2,
  referenceLabel,
  suppressDelta = false,
  suppressReason,
  compactSuppress = true,
  hideUnavailable = false,
  className = '',
}) => {
  // If suppressed due to hardware/timing mismatch or condition disparity
  if (suppressDelta && isSafeFinite(current) && isSafeFinite(previous)) {
    const tip = suppressReason || 'khác/chưa rõ điều kiện, chỉ tham khảo';
    const displayLabel = compactSuppress
      ? (suppressReason && suppressReason.length <= 16 ? suppressReason : 'Tham khảo')
      : (suppressReason || 'khác/chưa rõ điều kiện, chỉ tham khảo');
    return (
      <span
        className={`md-badge md-suppressed ${className}`}
        title={tip}
        aria-label={`Không so sánh tốc độ: ${tip}`}
        role="status"
      >
        <span className="md-value">{displayLabel}</span>
      </span>
    );
  }

  const result = computeMetricDelta(current, previous, {
    direction,
    unit,
    decimals,
    metricId,
    referenceLabel,
  });

  // If missing baseline and requested to hide
  if (result.status === 'unavailable' && hideUnavailable) {
    return null;
  }

  return (
    <span
      className={`md-badge md-${result.status} ${className}`}
      title={result.title}
      aria-label={result.ariaLabel}
      role="status"
    >
      {showArrow && result.arrow !== '—' && (
        <span className="md-arrow" aria-hidden="true">
          {result.arrow}
        </span>
      )}
      <span className="md-value">{result.formattedDelta}</span>
      {showLabel && result.status !== 'unavailable' && (
        <span className="md-label">({result.labelVi})</span>
      )}
    </span>
  );
};

export default MetricDelta;
