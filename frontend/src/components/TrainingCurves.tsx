import { useMemo, useState } from 'react';
import type { EpochPoint, ImportedRun } from '../types/experiments';

type Metric = 'trainLoss' | 'valLoss' | 'map50';
type ChartTab = 'loss' | 'map50';

interface Series {
  id: string;
  label: string;
  color: string;
  dashed?: boolean;
  points: EpochPoint[];
  metric: Metric;
}

function InteractivePlot({
  title,
  series,
  rate = false,
}: {
  title: string;
  series: Series[];
  rate?: boolean;
}) {
  const [hiddenIds, setHiddenIds] = useState<Record<string, boolean>>({});
  const [activeEpoch, setActiveEpoch] = useState<number | null>(null);
  const [tooltipPos, setTooltipPos] = useState<{ left: number; top: number; flipLeft: boolean } | null>(null);

  const visibleSeries = useMemo(
    () => series.filter((s) => !hiddenIds[s.id] && s.points.some((p) => p[s.metric] != null)),
    [series, hiddenIds]
  );

  const allMeasured = useMemo(
    () =>
      visibleSeries.flatMap((s) =>
        s.points
          .filter((p) => p[s.metric] != null)
          .map((p) => ({ epoch: p.epoch, value: p[s.metric] as number }))
      ),
    [visibleSeries]
  );

  const allEpochs = useMemo(() => {
    const set = new Set<number>();
    series.forEach((s) => s.points.forEach((p) => { if (p[s.metric] != null) set.add(p.epoch); }));
    return Array.from(set).sort((a, b) => a - b);
  }, [series]);

  if (!series.some((s) => s.points.some((p) => p[s.metric] != null))) {
    return <div className="curve-empty">{title}: chưa có số liệu.</div>;
  }

  const width = 920;
  const height = 258;
  const padL = 58;
  const padR = 20;
  const padT = 16;
  const padB = 42;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const minEpoch = allEpochs.length ? allEpochs[0] : 1;
  const maxEpoch = allEpochs.length ? allEpochs[allEpochs.length - 1] : 100;

  let minY = allMeasured.length ? Math.min(...allMeasured.map((m) => m.value)) : 0;
  let maxY = allMeasured.length ? Math.max(...allMeasured.map((m) => m.value)) : 1;
  const span = Math.max(0.01, maxY - minY);
  minY = Math.max(0, minY - span * 0.12);
  maxY = rate ? Math.min(1, maxY + span * 0.08) : maxY + span * 0.12;
  if (maxY <= minY) maxY = minY + 0.1;

  const x = (epoch: number) =>
    padL + ((epoch - minEpoch) / Math.max(1, maxEpoch - minEpoch)) * plotW;
  const y = (value: number) =>
    padT + plotH - ((value - minY) / Math.max(1e-6, maxY - minY)) * plotH;

  const format = (value: number) =>
    rate ? `${(value * 100).toFixed(1)}%` : value.toFixed(3);

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => minY + t * (maxY - minY));
  const xTickCount = 5;
  const xTicks = Array.from({ length: xTickCount + 1 }, (_, idx) =>
    Math.round(minEpoch + (idx / xTickCount) * (maxEpoch - minEpoch))
  );

  const toggleSeries = (id: string) => {
    setHiddenIds((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const handlePointer = (clientX: number, clientY: number, svgEl: SVGSVGElement) => {
    if (!allEpochs.length) return;
    const ctm = svgEl.getScreenCTM();
    let svgX: number;
    if (ctm) {
      const pt = svgEl.createSVGPoint();
      pt.x = clientX;
      pt.y = clientY;
      svgX = pt.matrixTransform(ctm.inverse()).x;
    } else {
      const rect = svgEl.getBoundingClientRect();
      if (rect.width <= 0) return;
      svgX = ((clientX - rect.left) / rect.width) * width;
    }
    const ratio = Math.max(0, Math.min(1, (svgX - padL) / plotW));
    const targetEpoch = minEpoch + ratio * (maxEpoch - minEpoch);
    let nearest = allEpochs[0];
    let bestDist = Math.abs(nearest - targetEpoch);
    for (const ep of allEpochs) {
      const dist = Math.abs(ep - targetEpoch);
      if (dist < bestDist) {
        bestDist = dist;
        nearest = ep;
      }
    }
    setActiveEpoch(nearest);

    const box = svgEl.parentElement;
    if (box && ctm) {
      const boxRect = box.getBoundingClientRect();
      const snappedPt = svgEl.createSVGPoint();
      snappedPt.x = x(nearest);
      snappedPt.y = padT;
      const screenPt = snappedPt.matrixTransform(ctm);
      const zoomScale = boxRect.width / Math.max(1, box.clientWidth);
      const localLeft = (screenPt.x - boxRect.left) / Math.max(0.1, zoomScale);
      const localTop = Math.max(8, Math.min(box.clientHeight - 96, (clientY - boxRect.top) / Math.max(0.1, zoomScale) - 24));
      setTooltipPos({
        left: localLeft,
        top: localTop,
        flipLeft: x(nearest) > width * 0.68,
      });
    }
  };

  const displayEpoch = activeEpoch ?? maxEpoch;

  return (
    <div className="tc-interactive-wrap">
      {/* Interactive Legend Toggles + Live Readout */}
      <div className="tc-top-bar">
        <div className="tc-legend-pills" role="group" aria-label="Bật tắt đường biểu diễn">
          {series
            .filter((s) => s.points.some((p) => p[s.metric] != null))
            .map((s) => {
              const isHidden = Boolean(hiddenIds[s.id]);
              return (
                <button
                  key={s.id}
                  type="button"
                  className={`tc-legend-btn ${isHidden ? 'is-off' : 'is-on'}`}
                  onClick={() => toggleSeries(s.id)}
                  aria-pressed={!isHidden}
                >
                  <span
                    className="tc-legend-swatch"
                    style={{
                      background: s.dashed ? 'transparent' : s.color,
                      borderTop: s.dashed ? `2.5px dashed ${s.color}` : 'none',
                      height: s.dashed ? 0 : 8,
                    }}
                  />
                  <span>{s.label}</span>
                </button>
              );
            })}
        </div>

        <div className="tc-readout mono">
          <strong>Epoch {displayEpoch}</strong>
          {visibleSeries.map((s) => {
            const pt = s.points.find((p) => p.epoch === displayEpoch);
            const val = pt?.[s.metric];
            return (
              <span key={s.id} className="tc-readout-item" style={{ color: s.color }}>
                {s.label}: {val != null ? format(val) : '—'}
              </span>
            );
          })}
        </div>
      </div>

      {/* Compact Chart Box with Floating Crosshair Tooltip */}
      <div className="tc-svg-box" style={{ position: 'relative' }}>
        {activeEpoch !== null && tooltipPos && visibleSeries.length > 0 && (
          <div
            className="tc-floating-tooltip mono"
            style={{
              left: `${tooltipPos.left}px`,
              top: `${tooltipPos.top}px`,
              transform: tooltipPos.flipLeft ? 'translateX(calc(-100% - 12px))' : 'translateX(12px)',
            }}
          >
            <div className="tc-tooltip-head">Epoch {activeEpoch}</div>
            {visibleSeries.map((s) => {
              const pt = s.points.find((p) => p.epoch === activeEpoch);
              const val = pt?.[s.metric];
              return (
                <div key={s.id} className="tc-tooltip-row">
                  <span className="tc-tooltip-dot" style={{ background: s.color }} />
                  <span className="tc-tooltip-name">{s.label}</span>
                  <strong>{val != null ? format(val) : '—'}</strong>
                </div>
              );
            })}
          </div>
        )}
        <svg
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label={title}
          onMouseMove={(e) => handlePointer(e.clientX, e.clientY, e.currentTarget)}
          onClick={(e) => handlePointer(e.clientX, e.clientY, e.currentTarget)}
          onMouseLeave={() => {
            setActiveEpoch(null);
            setTooltipPos(null);
          }}
          style={{ cursor: 'crosshair' }}
        >
          {/* Horizontal grid lines */}
          {yTicks.map((val, i) => (
            <g key={i}>
              <line
                x1={padL}
                x2={width - padR}
                y1={y(val)}
                y2={y(val)}
                stroke="#e2e8f0"
                strokeDasharray={i === 0 ? undefined : '3 3'}
              />
              <text
                x={padL - 10}
                y={y(val) + 4}
                textAnchor="end"
                fontSize="11.5"
                fill="#64748b"
                fontFamily="var(--font-mono)"
              >
                {format(val)}
              </text>
            </g>
          ))}

          {/* X-axis epoch ticks */}
          {xTicks.map((ep, i) => (
            <text
              key={`${ep}-${i}`}
              x={x(ep)}
              y={height - 14}
              textAnchor="middle"
              fontSize="11.5"
              fill="#64748b"
              fontFamily="var(--font-mono)"
            >
              {ep}
            </text>
          ))}

          {/* Active epoch vertical crosshair */}
          {activeEpoch !== null && (
            <line
              x1={x(activeEpoch)}
              x2={x(activeEpoch)}
              y1={padT}
              y2={padT + plotH}
              stroke="#94a3b8"
              strokeWidth="1.2"
              strokeDasharray="4 4"
            />
          )}

          {/* Data curves */}
          {visibleSeries.map((s) => {
            let drawing = false;
            const path = s.points
              .map((p) => {
                const value = p[s.metric];
                if (value == null) {
                  drawing = false;
                  return '';
                }
                const segment = `${drawing ? 'L' : 'M'}${x(p.epoch).toFixed(1)},${y(value).toFixed(1)}`;
                drawing = true;
                return segment;
              })
              .join(' ');

            const activePt = s.points.find((p) => p.epoch === displayEpoch);
            const activeVal = activePt?.[s.metric];

            return (
              <g key={s.id}>
                <path
                  d={path}
                  fill="none"
                  stroke={s.color}
                  strokeWidth="2.4"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeDasharray={s.dashed ? '6 4' : undefined}
                />
                {activeVal != null && (
                  <circle
                    cx={x(displayEpoch)}
                    cy={y(activeVal)}
                    r="4.5"
                    fill="#ffffff"
                    stroke={s.color}
                    strokeWidth="2.5"
                  />
                )}
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}

export function TrainingCurves({
  first,
  second,
}: {
  first: ImportedRun | null;
  second: ImportedRun | null;
}) {
  const [activeTab, setActiveTab] = useState<ChartTab>('map50');

  const losses: Series[] = [];
  const maps: Series[] = [];
  for (const [run, trainColor, valColor] of [
    [first, '#d97706', '#f59e0b'],
    [second, '#2563eb', '#60a5fa'],
  ] as const) {
    if (!run?.history?.length) continue;
    losses.push({
      id: `${run.model}-train`,
      label: `${run.model} train`,
      color: trainColor,
      points: run.history,
      metric: 'trainLoss',
    });
    losses.push({
      id: `${run.model}-val`,
      label: `${run.model} val`,
      color: valColor,
      dashed: true,
      points: run.history,
      metric: 'valLoss',
    });
    maps.push({
      id: `${run.model}-map50`,
      label: run.model,
      color: trainColor,
      points: run.history,
      metric: 'map50',
    });
  }

  const hasMeasurements = [...losses, ...maps].some((s) =>
    s.points.some((p) => p[s.metric] != null)
  );
  if (!hasMeasurements) {
    return (
      <p className="curve-empty">
        Chưa có giá trị lịch sử epoch. Nhập trường history với trainLoss, valLoss hoặc map50 để xem biểu đồ.
      </p>
    );
  }

  return (
    <div className="tc-container">
      <div className="tc-header-tabs">
        <div className="ws-source-segmented" role="tablist" aria-label="Chọn biểu đồ">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'map50'}
            className={`ws-seg-btn ${activeTab === 'map50' ? 'is-active' : ''}`}
            onClick={() => setActiveTab('map50')}
          >
            mAP@0.50 theo epoch
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'loss'}
            className={`ws-seg-btn ${activeTab === 'loss' ? 'is-active' : ''}`}
            onClick={() => setActiveTab('loss')}
          >
            Loss theo epoch
          </button>
        </div>
        <span className="tc-hint">Di chuột hoặc bấm lên biểu đồ để xem chi tiết từng epoch · Bấm nhãn để ẩn/hiện đường</span>
      </div>

      {activeTab === 'map50' ? (
        <InteractivePlot title="mAP@0.50 theo epoch" series={maps} rate />
      ) : (
        <InteractivePlot title="Loss theo epoch" series={losses} />
      )}
    </div>
  );
}
