import { AlertTriangle, CheckCircle2, RotateCcw, Sliders } from 'lucide-react';
import React, { useState } from 'react';

export const InteractiveIoU: React.FC = () => {
  // Box A is fixed at (40, 35) with size 150x150 in a 380x260 canvas
  const boxA = { x: 40, y: 35, w: 150, h: 150 };

  // Box B offset relative to Box A
  const DEFAULT_OFFSET_X = 45;
  const DEFAULT_OFFSET_Y = 30;
  const DEFAULT_SCALE = 1;

  const [offsetX, setOffsetX] = useState(DEFAULT_OFFSET_X);
  const [offsetY, setOffsetY] = useState(DEFAULT_OFFSET_Y);
  const [boxBScale, setBoxBScale] = useState(DEFAULT_SCALE);

  const handleReset = () => {
    setOffsetX(DEFAULT_OFFSET_X);
    setOffsetY(DEFAULT_OFFSET_Y);
    setBoxBScale(DEFAULT_SCALE);
  };

  const boxB = {
    x: boxA.x + offsetX,
    y: boxA.y + offsetY,
    w: 150 * boxBScale,
    h: 150 * boxBScale,
  };

  // Intersection rectangle
  const interX1 = Math.max(boxA.x, boxB.x);
  const interY1 = Math.max(boxA.y, boxB.y);
  const interX2 = Math.min(boxA.x + boxA.w, boxB.x + boxB.w);
  const interY2 = Math.min(boxA.y + boxA.h, boxB.y + boxB.h);

  const interW = Math.max(0, interX2 - interX1);
  const interH = Math.max(0, interY2 - interY1);
  const areaIntersection = interW * interH;

  const areaA = boxA.w * boxA.h;
  const areaB = boxB.w * boxB.h;
  const areaUnion = areaA + areaB - areaIntersection;

  const iou = areaUnion > 0 ? areaIntersection / areaUnion : 0;
  const iouPercent = (iou * 100).toFixed(1);

  const isMap50Passed = iou >= 0.5;
  const isStrictPassed = iou >= 0.75;

  return (
    <section className="card" style={{ marginTop: 20 }} aria-label="Mô phỏng hình học chỉ số IoU">
      <div className="card-header">
        <div>
          <div className="card-title">
            <Sliders size={17} color="var(--accent-primary)" />
            <span>Mô phỏng hình học chỉ số IoU (Intersection over Union)</span>
          </div>
          <div className="card-subtitle">
            Kéo các thanh trượt để quan sát độ chồng lấp giữa hộp nhãn gốc (GT) và hộp dự đoán
          </div>
        </div>
        <button
          type="button"
          className="btn btn-sm"
          onClick={handleReset}
          title="Đặt lại vị trí mặc định"
        >
          <RotateCcw size={13} />
          <span>Đặt lại</span>
        </button>
      </div>

      <div className="iou-grid">
        {/* Light Warm Visual Laboratory Canvas */}
        <div
          style={{
            backgroundColor: '#faf8f5',
            borderRadius: 'var(--radius-md)',
            padding: '16px',
            position: 'relative',
            border: '1px solid var(--border-subtle)',
          }}
        >
          <svg
            viewBox="0 0 380 260"
            style={{ width: '100%', height: 'auto', display: 'block' }}
          >
            {/* Grid pattern */}
            <defs>
              <pattern id="iouGridWarm" width="20" height="20" patternUnits="userSpaceOnUse">
                <path d="M 20 0 L 0 0 0 20" fill="none" stroke="rgba(37, 39, 34, 0.06)" strokeWidth="1" />
              </pattern>
              <pattern id="diagonalHatchWarm" width="10" height="10" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">
                <line x1="0" y1="0" x2="0" y2="10" stroke="#d97706" strokeWidth="2.5" />
              </pattern>
            </defs>
            <rect width="380" height="260" fill="url(#iouGridWarm)" rx="4" />

            {/* Box A (Ground Truth) */}
            <rect
              x={boxA.x}
              y={boxA.y}
              width={boxA.w}
              height={boxA.h}
              fill="rgba(217, 119, 6, 0.12)"
              stroke="#d97706"
              strokeWidth="2.5"
              rx="3"
            />
            <rect
              x={boxA.x}
              y={boxA.y}
              width="140"
              height="20"
              fill="#d97706"
              rx="2"
            />
            <text
              x={boxA.x + 6}
              y={boxA.y + 14}
              fill="#ffffff"
              fontSize="11"
              fontFamily="var(--font-sans)"
              fontWeight="700"
            >
              Hộp A (Ground Truth)
            </text>

            {/* Box B (Prediction) */}
            <rect
              x={boxB.x}
              y={boxB.y}
              width={boxB.w}
              height={boxB.h}
              fill="rgba(71, 85, 105, 0.1)"
              stroke="#475569"
              strokeWidth="2.5"
              strokeDasharray="6 4"
              rx="3"
            />
            <rect
              x={boxB.x}
              y={Math.max(0, boxB.y + boxB.h - 20)}
              width="120"
              height="20"
              fill="#475569"
              rx="2"
            />
            <text
              x={boxB.x + 6}
              y={Math.max(0, boxB.y + boxB.h - 20) + 14}
              fill="#ffffff"
              fontSize="11"
              fontFamily="var(--font-sans)"
              fontWeight="700"
            >
              Hộp B (Dự đoán)
            </text>

            {/* Intersection Highlight */}
            {interW > 0 && interH > 0 && (
              <g>
                <rect
                  x={interX1}
                  y={interY1}
                  width={interW}
                  height={interH}
                  fill="url(#diagonalHatchWarm)"
                  stroke="#b45309"
                  strokeWidth="1.5"
                  opacity="0.85"
                />
                <circle cx={interX1 + interW / 2} cy={interY1 + interH / 2} r="15" fill="#252722" />
                <text
                  x={interX1 + interW / 2}
                  y={interY1 + interH / 2 + 4}
                  fill="#ffffff"
                  fontSize="10"
                  fontFamily="var(--font-sans)"
                  textAnchor="middle"
                  fontWeight="700"
                >
                  A &cap; B
                </text>
              </g>
            )}
          </svg>

          {/* Quick status bar inside canvas */}
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              marginTop: 10,
              paddingTop: 10,
              borderTop: '1px solid var(--border-subtle)',
              fontSize: 12,
              color: 'var(--text-muted)',
              flexWrap: 'wrap',
              gap: 8,
            }}
          >
            <div style={{ display: 'flex', gap: 14 }}>
              <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <span style={{ width: 10, height: 10, backgroundColor: '#d97706', display: 'inline-block', borderRadius: 2 }} />
                <span>Hộp A: {Math.round(areaA)} px&sup2;</span>
              </span>
              <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <span style={{ width: 10, height: 10, backgroundColor: '#475569', display: 'inline-block', borderRadius: 2 }} />
                <span>Hộp B: {Math.round(areaB)} px&sup2;</span>
              </span>
            </div>
            <span style={{ color: 'var(--accent-primary)', fontWeight: 600 }}>
              Diện tích giao (A &cap; B): {Math.round(areaIntersection)} px&sup2;
            </span>
          </div>
        </div>

        {/* Calculation & Sliders */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          {/* Main result badge */}
          <div
            style={{
              padding: '14px 16px',
              backgroundColor: 'var(--bg-card)',
              border: '1px solid var(--border-subtle)',
              borderRadius: 'var(--radius-md)',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between' }}>
              <span style={{ fontSize: 12, textTransform: 'uppercase', fontWeight: 700, color: 'var(--text-muted)' }}>
                Chỉ số IoU tính toán
              </span>
              <span
                className="mono"
                style={{
                  fontSize: 26,
                  fontWeight: 800,
                  color: isStrictPassed ? 'var(--success-primary)' : isMap50Passed ? 'var(--accent-primary)' : 'var(--danger-primary)',
                }}
              >
                {iou.toFixed(4)} ({iouPercent}%)
              </span>
            </div>

            {/* Threshold validation indicators */}
            <div style={{ marginTop: 10, display: 'flex', flexDirection: 'column', gap: 6 }}>
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 8,
                  fontSize: 12.5,
                  color: isMap50Passed ? 'var(--success-primary)' : 'var(--text-muted)',
                }}
              >
                {isMap50Passed ? <CheckCircle2 size={16} /> : <AlertTriangle size={16} color="var(--text-faint)" />}
                <span>
                  <strong>Ngưỡng IoU 0,50:</strong>{' '}
                  {isMap50Passed ? 'ĐẠT NGƯỠNG' : 'CHƯA ĐẠT NGƯỠNG'}
                </span>
              </div>
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 8,
                  fontSize: 12.5,
                  color: isStrictPassed ? 'var(--success-primary)' : 'var(--text-muted)',
                }}
              >
                {isStrictPassed ? <CheckCircle2 size={16} /> : <AlertTriangle size={16} color="var(--text-faint)" />}
                <span>
                  <strong>Ngưỡng COCO khắt khe (IoU &ge; 0.75):</strong>{' '}
                  {isStrictPassed ? 'ĐẠT' : 'CHƯA ĐẠT'}
                </span>
              </div>
            </div>
          </div>

          {/* Interactive Sliders */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div className="form-group" style={{ marginBottom: 0 }}>
              <label className="form-label">
                <span>Dịch chuyển trục ngang (&Delta;X):</span>
                <span className="mono">{offsetX}px</span>
              </label>
              <input
                type="range"
                min="-120"
                max="180"
                aria-label="Dịch chuyển ngang"
                value={offsetX}
                onChange={(e) => setOffsetX(Number(e.target.value))}
                style={{ width: '100%', accentColor: 'var(--accent-primary)' }}
              />
            </div>

            <div className="form-group" style={{ marginBottom: 0 }}>
              <label className="form-label">
                <span>Dịch chuyển trục dọc (&Delta;Y):</span>
                <span className="mono">{offsetY}px</span>
              </label>
              <input
                type="range"
                min="-100"
                max="120"
                aria-label="Dịch chuyển dọc"
                value={offsetY}
                onChange={(e) => setOffsetY(Number(e.target.value))}
                style={{ width: '100%', accentColor: 'var(--accent-primary)' }}
              />
            </div>

            <div className="form-group" style={{ marginBottom: 0 }}>
              <label className="form-label">
                <span>Tỷ lệ kích thước Hộp B:</span>
                <span className="mono">{boxBScale.toFixed(2)}&times;</span>
              </label>
              <input
                type="range"
                min="0.5"
                max="1.5"
                step="0.05"
                aria-label="Tỉ lệ kích thước hộp B"
                value={boxBScale}
                onChange={(e) => setBoxBScale(Number(e.target.value))}
                style={{ width: '100%', accentColor: 'var(--slate-primary)' }}
              />
            </div>
          </div>

          {/* Mathematical explanation */}
          <div
            style={{
              fontSize: 12,
              color: 'var(--text-muted)',
              lineHeight: 1.5,
              borderTop: '1px solid var(--border-subtle)',
              paddingTop: 10,
            }}
          >
            <div>
              <strong>Công thức toán học:</strong> IoU = Diện tích (A &cap; B) &divide; Diện tích (A &cup; B) ={' '}
              <span className="mono">
                {Math.round(areaIntersection)} &divide; {Math.round(areaUnion)} = {iou.toFixed(3)}
              </span>
            </div>
            <div style={{ marginTop: 2, color: 'var(--text-faint)', fontSize: 11.5 }}>
              Minh họa cách tính IoU; không phải kết quả nhận diện thực tế.
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
