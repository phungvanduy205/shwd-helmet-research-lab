import React, { useMemo, useState } from 'react';
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  ArrowRight,
  Download,
  HardHat,
  Scale,
  UserX,
} from 'lucide-react';
import { EmptyState } from '../components/EmptyState';
import { TrainingCurves } from '../components/TrainingCurves';
import { EvaluationTargets, EvaluationSplit } from '../components/EvaluationTargets';
import { MetricDelta } from '../components/MetricDelta';
import { SplitType } from '../types/dataset';
import { ImportedRun, ModelVariant } from '../types/experiments';
import { exportComparisonToCsv } from '../utils/export';
import { calculateF1, canCompareSpeed } from '../utils/metricDelta';
import '../components/research-display.css';

interface ComparisonScreenProps {
  importedRuns: ImportedRun[];
  onNavigateToExperiments: () => void;
}

export const ComparisonScreen: React.FC<ComparisonScreenProps> = ({
  importedRuns,
  onNavigateToExperiments,
}) => {
  // Primary benchmark source: 'canonical' (/api/quality) vs 'legacy' (imported JSON runs)
  const [comparisonSource, setComparisonSource] = useState<'canonical' | 'legacy'>('canonical');

  // Split selection for canonical evaluation
  const [canonicalSplit, setCanonicalSplit] = useState<EvaluationSplit>('test');

  // Legacy JSON split & variant selections
  const [selectedSplit, setSelectedSplit] = useState<SplitType>('val');
  const [selectedVariant, setSelectedVariant] = useState<ModelVariant>('n');

  // Filter runs matching the current criteria
  const availableYolo8Runs = useMemo(
    () => importedRuns.filter((r) => r.model === 'YOLOv8' && r.split === selectedSplit && r.variant === selectedVariant),
    [importedRuns, selectedSplit, selectedVariant]
  );

  const availableYolo11Runs = useMemo(
    () => importedRuns.filter((r) => r.model === 'YOLO11' && r.split === selectedSplit && r.variant === selectedVariant),
    [importedRuns, selectedSplit, selectedVariant]
  );

  const [selectedYolo8Id, setSelectedYolo8Id] = useState<string>('');
  const [selectedYolo11Id, setSelectedYolo11Id] = useState<string>('');

  // Selected run objects (latest or explicit)
  const activeYolo8 = useMemo(() => {
    if (availableYolo8Runs.length === 0) return null;
    if (selectedYolo8Id) {
      return availableYolo8Runs.find((r) => r.id === selectedYolo8Id) || availableYolo8Runs[availableYolo8Runs.length - 1];
    }
    return availableYolo8Runs[availableYolo8Runs.length - 1];
  }, [availableYolo8Runs, selectedYolo8Id]);

  const activeYolo11 = useMemo(() => {
    if (availableYolo11Runs.length === 0) return null;
    if (selectedYolo11Id) {
      return availableYolo11Runs.find((r) => r.id === selectedYolo11Id) || availableYolo11Runs[availableYolo11Runs.length - 1];
    }
    return availableYolo11Runs[availableYolo11Runs.length - 1];
  }, [availableYolo11Runs, selectedYolo11Id]);

  const y8F1 = useMemo(
    () => calculateF1(activeYolo8?.metrics.precision, activeYolo8?.metrics.recall),
    [activeYolo8]
  );
  const y11F1 = useMemo(
    () => calculateF1(activeYolo11?.metrics.precision, activeYolo11?.metrics.recall),
    [activeYolo11]
  );

  const handleExportCsv = () => {
    exportComparisonToCsv(activeYolo8, activeYolo11, selectedSplit, selectedVariant);
  };

  const renderMetric = (val: number | null | undefined, isPercent: boolean = true) => {
    if (val === null || val === undefined || isNaN(val)) {
      return <span className="mono em-dash" style={{ color: 'var(--text-faint)' }}>&mdash;</span>;
    }
    return (
      <span className="mono" style={{ fontWeight: 700 }}>
        {isPercent ? `${(val * 100).toFixed(1)}%` : val.toFixed(1)}
      </span>
    );
  };

  const hasImportedData = activeYolo8 !== null || activeYolo11 !== null;
  const isSingleModelOnly = (activeYolo8 !== null && activeYolo11 === null) || (activeYolo8 === null && activeYolo11 !== null);

  const hasMismatch = Boolean(
    activeYolo8 &&
      activeYolo11 &&
      ['imgsz', 'hardware', 'batch', 'timingMethod'].some(
        (key) => activeYolo8[key as keyof ImportedRun] !== activeYolo11[key as keyof ImportedRun]
      )
  );

  const canSpeedCompare = !hasMismatch && canCompareSpeed(activeYolo8, activeYolo11);

  return (
    <div className="rs-container">
      {/* 1. Header with Title and Source Selector */}
      <header className="rs-header">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 14 }}>
          <div>
            <h1 className="rs-title">So sánh &amp; Đối chuẩn mô hình</h1>
            <p className="rs-subtitle">
              Đối chuẩn hiệu năng nhận diện mũ bảo hộ giữa YOLOv8 và YOLO11 trên cùng điều kiện tập dữ liệu.
            </p>
          </div>

          {/* Primary Source Switcher */}
          <div className="rd-segmented-bar" role="group" aria-label="Chọn nguồn dữ liệu đối chuẩn">
            <button
              type="button"
              className={`rd-segmented-btn ${comparisonSource === 'canonical' ? 'is-active' : ''}`}
              aria-pressed={comparisonSource === 'canonical'}
              onClick={() => setComparisonSource('canonical')}
            >
              <Scale size={14} />
              <span>Báo cáo đánh giá</span>
            </button>
            <button
              type="button"
              className={`rd-segmented-btn ${comparisonSource === 'legacy' ? 'is-active' : ''}`}
              aria-pressed={comparisonSource === 'legacy'}
              onClick={() => setComparisonSource('legacy')}
            >
              <Activity size={14} />
              <span>Kết quả JSON ({importedRuns.length})</span>
            </button>
          </div>
        </div>
      </header>

      {/* 2. SOURCE VIEW 1: CANONICAL QUALITY API (Primary Measured Source) */}
      {comparisonSource === 'canonical' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          {/* Split Selector & Scope Context */}
          <div className="card" style={{ padding: '12px 18px', marginBottom: 4 }}>
            <div
              style={{
                display: 'flex',
                flexWrap: 'wrap',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: 12,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--text-muted)' }}>
                  Tập phân chia:
                </span>
                <div className="segmented-control" role="group" aria-label="Chọn tập phân chia chất lượng">
                  {(['test', 'val', 'train'] as const).map((s) => (
                    <button
                      key={s}
                      type="button"
                      onClick={() => setCanonicalSplit(s)}
                      className={`btn btn-sm ${canonicalSplit === s ? 'btn-primary' : ''}`}
                      aria-pressed={canonicalSplit === s}
                      style={{ textTransform: 'uppercase', minWidth: 60, fontWeight: 700 }}
                    >
                      {s}
                    </button>
                  ))}
                </div>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                <span className="rd-tag">Phạm vi kiểm chuẩn: Biến thể Nano (n)</span>
                <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                  Dữ liệu chuẩn hóa đo đạc thực tế
                </span>
              </div>
            </div>
          </div>

          <EvaluationTargets split={canonicalSplit} />
        </div>
      )}

      {/* 3. SOURCE VIEW 2: LEGACY CUSTOM IMPORTED JSON RUNS */}
      {comparisonSource === 'legacy' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          {/* 2. Compact Segmented Control Bar: Split, Variant & Runs */}
          <div className="card" style={{ padding: '14px 18px', marginBottom: 4 }}>
            <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 16 }}>
              {/* Split Selector */}
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--text-muted)' }}>Tập dữ liệu:</span>
                <div className="segmented-control" role="group" aria-label="Chọn tập phân chia">
                  {(['train', 'val', 'test'] as const).map((s) => (
                    <button
                      key={s}
                      type="button"
                      onClick={() => setSelectedSplit(s)}
                      className={`btn btn-sm ${selectedSplit === s ? 'btn-primary' : ''}`}
                      aria-pressed={selectedSplit === s}
                      style={{ textTransform: 'uppercase', minWidth: 60, fontWeight: 700 }}
                    >
                      {s}
                    </button>
                  ))}
                </div>
              </div>

              {/* Variant Selector */}
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--text-muted)' }}>Biến thể:</span>
                <div className="segmented-control" role="group" aria-label="Chọn kích thước biến thể">
                  {(['n', 's', 'm', 'l', 'x'] as const).map((v) => (
                    <button
                      key={v}
                      type="button"
                      onClick={() => setSelectedVariant(v)}
                      className={`btn btn-sm ${selectedVariant === v ? 'btn-primary' : ''}`}
                      aria-pressed={selectedVariant === v}
                      style={{ textTransform: 'uppercase', fontWeight: 700, minWidth: 38 }}
                    >
                      {v}
                    </button>
                  ))}
                </div>
              </div>

              {/* Export CSV button scoped to Legacy view */}
              <button
                className="btn btn-sm"
                onClick={handleExportCsv}
                disabled={!hasImportedData}
                title="Xuất bảng đối chuẩn JSON hiện tại ra tệp CSV"
              >
                <Download size={14} />
                <span>Xuất CSV (JSON tùy chỉnh)</span>
              </button>
            </div>

            {/* Measured Run Identity Selectors */}
            {(availableYolo8Runs.length > 0 || availableYolo11Runs.length > 0) && (
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 280px), 1fr))',
                  gap: 14,
                  borderTop: '1px solid var(--border-subtle)',
                  paddingTop: 12,
                  marginTop: 12,
                }}
              >
                {([
                  { model: 'YOLOv8', runs: availableYolo8Runs, active: activeYolo8, select: setSelectedYolo8Id },
                  { model: 'YOLO11', runs: availableYolo11Runs, active: activeYolo11, select: setSelectedYolo11Id },
                ]).map((item) => (
                  <div key={item.model} style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <span style={{ fontSize: 12, fontWeight: 700, color: 'var(--text-main)' }}>
                        Lượt đo {item.model} ({item.runs.length})
                      </span>
                      {item.active && (
                        <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                          {item.active.hardware || 'CPU/GPU'}
                        </span>
                      )}
                    </div>
                    <select
                      className="form-control"
                      style={{ fontSize: 12.5, padding: '6px 10px' }}
                      value={item.active?.id ?? ''}
                      disabled={!item.runs.length}
                      aria-label={`Chọn lượt đo ${item.model}`}
                      onChange={(e) => item.select(e.target.value)}
                    >
                      {!item.runs.length && <option value="">Chưa có lượt đo</option>}
                      {item.runs.map((run) => (
                        <option key={run.id} value={run.id}>
                          {run.id} &middot; {run.imgsz}px &middot; b{run.batch} &middot; {run.hardware}
                        </option>
                      ))}
                    </select>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* 3. Prominent Mismatch Warning */}
          {hasMismatch && activeYolo8 && activeYolo11 && (
            <div
              role="status"
              style={{
                padding: '12px 16px',
                backgroundColor: 'var(--amber-pale)',
                border: '1px solid var(--amber-subtle)',
                borderRadius: 8,
                marginBottom: 8,
                display: 'flex',
                alignItems: 'center',
                gap: 10,
                fontSize: 13,
                color: 'var(--accent-primary)',
              }}
            >
              <AlertTriangle size={18} style={{ flexShrink: 0 }} />
              <span>
                <strong>Lưu ý đối chuẩn:</strong> Hai lượt đo có sự khác biệt về tham số (
                {activeYolo8.imgsz !== activeYolo11.imgsz && `độ phân giải ${activeYolo8.imgsz}px vs ${activeYolo11.imgsz}px; `}
                {activeYolo8.batch !== activeYolo11.batch && `batch size ${activeYolo8.batch} vs ${activeYolo11.batch}; `}
                {activeYolo8.hardware !== activeYolo11.hardware && `phần cứng ${activeYolo8.hardware} vs ${activeYolo11.hardware}; `}
                {activeYolo8.timingMethod !== activeYolo11.timingMethod && `phương pháp đo thời gian; `}
                ). Vui lòng đối chiếu điều kiện trước khi kết luận.
              </span>
            </div>
          )}

          {/* 4. Single-Model Available Factual Notice */}
          {isSingleModelOnly && (
            <div
              style={{
                padding: '14px 18px',
                backgroundColor: 'var(--bg-card)',
                border: '1px solid var(--border-subtle)',
                borderRadius: 8,
                marginBottom: 8,
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                flexWrap: 'wrap',
                gap: 12,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <AlertCircle size={18} color="var(--accent-primary)" />
                <span style={{ fontSize: 13.5, color: 'var(--text-main)' }}>
                  Chưa có kết quả <strong>{activeYolo8 ? 'YOLO11' : 'YOLOv8'}</strong> cho tập{' '}
                  <strong>{selectedSplit.toUpperCase()}</strong> và biến thể <strong>YOLO-{selectedVariant.toUpperCase()}</strong>.
                  Hệ thống hiển thị lượt đo đơn lẻ và giữ nguyên gạch ngang (—) cho mô hình còn thiếu.
                </span>
              </div>
              <button className="btn btn-sm btn-primary" onClick={onNavigateToExperiments}>
                <span>Nạp kết quả kiểm định</span>
                <ArrowRight size={13} />
              </button>
            </div>
          )}

          {/* 5. Zero-Data Empty State */}
          {!hasImportedData && (
            <div
              style={{
                padding: '40px 24px',
                textAlign: 'center',
                backgroundColor: 'var(--bg-card)',
                border: '1px solid var(--border-subtle)',
                borderRadius: 12,
                marginBottom: 12,
              }}
            >
              <Scale size={32} color="var(--text-muted)" style={{ margin: '0 auto 12px' }} />
              <h3 style={{ fontSize: 16, fontWeight: 700, margin: '0 0 6px 0', color: 'var(--text-main)' }}>
                Chưa có kết quả cho tập {selectedSplit.toUpperCase()} &middot; Biến thể {selectedVariant.toUpperCase()}
              </h3>
              <p style={{ fontSize: 13.5, color: 'var(--text-muted)', maxWidth: 520, margin: '0 auto 18px auto', lineHeight: 1.5 }}>
                Vui lòng chọn biến thể khác hoặc nạp tệp kết quả JSON từ phiên huấn luyện trên màn hình Thực nghiệm.
              </p>
              <button className="btn btn-primary" onClick={onNavigateToExperiments}>
                <span>Chuyển tới màn hình Thực nghiệm</span>
                <ArrowRight size={14} />
              </button>
            </div>
          )}

      {/* 6. Primary Comparison Table */}
      <section className="card" style={{ marginBottom: 20 }} aria-label="Bảng kết quả đối chuẩn mô hình">
        <div className="card-header">
          <div>
            <div className="card-title">
              <Scale size={17} color="var(--accent-primary)" />
              <span>Đối chuẩn chỉ số thực nghiệm</span>
            </div>
            <div className="card-subtitle">
              Tập đánh giá <strong>{selectedSplit.toUpperCase()}</strong> &middot; Biến thể <strong>YOLO-{selectedVariant.toUpperCase()}</strong>
            </div>
          </div>
          <span className="badge">Đơn vị chuẩn hóa</span>
        </div>

        {/* Legend bar explaining delta reference and signs */}
        <div className="cmp-legend-bar" role="note" aria-label="Chú thích mốc đối chuẩn và dấu chênh lệch">
          <span className="cmp-legend-item">
            <strong>Mốc đối chuẩn:</strong> Chênh lệch = YOLO11 &minus; YOLOv8. Dấu (+) thể hiện YOLO11 cao hơn, (&minus;) thể hiện YOLO11 thấp hơn.
          </span>
          <span className="cmp-legend-item">
            <span className="md-badge md-better" style={{ padding: '1px 6px', fontSize: 10.5 }}>Tốt hơn</span>
            <span className="md-badge md-worse" style={{ padding: '1px 6px', fontSize: 10.5 }}>Kém hơn</span>
            <span className="md-badge md-neutral" style={{ padding: '1px 6px', fontSize: 10.5 }}>→ Không đổi</span>
          </span>
          <span className="cmp-legend-item" style={{ color: 'var(--text-muted)' }}>
            * Tốc độ (FPS, ms) chỉ so sánh khi cùng phần cứng &amp; phương thức đo.
          </span>
        </div>

        <div className="data-table-container">
          <table className="data-table">
            <thead>
              <tr>
                <th style={{ width: '24%' }}>Chỉ số đo lường</th>
                <th style={{ width: '16%' }}>Đơn vị / Điều kiện</th>
                <th style={{ width: '20%', backgroundColor: 'rgba(217, 119, 6, 0.05)', color: 'var(--accent-primary)' }}>
                  YOLOv8-{selectedVariant}
                  {activeYolo8 && <span style={{ display: 'block', fontSize: 11, fontWeight: 400, color: 'var(--text-muted)' }}>{activeYolo8.id}</span>}
                </th>
                <th style={{ width: '20%', backgroundColor: 'rgba(71, 85, 105, 0.05)', color: 'var(--text-main)' }}>
                  YOLO11-{selectedVariant}
                  {activeYolo11 && <span style={{ display: 'block', fontSize: 11, fontWeight: 400, color: 'var(--text-muted)' }}>{activeYolo11.id}</span>}
                </th>
                <th style={{ width: '20%' }}>
                  Chênh lệch (YOLO11 so với YOLOv8)
                </th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td style={{ fontWeight: 600 }}>Precision (Độ chuẩn xác)</td>
                <td style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>% (TP / (TP + FP))</td>
                <td className="mono" style={{ backgroundColor: 'rgba(217, 119, 6, 0.02)' }}>
                  {renderMetric(activeYolo8?.metrics.precision)}
                </td>
                <td className="mono" style={{ backgroundColor: 'rgba(71, 85, 105, 0.02)' }}>
                  {renderMetric(activeYolo11?.metrics.precision)}
                </td>
                <td>
                  <MetricDelta
                    current={activeYolo11?.metrics.precision}
                    previous={activeYolo8?.metrics.precision}
                    direction="higher"
                    unit="rate"
                    metricId="precision"
                    referenceLabel="so với YOLOv8"
                  />
                </td>
              </tr>
              <tr>
                <td style={{ fontWeight: 600 }}>Recall (Độ bao phủ)</td>
                <td style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>% (TP / (TP + FN))</td>
                <td className="mono" style={{ backgroundColor: 'rgba(217, 119, 6, 0.02)' }}>
                  {renderMetric(activeYolo8?.metrics.recall)}
                </td>
                <td className="mono" style={{ backgroundColor: 'rgba(71, 85, 105, 0.02)' }}>
                  {renderMetric(activeYolo11?.metrics.recall)}
                </td>
                <td>
                  <MetricDelta
                    current={activeYolo11?.metrics.recall}
                    previous={activeYolo8?.metrics.recall}
                    direction="higher"
                    unit="rate"
                    metricId="recall"
                    referenceLabel="so với YOLOv8"
                  />
                </td>
              </tr>
              <tr>
                <td style={{ fontWeight: 600 }}>F1-Score (Hài hòa P &amp; R)</td>
                <td style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>% (2 &times; P &times; R / (P + R))</td>
                <td className="mono" style={{ backgroundColor: 'rgba(217, 119, 6, 0.02)' }}>
                  {renderMetric(y8F1)}
                </td>
                <td className="mono" style={{ backgroundColor: 'rgba(71, 85, 105, 0.02)' }}>
                  {renderMetric(y11F1)}
                </td>
                <td>
                  <MetricDelta
                    current={y11F1}
                    previous={y8F1}
                    direction="higher"
                    unit="rate"
                    metricId="f1"
                    referenceLabel="so với YOLOv8"
                  />
                </td>
              </tr>
              <tr style={{ backgroundColor: 'rgba(217, 119, 6, 0.03)' }}>
                <td style={{ fontWeight: 700 }} title="Mean Average Precision tại ngưỡng IoU 0.50">mAP@0.50</td>
                <td style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>% &middot; Ngưỡng IoU 0.50</td>
                <td className="mono" style={{ backgroundColor: 'rgba(217, 119, 6, 0.04)', fontWeight: 800 }}>
                  {renderMetric(activeYolo8?.metrics.map50)}
                </td>
                <td className="mono" style={{ backgroundColor: 'rgba(71, 85, 105, 0.04)', fontWeight: 800 }}>
                  {renderMetric(activeYolo11?.metrics.map50)}
                </td>
                <td style={{ backgroundColor: 'rgba(217, 119, 6, 0.04)' }}>
                  <MetricDelta
                    current={activeYolo11?.metrics.map50}
                    previous={activeYolo8?.metrics.map50}
                    direction="higher"
                    unit="rate"
                    metricId="map50"
                    referenceLabel="so với YOLOv8"
                  />
                </td>
              </tr>
              <tr>
                <td style={{ fontWeight: 600 }} title="Mean Average Precision trên dải IoU 0.50:0.95">mAP@0.50:0.95</td>
                <td style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>% &middot; Dải IoU COCO tiêu chuẩn</td>
                <td className="mono" style={{ backgroundColor: 'rgba(217, 119, 6, 0.02)' }}>
                  {renderMetric(activeYolo8?.metrics.map5095)}
                </td>
                <td className="mono" style={{ backgroundColor: 'rgba(71, 85, 105, 0.02)' }}>
                  {renderMetric(activeYolo11?.metrics.map5095)}
                </td>
                <td>
                  <MetricDelta
                    current={activeYolo11?.metrics.map5095}
                    previous={activeYolo8?.metrics.map5095}
                    direction="higher"
                    unit="rate"
                    metricId="map5095"
                    referenceLabel="so với YOLOv8"
                  />
                </td>
              </tr>
              <tr>
                <td style={{ fontWeight: 600 }} title="Tốc độ suy luận tính theo số ảnh mỗi giây">Thông lượng suy luận (FPS)</td>
                <td style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>Ảnh/giây</td>
                <td className="mono" style={{ backgroundColor: 'rgba(217, 119, 6, 0.02)' }}>
                  {typeof activeYolo8?.metrics.fps === 'number'
                    ? `${activeYolo8.metrics.fps.toFixed(1)} ảnh/s`
                    : <span className="em-dash">&mdash;</span>}
                </td>
                <td className="mono" style={{ backgroundColor: 'rgba(71, 85, 105, 0.02)' }}>
                  {typeof activeYolo11?.metrics.fps === 'number'
                    ? `${activeYolo11.metrics.fps.toFixed(1)} ảnh/s`
                    : <span className="em-dash">&mdash;</span>}
                </td>
                <td>
                  <MetricDelta
                    current={activeYolo11?.metrics.fps}
                    previous={activeYolo8?.metrics.fps}
                    direction="higher"
                    unit="fps"
                    metricId="fps"
                    suppressDelta={!canSpeedCompare}
                    suppressReason="khác/chưa rõ điều kiện, chỉ tham khảo"
                    referenceLabel="so với YOLOv8"
                  />
                </td>
              </tr>
              <tr>
                <td style={{ fontWeight: 600 }} title="Độ trễ xử lý suy luận cho mỗi ảnh">Độ trễ suy luận (Latency)</td>
                <td style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>ms / ảnh</td>
                <td className="mono" style={{ backgroundColor: 'rgba(217, 119, 6, 0.02)' }}>
                  {typeof activeYolo8?.metrics.latencyMs === 'number'
                    ? `${activeYolo8.metrics.latencyMs.toFixed(1)} ms`
                    : <span className="em-dash">&mdash;</span>}
                </td>
                <td className="mono" style={{ backgroundColor: 'rgba(71, 85, 105, 0.02)' }}>
                  {typeof activeYolo11?.metrics.latencyMs === 'number'
                    ? `${activeYolo11.metrics.latencyMs.toFixed(1)} ms`
                    : <span className="em-dash">&mdash;</span>}
                </td>
                <td>
                  <MetricDelta
                    current={activeYolo11?.metrics.latencyMs}
                    previous={activeYolo8?.metrics.latencyMs}
                    direction="lower"
                    unit="ms"
                    metricId="latency_ms"
                    suppressDelta={!canSpeedCompare}
                    suppressReason="khác/chưa rõ điều kiện, chỉ tham khảo"
                    referenceLabel="so với YOLOv8"
                  />
                </td>
              </tr>
            </tbody>
          </table>
        </div>

        {/* Per-class breakdown inside collapsible details */}
        <details className="rs-collapsible" style={{ marginTop: 14 }}>
          <summary>Chỉ số phân rã theo từng lớp (hat / person)</summary>
          <div className="rs-collapsible-content">
            {(!activeYolo8?.perClass && !activeYolo11?.perClass) ||
            (!activeYolo8?.perClass?.hat && !activeYolo8?.perClass?.person &&
             !activeYolo11?.perClass?.hat && !activeYolo11?.perClass?.person) ? (
              <p style={{ margin: 0, padding: '12px 16px', color: 'var(--text-muted)', fontSize: 13 }}>
                Các lượt chạy hiện tại chưa ghi nhận số liệu phân rã chi tiết theo từng lớp (hat/person). Các đợt huấn luyện mới từ backend sẽ tự động ghi nhận các chỉ số này.
              </p>
            ) : (
              <div className="grid-2" style={{ gap: 14 }}>
                {/* Hat class block */}
                <div
                  style={{
                    padding: 14,
                    backgroundColor: 'var(--amber-pale)',
                    border: '1px solid var(--amber-subtle)',
                    borderRadius: 8,
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 12 }}>
                    <HardHat size={16} color="var(--accent-primary)" />
                    <span style={{ fontWeight: 700, fontSize: 13.5, color: 'var(--accent-primary)' }}>
                      Lớp 0: hat (Người có đội mũ bảo hộ)
                    </span>
                  </div>
                  <div className="data-table-container">
                    <table className="data-table" style={{ fontSize: 12.5 }}>
                      <thead>
                        <tr>
                          <th>Chỉ số</th>
                          <th>YOLOv8</th>
                          <th>YOLO11</th>
                          <th>Chênh lệch</th>
                        </tr>
                      </thead>
                      <tbody>
                        {[
                          { key: 'precision', label: 'Precision', v8: activeYolo8?.perClass?.hat?.precision, v11: activeYolo11?.perClass?.hat?.precision },
                          { key: 'recall', label: 'Recall', v8: activeYolo8?.perClass?.hat?.recall, v11: activeYolo11?.perClass?.hat?.recall },
                          { key: 'f1', label: 'F1-score', v8: calculateF1(activeYolo8?.perClass?.hat?.precision, activeYolo8?.perClass?.hat?.recall), v11: calculateF1(activeYolo11?.perClass?.hat?.precision, activeYolo11?.perClass?.hat?.recall) },
                          { key: 'map50', label: 'mAP@0.50', v8: activeYolo8?.perClass?.hat?.map50, v11: activeYolo11?.perClass?.hat?.map50 },
                          { key: 'map5095', label: 'mAP@0.50:0.95', v8: activeYolo8?.perClass?.hat?.map5095, v11: activeYolo11?.perClass?.hat?.map5095 },
                        ].map((m) => (
                          <tr key={m.key}>
                            <td style={{ fontWeight: 600 }}>{m.label}</td>
                            <td className="mono">{renderMetric(m.v8)}</td>
                            <td className="mono">{renderMetric(m.v11)}</td>
                            <td>
                              <MetricDelta
                                current={m.v11}
                                previous={m.v8}
                                direction="higher"
                                unit="rate"
                                metricId={m.key}
                                showLabel={false}
                                referenceLabel="so với YOLOv8"
                              />
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Person class block */}
                <div
                  style={{
                    padding: 14,
                    backgroundColor: 'var(--slate-pale)',
                    border: '1px solid var(--slate-subtle)',
                    borderRadius: 8,
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 12 }}>
                    <UserX size={16} color="var(--text-main)" />
                    <span style={{ fontWeight: 700, fontSize: 13.5, color: 'var(--text-main)' }}>
                      Lớp 1: person (Người không đội mũ bảo hộ)
                    </span>
                  </div>
                  <div className="data-table-container">
                    <table className="data-table" style={{ fontSize: 12.5 }}>
                      <thead>
                        <tr>
                          <th>Chỉ số</th>
                          <th>YOLOv8</th>
                          <th>YOLO11</th>
                          <th>Chênh lệch</th>
                        </tr>
                      </thead>
                      <tbody>
                        {[
                          { key: 'precision', label: 'Precision', v8: activeYolo8?.perClass?.person?.precision, v11: activeYolo11?.perClass?.person?.precision },
                          { key: 'recall', label: 'Recall', v8: activeYolo8?.perClass?.person?.recall, v11: activeYolo11?.perClass?.person?.recall },
                          { key: 'f1', label: 'F1-score', v8: calculateF1(activeYolo8?.perClass?.person?.precision, activeYolo8?.perClass?.person?.recall), v11: calculateF1(activeYolo11?.perClass?.person?.precision, activeYolo11?.perClass?.person?.recall) },
                          { key: 'map50', label: 'mAP@0.50', v8: activeYolo8?.perClass?.person?.map50, v11: activeYolo11?.perClass?.person?.map50 },
                          { key: 'map5095', label: 'mAP@0.50:0.95', v8: activeYolo8?.perClass?.person?.map5095, v11: activeYolo11?.perClass?.person?.map5095 },
                        ].map((m) => (
                          <tr key={m.key}>
                            <td style={{ fontWeight: 600 }}>{m.label}</td>
                            <td className="mono">{renderMetric(m.v8)}</td>
                            <td className="mono">{renderMetric(m.v11)}</td>
                            <td>
                              <MetricDelta
                                current={m.v11}
                                previous={m.v8}
                                direction="higher"
                                unit="rate"
                                metricId={m.key}
                                showLabel={false}
                                referenceLabel="so với YOLOv8"
                              />
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            )}
          </div>
        </details>
      </section>

      {/* 7. Training History Curves Disclosure */}
      <details className="rs-collapsible">
        <summary>Đường cong mất mát và hội tụ (Loss &amp; mAP Curves)</summary>
        <div className="rs-collapsible-content">
          <div className="card">
            <div className="card-header">
              <div>
                <div className="card-title">
                  <Activity size={17} color="var(--accent-primary)" />
                  <span>Diễn biến theo Epoch</span>
                </div>
                <div className="card-subtitle">
                  Biểu diễn tiến trình hội tụ mất mát (loss) và chỉ số mAP50 qua từng epoch
                </div>
              </div>
              <span className="badge">Lịch sử Epoch</span>
            </div>

            {activeYolo8 || activeYolo11 ? (
              <TrainingCurves first={activeYolo8} second={activeYolo11} />
            ) : (
              <EmptyState
                icon={Activity}
                title="Chưa có dữ liệu lịch sử epoch"
                description="Đường cong mất mát (Loss) và mAP50 qua từng vòng lặp chỉ hiển thị khi tệp JSON nạp vào có chứa mảng thuộc tính 'history'. Không có dữ liệu giả lập để tránh sai lệch kết luận."
                actionLabel="Đi đến trang Thực nghiệm"
                onAction={onNavigateToExperiments}
                badge="Chưa ghi nhận"
              />
            )}
          </div>
        </div>
      </details>
        </div>
      )}

      {/* 8. Guidelines Disclosure */}
      <details className="rs-collapsible">
        <summary>Tiêu chí đối chuẩn công bằng trong nghiên cứu</summary>
        <div className="rs-collapsible-content">
          <div
            style={{
              padding: '16px 20px',
              backgroundColor: 'var(--bg-card)',
              borderRadius: 8,
              border: '1px solid var(--border-subtle)',
              display: 'flex',
              flexDirection: 'column',
              gap: 12,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <Scale size={18} color="var(--accent-primary)" />
              <h4 style={{ fontSize: 14, fontWeight: 700, color: 'var(--text-main)', margin: 0 }}>
                Nguyên tắc đối chuẩn khoa học (Fair Comparability Guidelines)
              </h4>
            </div>
            <p style={{ fontSize: 13, color: 'var(--text-muted)', lineHeight: 1.55, margin: 0 }}>
              Để đảm bảo so sánh khách quan và có giá trị khoa học giữa <strong>YOLOv8</strong> và <strong>YOLO11</strong>, cần thỏa mãn các điều kiện:
            </p>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 10 }}>
              <div style={{ fontSize: 13, display: 'flex', gap: 8, alignItems: 'flex-start' }}>
                <span style={{ color: 'var(--accent-primary)', fontWeight: 700 }}>1.</span>
                <span><strong>Cùng tập phân chia (Split):</strong> Không đối chiếu chỉ số Val của mô hình này với chỉ số Test của mô hình kia.</span>
              </div>
              <div style={{ fontSize: 13, display: 'flex', gap: 8, alignItems: 'flex-start' }}>
                <span style={{ color: 'var(--accent-primary)', fontWeight: 700 }}>2.</span>
                <span><strong>Cùng biến thể kích thước:</strong> So sánh Nano với Nano (n vs n), Small với Small (s vs s)...</span>
              </div>
              <div style={{ fontSize: 13, display: 'flex', gap: 8, alignItems: 'flex-start' }}>
                <span style={{ color: 'var(--accent-primary)', fontWeight: 700 }}>3.</span>
                <span><strong>Cùng độ phân giải (imgsz):</strong> Letterbox đầu vào phải cùng kích thước (ví dụ 640&times;640).</span>
              </div>
              <div style={{ fontSize: 13, display: 'flex', gap: 8, alignItems: 'flex-start' }}>
                <span style={{ color: 'var(--accent-primary)', fontWeight: 700 }}>4.</span>
                <span><strong>Cùng cấu hình phần cứng:</strong> Đo thông lượng suy luận và độ trễ trên cùng GPU/CPU, cùng trạng thái cấp nguồn.</span>
              </div>
              <div style={{ fontSize: 13, display: 'flex', gap: 8, alignItems: 'flex-start' }}>
                <span style={{ color: 'var(--accent-primary)', fontWeight: 700 }}>5.</span>
                <span><strong>Cùng Batch Size:</strong> Thử nghiệm tốc độ suy luận với Batch=1 (thời gian thực) hoặc Batch cố định.</span>
              </div>
              <div style={{ fontSize: 13, display: 'flex', gap: 8, alignItems: 'flex-start' }}>
                <span style={{ color: 'var(--accent-primary)', fontWeight: 700 }}>6.</span>
                <span><strong>Không phán quyết người thắng tùy tiện:</strong> Khi chưa có kết quả đo đạc thực tế khách quan trên tập test, không tuyên bố mô hình nào vượt trội hơn.</span>
              </div>
            </div>
          </div>
        </div>
      </details>
    </div>
  );
};
