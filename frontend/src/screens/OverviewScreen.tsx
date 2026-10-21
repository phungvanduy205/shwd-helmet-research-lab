import React, { useState } from 'react';
import {
  Camera,
  Database,
  SlidersHorizontal,
  BookOpen,
  ArrowRight,
  Maximize2,
  AlertTriangle,
  Layers,
} from 'lucide-react';
import { ClassImbalanceChart } from '../components/ClassImbalanceChart';
import { SplitDistributionChart } from '../components/SplitDistributionChart';
import { SampleViewerModal } from '../components/SampleViewerModal';
import { CAVEATS_LIST, DATASET_STATS, DATASET_TOTALS } from '../constants/datasetData';
import { FALLBACK_SAMPLES } from '../constants/samplesData';
import { SampleImage } from '../types/dataset';

export interface OverviewScreenProps {
  onNavigateToDataset: () => void;
  onNavigateToExperiments: () => void;
  onNavigateToMethodology: () => void;
  onNavigateToCamera?: () => void;
}

export const OverviewScreen: React.FC<OverviewScreenProps> = ({
  onNavigateToDataset,
  onNavigateToExperiments,
  onNavigateToMethodology,
  onNavigateToCamera,
}) => {
  // Real construction-site ground-truth sample (FALLBACK_SAMPLES[5] or fallback to [0])
  const sample: SampleImage = FALLBACK_SAMPLES[5] || FALLBACK_SAMPLES[0];
  const [selectedSample, setSelectedSample] = useState<SampleImage | null>(null);

  const hatBoxes = sample.boxes ? sample.boxes.filter((b) => b[0] === 0) : [];
  const personBoxes = sample.boxes ? sample.boxes.filter((b) => b[0] === 1) : [];

  const handlePrimaryCamera = onNavigateToCamera || onNavigateToExperiments;

  return (
    <div className="rs-container studio-overview">
      {/* 1. Eyebrow & Compact Left-Aligned Header */}
      <header className="rs-header studio-header">
        <div className="studio-header-row">
          <div>
            <div className="studio-eyebrow">
              <span>Không gian thực nghiệm</span>
            </div>
            <h1 className="rs-title studio-title">Tổng quan</h1>
            <p className="rs-subtitle studio-subtitle">
              Nhận diện mũ bảo hộ · YOLOv8 / YOLO11
            </p>
          </div>
        </div>
      </header>

      {/* 2. Asymmetric Laboratory Stage: Research Context (~38%) + Ground-Truth Visual (~62%) */}
      <section className="studio-showcase" aria-label="Không gian đối chuẩn mô hình và dữ liệu thực tế">
        {/* Left Column: Research Purpose & Model Pair Context */}
        <div className="card studio-lead-card">
          <div className="studio-lead-body">
            <div className="studio-tag-row">
              <span className="studio-tag studio-tag-amber">SHWD Benchmark</span>
              <span className="studio-tag studio-tag-slate">Ultralytics PyTorch</span>
            </div>

            <h2 className="studio-headline">
              Nhận diện mũ bảo hộ
            </h2>

            <p className="studio-lead-desc">
              Khám phá dữ liệu SHWD, chạy nhận diện và đối chiếu kết quả của hai mô hình.
            </p>

            {/* Understated inline model pair */}
            <div className="studio-model-pair" role="region" aria-label="Cặp mô hình đối chuẩn">
              <div className="studio-model-pill">
                <span className="studio-model-dot dot-v8" aria-hidden="true" />
                <div className="studio-model-meta">
                  <strong>YOLOv8</strong>
                  <span>C2f · Anchor-free</span>
                </div>
              </div>
              <div className="studio-model-pill">
                <span className="studio-model-dot dot-v11" aria-hidden="true" />
                <div className="studio-model-meta">
                  <strong>YOLO11</strong>
                  <span>C3k2 · C2PSA</span>
                </div>
              </div>
            </div>
          </div>

          <div className="studio-lead-footer">
            <div className="studio-action-row">
              <button
                type="button"
                className="btn btn-primary"
                onClick={handlePrimaryCamera}
              >
                <Camera size={16} aria-hidden="true" />
                <span>Bắt đầu nhận diện</span>
              </button>
              <button
                type="button"
                className="btn"
                onClick={onNavigateToMethodology}
              >
                <span>Kiến trúc mô hình</span>
                <ArrowRight size={14} aria-hidden="true" />
              </button>
            </div>
            <div className="studio-lead-source">
              SHWD · Ảnh đầu vào 640 × 640
            </div>
          </div>
        </div>

        {/* Right Column: LARGE Ground Truth Image with Real SVG Boxes */}
        <div className="card studio-stage-card">
          <div className="card-header studio-stage-header">
            <div>
              <div className="card-title">
                <Maximize2 size={16} color="var(--accent-primary)" aria-hidden="true" />
                <span>Nhãn gốc / Ground truth</span>
              </div>
              <div className="card-subtitle">
                Tập {sample.split?.toUpperCase() || 'TRAIN'} · Nhãn gán sẵn, chưa phải dự đoán
              </div>
            </div>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setSelectedSample(sample)}
              aria-label="Phóng to ảnh mẫu công trường và xem toàn bộ nhãn ground-truth"
            >
              <Maximize2 size={13} aria-hidden="true" />
              <span>Phóng to</span>
            </button>
          </div>

          <div className="ov-gt-stage-container studio-gt-container">
            <button
              type="button"
              className="ov-gt-stage-btn studio-gt-button"
              onClick={() => setSelectedSample(sample)}
              aria-label="Phóng to ảnh mẫu công trường và xem chi tiết nhãn ground-truth"
            >
              <div
                className="ov-gt-image-frame studio-gt-frame"
                style={{ aspectRatio: `${sample.width} / ${sample.height}` }}
              >
                <img
                  src={sample.src}
                  alt="Ảnh mẫu công trường SHWD với bounding box nhãn ground-truth"
                  width={sample.width}
                  height={sample.height}
                  loading="eager"
                  className="ov-gt-img studio-gt-img"
                />
                <svg
                  className="ov-gt-svg studio-gt-svg"
                  viewBox={`0 0 ${sample.width} ${sample.height}`}
                  preserveAspectRatio="xMidYMid meet"
                  aria-hidden="true"
                >
                  {sample.boxes?.map((box: number[], idx: number) => {
                    const [cls, xc, yc, w, h] = box;
                    const rectX = (xc - w / 2) * sample.width;
                    const rectY = (yc - h / 2) * sample.height;
                    const rectW = w * sample.width;
                    const rectH = h * sample.height;
                    const isHat = cls === 0;
                    const badgeH = Math.max(14, sample.height / 36);
                    const badgeW = isHat ? Math.max(34, sample.width / 16) : Math.max(50, sample.width / 11);
                    const badgeY = Math.max(0, rectY - badgeH);

                    return (
                      <g key={idx}>
                        <rect
                          x={rectX}
                          y={rectY}
                          width={rectW}
                          height={rectH}
                          fill={isHat ? 'rgba(217, 119, 6, 0.18)' : 'rgba(220, 38, 38, 0.16)'}
                          stroke={isHat ? '#d97706' : '#dc2626'}
                          strokeWidth={Math.max(1.8, sample.width / 350)}
                          vectorEffect="non-scaling-stroke"
                        />
                        <rect
                          x={rectX}
                          y={badgeY}
                          width={badgeW}
                          height={badgeH}
                          fill={isHat ? '#d97706' : '#dc2626'}
                          rx="2"
                        />
                        <text
                          x={rectX + 4}
                          y={badgeY + badgeH * 0.72}
                          fill={isHat ? '#252722' : '#ffffff'}
                          fontSize={Math.max(10, sample.width / 60)}
                          fontFamily="sans-serif"
                          fontWeight="700"
                        >
                          {isHat ? 'hat' : 'person'}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              </div>
            </button>

            {/* Bottom sample meta pill bar */}
            <div className="ov-gt-meta-bar studio-gt-meta">
              <div className="studio-pill-group">
                <span className="badge badge-val">TẬP: {sample.split?.toUpperCase() || 'TRAIN'}</span>
                <span className="badge">{sample.width} &times; {sample.height} px</span>
                <span className="badge badge-amber">Mũ (hat): {hatBoxes.length}</span>
                <span className="badge badge-slate">Không mũ (person): {personBoxes.length}</span>
              </div>
              <span className="studio-gt-hint">Bấm ảnh để xem nhãn</span>
            </div>
          </div>
        </div>
      </section>

      {/* 3. FOUR REAL METRICS IN ONE HORIZONTAL PLAIN RIBBON */}
      <section className="studio-ribbon" aria-label="Các chỉ số thực tế của tập dữ liệu SHWD">
        <div className="studio-ribbon-item">
          <div className="studio-ribbon-label">Tổng số ảnh</div>
          <div className="studio-ribbon-num mono">{DATASET_TOTALS.images.toLocaleString('vi-VN')}</div>
          <div className="studio-ribbon-hint">Sau lọc ảnh trùng</div>
        </div>

        <div className="studio-ribbon-item">
          <div className="studio-ribbon-label">Tổng hộp nhãn</div>
          <div className="studio-ribbon-num mono">{DATASET_TOTALS.totalObjects.toLocaleString('vi-VN')}</div>
          <div className="studio-ribbon-hint">Hộp giới hạn đối tượng</div>
        </div>

        <div className="studio-ribbon-item studio-ribbon-highlight">
          <div className="studio-ribbon-label">Có mũ &middot; hat</div>
          <div className="studio-ribbon-num mono" style={{ color: 'var(--accent-primary)' }}>
            {DATASET_TOTALS.hatObjects.toLocaleString('vi-VN')}
          </div>
          <div className="studio-ribbon-hint">7,5% tổng nhãn</div>
        </div>

        <div className="studio-ribbon-item">
          <div className="studio-ribbon-label">Không mũ &middot; person</div>
          <div className="studio-ribbon-num mono">
            {DATASET_TOTALS.personObjects.toLocaleString('vi-VN')}
          </div>
          <div className="studio-ribbon-hint">92,5% tổng nhãn</div>
        </div>
      </section>

      {/* 4. Lower Section: Splits Distribution + Concise Action Workflow */}
      <div className="studio-lower-grid">
        {/* Left Column: Split Distribution Table */}
        <section className="card studio-lower-card" aria-labelledby="studio-split-heading">
          <div className="card-header">
            <div>
              <div className="card-title" id="studio-split-heading">
                <Layers size={16} color="var(--accent-primary)" aria-hidden="true" />
                <span>Phân chia dữ liệu</span>
              </div>
              <div className="card-subtitle">
                Phân bổ Train / Validation / Test
              </div>
            </div>
            <button
              type="button"
              className="btn btn-sm"
              onClick={onNavigateToDataset}
            >
              <span>Xem tập dữ liệu</span>
              <ArrowRight size={13} aria-hidden="true" />
            </button>
          </div>

          <div className="data-table-container">
            <table className="data-table studio-split-table">
              <thead>
                <tr>
                  <th scope="col">Tập</th>
                  <th scope="col">Số ảnh</th>
                  <th scope="col">Số hộp nhãn</th>
                  <th scope="col">Tỷ lệ</th>
                </tr>
              </thead>
              <tbody>
                {DATASET_STATS.map((row) => {
                  const pct = ((row.images / DATASET_TOTALS.images) * 100).toFixed(1);
                  const isTrain = row.split === 'train';
                  return (
                    <tr key={row.split}>
                      <td>
                        <strong className="mono" style={{ textTransform: 'uppercase', color: 'var(--text-main)' }}>
                          {row.split}
                        </strong>
                      </td>
                      <td className="mono">{row.images.toLocaleString('vi-VN')}</td>
                      <td className="mono">{row.total_objects.toLocaleString('vi-VN')}</td>
                      <td>
                        <div className="studio-split-bar-cell">
                          <span className="mono studio-split-pct">{pct}%</span>
                          <div className="studio-split-track" aria-hidden="true">
                            <div
                              className="studio-split-fill"
                              style={{
                                width: `${pct}%`,
                                background: isTrain ? 'var(--accent-primary)' : 'var(--slate-primary)',
                              }}
                            />
                          </div>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>

        {/* Right Column: Imbalance Warning + 3 Actionable Callbacks */}
        <section className="card studio-lower-card" aria-labelledby="studio-workflow-heading">
          <div className="card-header">
            <div>
              <div className="card-title" id="studio-workflow-heading">
                <SlidersHorizontal size={16} color="var(--accent-primary)" aria-hidden="true" />
                <span>Tiếp tục khám phá</span>
              </div>
            </div>
          </div>

          {/* Concise One-Sentence Imbalance Warning */}
          <div className="studio-alert-callout" role="note">
            <AlertTriangle size={16} className="studio-alert-icon" aria-hidden="true" />
            <p className="studio-alert-text">
              Nhãn không mũ chiếm 92,5%. Cần đối chiếu chỉ số trên từng lớp.
            </p>
          </div>

          {/* 3 Meaningful Callbacks */}
          <div className="studio-workflow-list">
            <button
              type="button"
              className="studio-workflow-item"
              onClick={onNavigateToDataset}
            >
              <div className="studio-workflow-icon">
                <Database size={16} aria-hidden="true" />
              </div>
              <div className="studio-workflow-meta">
                <strong>Dữ liệu SHWD</strong>
                <span>Khám phá ảnh mẫu và nhãn gốc</span>
              </div>
              <ArrowRight size={15} className="studio-workflow-arrow" aria-hidden="true" />
            </button>

            <button
              type="button"
              className="studio-workflow-item"
              onClick={onNavigateToExperiments}
            >
              <div className="studio-workflow-icon">
                <SlidersHorizontal size={16} aria-hidden="true" />
              </div>
              <div className="studio-workflow-meta">
                <strong>Thực nghiệm mô hình</strong>
                <span>Xem kết quả huấn luyện hai mô hình</span>
              </div>
              <ArrowRight size={15} className="studio-workflow-arrow" aria-hidden="true" />
            </button>

            <button
              type="button"
              className="studio-workflow-item"
              onClick={onNavigateToMethodology}
            >
              <div className="studio-workflow-icon">
                <BookOpen size={16} aria-hidden="true" />
              </div>
              <div className="studio-workflow-meta">
                <strong>Phương pháp &amp; IoU</strong>
                <span>Tìm hiểu kiến trúc và ngưỡng IoU</span>
              </div>
              <ArrowRight size={15} className="studio-workflow-arrow" aria-hidden="true" />
            </button>
          </div>
        </section>
      </div>

      {/* 5. Accessible Collapsible: Detailed Charts & Academic Caveats */}
      <details className="rs-collapsible studio-collapsible">
        <summary>Biểu đồ phân bố và lưu ý học thuật tập dữ liệu SHWD</summary>
        <div className="rs-collapsible-content">
          <div className="grid-2" style={{ gap: 16, marginBottom: 16 }}>
            <SplitDistributionChart />
            <ClassImbalanceChart />
          </div>
          <div className="grid-3" style={{ gap: 14 }}>
            {CAVEATS_LIST.map((caveat, idx) => (
              <article
                key={idx}
                className="studio-caveat-card"
              >
                <span className="badge studio-caveat-badge">{caveat.tag}</span>
                <h4 className="studio-caveat-title">
                  {caveat.title}
                </h4>
                <p className="studio-caveat-desc">
                  {caveat.desc}
                </p>
              </article>
            ))}
          </div>
        </div>
      </details>

      {/* Modal rendered outside transformed DOM hierarchy */}
      {selectedSample && (
        <SampleViewerModal
          sample={selectedSample}
          onClose={() => setSelectedSample(null)}
        />
      )}
    </div>
  );
};

export default OverviewScreen;
