import React, { useState } from 'react';
import { Camera, ArrowRight, Maximize2, HardHat, UserX, Layers } from 'lucide-react';
import { SampleViewerModal } from '../components/SampleViewerModal';
import { DATASET_TOTALS } from '../constants/datasetData';
import { FALLBACK_SAMPLES } from '../constants/samplesData';
import { SampleImage } from '../types/dataset';

export interface OverviewScreenProps {
  onNavigateToDataset: () => void;
  onNavigateToExperiments: () => void;
  onNavigateToMethodology?: () => void;
  onNavigateToCamera?: () => void;
}

export const OverviewScreen: React.FC<OverviewScreenProps> = ({
  onNavigateToDataset,
  onNavigateToExperiments,
  onNavigateToCamera,
}) => {
  const sample: SampleImage = FALLBACK_SAMPLES[5] || FALLBACK_SAMPLES[0];
  const [selectedSample, setSelectedSample] = useState<SampleImage | null>(null);

  const handlePrimaryCamera = onNavigateToCamera || onNavigateToExperiments;

  return (
    <div className="rs-container studio-overview ov-minimal">
      {/* 1. Unified Dark Studio Hero Banner */}
      <section className="ov-hero-banner" aria-label="Giới thiệu hệ thống">
        <div className="ov-hero-copy">
          <div className="ov-hero-pill">
            <span className="ov-hero-dot" aria-hidden="true" />
            <span>SHWD · YOLOv8n &amp; YOLO11n</span>
          </div>

          <h1 className="ov-hero-title">Nhận diện mũ bảo hộ</h1>

          <p className="ov-hero-desc">
            Phát hiện đầu có mũ (<code>hat</code>) và không mũ (<code>person</code>), đối chiếu trực tiếp YOLOv8 và YOLO11 trên camera, ảnh và video.
          </p>

          <div className="ov-hero-actions">
            <button
              type="button"
              className="ov-btn-glow"
              onClick={handlePrimaryCamera}
            >
              <Camera size={16} aria-hidden="true" />
              <span>Bắt đầu nhận diện</span>
            </button>
            <button
              type="button"
              className="ov-btn-ghost"
              onClick={onNavigateToDataset}
            >
              <span>Xem dữ liệu</span>
              <ArrowRight size={14} aria-hidden="true" />
            </button>
          </div>
        </div>

        <div className="ov-hero-media">
          <button
            type="button"
            className="ov-sample-btn"
            onClick={() => setSelectedSample(sample)}
            aria-label="Phóng to ảnh mẫu SHWD"
          >
            <div
              className="ov-sample-frame"
              style={{ aspectRatio: `${sample.width} / ${sample.height}` }}
            >
              <img
                src={sample.src}
                alt="Ảnh mẫu công trường SHWD"
                width={sample.width}
                height={sample.height}
                loading="eager"
              />
              <svg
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
                  return (
                    <rect
                      key={idx}
                      x={rectX}
                      y={rectY}
                      width={rectW}
                      height={rectH}
                      fill={isHat ? 'rgba(16, 185, 129, 0.18)' : 'rgba(239, 68, 68, 0.18)'}
                      stroke={isHat ? '#10b981' : '#ef4444'}
                      strokeWidth={Math.max(2, sample.width / 300)}
                      vectorEffect="non-scaling-stroke"
                    />
                  );
                })}
              </svg>
              <span className="ov-sample-zoom">
                <Maximize2 size={13} aria-hidden="true" />
                <span>Phóng to mẫu SHWD</span>
              </span>
            </div>
          </button>
        </div>
      </section>

      {/* 2. Three Crisp Stat Cards */}
      <section className="ov-kpi-row" aria-label="Số liệu chính tập dữ liệu">
        <div className="card ov-kpi-card">
          <div className="ov-kpi-top">
            <span className="ov-kpi-label">Ảnh SHWD</span>
            <span className="ov-kpi-icon is-slate" aria-hidden="true">
              <Layers size={16} />
            </span>
          </div>
          <div className="ov-kpi-value mono">{DATASET_TOTALS.images.toLocaleString('vi-VN')}</div>
          <div className="ov-kpi-sub">70% Train · 15% Val · 15% Test</div>
        </div>

        <div className="card ov-kpi-card is-hat">
          <div className="ov-kpi-top">
            <span className="ov-kpi-label">Có mũ · hat</span>
            <span className="ov-kpi-icon is-hat" aria-hidden="true">
              <HardHat size={16} />
            </span>
          </div>
          <div className="ov-kpi-value mono">{DATASET_TOTALS.hatObjects.toLocaleString('vi-VN')}</div>
          <div className="ov-kpi-sub">{DATASET_TOTALS.hatPct.toLocaleString('vi-VN')}% tổng nhãn</div>
        </div>

        <div className="card ov-kpi-card is-person">
          <div className="ov-kpi-top">
            <span className="ov-kpi-label">Không mũ · person</span>
            <span className="ov-kpi-icon is-person" aria-hidden="true">
              <UserX size={16} />
            </span>
          </div>
          <div className="ov-kpi-value mono">{DATASET_TOTALS.personObjects.toLocaleString('vi-VN')}</div>
          <div className="ov-kpi-sub">{DATASET_TOTALS.personPct.toLocaleString('vi-VN')}% tổng nhãn</div>
        </div>
      </section>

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
