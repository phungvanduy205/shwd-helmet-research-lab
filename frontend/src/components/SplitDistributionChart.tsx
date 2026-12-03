import React from 'react';
import { DATASET_STATS,DATASET_TOTALS } from '../constants/datasetData';

export const SplitDistributionChart: React.FC = () => {
  const train = DATASET_STATS.find((s) => s.split === 'train')!;
  const val = DATASET_STATS.find((s) => s.split === 'val')!;
  const test = DATASET_STATS.find((s) => s.split === 'test')!;

  const trainImgPct = ((train.images / DATASET_TOTALS.images) * 100).toFixed(1);
  const valImgPct = ((val.images / DATASET_TOTALS.images) * 100).toFixed(1);
  const testImgPct = ((test.images / DATASET_TOTALS.images) * 100).toFixed(1);

  const trainObjPct = ((train.total_objects / DATASET_TOTALS.totalObjects) * 100).toFixed(1);
  const valObjPct = ((val.total_objects / DATASET_TOTALS.totalObjects) * 100).toFixed(1);
  const testObjPct = ((test.total_objects / DATASET_TOTALS.totalObjects) * 100).toFixed(1);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      {/* Visual Bar 1: Image Split */}
      <div>
        <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6, fontSize: 12.5 }}>
          <span style={{ fontWeight: 600 }}>Phân bố số lượng hình ảnh ({DATASET_TOTALS.images.toLocaleString('vi-VN')} ảnh)</span>
          <span className="mono" style={{ color: 'var(--text-muted)' }}>Tỷ lệ: {trainImgPct}% / {valImgPct}% / {testImgPct}%</span>
        </div>

        {/* Stacked Bar */}
        <div
          style={{
            height: 28,
            width: '100%',
            backgroundColor: 'var(--bg-card-subtle)',
            borderRadius: 'var(--radius-sm)',
            overflow: 'hidden',
            display: 'flex',
            border: '1px solid var(--border-main)',
          }}
        >
          <div
            style={{
              width: `${trainImgPct}%`,
              backgroundColor: '#D97706',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: '#FFFFFF',
              fontSize: 11,
              fontWeight: 700,
              fontFamily: 'var(--font-mono)',
              transition: 'width 0.3s ease',
            }}
            title={`Train: ${train.images} ảnh (${trainImgPct}%)`}
          >
            Train {trainImgPct}%
          </div>
          <div
            style={{
              width: `${valImgPct}%`,
              backgroundColor: '#16A34A',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: '#FFFFFF',
              fontSize: 11,
              fontWeight: 700,
              fontFamily: 'var(--font-mono)',
              transition: 'width 0.3s ease',
            }}
            title={`Val: ${val.images} ảnh (${valImgPct}%)`}
          >
            Val {valImgPct}%
          </div>
          <div
            style={{
              width: `${testImgPct}%`,
              backgroundColor: '#475569',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: '#FFFFFF',
              fontSize: 11,
              fontWeight: 700,
              fontFamily: 'var(--font-mono)',
              transition: 'width 0.3s ease',
            }}
            title={`Test: ${test.images} ảnh (${testImgPct}%)`}
          >
            Test {testImgPct}%
          </div>
        </div>
      </div>

      {/* Visual Bar 2: Annotation Bounding Box Split */}
      <div>
        <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6, fontSize: 12.5 }}>
          <span style={{ fontWeight: 600 }}>Phân bố số lượng Bounding Box ({DATASET_TOTALS.totalObjects.toLocaleString('vi-VN')} hộp)</span>
          <span className="mono" style={{ color: 'var(--text-muted)' }}>Tỷ lệ: {trainObjPct}% / {valObjPct}% / {testObjPct}%</span>
        </div>

        <div
          style={{
            height: 24,
            width: '100%',
            backgroundColor: 'var(--bg-card-subtle)',
            borderRadius: 'var(--radius-sm)',
            overflow: 'hidden',
            display: 'flex',
            border: '1px solid var(--border-main)',
          }}
        >
          <div
            style={{
              width: `${trainObjPct}%`,
              backgroundColor: 'rgba(217, 119, 6, 0.85)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: '#FFFFFF',
              fontSize: 10.5,
              fontWeight: 600,
              fontFamily: 'var(--font-mono)',
            }}
          >
            {train.total_objects.toLocaleString('vi-VN')} ({trainObjPct}%)
          </div>
          <div
            style={{
              width: `${valObjPct}%`,
              backgroundColor: 'rgba(22, 163, 74, 0.85)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: '#FFFFFF',
              fontSize: 10.5,
              fontWeight: 600,
              fontFamily: 'var(--font-mono)',
            }}
          >
            {val.total_objects.toLocaleString('vi-VN')}
          </div>
          <div
            style={{
              width: `${testObjPct}%`,
              backgroundColor: 'rgba(71, 85, 105, 0.85)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: '#FFFFFF',
              fontSize: 10.5,
              fontWeight: 600,
              fontFamily: 'var(--font-mono)',
            }}
          >
            {test.total_objects.toLocaleString('vi-VN')}
          </div>
        </div>
      </div>

      {/* Detailed Legend and Table breakdown */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(3, 1fr)',
          gap: 12,
          marginTop: 4,
        }}
        className="split-legend-grid"
      >
        {/* Train Card */}
        <div
          style={{
            padding: '12px 14px',
            borderRadius: 'var(--radius-md)',
            backgroundColor: '#FFFBEB',
            border: '1px solid #FDE68A',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 4 }}>
            <span style={{ width: 10, height: 10, borderRadius: '50%', backgroundColor: '#D97706' }} />
            <span style={{ fontWeight: 700, fontSize: 13, color: '#92400E' }}>TẬP TRAIN (HUẤN LUYỆN)</span>
          </div>
          <div style={{ fontSize: 18, fontWeight: 700, fontFamily: 'var(--font-mono)', color: '#78350F' }}>
            {train.images.toLocaleString('vi-VN')} <span style={{ fontSize: 12, fontWeight: 400 }}>ảnh</span>
          </div>
          <div style={{ fontSize: 11.5, color: '#D97706', marginTop: 4 }}>
            {train.hat_objects.toLocaleString('vi-VN')} mũ &bull; {train.person_objects.toLocaleString('vi-VN')} đầu
          </div>
        </div>

        {/* Val Card */}
        <div
          style={{
            padding: '12px 14px',
            borderRadius: 'var(--radius-md)',
            backgroundColor: '#F0FDF4',
            border: '1px solid #BBF7D0',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 4 }}>
            <span style={{ width: 10, height: 10, borderRadius: '50%', backgroundColor: '#16A34A' }} />
            <span style={{ fontWeight: 700, fontSize: 13, color: '#166534' }}>TẬP VAL (KIỂM ĐỊNH)</span>
          </div>
          <div style={{ fontSize: 18, fontWeight: 700, fontFamily: 'var(--font-mono)', color: '#14532D' }}>
            {val.images.toLocaleString('vi-VN')} <span style={{ fontSize: 12, fontWeight: 400 }}>ảnh</span>
          </div>
          <div style={{ fontSize: 11.5, color: '#22C55E', marginTop: 4 }}>
            {val.hat_objects.toLocaleString('vi-VN')} mũ &bull; {val.person_objects.toLocaleString('vi-VN')} đầu
          </div>
        </div>

        {/* Test Card */}
        <div
          style={{
            padding: '12px 14px',
            borderRadius: 'var(--radius-md)',
            backgroundColor: '#F1F5F9',
            border: '1px solid #CBD5E1',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 4 }}>
            <span style={{ width: 10, height: 10, borderRadius: '50%', backgroundColor: '#475569' }} />
            <span style={{ fontWeight: 700, fontSize: 13, color: '#334155' }}>TẬP TEST (KIỂM THỬ)</span>
          </div>
          <div style={{ fontSize: 18, fontWeight: 700, fontFamily: 'var(--font-mono)', color: '#1E293B' }}>
            {test.images.toLocaleString('vi-VN')} <span style={{ fontSize: 12, fontWeight: 400 }}>ảnh</span>
          </div>
          <div style={{ fontSize: 11.5, color: '#64748B', marginTop: 4 }}>
            {test.hat_objects.toLocaleString('vi-VN')} mũ &bull; {test.person_objects.toLocaleString('vi-VN')} đầu
          </div>
        </div>
      </div>
    </div>
  );
};
