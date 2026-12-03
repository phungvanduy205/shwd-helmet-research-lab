import { AlertOctagon, HardHat, UserX } from 'lucide-react';
import React from 'react';
import { DATASET_TOTALS } from '../constants/datasetData';

export const ClassImbalanceChart: React.FC = () => {
  return (
    <div className="imbalance-chart" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {/* Ratio Callout */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          padding: '12px 16px',
          backgroundColor: 'var(--class1-bg)',
          border: '1px solid var(--class1-border)',
          borderRadius: 'var(--radius-md)',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <AlertOctagon size={20} color="var(--danger-primary)" />
          <div>
            <div style={{ fontWeight: 700, fontSize: 13, color: 'var(--danger-primary)' }}>
              Tỷ lệ hộp nhãn: 1 hat : {DATASET_TOTALS.imbalanceRatio} person
            </div>
            <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
              Lớp 0 (hat) chỉ chiếm {DATASET_TOTALS.hatPct.toLocaleString('vi-VN')}% tổng số mẫu gán nhãn, lớp 1 (person) áp đảo với {DATASET_TOTALS.personPct.toLocaleString('vi-VN')}%.
            </div>
          </div>
        </div>
        <div className="mono" style={{ fontSize: 16, fontWeight: 800, color: 'var(--danger-primary)' }}>
          1 : {DATASET_TOTALS.imbalanceRatio.toLocaleString('vi-VN')}
        </div>
      </div>

      {/* Visual Bar representation */}
      <div>
        <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6, fontSize: 12 }}>
          <span style={{ fontWeight: 600 }}>Tỷ lệ phân bổ Bounding Box thực tế</span>
          <span className="mono" style={{ color: 'var(--text-muted)' }}>
            Tổng {DATASET_TOTALS.totalObjects.toLocaleString('vi-VN')} bounding box
          </span>
        </div>

        <div
          style={{
            height: 32,
            width: '100%',
            borderRadius: 'var(--radius-sm)',
            overflow: 'hidden',
            display: 'flex',
            border: '1px solid var(--border-main)',
          }}
        >
          {/* Hat segment */}
          <div
            style={{
              width: `${DATASET_TOTALS.hatPct}%`,
              backgroundColor: 'var(--class0-color)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: '#ffffff',
              fontSize: 11,
              fontWeight: 700,
              fontFamily: 'var(--font-mono)',
              minWidth: 0,
              position: 'relative',
            }}
            title={`Hat: ${DATASET_TOTALS.hatObjects.toLocaleString('vi-VN')} (${DATASET_TOTALS.hatPct}%)`}
          />

          {/* Person segment */}
          <div
            style={{
              width: `${DATASET_TOTALS.personPct}%`,
              backgroundColor: 'var(--class1-color)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: '#ffffff',
              fontSize: 12,
              fontWeight: 700,
              fontFamily: 'var(--font-mono)',
            }}
            title={`Person: ${DATASET_TOTALS.personObjects.toLocaleString('vi-VN')} (${DATASET_TOTALS.personPct}%)`}
          >
            Không mũ · {DATASET_TOTALS.personPct.toLocaleString('vi-VN')}%
          </div>
        </div>
      </div>

      {/* Detailed 2 columns breakdown */}
      <div className="imbalance-breakdown">
        {/* Hat class info (Class 0 green) */}
        <div
          style={{
            padding: '14px',
            backgroundColor: 'var(--class0-bg)',
            border: '1px solid var(--class0-border)',
            borderRadius: 'var(--radius-md)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 6 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <HardHat size={18} color="var(--class0-color)" />
              <span style={{ fontWeight: 700, fontSize: 13.5, color: 'var(--class0-color)' }}>
                Lớp 0: hat (Đội mũ)
              </span>
            </div>
            <span className="badge badge-green">Thiểu số ({DATASET_TOTALS.hatPct.toLocaleString('vi-VN')}%)</span>
          </div>
          <div className="mono" style={{ fontSize: 22, fontWeight: 800, color: 'var(--class0-color)' }}>
            {DATASET_TOTALS.hatObjects.toLocaleString('vi-VN')}
          </div>
          <div style={{ fontSize: 11.5, color: '#14532d', marginTop: 4, lineHeight: 1.4 }}>
            Đầu người được gán nhãn đội mũ bảo hộ. Là mục tiêu nhận diện trọng yếu để xác định tuân thủ an toàn.
          </div>
        </div>

        {/* Person class info (Class 1 red) */}
        <div
          style={{
            padding: '14px',
            backgroundColor: 'var(--class1-bg)',
            border: '1px solid var(--class1-border)',
            borderRadius: 'var(--radius-md)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 6 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <UserX size={18} color="var(--class1-color)" />
              <span style={{ fontWeight: 700, fontSize: 13.5, color: 'var(--class1-color)' }}>
                Lớp 1: person (Không đội mũ)
              </span>
            </div>
            <span className="badge badge-red">Đa số ({DATASET_TOTALS.personPct.toLocaleString('vi-VN')}%)</span>
          </div>
          <div className="mono" style={{ fontSize: 22, fontWeight: 800, color: 'var(--class1-color)' }}>
            {DATASET_TOTALS.personObjects.toLocaleString('vi-VN')}
          </div>
          <div style={{ fontSize: 11.5, color: '#7f1d1d', marginTop: 4, lineHeight: 1.4 }}>
            Vùng đầu của người <strong>không</strong> đội mũ bảo hộ. Lưu ý: Nhãn chỉ khoanh vùng đầu, KHÔNG bao gồm toàn bộ thân thể.
          </div>
        </div>
      </div>
    </div>
  );
};

