import React, { useEffect, useId, useState } from 'react';
import { AlertCircle, Download, RefreshCw } from 'lucide-react';
import { calculateF1 } from '../utils/metricDelta';
import { ComparisonVerdict, ModelComparisonTable, ComparisonRow } from './ModelComparisonTable';
import './clean-validation.css';

const METRICS = [
  { key: 'precision', label: 'Precision' },
  { key: 'recall', label: 'Recall' },
  { key: 'map50', label: 'mAP50' },
  { key: 'map5095', label: 'mAP50–95' },
] as const;
type Rates = Record<typeof METRICS[number]['key'], number | null>;
interface ValidationModel {
  id: 'yolov8' | 'yolo11'; label: string; runId: string; checkpointSha256: string; measuredAt: string;
  metrics: Rates; perClass: { hat: Rates; person: Rates };
}
interface ValidationPayload {
  version: 1; scope: 'validation-detector-only'; publishedAt: string;
  dataset: { name: string; images: number; split: 'val'; splitImages: number; manifestSha256: string };
  imgsz: number; target: number; models: ValidationModel[]; sources: { path: string; sha256: string }[];
  evaluationIntegrity: { status: 'passed'; scope: 'exact-byte-only' };
}
const object = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v);
const text = (v: unknown): v is string => typeof v === 'string' && v.trim().length > 0;
const hash = (v: unknown) => typeof v === 'string' && /^[a-f\d]{64}$/i.test(v);
const date = (v: unknown) => text(v) && Number.isFinite(Date.parse(v));
const count = (v: unknown): v is number => typeof v === 'number' && Number.isInteger(v) && v > 0;
const rate = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= 1;
const rates = (v: unknown) => object(v) && METRICS.every(({ key }) => v[key] === null || rate(v[key]));

export function validateCleanValidation(v: unknown): ValidationPayload | null {
  if (!object(v) || v.version !== 1 || v.scope !== 'validation-detector-only' || !date(v.publishedAt)) return null;
  const ds = v.dataset;
  if (!object(ds) || !text(ds.name) || ds.split !== 'val' || !count(ds.images) || !count(ds.splitImages) || ds.splitImages > ds.images || !hash(ds.manifestSha256)) return null;
  if (!count(v.imgsz) || !rate(v.target) || !Array.isArray(v.models) || v.models.length !== 2) return null;
  const ids = new Set<string>();
  for (const m of v.models) {
    if (!object(m) || (m.id !== 'yolov8' && m.id !== 'yolo11') || ids.has(m.id) || !text(m.label) || !text(m.runId) || !hash(m.checkpointSha256) || !date(m.measuredAt) || !rates(m.metrics)) return null;
    if (!object(m.perClass) || !rates(m.perClass.hat) || !rates(m.perClass.person)) return null;
    ids.add(m.id);
  }
  if (!Array.isArray(v.sources) || !v.sources.length || v.sources.some(s => !object(s) || !text(s.path) || !hash(s.sha256))) return null;
  if (!object(v.evaluationIntegrity) || v.evaluationIntegrity.status !== 'passed' || v.evaluationIntegrity.scope !== 'exact-byte-only') return null;
  return v as unknown as ValidationPayload;
}
const fmt = (v: number | null) => v === null ? '—' : `${(v * 100).toLocaleString('vi-VN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}%`;
const fmtCount = (v: number) => v.toLocaleString('vi-VN');
export const CleanValidation: React.FC = () => {
  const [data, setData] = useState<ValidationPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [reload, setReload] = useState(0);
  const id = useId();
  useEffect(() => {
    const controller = new AbortController(); let disposed = false;
    setLoading(true); setError(null);
    fetch('/data/clean-validation.json', { cache: 'no-store', signal: controller.signal })
      .then(res => { if (!res.ok) throw new Error(`HTTP ${res.status}`); return res.json(); })
      .then(raw => {
        if (disposed) return;
        const parsed = validateCleanValidation(raw);
        if (!parsed) throw new Error('Số liệu chưa đủ hoặc không đúng phạm vi Validation.');
        setData(parsed);
      })
      .catch(err => { if (!disposed && !controller.signal.aborted) setError(err instanceof Error ? err.message : 'Không tải được số liệu.'); })
      .finally(() => { if (!disposed) setLoading(false); });
    return () => { disposed = true; controller.abort(); };
  }, [reload]);
  if (loading) return <section className="cv-container cv-state" aria-busy="true"><RefreshCw size={20} className="cv-spin" /> Đang tải Validation…</section>;
  if (error || !data) return <section className="cv-container cv-state" role="alert"><AlertCircle size={20} /><p>{error || 'Chưa có dữ liệu.'}</p><button type="button" className="cv-btn" disabled={loading} onClick={() => setReload(v => v + 1)}><RefreshCw size={15} className={loading ? 'cv-spin' : undefined} />Thử lại</button></section>;
  const v8 = data.models.find(m => m.id === 'yolov8')!;
  const v11 = data.models.find(m => m.id === 'yolo11')!;
  const models = [v8, v11];
  const pr = models.flatMap(m => [m.metrics.precision, m.metrics.recall]);
  const status = pr.some(v => v === null) ? 'Chưa đủ số đo P/R' : 'Đã đo đủ P/R cho YOLOv8 và YOLO11';
  const measured = new Date(Math.max(...models.map(m => Date.parse(m.measuredAt)))).toLocaleDateString('vi-VN');
  const rows: ComparisonRow[] = [
    ...METRICS.map(({ key, label }) => ({ id: key, label, first: v8.metrics[key], second: v11.metrics[key] })),
    { id: 'f1', label: 'F1 từ P/R tổng hợp', note: 'Tính từ P/R hiển thị; không phải macro-F1.', first: calculateF1(v8.metrics.precision, v8.metrics.recall), second: calculateF1(v11.metrics.precision, v11.metrics.recall) },
  ];
  return <section className="cv-container" aria-labelledby={id}>
    <header className="cv-header">
      <div><div className="cv-title-row"><h3 id={id}>So sánh hai mô hình · Validation</h3><span className="cv-pill">{fmtCount(data.dataset.splitImages)} ảnh</span></div><p className="cv-note">Snapshot đã đo · Chỉ detector, không phải camera hoặc Test, chưa xác nhận trùng model đang dùng.</p></div>
      <button className="cv-btn" type="button" disabled={loading} onClick={() => setReload(v => v + 1)}><RefreshCw size={15} className={loading ? 'cv-spin' : undefined} /> Tải lại</button>
    </header>
    <div className="cv-context"><span>{data.dataset.name} · Val {fmtCount(data.dataset.splitImages)} / tổng {fmtCount(data.dataset.images)} ảnh · {data.imgsz} px · Đo {measured}</span><strong>{status}</strong></div>
    <ModelComparisonTable rows={rows} caption="Kết quả tổng hợp trên cùng tập Validation" />
    <p className="cv-note">Mỗi dòng so trực tiếp hai giá trị %. Chênh lệch là điểm phần trăm, không phải % tăng tương đối. Không kết luận mô hình thắng toàn diện.</p>
    <details className="cv-details"><summary>Chi tiết và nguồn số liệu</summary><div className="cv-chart-content">
    <details className="cv-details"><summary>Biểu đồ so sánh bốn chỉ số</summary><div className="cv-chart-content">
    <div className="cv-legend"><span><i className="cv-swatch" /> YOLOv8</span><span><i className="cv-swatch is-amber" /> YOLO11</span></div>
    <div className="cv-bars-grid" aria-label="So sánh bốn chỉ số Validation">
      {METRICS.map(({ key, label }) => <div className="cv-metric-card" key={key}>
        <div className="cv-card-head"><h4>{label}</h4><ComparisonVerdict first={v8.metrics[key]} second={v11.metrics[key]} /></div>
        {models.map(m => <div className="cv-bar-row" key={m.id}>
          <span className="cv-bar-name">{m.label}</span><div className="cv-bar-track" aria-hidden="true">
            {m.metrics[key] !== null && <div className={`cv-bar-fill ${m.id === 'yolo11' ? 'is-amber' : ''}`} style={{ width: `${m.metrics[key]! * 100}%` }} />}
          </div><strong className={`cv-value ${m.id === 'yolo11' ? 'is-amber' : ''}`}>{fmt(m.metrics[key])}</strong>
        </div>)}
      </div>)}
    </div>
    </div></details>
    <details className="cv-details"><summary>So sánh từng lớp · Mũ / Không mũ</summary><ModelComparisonTable caption="Các chỉ số theo từng lớp trên cùng tập Validation" rows={(['hat', 'person'] as const).flatMap(cls => [
      ...METRICS.map(({ key, label }) => ({ id: `${cls}-${key}`, label: `${cls === 'hat' ? 'Mũ' : 'Không mũ'} · ${label}`, first: v8.perClass[cls][key], second: v11.perClass[cls][key] })),
      { id: `${cls}-f1`, label: `${cls === 'hat' ? 'Mũ' : 'Không mũ'} · F1`, first: calculateF1(v8.perClass[cls].precision, v8.perClass[cls].recall), second: calculateF1(v11.perClass[cls].precision, v11.perClass[cls].recall) },
    ])} /></details>
    <details className="cv-details"><summary>Thông tin phép đo</summary><div className="cv-meta"><p>Validation của detector · Không đo tốc độ camera.</p>{models.map(m => <p key={m.id}><strong>{m.label}</strong> · {m.runId}</p>)}<a className="cv-btn" href="/data/clean-validation.json" download="clean-validation.json"><Download size={15} /> Tải số liệu</a></div></details>
    </div></details>
  </section>;
};
