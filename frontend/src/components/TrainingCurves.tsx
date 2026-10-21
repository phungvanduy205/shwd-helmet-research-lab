import type { EpochPoint, ImportedRun } from '../types/experiments';

type Metric = 'trainLoss' | 'valLoss' | 'map50';
interface Series { label: string; color: string; dashed?: boolean; points: EpochPoint[]; metric: Metric }

function Plot({ title, series, rate = false }: { title: string; series: Series[]; rate?: boolean }) {
  const measured = series.flatMap(s => s.points.filter(p => p[s.metric] != null).map(p => ({ epoch: p.epoch, value: p[s.metric] as number })));
  if (!measured.length) return <div className="curve-empty">{title}: chưa có số liệu.</div>;
  const minEpoch = Math.min(...measured.map(p => p.epoch));
  const maxEpoch = Math.max(...measured.map(p => p.epoch));
  const maxY = rate ? 1 : Math.max(0.01, ...measured.map(p => p.value)) * 1.1;
  const x = (epoch: number) => 52 + (epoch - minEpoch) / Math.max(1, maxEpoch - minEpoch) * 450;
  const y = (value: number) => 208 - value / maxY * 176;
  const format = (value: number) => rate ? `${Math.round(value * 100)}%` : value.toFixed(2);
  return <figure className="curve-panel">
    <figcaption>{title}</figcaption>
    <svg viewBox="0 0 530 252" role="img" aria-label={title}>
      {[0, 0.25, 0.5, 0.75, 1].map(t => <g key={t}>
        <line x1="52" x2="502" y1={y(t * maxY)} y2={y(t * maxY)} stroke="var(--border-main)" />
        <text x="44" y={y(t * maxY) + 4} textAnchor="end" fontSize="11" fill="var(--text-muted)">{format(t * maxY)}</text>
      </g>)}
      {series.map(s => {
        let drawing = false;
        const path = s.points.map(p => {
          const value = p[s.metric];
          if (value == null) { drawing = false; return ''; }
          const segment = `${drawing ? 'L' : 'M'}${x(p.epoch)},${y(value)}`;
          drawing = true;
          return segment;
        }).join(' ');
        return <g key={s.label}>
          <path d={path} fill="none" stroke={s.color} strokeWidth="2" strokeDasharray={s.dashed ? '5 4' : undefined} />
          {s.points.filter(p => p[s.metric] != null).map(p => <circle key={p.epoch} cx={x(p.epoch)} cy={y(p[s.metric] as number)} r="3" fill={s.color}>
            <title>{s.label} · Epoch {p.epoch}: {format(p[s.metric] as number)}</title>
          </circle>)}
        </g>;
      })}
      <text x="52" y="229" fontSize="11" fill="var(--text-muted)">{minEpoch}</text>
      {maxEpoch !== minEpoch && <text x="502" y="229" textAnchor="end" fontSize="11" fill="var(--text-muted)">{maxEpoch}</text>}
      <text x="275" y="246" textAnchor="middle" fontSize="11" fill="var(--text-muted)">Epoch</text>
    </svg>
    <div className="curve-legend">{series.filter(s => s.points.some(p => p[s.metric] != null)).map(s => <span key={s.label}>
      <i style={{ background: s.color }} />{s.label}
    </span>)}</div>
  </figure>;
}

export function TrainingCurves({ first, second }: { first: ImportedRun | null; second: ImportedRun | null }) {
  const losses: Series[] = [];
  const maps: Series[] = [];
  for (const [run, color] of [[first, '#d97706'], [second, '#475569']] as const) {
    if (!run?.history?.length) continue;
    losses.push({ label: `${run.model} · train`, color, points: run.history, metric: 'trainLoss' });
    losses.push({ label: `${run.model} · val`, color, points: run.history, metric: 'valLoss', dashed: true });
    maps.push({ label: run.model, color, points: run.history, metric: 'map50' });
  }
  const hasMeasurements = [...losses, ...maps].some(s => s.points.some(p => p[s.metric] != null));
  if (!hasMeasurements) return <p className="curve-empty">Chưa có giá trị lịch sử epoch. Nhập trường history với trainLoss, valLoss hoặc map50 để xem biểu đồ.</p>;
  return <>
    <div className="grid-2"><Plot title="Loss theo epoch" series={losses} /><Plot title="mAP@0.50 theo epoch" series={maps} rate /></div>
    <p className="form-hint">Biểu đồ lấy từ history của lượt đang chọn. map50 là chỉ số theo split khai báo trong lượt; giá trị null được giữ trống.</p>
  </>;
}
