import { ComparisonUnit, compareModelValues } from '../utils/modelComparison';
import './model-comparison-table.css';

export interface ComparisonRow {
  id: string;
  label: string;
  note?: string;
  first: number | null | undefined;
  second: number | null | undefined;
  unit?: ComparisonUnit;
  direction?: 'higher' | 'lower';
}

export function ComparisonVerdict({ first, second, unit = 'rate', direction = 'higher' }: Omit<ComparisonRow, 'id' | 'label'>) {
  const { winner, gap } = compareModelValues(first, second, unit, direction);
  if (winner === 'unknown') return <span className="mc-verdict is-neutral">Chưa đủ số liệu</span>;
  if (winner === 'tie') return <span className="mc-verdict is-neutral">= Ngang nhau ở mức làm tròn</span>;
  const model = winner === 'first' ? 'YOLOv8' : 'YOLO11';
  const difference = gap!.toLocaleString('vi-VN', { minimumFractionDigits: unit === 'rate' ? 2 : 0, maximumFractionDigits: 2 });
  return <span className="mc-verdict">
    <strong>{model} {direction === 'lower' ? 'ít hơn' : 'cao hơn'}</strong>
    <span>{difference} {unit === 'rate' ? 'điểm %' : 'đối tượng'}</span>
  </span>;
}

export function ModelComparisonTable({ rows, caption }: { rows: ComparisonRow[]; caption: string }) {
  return <div className="mc-table-wrap" role="region" aria-label={caption} tabIndex={0}>
    <table className="mc-table">
      <caption>{caption}</caption>
      <thead><tr><th scope="col">Chỉ số</th><th scope="col">YOLOv8</th><th scope="col">YOLO11</th><th scope="col">Đối chiếu hai mô hình</th></tr></thead>
      <tbody>{rows.map(row => {
        const unit = row.unit ?? 'rate';
        const { winner } = compareModelValues(row.first, row.second, unit, row.direction);
        const format = (value: number | null | undefined) => typeof value !== 'number' || !Number.isFinite(value)
          || value < 0 || (unit === 'rate' ? value > 1 : !Number.isInteger(value)) ? '—'
          : unit === 'rate' ? `${(value * 100).toLocaleString('vi-VN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}%` : value.toLocaleString('vi-VN');
        return <tr key={row.id}>
          <th scope="row">{row.label}{row.note && <span className="mc-row-note">{row.note}</span>}</th>
          <td className={winner === 'first' ? 'mc-value is-higher' : 'mc-value'}>{format(row.first)}{winner === 'first' && <span className="mc-value-hint">▲ {row.direction === 'lower' ? 'Ít hơn' : 'Cao hơn'}</span>}</td>
          <td className={winner === 'second' ? 'mc-value is-higher' : 'mc-value'}>{format(row.second)}{winner === 'second' && <span className="mc-value-hint">▲ {row.direction === 'lower' ? 'Ít hơn' : 'Cao hơn'}</span>}</td>
          <td><ComparisonVerdict {...row} /></td>
        </tr>;
      })}</tbody>
    </table>
  </div>;
}
