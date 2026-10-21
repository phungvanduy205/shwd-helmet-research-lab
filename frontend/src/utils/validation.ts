import type { EpochPoint,ImportedRun,MetricValues,PerClassMetrics,ValidationResult } from '../types/experiments';

const isObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);
const isInteger = (value: unknown): value is number =>
  typeof value === 'number' && Number.isSafeInteger(value) && value > 0;
const rates = ['precision', 'recall', 'map50', 'map5095'] as const;

export function validateImportPayload(text: string, existing: ImportedRun[] = []): ValidationResult {
  const errors: string[] = [];
  if (new TextEncoder().encode(text).length > 5 * 1024 * 1024) {
    return { isValid: false, errors: ['Tệp vượt quá giới hạn 5 MB.'] };
  }
  let data: unknown;
  try { data = JSON.parse(text); }
  catch { return { isValid: false, errors: ['Tệp không phải JSON hợp lệ.'] }; }
  if (!isObject(data) || data.version !== 1 || !Array.isArray(data.runs) || !data.runs.length) {
    return { isValid: false, errors: ['Yêu cầu đối tượng JSON có version: 1 và mảng runs không rỗng.'] };
  }

  const ids = new Set(existing.map(run => run.id));
  const normalized: ImportedRun[] = [];
  const numberOrNull = (value: unknown, path: string, kind: 'rate' | 'positive' | 'loss'): number | null => {
    if (value === undefined || value === null) return null;
    const valid = typeof value === 'number' && Number.isFinite(value) &&
      (kind === 'rate' ? value >= 0 && value <= 1 : kind === 'positive' ? value > 0 : value >= 0);
    if (!valid) {
      errors.push(`${path}: cần null hoặc số hữu hạn ${kind === 'rate' ? 'trong [0, 1]' : kind === 'positive' ? 'lớn hơn 0' : 'không âm'}.`);
      return null;
    }
    return value as number;
  };
  const classMetrics = (raw: Record<string, unknown>, path: string) => Object.fromEntries(
    rates.map(key => [key, numberOrNull(raw[key], `${path}.${key}`, 'rate')])
  ) as NonNullable<PerClassMetrics['hat']>;

  data.runs.forEach((raw: unknown, index: number) => {
    const path = `Lượt #${index + 1}`;
    if (!isObject(raw)) { errors.push(`${path}: phải là đối tượng JSON.`); return; }
    const id = typeof raw.id === 'string' ? raw.id.trim() : '';
    if (!id || ids.has(id)) errors.push(`${path}: ID rỗng hoặc trùng với lượt đã có.`);
    ids.add(id);
    if (raw.model !== 'YOLOv8' && raw.model !== 'YOLO11') errors.push(`${path}: model phải là YOLOv8 hoặc YOLO11.`);
    if (typeof raw.variant !== 'string' || !['n', 's', 'm', 'l', 'x'].includes(raw.variant)) errors.push(`${path}: variant phải là n/s/m/l/x.`);
    if (typeof raw.split !== 'string' || !['train', 'val', 'test'].includes(raw.split)) errors.push(`${path}: split phải là train/val/test.`);
    for (const key of ['imgsz', 'batch'] as const) {
      if (!isInteger(raw[key])) errors.push(`${path}.${key}: phải là số nguyên dương hữu hạn.`);
    }
    for (const key of ['hardware', 'timingMethod'] as const) {
      if (typeof raw[key] !== 'string' || !raw[key].trim()) errors.push(`${path}.${key}: cần chuỗi văn bản không rỗng.`);
    }
    if (!isObject(raw.metrics)) errors.push(`${path}.metrics: cần đối tượng chỉ số.`);
    const sourceMetrics = isObject(raw.metrics) ? raw.metrics : {};
    const metrics: MetricValues = {
      ...classMetrics(sourceMetrics, `${path}.metrics`),
      fps: numberOrNull(sourceMetrics.fps, `${path}.metrics.fps`, 'positive'),
      latencyMs: numberOrNull(sourceMetrics.latencyMs, `${path}.metrics.latencyMs`, 'positive'),
    };
    const perClass: PerClassMetrics = {};
    if (raw.perClass !== undefined) {
      if (!isObject(raw.perClass)) errors.push(`${path}.perClass: cần đối tượng JSON.`);
      else for (const key of ['hat', 'person'] as const) {
        const value = raw.perClass[key];
        if (value !== undefined) {
          if (!isObject(value)) errors.push(`${path}.perClass.${key}: cần đối tượng chỉ số.`);
          else perClass[key] = classMetrics(value, `${path}.perClass.${key}`);
        }
      }
    }
    const history: EpochPoint[] = [];
    if (raw.history !== undefined) {
      if (!Array.isArray(raw.history)) errors.push(`${path}.history: cần mảng các epoch.`);
      else {
        let previous = 0;
        for (const [pointIndex, point] of raw.history.entries()) {
          const hp = `${path}.history[${pointIndex}]`;
          if (!isObject(point)) { errors.push(`${hp}: cần đối tượng JSON.`); continue; }
          if (!isInteger(point.epoch) || point.epoch <= previous) errors.push(`${hp}.epoch: cần số nguyên dương, tăng dần và không trùng.`);
          if (isInteger(point.epoch)) previous = point.epoch;
          history.push({
            epoch: point.epoch as number,
            trainLoss: numberOrNull(point.trainLoss, `${hp}.trainLoss`, 'loss'),
            valLoss: numberOrNull(point.valLoss, `${hp}.valLoss`, 'loss'),
            map50: numberOrNull(point.map50, `${hp}.map50`, 'rate'),
          });
        }
      }
    }
    normalized.push({
      id, model: raw.model as ImportedRun['model'], variant: raw.variant as ImportedRun['variant'],
      split: raw.split as ImportedRun['split'], imgsz: raw.imgsz as number, batch: raw.batch as number,
      hardware: typeof raw.hardware === 'string' ? raw.hardware.trim() : '',
      timingMethod: typeof raw.timingMethod === 'string' ? raw.timingMethod.trim() : '',
      metrics, perClass, history, importedAt: new Date().toISOString(),
    });
  });
  // Reject invalid batches atomically; never retain only their valid rows.
  return errors.length ? { isValid: false, errors } : {
    isValid: true, runs: normalized, message: `Đã xác thực ${normalized.length} lượt thực nghiệm.`,
  };
}
