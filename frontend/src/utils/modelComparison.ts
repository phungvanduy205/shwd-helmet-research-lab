export type ComparisonUnit = 'rate' | 'count';
export type ComparisonWinner = 'first' | 'second' | 'tie' | 'unknown';

// Only the TEST report stores the gap verified against the matching VAL checkpoint.
export function pairedTestRun<T extends { id: string; model: string; split: string; checkpointSha256?: string }>(
  run: T | null, runs: T[]
): T | null {
  if (!run || run.split === 'test') return run;
  if (run.split !== 'val' || !run.id.endsWith('-val') || !/^[a-f0-9]{64}$/i.test(run.checkpointSha256 ?? '')) return null;
  const testId = run.id.slice(0, -4) + '-test';
  return runs.find(candidate => candidate.id === testId && candidate.split === 'test'
    && candidate.model === run.model && candidate.checkpointSha256 === run.checkpointSha256) ?? null;
}

export function compareModelValues(
  first: number | null | undefined,
  second: number | null | undefined,
  unit: ComparisonUnit = 'rate',
  direction: 'higher' | 'lower' = 'higher'
): { winner: ComparisonWinner; gap: number | null } {
  const valid = (value: unknown): value is number => typeof value === 'number'
    && Number.isFinite(value) && value >= 0
    && (unit === 'rate' ? value <= 1 : Number.isInteger(value));
  if (!valid(first) || !valid(second)) return { winner: 'unknown', gap: null };
  // Match the displayed precision: an invisible difference is not a winner.
  const scale = unit === 'rate' ? 100 : 1;
  const a = Number((first * scale).toFixed(unit === 'rate' ? 2 : 0));
  const b = Number((second * scale).toFixed(unit === 'rate' ? 2 : 0));
  const gap = Number(Math.abs(a - b).toFixed(2));
  if (gap === 0) return { winner: 'tie', gap: 0 };
  return { winner: (direction === 'higher' ? a > b : a < b) ? 'first' : 'second', gap };
}

export function reviewedRegionRate(value: number | null, total: number): number | null {
  return value !== null && Number.isInteger(value) && value >= 0
    && Number.isInteger(total) && total > 0 && value <= total ? value / total : null;
}
