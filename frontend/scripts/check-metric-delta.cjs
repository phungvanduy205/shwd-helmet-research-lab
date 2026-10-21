const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const ts = require('typescript');

async function main() {
  const source = fs.readFileSync(path.join(__dirname, '../src/utils/metricDelta.ts'), 'utf8');
  const output = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.ES2022, target: ts.ScriptTarget.ES2022 } }).outputText;
  const m = await import(`data:text/javascript;base64,${Buffer.from(output).toString('base64')}`);
  const up = m.computeMetricDelta(.91, .90, { direction: 'higher', unit: 'rate' });
  assert.equal(up.status, 'better');
  assert.equal(up.formattedDelta, '+1.00%');
  assert.ok(up.title.includes('điểm phần trăm'));
  assert.ok(up.ariaLabel.includes('điểm phần trăm'));
  assert.ok(Math.abs(up.delta - 1) < 1e-10, 'Rate deltas must use percentage points');
  assert.equal(m.computeMetricDelta(2.8, 2.9, { direction: 'lower', unit: 'number' }).status, 'better');
  assert.equal(m.computeMetricDelta(31, 29, { direction: 'lower', unit: 'ms' }).status, 'worse');
  for (const value of [null, undefined, NaN, Infinity]) {
    assert.equal(m.computeMetricDelta(value, .9).status, 'unavailable');
  }
  assert.equal(m.computeMetricDelta(0, .1, { direction: 'higher' }).status, 'worse');
  assert.equal(m.computeMetricDelta(.900001, .9, { direction: 'higher', unit: 'rate' }).status, 'neutral');
  assert.equal(m.calculateF1(0, 0), 0);
  assert.equal(m.calculateF1(null, .9), null);
  assert.equal(m.calculateF1(1.1, .9), null, 'Invalid rate must not become an F1 measurement');
  assert.equal(m.getMetricDirection('valTrainLossGap'), undefined, 'Loss gap has no universal improvement direction');
  assert.equal(m.getMetricDirection('support'), undefined, 'More labeled objects is not improved model quality');
  assert.equal(m.getMetricDirection('unknown_metric'), undefined);
  assert.equal(m.computeMetricDelta(.9, .8, { metricId: 'unknown_metric' }).status, 'unavailable');
  assert.equal(m.getMetricDirection('latency'), 'lower');
  const hardware = 'RTX 3050';
  assert.equal(m.canCompareSpeed({ hardware }, { hardware }), false, 'Unknown timing method cannot certify comparable speed');
  assert.equal(m.canCompareSpeed({ hardware, timingMethod: 'A' }, { hardware, timingMethod: 'B' }), false);
  assert.equal(m.canCompareSpeed({ hardware, timingMethod: 'A' }, { hardware: 'CPU', timingMethod: 'A' }), false);
  assert.equal(m.canCompareSpeed({ hardware, timingMethod: 'A', imgsz: 640, batch: 1 }, { hardware, timingMethod: 'A', imgsz: 640, batch: 1 }), true);
  console.log('Metric delta regression checks PASS');
}

main().catch(error => { console.error(error); process.exitCode = 1; });
