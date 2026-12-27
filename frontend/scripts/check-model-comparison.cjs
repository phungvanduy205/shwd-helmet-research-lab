const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const ts = require('typescript');

async function main() {
  const source = fs.readFileSync(path.join(__dirname, '../src/utils/modelComparison.ts'), 'utf8');
  const output = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.ES2022 } }).outputText;
  const { compareModelValues: compare, reviewedRegionRate: ratio, pairedTestRun } = await import(`data:text/javascript;base64,${Buffer.from(output).toString('base64')}`);
  const val = { id: 'a-val', model: 'YOLOv8', split: 'val', checkpointSha256: 'a'.repeat(64) };
  const test = { ...val, id: 'a-test', split: 'test' };
  const unrelated = { ...test, id: 'other-test' };
  assert.equal(pairedTestRun(val, [unrelated, test]), test);
  assert.equal(pairedTestRun(test, []), test);
  assert.equal(pairedTestRun(val, [unrelated]), null);
  assert.equal(pairedTestRun(val, [{ ...test, checkpointSha256: 'b'.repeat(64) }]), null);
  assert.equal(pairedTestRun({ ...val, checkpointSha256: undefined }, [test]), null);
  assert.deepEqual(compare(.92, .91), { winner: 'first', gap: 1 });
  assert.deepEqual(compare(.91, .92), { winner: 'second', gap: 1 });
  assert.deepEqual(compare(.900001, .9), { winner: 'tie', gap: 0 });
  assert.deepEqual(compare(.900049, .900051), { winner: 'second', gap: .01 });
  assert.deepEqual(compare(5, 7, 'count', 'lower'), { winner: 'first', gap: 2 });
  assert.deepEqual(compare(7, 5, 'count', 'lower'), { winner: 'second', gap: 2 });
  assert.equal(compare(0, .9).winner, 'second');
  for (const value of [null, undefined, NaN, Infinity, -1, 1.1]) {
    assert.equal(compare(value, .9).winner, 'unknown');
    assert.equal(compare(.9, value).winner, 'unknown');
  }
  assert.equal(compare(1.5, 2, 'count').winner, 'unknown');
  assert.equal(ratio(0, 10), 0);
  assert.equal(ratio(5, 10), .5);
  assert.equal(ratio(null, 10), null);
  assert.equal(ratio(1, 0), null);
  assert.equal(ratio(11, 10), null);
  const data = JSON.parse(fs.readFileSync(path.join(__dirname, '../public/data/clean-validation.json'), 'utf8'));
  const a = data.models.find(m => m.id === 'yolov8').metrics;
  const b = data.models.find(m => m.id === 'yolo11').metrics;
  assert.equal(compare(a.precision, b.precision).winner, 'first');
  assert.equal(compare(a.recall, b.recall).winner, 'first');
  assert.equal(compare(a.map50, b.map50).winner, 'first');
  assert.equal(compare(a.map5095, b.map5095).winner, 'second');
  console.log('Symmetric model comparison checks PASS');
}
main().catch(error => { console.error(error); process.exitCode = 1; });
