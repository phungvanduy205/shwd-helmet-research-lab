const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const ts = require('typescript');

function load(relative, resolve = require) {
  const source = fs.readFileSync(path.join(__dirname, '..', relative), 'utf8');
  const code = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText;
  const exports = {};
  new Function('exports', 'require', code)(exports, resolve);
  return exports;
}
const validation = load('src/utils/validation.ts');
const validate = validation.validateImportPayload;
const base = { id: 'qa-only', model: 'YOLOv8', variant: 'n', split: 'val', imgsz: 640, batch: 1, hardware: 'QA fixture', timingMethod: 'QA fixture', metrics: { precision: null, recall: null, map50: null, map5095: null, fps: null, latencyMs: null } };
const check = (patch = {}, existing = []) => validate(JSON.stringify({ version: 1, runs: [{ ...base, ...patch }] }), existing);
assert.equal(check().isValid, true);
assert.equal(check({ metrics: { precision: 0, recall: 1 } }).runs[0].metrics.precision, 0);
for (const value of ['[]', 'null', '{}', '{broken', '{"version":1,"runs":[]}']) assert.equal(validate(value).isValid, false);
for (const patch of [
  { split: ['val'] }, { variant: ['s'] }, { model: 'SSD' }, { metrics: [] }, { metrics: null },
  { imgsz: 0 }, { imgsz: 1.5 }, { batch: -1 }, { hardware: '' }, { timingMethod: [] },
  { metrics: { map50: 95 } }, { metrics: { precision: '0.9' } }, { metrics: { fps: 0 } },
  { perClass: { hat: { recall: -0.1 } } }, { history: [{ epoch: 0 }] },
  { history: [{ epoch: 1, trainLoss: 'wrong' }] }, { history: [{ epoch: 1, valLoss: -1 }] },
  { history: [{ epoch: 1, map50: 1.1 }] }, { history: [{ epoch: 2 }, { epoch: 1 }] },
  { history: [{ epoch: 1 }, { epoch: 1 }] },
]) assert.equal(check(patch).isValid, false, JSON.stringify(patch));
assert.equal(check({}, [base]).isValid, false);
assert.equal(validate(JSON.stringify({ version: 1, runs: [base, base] })).isValid, false);
assert.equal(validate('{"version":1,"runs":[{"imgsz":1e400}]}').isValid, false);
assert.equal(check({ history: [{ epoch: 1, trainLoss: 0, map50: 0 }, { epoch: 2, map50: null }] }).isValid, true);
let stored = null;
global.localStorage = { getItem: () => stored, setItem: (_key, value) => { stored = value; }, removeItem: () => { stored = null; } };
const storage = load('src/utils/storage.ts', name => name === './validation' ? validation : require(name));
for (stored of ['[{}]', '[null]', '{}', '[]', null]) assert.deepEqual(storage.loadStoredRuns(), []);
const valid = check().runs;
assert.equal(storage.saveStoredRuns(valid), true);
assert.equal(storage.loadStoredRuns()[0].id, base.id);
assert.equal(storage.loadStoredRuns()[0].importedAt, valid[0].importedAt);
assert.equal(storage.clearStoredRuns(), true);
assert.deepEqual(storage.loadStoredRuns(), []);
const readData = name => JSON.parse(fs.readFileSync(path.join(__dirname, '../public/data', name), 'utf8'));
const stats = readData('dataset.json').statistics;
const bySplit = Object.fromEntries(stats.map(row => [row.split, row]));
assert.deepEqual(
  { train: bySplit.train.images, val: bySplit.val.images, test: bySplit.test.images, combined: bySplit.combined.images },
  { train: 7000, val: 1500, test: 1500, combined: 10000 },
);
assert.equal(bySplit.combined.total_objects, 131646);
const samples = readData('samples.json');
assert.equal(samples.length, 18);
for (const split of ['train', 'val', 'test']) assert.ok(samples.some(sample => sample.split === split));
for (const sample of samples) {
  // Dataset images are served by the FastAPI dataset route in development;
  // they are intentionally not copied into the frontend public bundle.
  assert.ok(typeof sample.src === 'string' && sample.src.startsWith('/api/dataset/images/'));
  assert.ok(sample.boxes.every(box => box.length === 5 && [0, 1].includes(box[0]) && box.slice(1).every(n => Number.isFinite(n) && n >= 0 && n <= 1)));
}
console.log('PASS: dataset totals, sample assets, metric validation, rejection and storage recovery. QA fixtures are not installed into the application.');
