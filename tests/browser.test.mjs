// End-to-end checks in headless Chromium: the Live Lab served as a static site.
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { readFile, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { extname, join, normalize } from 'node:path';
import { after, before, test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';

import { MAX_ISSUE_URL, extractCard, submissionText, validateCard, verifyLabCard, verifyMergeCard } from '../web/js/community.js';
import { matchedSize, matchedTokenWidth, parameterCount, tokenParameterCount } from '../web/js/models.js';
import { parseRecoveryWindows, recoveryCard, recoveryConfig, runRecoveryUnit, verifyRecoveryCard } from '../web/js/recovery.js';
import { RESULT_CARD_VERSION, SPEC } from '../web/js/workunits.js';
import { describeSample, sampleTitle } from '../web/js/sample.js';
import { describeDataset } from '../web/js/slices.js';
import { sessions } from '../web/js/splits.js';
import { lineSlice, makeCard, publishedSlices, writeSliceFolder } from './fixtures.mjs';

const { chromium } = createRequire(import.meta.url)('playwright');
const WEB = fileURLToPath(new URL('../web/', import.meta.url));
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm', '.bin': 'application/octet-stream' };
const ATTACK = '<img src=x onerror="window.__pwned=1">';

let server;
let browser;
let base;
const overrides = new Map(); // path -> body, to serve fixture data in place of the real file
const holds = new Map(); // path -> promise the server waits for before answering, to delay a file

before(async () => {
  server = createServer(async (req, res) => {
    const path = normalize(decodeURIComponent(new URL(req.url, 'http://x').pathname)).replace(/^(\.\.[/\\])+/, '');
    await holds.get(path);
    if (overrides.has(path)) {
      res.writeHead(200, { 'content-type': path.endsWith('/') ? TYPES['.html'] : TYPES[extname(path)] ?? 'application/json' });
      res.end(overrides.get(path));
      return;
    }
    const file = join(WEB, path.endsWith('/') ? `${path}index.html` : path);
    try {
      const body = await readFile(file);
      res.writeHead(200, { 'content-type': TYPES[extname(file)] ?? 'application/octet-stream' });
      res.end(body);
    } catch {
      res.writeHead(404);
      res.end();
    }
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  base = `http://127.0.0.1:${server.address().port}/`;
  browser = await chromium.launch(process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH } : {});
});

after(async () => {
  await browser?.close();
  server?.close();
});

async function openLab(init, arg) {
  const page = await browser.newPage();
  if (init) await page.addInitScript(init, arg);
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(base);
  await page.waitForFunction(() => document.getElementById('backend-status').textContent.startsWith('Computing'), null, { timeout: 60000 });
  return { page, errors };
}

async function loadSlices(page, slices) {
  await page.click('.tabs button[data-tab="data"]');
  await page.setInputFiles('#slice-files', writeSliceFolder(slices));
  await page.waitForFunction(() => /loaded/.test(document.getElementById('slice-status').textContent), null, { timeout: 10000 });
  await page.click('.tabs button[data-tab="lab"]');
}

async function train(page, family, epochs = '1') {
  await page.click(`#families button[data-family="${family}"]`);
  await page.fill('#epochs', epochs);
  await page.selectOption('#ntrain', '400');
  await page.click('#train');
  await page.waitForFunction(() => /^(Done|Stopped)/.test(document.getElementById('lab-status').textContent), null, { timeout: 120000 });
}

async function runUnit(page, unit) {
  await page.click('.tabs button[data-tab="units"]');
  await page.fill('#wu-number', String(unit));
  await page.click('#wu-run');
  await page.waitForFunction((u) => document.getElementById('wu-status').textContent.startsWith(`Unit ${u} finished`), unit, { timeout: 180000 });
  const card = JSON.parse(await page.textContent('#wu-card'));
  await page.evaluate(() => (document.getElementById('wu-status').textContent = ''));
  return card;
}

// A Track A or merge unit run again as the ingestion workflow does, in Node.
const RUN_UNIT = fileURLToPath(new URL('../tools/run_unit.mjs', import.meta.url));
const recompute = async (unit, spec = SPEC) => JSON.parse((await promisify(execFile)(process.execPath, [RUN_UNIT, spec, String(unit)])).stdout.trim().split('\n').pop());

test('HTML in slice metadata is displayed literally, never run', async () => {
  const { page, errors } = await openLab();
  await loadSlices(page, [{ meta: { id: ATTACK, group: '<b>carrier</b>' }, bytes: lineSlice(2.4) }]);

  await page.click('.tabs button[data-tab="data"]');
  assert.equal(await page.textContent('#slice-table tbody td:first-child'), ATTACK);
  assert.equal(await page.locator('#slice-table img, #slice-table b').count(), 0);

  await page.click('.tabs button[data-tab="lab"]');
  await train(page, 'tone'); // trains on tones; the drift probe then reads out the Voyager groups
  assert.equal(await page.textContent('#probe tbody td:first-child'), '<b>carrier</b>');
  assert.equal(await page.locator('#probe img, #probe td b').count(), 0);
  assert.equal(await page.evaluate(() => window.__pwned), undefined);
  assert.deepEqual(errors, []);
  await page.close();
});

test('every Track A model trains, at the parameter count the size matching promises', async () => {
  const { page, errors } = await openLab();
  for (const arch of ['gru', 'lstm', 'attention']) {
    await page.selectOption('#arch', arch);
    await train(page, 'tone');
    const expected = parameterCount(arch, matchedSize(arch, 32)).toLocaleString('en-US');
    assert.match(await page.textContent('#lab-status'), new RegExp(`${expected} parameters`), arch);
    assert.ok(Number.isFinite(Number(await page.textContent('#gains tbody tr.current td:nth-child(4)'))), `${arch} reports a gain`);
  }
  assert.deepEqual(errors, []);
  await page.close();
});

test('both token models find the structure in Rosetta text but not in shuffled tokens', async () => {
  const { page, errors } = await openLab();
  await page.click('#families button[data-family="rosetta"]');
  await page.waitForFunction(() => document.getElementById('tb-status').textContent.startsWith('Rosetta'), null, { timeout: 60000 });
  const k = Number(await page.inputValue('#k'));
  const window = 32;
  const sizes = { gru: 32, transformer: matchedTokenWidth(k, window) };
  // The control that says how much of that structure is language: the same letters in random order.
  const ngram = await page.$$eval('#tb-entropy-table tbody tr', (trs) => trs.map((tr) => [...tr.cells].map((td) => td.textContent)));
  assert.deepEqual(ngram.map(([name]) => name), ['real', 'shuffled', 'Markov-1', 'letters shuffled']);
  const saved = Object.fromEntries(ngram.map(([name, none, ...context]) => [name, Number(none) - Math.min(...context.slice(0, 3).map(Number))]));
  assert.ok(saved.shuffled < saved['letters shuffled'] - 0.5 && saved['letters shuffled'] < saved.real - 0.1, JSON.stringify(saved));
  assert.match(await page.textContent('#tb-control-note'), /^Is it language\? .* So \d+% of the improvement is letter coding, and the order of the letters adds the other 0\.\d+ bits\.$/);
  assert.match(await page.textContent('#tb-pairs-note'), /two or three save 0\.\d+ bits here\. On 19 Markov-1 streams.* This stream beats all 19,.*Don’t read the gap between the real and Markov-1 rows as this/);
  for (const [arch, label] of [['gru', 'GRU'], ['transformer', 'Transformer']]) {
    await page.selectOption('#tb-lm-arch', arch);
    await page.click('#tb-lm');
    await page.waitForFunction(() => /^Done/.test(document.getElementById('tb-lm-status').textContent) && !document.getElementById('tb-lm').disabled, null, { timeout: 240000 });
    const parameters = tokenParameterCount(arch, sizes[arch], k, window).toLocaleString('en-US');
    assert.match(await page.textContent('#tb-lm-status'), new RegExp(`^Done: ${label}, ${parameters} parameters`), 'TF.js counts what the size matching promises');
    const rows = await page.$$eval('#tb-lm-table tbody tr', (trs) => trs.map((tr) => [...tr.cells].map((td) => td.textContent)));
    const bits = Object.fromEntries(rows.map(([name, model, , noContext]) => [name, { model: Number(model), noContext: Number(noContext) }]));
    assert.ok(bits.real.model < bits.shuffled.model - 0.5, `${arch}: ${JSON.stringify(bits)}`);
    const letters = bits['letters shuffled'].model;
    assert.ok(letters < bits.shuffled.model - 0.3, `${arch}: it learns the letters’ coding: ${JSON.stringify(bits)}`);
    assert.ok(Math.abs(bits.shuffled.model - bits.shuffled.noContext) < 0.3, `${arch}: early stopping keeps shuffled near its no-context entropy`);
    for (const [name, b] of Object.entries(bits)) assert.ok(b.model > 0.5, `${arch} ${name}: a model that could see the next token would score near 0 bits`);
    assert.equal(await page.isVisible('#tb-lm-sample'), true);
    // The GRU continues for 32 tokens; the transformer stops when its input would exceed its 32 trained positions.
    const generated = arch === 'gru' ? 32 : window + 1 - 16;
    assert.equal(await page.textContent('#tb-lm-generated-caption'), `The model’s ${generated}-token continuation (sampled)`);
  }
  assert.deepEqual(errors, []);
  await page.close();
});

const waitForPublished = (page) =>
  page.waitForFunction(() => /loaded from this site/.test(document.getElementById('slice-status').textContent), null, { timeout: 30000 });

test('no tab has an accessibility problem axe-core can find, in either theme, on a desktop or a phone', async () => {
  const axe = await readFile(createRequire(import.meta.url).resolve('axe-core/axe.min.js'), 'utf8');
  const check = async (colorScheme, viewport) => {
    const page = await browser.newPage({ colorScheme, viewport });
    await page.goto(base);
    await waitForPublished(page);
    await page.evaluate(axe);
    for (const tab of ['lab', 'units', 'recovery', 'contributions', 'data', 'about']) {
      await page.click(`.tabs button[data-tab="${tab}"]`);
      await page.waitForTimeout(500); // for what the tab loads or draws when it's first shown
      const { violations } = await page.evaluate(() => axe.run(document, { resultTypes: ['violations'] }));
      assert.deepEqual(violations.map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(' ')).join(', ')}`), [], `${tab}, ${colorScheme}, ${viewport.width} px`);
    }
    await page.close();
  };
  await Promise.all([check('light', { width: 1280, height: 900 }), check('dark', { width: 390, height: 844 })]);
});

test('the published slices load at startup, and the gains table says whether each real family was held out', async () => {
  const published = await publishedSlices();
  const { page, errors } = await openLab();
  await waitForPublished(page);
  assert.equal(await page.locator('#slice-table tbody tr').count(), published.length);

  for (const family of ['voyager', 'offsource']) {
    const own = published.filter((s) => s.family === family);
    assert.ok(own.length, `${family} slices are published`);
    assert.equal(await page.isDisabled(`#families button[data-family="${family}"]`), false);
    await train(page, family);
    const label = await page.textContent('#gains tbody tr.current td:first-child');
    if (sessions(own).length < 2) assert.match(label, /not held out/);
    else assert.doesNotMatch(label, /not held out/);
    const rows = await page.$$eval('#gains tbody tr td:first-child', (tds) => tds.map((td) => td.textContent));
    assert.ok(rows.some((r) => r.startsWith('Voyager 1')) && rows.some((r) => r.startsWith('Off-source')), 'both real families are evaluated');
  }
  assert.deepEqual(errors, []);
  await page.close();
});

test('Track B finds held-out structure in Voyager data but not in off-source noise', async () => {
  const { page, errors } = await openLab();
  await waitForPublished(page);
  const entropyTable = async (label) => {
    await page.waitForFunction((l) => document.getElementById('tb-status').textContent.startsWith(l), label, { timeout: 120000 });
    const rows = await page.$$eval('#tb-entropy-table tbody tr', (trs) => trs.map((tr) => [...tr.cells].map((td) => td.textContent)));
    return Object.fromEntries(rows.map(([name, ...cells]) => [name, cells.slice(0, 4).map(Number)]));
  };

  await page.click('#families button[data-family="voyager"]');
  const voyager = await entropyTable('Voyager');
  assert.match(await page.textContent('#tb-status'), /whole scans \(4 scans from 2 observing sessions, 2016-09-19 and 2020-07-16; holding out whole sessions needs 3\); 45 test tokens scored/);
  assert.match(await page.textContent('#tb-notes'), /Training scans come from 2016-09-19 and 2020-07-16, validation and test scans from 2020-07-16\. The validation and test scans share a session with training scans, so this is a within-session holdout\./);
  assert.match(await page.textContent('#lab-viewport .hud-telemetry'), /Data from Voyager 1 · 2016-09-19 and 2020-07-16: 4 scans in 2 observing sessions/);
  // Why the control row starts low and what context adds, from this run's numbers.
  const note = await page.textContent('#tb-control-note');
  assert.match(note, /Off-source’s 144 frames/);
  assert.match(note, new RegExp(`Context is the test\\. With up to 3 tokens of it, Off-source .* while Voyager 1 improves by ${(voyager.real[0] - Math.min(...voyager.real.slice(1))).toFixed(2)} bits at best`));
  assert.ok(voyager.real[3] < voyager.real[0] - 1, `context predicts Voyager's next token: ${voyager.real}`);
  assert.ok(voyager.shuffled[3] > voyager.shuffled[0] - 0.25, `but not once its order is shuffled: ${voyager.shuffled}`);
  const control = voyager['Off-source (control)'];
  assert.ok(control[3] > control[0], `what Voyager's model learned doesn't transfer to off-source noise: ${control}`);

  await page.click('#tb-lm');
  await page.waitForFunction(() => /^Done/.test(document.getElementById('tb-lm-status').textContent), null, { timeout: 240000 });
  const lm = await page.$$eval('#tb-lm-table tbody tr', (trs) => trs.map((tr) => [...tr.cells].map((td) => td.textContent)));
  const controlRow = lm.find(([name]) => name === 'Off-source (control)');
  assert.ok(controlRow && Number.isFinite(Number(controlRow[1])), 'the token model is also scored on the control');
  assert.equal(controlRow[5], 'real model');

  await page.click('#families button[data-family="offsource"]');
  const offsource = await entropyTable('Off-source');
  assert.match(await page.textContent('#tb-status'), /whole scans \(3 scans, all from one observing session\)/);
  assert.ok(offsource.real[3] > offsource.real[0] - 0.25, `no held-out structure in off-source noise: ${offsource.real}`);
  assert.deepEqual(errors, []);
  await page.close();
});

// The SETI targets and the blind windows are each other's control: both plural names.
test('Track B’s control note writes a plural family name’s possessive with the apostrophe alone', async () => {
  const { page, errors } = await openLab();
  await waitForPublished(page);
  for (const [family, own, control] of [['stars', 'SETI targets', 'Blind windows'], ['blind-window', 'Blind windows', 'SETI targets']]) {
    await page.click(`#families button[data-family="${family}"]`);
    await page.waitForFunction((l) => document.getElementById('tb-status').textContent.startsWith(l) && !document.getElementById('tb-control-note').hidden, own, { timeout: 120000 });
    const note = await page.textContent('#tb-control-note');
    assert.match(note, new RegExp(`${control}’ \\d+ frames`), note);
    assert.match(note, new RegExp(`${own}’ (commonest )?training token`), note);
    assert.doesNotMatch(note, /s’s\b/, note);
  }
  assert.deepEqual(errors, []);
  await page.close();
});

// Runs in a test-only page against the real layers (web/js/layers.js), on TF.js's CPU backend.
const LAYER_CHECKS = `<!doctype html><meta charset="utf-8"><script type="module">
import { LayerNorm, attentionStates, buildTokenModel } from '/js/layers.js';
const tf = globalThis.tf;
await tf.setBackend('cpu');
const maxDiff = (a, b) => tf.tidy(() => tf.max(tf.abs(tf.sub(a, b))).dataSync()[0]);
const out = {};

// Changing tokens from position 20 on must leave the logits at positions 0-19 exactly unchanged.
const k = 16;
const lm = buildTokenModel(k, 7, 'transformer');
const tokens = Array.from({ length: 32 }, (_, i) => (i * 7 + 3) % k);
const changed = tokens.map((t, i) => (i >= 20 ? (t + 5) % k : t));
const logits = (seq) => lm.apply(tf.oneHot(tf.tensor2d(seq, [1, seq.length], 'int32'), k).cast('float32'));
const [a, b] = [logits(tokens), logits(changed)];
out.tokenEarlier = maxDiff(a.slice([0, 0, 0], [1, 20, k]), b.slice([0, 0, 0], [1, 20, k]));
out.tokenLater = maxDiff(a.slice([0, 20, 0], [1, 12, k]), b.slice([0, 20, 0], [1, 12, k]));
// A shorter input gives the same logits as the prefix of a longer one.
out.tokenPrefix = maxDiff(logits(tokens.slice(0, 8)), a.slice([0, 0, 0], [1, 8, k]));

// Track A's attention block on continuous frames: the same causality check.
const input = tf.input({ shape: [null, 64] });
const block = tf.model({ inputs: input, outputs: attentionStates(input, 24, 3) });
const frames = tf.randomNormal([1, 16, 64], 0, 1, 'float32', 5);
const later = tf.concat([frames.slice([0, 0, 0], [1, 10, 64]), tf.randomNormal([1, 6, 64], 0, 1, 'float32', 6)], 1);
const [fa, fb] = [block.apply(frames), block.apply(later)];
out.frameEarlier = maxDiff(fa.slice([0, 0, 0], [1, 10, -1]), fb.slice([0, 0, 0], [1, 10, -1]));
out.frameLater = maxDiff(fa.slice([0, 10, 0], [1, 6, -1]), fb.slice([0, 10, 0], [1, 6, -1]));

// The custom layer norm against TF.js's own, with a non-default scale and offset.
const x = tf.randomNormal([4, 7, 22], 0, 3, 'float32', 1);
const ours = new LayerNorm({});
const theirs = tf.layers.layerNormalization();
ours.apply(x);
theirs.apply(x);
const weights = [tf.randomNormal([22], 1, 0.5, 'float32', 2), tf.randomNormal([22], 0, 0.5, 'float32', 3)];
ours.setWeights(weights);
theirs.setWeights(weights);
out.normOutput = maxDiff(ours.apply(x), theirs.apply(x));
const loss = (layer) => () => layer.apply(x).square().sum();
const inputGrad = (layer) => tf.grad((v) => layer.apply(v).square().sum())(x);
out.normInputGradient = maxDiff(inputGrad(ours), inputGrad(theirs));
const paramGrads = (layer) => tf.variableGrads(loss(layer), layer.trainableWeights.map((w) => w.val)).grads;
const [g1, g2] = [paramGrads(ours), paramGrads(theirs)];
out.normParameterGradient = Math.max(...ours.trainableWeights.map((w, i) => maxDiff(g1[w.val.name], g2[theirs.trainableWeights[i].val.name])));
out.epsilon = theirs.epsilon;
window.__layerChecks = out;
</script>`;

// Track A's next-frame model as the engine builds it (tf.layers.gru then a dense layer, as in
// buildModel), with the reference weights of tests/track_a_gru.json: TF.js must reproduce the
// reference outputs that the Python port (tracks/recovery/learned.py) is also checked against.
const GRU_CHECK = `<!doctype html><meta charset="utf-8"><script type="module">
import '/vendor/tfjs/tf.min.js';
const tf = globalThis.tf;
await tf.setBackend('cpu');
const f = await (await fetch('/__test/track_a_gru.json')).json();
const maxDiff = (a, b) => tf.tidy(() => tf.max(tf.abs(tf.sub(a, tf.tensor(b)))).dataSync()[0]);
const build = (channels, units) => {
  const input = tf.input({ shape: [null, channels] });
  const gru = tf.layers.gru({ units, returnSequences: true });
  const dense = tf.layers.dense({ units: channels });
  const states = gru.apply(input);
  return { gru, dense, model: tf.model({ inputs: input, outputs: [states, dense.apply(states)] }) };
};
const { gru, dense, model } = build(f.channels, f.units);
gru.setWeights([tf.tensor2d(f.kernel), tf.tensor2d(f.recurrent_kernel), tf.tensor1d(f.bias)]);
dense.setWeights([tf.tensor2d(f.dense_kernel), tf.tensor1d(f.dense_bias)]);
const [states, prediction] = model.predict(tf.tensor3d(f.input));
window.__gruCheck = {
  states: maxDiff(states, f.states),
  prediction: maxDiff(prediction, f.prediction),
  parameters: build(64, 64).model.countParams(),
};
</script>`;

test('Track A’s GRU in TF.js reproduces the reference that the Python port is checked against', async () => {
  overrides.set('/__test/gru.html', GRU_CHECK);
  overrides.set('/__test/track_a_gru.json', await readFile(new URL('./track_a_gru.json', import.meta.url), 'utf8'));
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  try {
    await page.goto(`${base}__test/gru.html`);
    await page.waitForFunction(() => window.__gruCheck, null, { timeout: 60000 });
    const c = await page.evaluate(() => window.__gruCheck);
    assert.ok(c.states < 1e-5, `GRU states: ${c.states}`);
    assert.ok(c.prediction < 1e-5, `next-frame predictions: ${c.prediction}`);
    assert.equal(c.parameters, parameterCount('gru', 64), 'one bias per gate, as models.js counts');
    assert.deepEqual(errors, []);
  } finally {
    overrides.delete('/__test/gru.html');
    overrides.delete('/__test/track_a_gru.json');
    await page.close();
  }
});

test('attention is causal, and the custom layer norm matches TF.js’s', async () => {
  overrides.set('/__test/layers.html', LAYER_CHECKS);
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  try {
    await page.goto(`${base}__test/layers.html`);
    await page.waitForFunction(() => window.__layerChecks, null, { timeout: 60000 });
    const c = await page.evaluate(() => window.__layerChecks);
    assert.equal(c.tokenEarlier, 0, 'later tokens never change earlier logits (token transformer)');
    assert.ok(c.tokenLater > 0, 'and the check would see a change');
    assert.ok(c.tokenPrefix < 1e-6, `a prefix pass matches the full pass: ${c.tokenPrefix}`);
    assert.equal(c.frameEarlier, 0, 'later frames never change earlier states (Track A attention)');
    assert.ok(c.frameLater > 0);
    assert.equal(c.epsilon, 1e-3, 'the custom layer norm uses TF.js’s epsilon');
    assert.ok(c.normOutput < 1e-5, `layer-norm outputs: ${c.normOutput}`);
    assert.ok(c.normInputGradient < 1e-4, `layer-norm input gradients: ${c.normInputGradient}`);
    assert.ok(c.normParameterGradient < 1e-4, `layer-norm scale and offset gradients: ${c.normParameterGradient}`);
    assert.deepEqual(errors, []);
  } finally {
    overrides.delete('/__test/layers.html');
    await page.close();
  }
});

// Runs in a test-only page: the merge anchor (web/js/anchor.js) against the real token transformer.
const ANCHOR_CHECKS = `<!doctype html><meta charset="utf-8"><script type="module">
import { ANCHOR, anchorTheta0, flatten, layoutProblems } from '/js/anchor.js';
import { buildTokenModel } from '/js/layers.js';
const tf = globalThis.tf;
await tf.setBackend('cpu');
const model = buildTokenModel(ANCHOR.k, 1, ANCHOR.arch);
const theta0 = flatten(await anchorTheta0()); // checks the pinned SHA-256 with this browser's crypto
const tensors = model.weights.map((w, i, all) => {
  const start = all.slice(0, i).reduce((n, v) => n + v.shape.reduce((a, b) => a * b, 1), 0);
  return tf.tensor(theta0.subarray(start, start + w.shape.reduce((a, b) => a * b, 1)), w.shape);
});
model.setWeights(tensors);
const back = flatten(model.getWeights().map((w) => w.dataSync()));
window.__anchorChecks = { problems: layoutProblems(model.weights), parameters: model.countParams(), size: theta0.length, same: back.every((v, i) => v === theta0[i]) };
</script>`;

test('the merge anchor’s θ₀ rebuilds to its pin in the browser and fits the token transformer exactly', async () => {
  overrides.set('/__test/anchor.html', ANCHOR_CHECKS);
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  try {
    await page.goto(`${base}__test/anchor.html`);
    await page.waitForFunction(() => window.__anchorChecks, null, { timeout: 60000 });
    const c = await page.evaluate(() => window.__anchorChecks);
    assert.deepEqual(c.problems, [], 'TF.js lays the weights out as the anchor does');
    assert.equal(c.parameters, tokenParameterCount('transformer', matchedTokenWidth(33, 32), 33, 32));
    assert.equal(c.size, c.parameters);
    assert.equal(c.same, true, 'the model holds θ₀ exactly');
    assert.deepEqual(errors, []);
  } finally {
    overrides.delete('/__test/anchor.html');
    await page.close();
  }
});

async function runMergeUnit(page, unit) {
  await page.click('.tabs button[data-tab="units"]');
  await page.fill('#mg-number', String(unit));
  await page.click('#mg-run');
  await page.waitForFunction((u) => document.getElementById('mg-status').textContent.startsWith(`Unit ${u} finished`), unit, { timeout: 300000 });
  const card = JSON.parse(await page.textContent('#mg-card'));
  await page.evaluate(() => (document.getElementById('mg-status').textContent = ''));
  return card;
}

test('a merge unit trains three sets of workers from the anchor, merges each, and its card passes ingestion’s checks, a second run in Node included', async () => {
  const { page, errors } = await openLab();
  const card = await runMergeUnit(page, 1);
  assert.equal(card.spec, 'trackb-merge/v1');
  assert.deepEqual(validateCard(card), []);
  const m = card.metrics;
  assert.ok(m.theta0 > m.unigram, `θ₀ is untrained: ${m.theta0} against unigram ${m.unigram}`);
  for (const arm of ['seeds', 'shards', 'warm_shards']) {
    for (const bits of m[arm].test.workers) assert.ok(bits < m.unigram - 0.5, `${arm}: every worker learns more than token counts: ${m[arm].test.workers}`);
    assert.ok(m[arm].test.dare_ties_all < m[arm].test.dare_ties, `${arm}: dividing by every worker removes DARE’s excess inside TIES`);
  }
  const mean = m.seeds.test.workers.reduce((a, b) => a + b, 0) / 4;
  assert.ok(Math.abs(m.seeds.test.average - mean) < 0.1, `averaging seeds from one start keeps what they learned: ${m.seeds.test.average} against ${mean}`);
  assert.ok(Math.min(...m.seeds.test.workers) < Math.min(...m.shards.test.workers), 'a worker on all the text beats one on a quarter of it');

  const header = await page.$$eval('#mg-table thead th', (ths) => ths.map((th) => th.textContent));
  assert.deepEqual(header, ['Test bits per token', 'Seeds, all the text', 'Shards, from θ₀', 'Shards, from the warm start']);
  const rows = await page.$$eval('#mg-table tbody tr', (trs) => trs.map((tr) => [...tr.cells].map((td) => td.textContent)));
  assert.deepEqual(rows.map((r) => r[0]), ['Worker 1', 'Worker 2', 'Worker 3', 'Worker 4', 'Kept worker (best on validation)', 'Plain average', 'DARE, then the average', 'TIES', 'DARE, then TIES', 'DARE, then TIES over all workers', 'Sign agreement across workers']);
  assert.match(rows[card.arms.shards.best_worker][2], /✓$/);
  assert.match(await page.textContent('#mg-summary'), /^Unit 1 trained a token transformer on Rosetta text in three ways/);
  assert.equal(await page.textContent('#mg-review'), 'Review and submit (1)');
  const href = await page.getAttribute('#mg-submit', 'href');
  assert.ok(href.length <= MAX_ISSUE_URL, `${href.length} characters`);
  assert.deepEqual(extractCard(new URL(href).searchParams.get('body')), card);

  // The same unit gives the same card on the same backend, here and in the check's own run in Node.
  const [again, rerun] = await Promise.all([runMergeUnit(page, 1), recompute(1, card.spec)]);
  assert.deepEqual(verifyMergeCard(card, rerun), []);
  assert.deepEqual(rerun.metrics, card.metrics);
  assert.deepEqual(again.metrics, card.metrics);
  assert.deepEqual([again.arms, again.warm_best_epoch], [card.arms, card.warm_best_epoch]);

  // Kept in this browser, and listed by the review.
  await page.reload();
  await page.waitForFunction(() => document.querySelectorAll('#mg-history tbody tr').length === 2, null, { timeout: 30000 });
  await page.click('.tabs button[data-tab="units"]');
  await page.click('#mg-review');
  assert.equal(await page.textContent('#review-title'), 'Your merge units in this browser');
  assert.match(await page.textContent('#review-outcome'), /^Unit 1 trained a token transformer on Rosetta text in three ways/);
  assert.equal(await page.locator('#review-table tbody tr').count(), 2);
  assert.deepEqual(errors, []);
  await page.close();
});

test('with pinned tokens, the token transformer trains from the anchor’s θ₀ and finds the structure in Rosetta text', async () => {
  const { page, errors } = await openLab();
  await page.click('#families button[data-family="rosetta"]');
  await page.selectOption('#k', 'peak');
  await page.waitForFunction(() => /^Rosetta.* of 33 token types used/.test(document.getElementById('tb-status').textContent), null, { timeout: 60000 });
  assert.match(await page.textContent('#tb-notes'), /Pinned tokens \(token-anchor\/v1\)/);
  await page.selectOption('#tb-lm-arch', 'transformer');
  await page.click('#tb-lm');
  await page.waitForFunction(() => /^Done/.test(document.getElementById('tb-lm-status').textContent), null, { timeout: 240000 });
  assert.match(await page.textContent('#tb-lm-status'), /^Done: Transformer, 6,325 parameters, trained from the anchor’s θ₀ \(token-anchor\/v1\)/);
  const rows = await page.$$eval('#tb-lm-table tbody tr', (trs) => trs.map((tr) => [...tr.cells].map((td) => td.textContent)));
  const bits = Object.fromEntries(rows.map(([name, model]) => [name, Number(model)]));
  assert.ok(bits.real < bits.shuffled - 0.5, JSON.stringify(bits));
  assert.deepEqual(errors, []);
  await page.close();
});

test('token-model training can be stopped, and the controls come back', async () => {
  const { page, errors } = await openLab();
  await page.click('#families button[data-family="rosetta"]');
  await page.waitForFunction(() => document.getElementById('tb-status').textContent.startsWith('Rosetta'), null, { timeout: 60000 });
  await page.click('#tb-lm');
  await page.waitForFunction(() => /^Training on/.test(document.getElementById('tb-lm-status').textContent), null, { timeout: 60000 });
  assert.equal(await page.isDisabled('#tb-lm-stop'), false, 'Stop is available while the token model trains');
  assert.equal(await page.isDisabled('#train'), true);

  await page.click('#tb-lm-stop');
  await page.waitForFunction(() => document.getElementById('tb-lm-status').textContent === 'Stopped.', null, { timeout: 60000 });
  for (const id of ['#train', '#wu-run', '#tb-lm', '#backend']) assert.equal(await page.isDisabled(id), false, `${id} is enabled again`);
  for (const id of ['#tb-lm-stop', '#stop', '#wu-stop']) assert.equal(await page.isDisabled(id), true, `${id} is disabled again`);
  assert.equal(await page.isVisible('#tb-lm-sample'), false, 'a stopped run shows no results');
  assert.deepEqual(errors, []);
  await page.close();
});

test('training on the only Voyager observation is labelled as reconstruction', async () => {
  const { page, errors } = await openLab();
  await loadSlices(page, [
    { meta: { id: 'v-carrier', group: 'carrier' }, bytes: lineSlice(2.4, 1) },
    { meta: { id: 'v-sideband', group: 'sideband' }, bytes: lineSlice(2.5, 2) },
  ]);
  await train(page, 'voyager');
  assert.match(await page.textContent('#gains tbody tr.current td:first-child'), /not held out/);
  assert.equal(await page.isVisible('#gains-note'), true);
  assert.match(await page.textContent('#lab-status'), /reconstructs data it trained on/);

  // One scan can't be split for Track B, and the previous family's tokens must not be reused.
  await page.waitForFunction(() => /at least 3 scans/.test(document.getElementById('tb-status').textContent), null, { timeout: 30000 });
  await page.click('#tb-lm');
  assert.equal(await page.textContent('#tb-lm-status'), 'Analyze tokens first.');
  assert.deepEqual(errors, []);
  await page.close();
});

test('reordering the manifest (and renaming its files) changes neither inputs nor results', async () => {
  const slices = [
    { meta: { id: 'v-a', group: 'carrier', tstart: 57650.78 }, bytes: lineSlice(2.4, 1) },
    { meta: { id: 'v-b', group: 'sideband', tstart: 57652.9 }, bytes: lineSlice(2.6, 2) },
  ];
  const cards = [];
  for (const order of [slices, [...slices].reverse()]) {
    const { page, errors } = await openLab();
    await loadSlices(page, order); // files are named by position, so reversing also renames them
    cards.push(await runUnit(page, 0));
    assert.deepEqual(errors, []);
    await page.close();
  }
  assert.ok(cards[0].inputs.slices.dataset_id);
  assert.deepEqual(cards[1].inputs.slices, cards[0].inputs.slices);
  assert.deepEqual(cards[1].metrics, cards[0].metrics);
});

test('slices and texts too small to use are refused with a reason, and change nothing', async () => {
  const { page, errors } = await openLab();
  await waitForPublished(page);
  await page.click('.tabs button[data-tab="data"]');
  const narrow = writeSliceFolder([{ meta: { id: 'narrow' }, bytes: lineSlice(2.4) }]);
  const manifest = JSON.parse(await readFile(narrow[0], 'utf8'));
  manifest.slices[0].shape = [16, 64];
  await writeFile(narrow[0], JSON.stringify(manifest));
  await page.setInputFiles('#slice-files', narrow);
  await page.waitForFunction(() => /narrow: needs at least 76 channels, has 64/.test(document.getElementById('slice-status').textContent), null, { timeout: 10000 });

  for (const short of ['', 'Too short to split in two']) {
    await page.fill('#rosetta-text', short);
    await page.click('#rosetta-apply');
    assert.match(await page.textContent('#rosetta-status'), /too short, so nothing changed\. It needs at least 27 characters/);
  }
  assert.equal(await page.evaluate(() => localStorage.getItem('eiathome.rosettaText')), null);
  await page.fill('#rosetta-text', 'Just enough letters for two.');
  await page.click('#rosetta-apply');
  assert.match(await page.textContent('#rosetta-status'), /^Using your text: 56 symbols\./);
  assert.deepEqual(errors, []);
  await page.close();
});

test('work units evaluate the frozen corpus, whatever custom text is set', async () => {
  const { page, errors } = await openLab();
  const before = await runUnit(page, 0);

  await page.click('.tabs button[data-tab="data"]');
  await page.fill('#rosetta-text', 'The quick brown fox jumps over the lazy dog. '.repeat(60));
  await page.click('#rosetta-apply');
  const afterCustomText = await runUnit(page, 0);

  assert.equal(before.version, RESULT_CARD_VERSION);
  assert.deepEqual(before.inputs.rosetta_corpus, afterCustomText.inputs.rosetta_corpus);
  assert.deepEqual(before.metrics, afterCustomText.metrics);
  assert.ok(Number.isFinite(before.metrics.drift_probe.untrained_r2_synthetic), 'reports the untrained-GRU control');
  assert.deepEqual(errors, []);
  await page.close();
});

test('a card from a real work unit passes the checks the ingestion workflow runs', async () => {
  const { page, errors } = await openLab();
  await waitForPublished(page);
  const card = await runUnit(page, 2);
  const published = await describeDataset(await publishedSlices());
  assert.equal(card.inputs.slices.dataset_id, published.datasetId);
  assert.ok(published.families.every((f) => card.families.includes(f)), 'the card covers every published family');
  assert.deepEqual(validateCard(card, { published }), []);
  assert.deepEqual(verifyLabCard(card, await recompute(2)), [], 'the workflow’s recomputation in Node gives the same metrics');

  // Submit: the link fits GitHub's URL limit and its issue body holds this card. Clicking it
  // opens the issue (stubbed here) and puts the card on the clipboard too.
  const href = await page.getAttribute('#wu-submit', 'href');
  assert.ok(href.length <= MAX_ISSUE_URL, `${href.length} characters`);
  assert.deepEqual(extractCard(new URL(href).searchParams.get('body')), card);
  await page.context().route('https://github.com/**', (route) => route.fulfill({ status: 200, contentType: 'text/html', body: 'stub' }));
  await page.context().grantPermissions(['clipboard-read', 'clipboard-write'], { origin: base.slice(0, -1) });
  const [issue] = await Promise.all([page.waitForEvent('popup'), page.click('#wu-submit')]);
  assert.equal(issue.url(), href);
  await page.waitForFunction(() => /^Opened a GitHub issue/.test(document.getElementById('wu-status').textContent), null, { timeout: 10000 });
  assert.match(await page.textContent('#wu-status'), /also on your clipboard/);
  assert.equal(await page.evaluate(() => navigator.clipboard.readText()), submissionText(card));
  await issue.close();
  assert.deepEqual(errors, []);
  await page.close();
});

test('a unit run on WebGL gives the metrics WebAssembly does, so a card from a GPU passes the check', async () => {
  // Its own browser: headless Chromium offers WebGL in software only when asked.
  const gl = await chromium.launch({ ...(process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH } : {}), args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  try {
    const page = await gl.newPage();
    await page.goto(base);
    await page.waitForFunction(() => document.getElementById('backend-status').textContent.startsWith('Computing'), null, { timeout: 60000 });
    await waitForPublished(page);
    await page.selectOption('#backend', 'webgl');
    await page.waitForFunction(() => /WebGL/.test(document.getElementById('backend-status').textContent), null, { timeout: 60000 });
    const [card, recomputed] = await Promise.all([runUnit(page, 0), recompute(0)]);
    assert.deepEqual([card.backend, recomputed.backend], ['webgl', 'wasm']);
    assert.deepEqual(verifyLabCard(card, recomputed), []);
  } finally {
    await gl.close();
  }
});

test('a card too long for a link is put on the clipboard, for an issue with a json block to paste into', async () => {
  const { page, errors } = await openLab();
  // Forty slices with long ids: the card lists every id, which makes it too long for a link.
  await loadSlices(page, Array.from({ length: 40 }, (_, i) => ({
    meta: { id: `voyager-session-${String(i).padStart(2, '0')}-${'carrier-window-'.repeat(7)}`, group: i % 3 ? 'sideband' : 'carrier', tstart: 57650.78 + Math.floor(i / 3) * 0.004 },
    bytes: lineSlice(2.4 + (i % 5) * 0.1, i + 1),
  })));
  const card = await runUnit(page, 0);
  assert.equal(card.inputs.slices.slices.length, 40);
  const href = await page.getAttribute('#wu-submit', 'href');
  assert.ok(href.length <= MAX_ISSUE_URL, `${href.length} characters`);
  const body = new URL(href).searchParams.get('body');
  assert.ok(body.includes('```json\n\n```') && !body.includes(card.inputs.slices.dataset_id), 'an empty json block, not the card');
  await page.context().route('https://github.com/**', (route) => route.fulfill({ status: 200, contentType: 'text/html', body: 'stub' }));
  await page.context().grantPermissions(['clipboard-read', 'clipboard-write'], { origin: base.slice(0, -1) });
  const [issue] = await Promise.all([page.waitForEvent('popup'), page.click('#wu-submit')]);
  await page.waitForFunction(() => /too long to fill in automatically/.test(document.getElementById('wu-status').textContent), null, { timeout: 10000 });
  assert.match(await page.textContent('#wu-status'), /on your clipboard: paste it into the empty json block/);
  const clipboard = await page.evaluate(() => navigator.clipboard.readText());
  assert.equal(clipboard, submissionText(card), 'the compact submission text, not the pretty-printed card');
  assert.deepEqual(extractCard(body.replace('```json\n\n```', `\`\`\`json\n${clipboard}\n\`\`\``)), card, 'pasting the clipboard fills the issue with the card');
  await issue.close();
  assert.equal(await page.isVisible('#wu-submit-text'), false);

  // If the browser blocks copying, the same text is shown and selected, to copy by hand.
  await page.evaluate(() => (navigator.clipboard.writeText = () => Promise.reject(new Error('blocked'))));
  const [again] = await Promise.all([page.waitForEvent('popup'), page.click('#wu-submit')]);
  await page.waitForFunction(() => /blocked copying/.test(document.getElementById('wu-status').textContent), null, { timeout: 10000 });
  assert.equal(await page.isVisible('#wu-submit-text'), true);
  assert.equal(await page.inputValue('#wu-submit-text'), submissionText(card));
  assert.deepEqual(await page.$eval('#wu-submit-text', (box) => [box.selectionStart, box.selectionEnd, box.value.length]).then(([a, b, n]) => [a, b === n]), [0, true], 'all of it is selected');
  await again.close();
  assert.deepEqual(errors, []);
  await page.close();
});

test('community results are summarized, with volunteer names shown as text', async () => {
  const run = async (issue, by, unit, more) => ({ issue, submitted_by: by, submitted_at: '2026-10-26T01:00:00Z', ...more, card: await makeCard(unit) });
  const results = [await run(21, 'alice', 4, { recomputed_within: 0 }), await run(22, 'bob', 4, { recomputed_within: 0.0104 }), await run(23, '<b>eve</b>', 5)];
  overrides.set('/data/community_results.json', JSON.stringify({ format: 'eiathome-community-results', version: 1, results }));
  try {
    const { page, errors } = await openLab();
    await page.click('.tabs button[data-tab="units"]');
    await page.waitForFunction(() => !document.getElementById('community-tables').hidden, null, { timeout: 10000 });
    assert.match(await page.textContent('#community-status'), /^3 result cards for 2 units from 3 volunteers\. The check’s own run confirms 1 of 2 units\.$/);
    const units = await page.$$eval('#community-units tbody tr', (trs) => trs.map((tr) => [...tr.cells].map((td) => td.textContent)));
    assert.deepEqual(units.map((u) => [u[0], u[3], u[4]]), [['4', 'Yes (largest difference 0.0104)', '2'], ['5', 'Not yet', '1']]);
    const names = await page.$$eval('#community-volunteers tbody tr td:first-child', (tds) => tds.map((td) => td.textContent));
    assert.ok(names.includes('<b>eve</b>'));
    assert.equal(await page.locator('#community-volunteers b').count(), 0);
    assert.deepEqual(errors, []);
    await page.close();
  } finally {
    overrides.clear();
  }
});

async function recoveryWindows() {
  const bytes = await readFile(join(WEB, 'data/recovery/test.i8'));
  return parseRecoveryWindows(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
}

async function runRecovery(page, unit) {
  await page.click('.tabs button[data-tab="recovery"]');
  await page.waitForFunction(() => /^Ready/.test(document.getElementById('rc-status').textContent), null, { timeout: 30000 });
  await page.fill('#rc-number', String(unit));
  await page.click('#rc-run');
  await page.waitForFunction((u) => document.getElementById('rc-status').textContent.startsWith(`Unit ${u} finished`), unit, { timeout: 30000 });
  return JSON.parse(await page.textContent('#rc-card'));
}

test('a recovery unit runs in the browser, and its card passes the checks ingestion runs, recomputation included', async () => {
  const { page, errors } = await openLab();
  const card = await runRecovery(page, 12);
  assert.deepEqual(validateCard(card), []);
  assert.deepEqual(verifyRecoveryCard(card, await recoveryWindows()), [], 'Node recomputes the same counts');
  assert.match(await page.textContent('#rc-summary'), /^Unit 12 tested whether two standard detectors find weak signals in real data/);
  assert.equal(await page.locator('#rc-unit-charts canvas').count(), 7, 'one chart per class');
  const href = await page.getAttribute('#rc-submit', 'href');
  assert.ok(href.length <= MAX_ISSUE_URL, `${href.length} characters`);
  assert.deepEqual(extractCard(new URL(href).searchParams.get('body')), card);

  await page.selectOption('#rc-source', 'browser');
  assert.match(await page.textContent('#rc-combined-status'), /^1 unit run in this browser: 18 injections/);
  await page.selectOption('#rc-rate', '0.001');
  assert.match(await page.textContent('#rc-summary'), /flag 0\.1% of empty windows/);
  await page.selectOption('#rc-source', 'community');
  assert.match(await page.textContent('#rc-combined-status'), /No recovery units submitted yet/);
  assert.deepEqual(errors, []);
  await page.close();
});

test('community recovery units are combined once per unit, apart from the other units', async () => {
  const data = await recoveryWindows();
  const run = (issue, by, unit, spec) => ({ issue, submitted_by: by, submitted_at: '2026-10-27T01:00:00Z', card: recoveryCard(unit, runRecoveryUnit(unit, data, { spec }).results, { seconds: 0.6, started: '2026-10-27T00:00:00.000Z', spec }) });
  const results = [run(31, 'alice', 3), run(32, 'bob', 3), run(33, '<b>eve</b>', 8), run(34, 'dan', 5, 'recovery/v0')];
  overrides.set('/data/community_results.json', JSON.stringify({ format: 'eiathome-community-results', version: 1, results }));
  try {
    const { page, errors } = await openLab();
    // Load the community results while the tab is hidden: the status line is then already set
    // when the tab opens, so wait for the table itself, drawn once the tab shows.
    await page.waitForFunction(() => document.getElementById('community-status').textContent !== '', null, { timeout: 30000 });
    await page.click('.tabs button[data-tab="recovery"]');
    await page.waitForFunction(() => !document.getElementById('tab-recovery').hidden && document.querySelectorAll('#rc-combined-table tbody tr').length === 4, null, { timeout: 30000 });
    assert.match(await page.textContent('#rc-combined-status'), /^2 units from 3 volunteers, each recomputed when submitted: 36 injections of each class at each strength\. 1 card from an earlier spec is left out\.$/);
    const found = await page.$$eval('#rc-combined-table tbody tr', (trs) => trs.map((tr) => [...tr.cells].map((td) => td.textContent)));
    assert.match(found[0][1], / of 536: /, 'false alarms among both units’ empty windows');
    await page.waitForFunction(() => /flags \d+ of the 1,024 windows/.test(document.getElementById('rc-empty-note').textContent), null, { timeout: 30000 });
    await page.click('.tabs button[data-tab="units"]');
    assert.match(await page.textContent('#community-status'), /No community results yet/, 'recovery cards are listed on their own tab');
    assert.deepEqual(errors, []);
    await page.close();
  } finally {
    overrides.clear();
  }
});

const viewportState = (page, host) =>
  page.$eval(`#${host} canvas`, (c) => ({
    center: c.dataset.center.split(',').map(Number),
    fov: Number(c.dataset.fov),
    beacons: Object.fromEntries((c.dataset.beacons ?? '').split(';').filter(Boolean).map((b) => {
      const [id, x, y] = b.split(' ');
      return [id, [Number(x), Number(y)]];
    })),
  }));

test('the observatory viewport slews to a signal on the sky, and clicking a beacon selects its signal', async () => {
  const { page, errors } = await openLab();
  await waitForPublished(page);
  await page.click('#families button[data-family="voyager"]');
  // Voyager 1's 2020 pointing, from the manifest's sky block.
  await page.waitForFunction(() => {
    const [ra, dec] = document.querySelector('#lab-viewport canvas').dataset.center.split(',').map(Number);
    return Math.abs(ra - 258.1687) < 0.01 && Math.abs(dec - 12.4038) < 0.01;
  }, null, { timeout: 15000 });
  assert.match(await page.textContent('#lab-viewport .hud-target'), /Voyager 1 · 2020-07-16[\s\S]*Ophiuchus[\s\S]*≈150 AU from the Sun/);

  // Zoom in until the 1° nod separates the positions, then click the off-source one east of Voyager.
  const canvas = await page.$('#lab-viewport canvas');
  const box = await canvas.boundingBox();
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.wheel(0, -1500);
  await page.waitForFunction(() => Number(document.querySelector('#lab-viewport canvas').dataset.fov) < 4, null, { timeout: 10000 });
  await page.waitForFunction(() => /offsource@17\.2795/.test(document.querySelector('#lab-viewport canvas').dataset.beacons), null, { timeout: 10000 });
  const { beacons } = await viewportState(page, 'lab-viewport');
  const [east] = Object.entries(beacons).filter(([id]) => id.startsWith('offsource@17.2795'));
  assert.ok(east, JSON.stringify(beacons));
  assert.ok(Object.keys(beacons).some((id) => id.startsWith('voyager@17.1678')), 'the 2016 pointing is in view too');
  await page.mouse.click(box.x + east[1][0], box.y + east[1][1]);
  await page.waitForFunction(() => document.querySelector('#families button[data-family="offsource"]').getAttribute('aria-checked') === 'true', null, { timeout: 10000 });
  assert.match(await page.textContent('#lab-viewport .hud-target'), /Off-source · 2020-07-16[\s\S]*Empty sky, 1\.0° east of Voyager 1/);
  assert.deepEqual(errors, []);
  await page.close();
});

// The whole-sky map's places, as { id: { x, y, using } } in its CSS pixels.
const wholeSky = (page) =>
  page.$eval('#lab-viewport .locator-map', (c) => Object.fromEntries((c.dataset.places ?? '').split(';').filter(Boolean).map((p) => {
    const [id, x, y, using] = p.split(' ');
    return [id, { x: Number(x), y: Number(y), using: using === 'using' }];
  })));

test('the whole-sky map and the table under it show where the data comes from, and go there', async () => {
  const { page, errors } = await openLab();
  await waitForPublished(page);
  const line = () => page.textContent('#lab-viewport .locator-text');
  assert.equal(await line(), 'Drifting tone: made in this browser, so it has no place on the sky');
  assert.ok(Object.values(await wholeSky(page)).every((p) => !p.using), 'nothing on the sky is lit for a synthetic signal');

  // A family lights every place its data comes from, and no other.
  await page.click('#families button[data-family="stars"]');
  assert.equal(await line(), 'SETI targets: data from 15 of 22 places');
  await page.waitForFunction(() => / using/.test(document.querySelector('#lab-viewport .locator-map').dataset.places));
  for (const [id, p] of Object.entries(await wholeSky(page))) assert.equal(p.using, id.startsWith('stars@'), id);
  assert.equal(await page.$$eval('#places-table tr.in-use', (trs) => trs.length), 15);

  // Pointing at a place names it; clicking it goes there and selects its signal.
  const box = await (await page.$('#lab-viewport .locator-map')).boundingBox();
  const [, voyager] = Object.entries(await wholeSky(page)).find(([id]) => id.startsWith('voyager@17.1678'));
  await page.mouse.move(box.x + voyager.x, box.y + voyager.y);
  assert.match(await page.textContent('#lab-viewport .hud-tip'), /Voyager 1[\s\S]*Ophiuchus/);
  const [id, proxima] = Object.entries(await wholeSky(page)).find(([id]) => id.startsWith('stars@14.4953'));
  assert.match(id, /,-62\.679@/, 'Proxima Centauri where the catalogue has it');
  await page.mouse.click(box.x + proxima.x, box.y + proxima.y);
  await page.waitForFunction(() => /Proxima Centauri[\s\S]*In Centaurus/.test(document.querySelector('#lab-viewport .hud-target').textContent), null, { timeout: 10000 });
  await page.waitForFunction(() => Math.abs(Number(document.querySelector('#lab-viewport canvas').dataset.center.split(',')[1]) + 62.6795) < 0.01, null, { timeout: 15000 });

  // So does its row in the table, which says what's there.
  await page.click('#places-summary');
  await page.click('#places-table button:text-is("Empty sky, 1.0° east of Voyager 1")');
  assert.equal(await page.getAttribute('#families button[data-family="offsource"]', 'aria-checked'), 'true');
  assert.equal(await line(), 'Off-source: data from 3 of 22 places');
  await page.waitForFunction(() => Math.abs(Number(document.querySelector('#lab-viewport canvas').dataset.center.split(',')[0]) - 259.1926) < 0.01, null, { timeout: 15000 });

  // The zoom buttons: into the beam, where the view is too small for its outline to show.
  assert.equal(await page.getAttribute('#lab-viewport .locator-map', 'data-view'), 'outline');
  for (let i = 0; i < 7; i++) await page.click('#lab-viewport button[aria-label="Zoom in"]');
  await page.waitForFunction(() => Number(document.querySelector('#lab-viewport canvas').dataset.fov) < 1.5, null, { timeout: 10000 });
  assert.equal(await page.getAttribute('#lab-viewport .locator-map', 'data-view'), 'ring');
  assert.match(await page.textContent('#lab-viewport .hud-scale'), /full Moon/);

  // Recovery's map lights the one place its windows come from.
  assert.equal(await page.textContent('#rc-viewport .locator-text'), 'Every recovery unit searches this one place: empty sky, 1.0° south of Voyager 1');

  // On a phone the whole-sky map sits below the main one, not over it.
  await page.setViewportSize({ width: 390, height: 844 });
  const [map, whole] = await page.evaluate(() => ['canvas.sky', '.locator-map'].map((s) => document.querySelector(`#lab-viewport ${s}`).getBoundingClientRect().toJSON()));
  assert.ok(whole.top >= map.bottom && whole.width > 150, JSON.stringify([map, whole]));
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'nothing wider than the phone');
  assert.deepEqual(errors, []);
  await page.close();
});

// Math.random returns these values next, then goes on as usual: it decides the random sky
// sample's draw (pickSample: signal or control, which control family, which slice).
const drawNext = (page, values) =>
  page.evaluate((values) => {
    const native = (window.__nativeRandom ??= Math.random);
    const queue = [...values];
    Math.random = () => (queue.length ? queue.shift() : native());
  }, values);

// Stops the token model that the random sky sample starts once Track A is done.
async function stopTokenModel(page) {
  await page.waitForFunction(() => !document.getElementById('tb-lm-stop').disabled, null, { timeout: 120000 });
  await page.click('#tb-lm-stop');
  await page.waitForFunction(() => document.getElementById('tb-lm-status').textContent === 'Stopped.', null, { timeout: 120000 });
}

test('one click on the random sky sample picks a real slice, flies to where it came from, and scores it in Track A and Track B', async () => {
  const published = await publishedSlices();
  const { page, errors } = await openLab();
  await waitForPublished(page);
  await page.fill('#epochs', '1');
  await page.selectOption('#ntrain', '400');
  assert.equal(await page.isDisabled('#sample'), false);
  await page.click('#sample');

  // A published slice, its family selected, and Track A running: no second click.
  const picked = await page.getAttribute('#sample-status', 'data-slice');
  const slice = published.find((s) => s.id === picked);
  assert.ok(slice, `picked ${picked}`);
  assert.equal(await page.getAttribute(`#families button[data-family="${slice.family}"]`, 'aria-checked'), 'true');
  assert.equal(await page.isDisabled('#train'), true, 'Track A started');
  assert.equal(await page.isDisabled('#sample'), true, 'one sample at a time');
  assert.match(await page.textContent('#lab-status'), /^Building snippets/);

  // Section 1 shows the slice's spectrogram, labelled with what it is.
  const title = sampleTitle(describeSample(slice));
  assert.equal(await page.isVisible('#sample-card'), true);
  assert.equal(await page.textContent('#sample-title'), title);
  assert.match(await page.textContent('#sample-detail'), new RegExp(`(drift [+−]\\d\\.\\d{3} Hz/s|no drift measured) · peak SNR \\d+\\.\\d · .+ · ${picked}$`));

  // The map flies out to a wide view of the slice's part of the sky, constellations showing,
  // then into the beam at its pointing; the job runs there, and the card describes the slice.
  const { ra_hours: ra, dec_deg: dec, telescope } = slice.source.sky;
  const at = ([ra, dec]) => {
    const [r, d] = document.querySelector('#lab-viewport canvas').dataset.center.split(',').map(Number);
    return Math.abs(r - ra) < 0.01 && Math.abs(d - dec) < 0.01;
  };
  await page.waitForFunction(() => document.querySelector('#lab-viewport canvas').dataset.flight === 'wide', null, { timeout: 15000 });
  const wide = await viewportState(page, 'lab-viewport');
  assert.ok(Math.abs(wide.fov - 35) < 1e-6, `${wide.fov}° wide`);
  assert.ok(await page.evaluate(at, [ra * 15, dec]), 'centred on the pointing');
  await page.waitForFunction(() => document.querySelector('#lab-viewport canvas').dataset.flight === 'beam', null, { timeout: 15000 });
  assert.ok(await page.evaluate(at, [ra * 15, dec]));
  const beam = await viewportState(page, 'lab-viewport');
  assert.ok(beam.fov <= 2, `into the beam: ${beam.fov}°`);
  const freq = Number(slice.source.centre_freq_mhz);
  const name = slice.source.sky.target ?? { voyager: 'Voyager 1', offsource: 'Off-source' }[slice.family];
  assert.equal(await page.getAttribute('#lab-viewport canvas', 'data-reticle'), `${name} · ${(freq / 1000).toFixed(2)} GHz`, 'the reticle names the target and frequency');
  const target = await page.getAttribute('#sample-status', 'data-target');
  assert.equal(target, `${slice.family}@${ra.toFixed(4)},${dec.toFixed(3)}@${slice.source.sky.epoch.slice(0, 10)}`);
  await page.waitForFunction((t) => document.querySelector('#lab-viewport canvas').dataset.job === t, target, { timeout: 10000 });
  const card = await page.textContent('#lab-viewport .hud-sample');
  const window = slice.source.window_type
    ? slice.source.window_type[0].toUpperCase() + slice.source.window_type.slice(1)
    : { voyager: 'On-target hit', stars: 'On-target hit', offsource: 'Off-source', 'blind-window': 'Random blind window' }[slice.family];
  assert.ok(card.startsWith(window), card);
  assert.ok(card.includes(telescope), card);
  assert.match(card, new RegExp(`MJD ${slice.source.tstart_mjd.toFixed(4).replace('.', '\\.')}`));
  assert.match(card, new RegExp(`${Number(slice.source.centre_freq_mhz).toFixed(6).replace('.', '\\.')} MHz`));
  assert.match(card, /drift [+−]\d\.\d{3} Hz\/s · SNR|no drift measured · peak SNR/);
  assert.deepEqual(await page.$eval('#lab-viewport .hud-thumb', (c) => [c.width, c.height, getComputedStyle(c).display !== 'none']), [64, 16, true], 'its spectrogram, a pixel per channel and frame');
  // The beam stays framed while Track A trains: no zooming back out with progress.
  assert.ok((await viewportState(page, 'lab-viewport')).fov <= 2);

  // Track B tokenizes the family meanwhile; once Track A is done, the token model trains.
  await page.waitForFunction(() => /^(Done|Stopped)/.test(document.getElementById('lab-status').textContent), null, { timeout: 120000 });
  const caption = await page.textContent('#wf-actual-caption');
  assert.ok([`Actual: ${title} (held out in the test split)`, `Actual: ${title} (in the training split)`].includes(caption), caption);
  assert.ok((await viewportState(page, 'lab-viewport')).fov <= 2, 'still in the beam');

  // Track A scores the sample itself, under its family's row.
  const scoreA = async () => ({
    row: await page.$eval('#gains tbody tr.this-sample', (tr) => [...tr.cells].map((td) => td.textContent)),
    display: await page.$eval('#gains tbody tr.this-sample', (tr) => getComputedStyle(tr).display),
    current: await page.$eval('#gains tbody tr.current + tr', (tr) => tr.className),
    callout: await page.textContent('#sample-score-a'),
    slice: await page.getAttribute('#sample-score-a', 'data-slice'),
  });
  const a = await scoreA();
  assert.match(a.row[0], new RegExp(`^This sample \\(${picked}\\) · (held out in the test split|in the training split)$`));
  assert.ok(a.row.slice(1).every((v) => /^-?\d+\.\d\d$/.test(v)), a.row.join());
  const gains = await page.$$eval('#gains tbody td', (tds) => tds.map((td) => td.textContent));
  assert.ok(!gains.includes('-0.00') && !a.callout.includes('-0.00'), 'a gain that rounds to zero is written 0.00');
  assert.equal(a.current, 'this-sample', 'right under its family');
  assert.equal(a.display, 'table-row', 'laid out as a row of the table');
  assert.equal(a.slice, picked);
  // Against the family's held-out snippets, or, for off-source (one session), what it trained on.
  assert.match(a.callout, /prediction gain -?\d+\.\d\d, against -?\d+\.\d\d averaged over (the held-out snippets of .+|snippets of Off-source from the data it trained on \(nothing could be held out: .+\)); residual error \d+\.\d\d, against \d+\.\d\d on those snippets/);

  // Track B tokenizes the family meanwhile and scores the sample's tokens; once Track A is done,
  // the token model trains and scores them too.
  assert.match(await page.textContent('#tb-status'), new RegExp(`^${slice.family === 'blind-window' ? 'Blind windows' : '[A-Z]'}`));
  await page.waitForFunction((id) => document.getElementById('sample-score-b').dataset.slice === id, picked, { timeout: 60000 });
  assert.match(await page.$eval('#tb-entropy-table tbody tr.this-sample', (tr) => tr.cells[0].textContent), new RegExp(`^This sample \\(${picked}\\) · `));
  assert.match(await page.textContent('#sample-score-b'), /its 16 tokens \([0-9a-w ]+\) cost \d\.\d\d bits per token with 3 tokens of context under the n-gram model, against \d\.\d\d for the held-out test tokens of .+ \(/);
  await page.waitForFunction(() => /^Done: GRU/.test(document.getElementById('tb-lm-status').textContent), null, { timeout: 180000 });
  assert.match(await page.$eval('#tb-lm-table tbody tr.this-sample', (tr) => tr.cells[0].textContent), new RegExp(`^This sample \\(${picked}\\)`));
  assert.match(await page.textContent('#sample-score-b'), /The token GRU: \d\.\d\d bits per token, against \d\.\d\d on the test split\.$/);

  // The next click picks another slice, and its own scores replace the first one's.
  await page.click('#sample');
  const next = await page.getAttribute('#sample-status', 'data-slice');
  assert.ok(next && next !== picked, `${next} after ${picked}`);
  await page.waitForFunction(() => /^(Done|Stopped)/.test(document.getElementById('lab-status').textContent), null, { timeout: 120000 });
  const b = await scoreA();
  assert.equal(b.slice, next);
  assert.notEqual(b.callout, a.callout);
  assert.notDeepEqual(b.row, a.row, 'another sample, its own scores');
  await page.waitForFunction((id) => document.getElementById('sample-score-b').dataset.slice === id, next, { timeout: 60000 });
  await stopTokenModel(page);
  assert.deepEqual(errors, []);
  await page.close();
});

test('an off-source sample is scored as reconstruction, and its caption outlives the files it came from', async () => {
  const published = await publishedSlices();
  const { page, errors } = await openLab();
  await waitForPublished(page);
  await page.fill('#epochs', '1');
  await page.selectOption('#ntrain', '400');
  await drawNext(page, [0.9, 0.9, 0.5]); // a control, off-source, a slice from the middle
  await page.click('#sample');
  const picked = await page.getAttribute('#sample-status', 'data-slice');
  const slice = published.find((s) => s.id === picked);
  assert.equal(slice?.family, 'offsource', picked);
  const title = sampleTitle(describeSample(slice));
  await page.waitForFunction(() => /^(Done|Stopped)/.test(document.getElementById('lab-status').textContent), null, { timeout: 120000 });

  // The published off-source slices all come from one session, so nothing of the family is held
  // out: its row says so, and the callout compares the sample with what the model trained on.
  assert.match(await page.$eval('#gains tbody tr.current', (tr) => tr.cells[0].textContent), /\(trained on; not held out\)$/);
  const callout = await page.textContent('#sample-score-a');
  assert.match(callout, new RegExp(`^This sample \\(${picked}\\), in the training split: GRU prediction gain -?\\d+\\.\\d\\d, against -?\\d+\\.\\d\\d averaged over snippets of Off-source from the data it trained on \\(nothing could be held out: all loaded slices come from one observing session, so both scores measure reconstruction\\); `));
  assert.doesNotMatch(callout, /held-out/);
  await stopTokenModel(page);

  // Files that don't include the sample replace the published ones (the status already said
  // "loaded" before, so wait for the sample to go with its file and the family with it). Back in
  // the Live Lab, the last run's waterfall is drawn again, still named for the sample it showed.
  await loadSlices(page, [{ meta: { id: 'replacement' }, bytes: lineSlice(2.4) }]);
  await page.waitForFunction(() => document.getElementById('sample-status').dataset.slice === '' && document.querySelector('#families button[data-family="tone"]').getAttribute('aria-checked') === 'true', null, { timeout: 10000 });
  assert.equal(await page.isVisible('#sample-card'), false);
  // A tab button sets the location hash, and the Live Lab redraws on the hashchange that follows.
  await page.click('.tabs button[data-tab="data"]');
  await page.click('.tabs button[data-tab="lab"]');
  const caption = `Actual: ${title} (in the training split)`;
  await page.waitForFunction((caption) => document.getElementById('wf-actual-caption').textContent === caption, caption, { timeout: 10000 })
    .catch(async () => assert.equal(await page.textContent('#wf-actual-caption'), caption));
  assert.deepEqual(errors, []);
  await page.close();
});

test('the token model waits for the Track B analysis of the latest sample, even when it arrives after Track A', async () => {
  const { page, errors } = await openLab(() => {
    // Track B's replies are held back while window.__holdTrackB is set; each token run's sample
    // tokens are recorded as the page sends them to the engine.
    const Native = window.Worker;
    window.__tokenRuns = [];
    window.Worker = class extends Native {
      constructor(url, options) {
        super(url, options);
        if (String(url).includes('engine.worker')) {
          const post = this.postMessage.bind(this);
          this.postMessage = (msg, ...rest) => {
            if (msg?.type === 'token-lm') window.__tokenRuns.push(msg.focus);
            return post(msg, ...rest);
          };
        }
        if (String(url).includes('trackb.worker')) {
          const held = [];
          // Registered before the page's onmessage, so it can keep a reply from reaching it.
          this.addEventListener('message', (e) => {
            if (!window.__holdTrackB) return;
            e.stopImmediatePropagation();
            held.push(e.data);
          });
          window.__releaseTrackB = () => {
            window.__holdTrackB = false;
            for (const data of held.splice(0)) this.onmessage({ data });
          };
        }
      }
    };
  });
  await waitForPublished(page);
  await page.fill('#epochs', '1');
  await page.selectOption('#ntrain', '400');
  const tokensIn = async () => (await page.textContent('#sample-score-b')).match(/its 16 tokens \(([0-9a-w ]+)\)/)[1];
  const tokenRun = (i) => page.evaluate((i) => window.__tokenRuns[i]?.map((t) => t.toString(36)).join(' '), i);

  // A first blind window: its token run starts on its own analysis.
  await drawNext(page, [0.9, 0.1, 0.2]);
  await page.click('#sample');
  const first = await page.getAttribute('#sample-status', 'data-slice');
  assert.match(first, /-blind-\d$/);
  await page.waitForFunction(() => window.__tokenRuns.length === 1, null, { timeout: 120000 });
  assert.equal(await tokenRun(0), await tokensIn());
  await stopTokenModel(page);

  // Another blind window, with Track B's analysis of it held back until Track A is done.
  await page.evaluate(() => (window.__holdTrackB = true));
  await drawNext(page, [0.9, 0.1, 0.7]);
  await page.click('#sample');
  const second = await page.getAttribute('#sample-status', 'data-slice');
  assert.match(second, /-blind-\d$/);
  assert.notEqual(second, first);
  await page.waitForFunction(() => /^(Done|Stopped)/.test(document.getElementById('lab-status').textContent), null, { timeout: 120000 });
  await page.waitForTimeout(500);
  assert.equal(await page.evaluate(() => window.__tokenRuns.length), 1, 'no token run on the first sample’s analysis');
  assert.equal(await page.isDisabled('#tb-lm-stop'), true);
  assert.equal(await page.getAttribute('#sample-score-b', 'data-slice'), first, 'Track B still shows the first sample');

  // The analysis arrives, and the token run starts on this sample's tokens.
  await page.evaluate(() => window.__releaseTrackB());
  await page.waitForFunction(() => window.__tokenRuns.length === 2, null, { timeout: 30000 });
  assert.equal(await page.getAttribute('#sample-score-b', 'data-slice'), second);
  assert.equal(await tokenRun(1), await tokensIn());
  await stopTokenModel(page);
  assert.deepEqual(errors, []);
  await page.close();
});

test('with Shuffle frames on, the waterfall keeps showing the sample, in its own shuffled order', async () => {
  const { page, errors } = await openLab();
  await waitForPublished(page);
  await page.fill('#epochs', '1');
  await page.selectOption('#ntrain', '400');
  await page.check('#shuffle');
  await page.click('#sample');
  const picked = await page.getAttribute('#sample-status', 'data-slice');
  assert.ok(picked);
  const title = sampleTitle(describeSample((await publishedSlices()).find((s) => s.id === picked)));
  assert.equal(await page.textContent('#wf-actual-caption'), `Actual: ${title}, frames shuffled`);
  const preview = await page.$eval('#wf-actual', (c) => c.toDataURL());
  // Training on the shuffled family still shows the sample, not another random example.
  await page.waitForFunction((title) => [' (held out in the test split)', ' (in the training split)'].map((s) => `Actual: ${title}, frames shuffled${s}`).includes(document.getElementById('wf-actual-caption').textContent), title, { timeout: 120000 });
  await page.waitForFunction(() => /^(Done|Stopped)/.test(document.getElementById('lab-status').textContent), null, { timeout: 120000 });
  assert.equal(await page.getAttribute('#sample-status', 'data-slice'), picked);
  // The same frames in the same order: the worker's waterfall drops the first two frames of the
  // 16, as the preview does, so the two images match.
  assert.equal(await page.$eval('#wf-actual', (c) => c.toDataURL()), preview, 'the preview and the training waterfall show the same shuffled sample');
  assert.deepEqual(errors, []);
  await page.close();
});

test('the Wow! signal slews the map to where it came from, and both of its fields are on it', async () => {
  const { page, errors } = await openLab();
  await page.click('#families button[data-family="wow"]');
  // The first of its two possible fields (Méndez et al. 2025): RA 19h25m02s, Dec −26°57′.
  await page.waitForFunction(() => {
    const [ra, dec] = document.querySelector('#lab-viewport canvas').dataset.center.split(',').map(Number);
    return Math.abs(ra - 291.2583) < 0.01 && Math.abs(dec + 26.95) < 0.01;
  }, null, { timeout: 15000 });
  assert.match(await page.textContent('#lab-viewport .hud-target'), /Wow! signal, field 1[\s\S]*Sagittarius[\s\S]*Big Ear, Ohio State University/);
  assert.match(await page.textContent('#family-about'), /6EQUJ5/);
  // Track B says what its scores can and can't show for a reconstruction.
  await page.waitForFunction(() => document.getElementById('tb-status').textContent.startsWith('Wow!'), null, { timeout: 60000 });
  assert.match(await page.textContent('#tb-notes'), /fresh noisy copy of the same six printout readings[\s\S]*can’t show language, or any structure in the 1977 observation itself/);

  // The second field, 0.6° east: clicking its beacon describes it, and the signal stays selected.
  await page.waitForFunction(() => /wow-2 /.test(document.querySelector('#lab-viewport canvas').dataset.beacons), null, { timeout: 15000 });
  const box = await (await page.$('#lab-viewport canvas')).boundingBox();
  const { beacons } = await viewportState(page, 'lab-viewport');
  await page.mouse.click(box.x + beacons['wow-2'][0], box.y + beacons['wow-2'][1]);
  await page.waitForFunction(() => /Wow! signal, field 2/.test(document.querySelector('#lab-viewport .hud-target').textContent), null, { timeout: 10000 });
  assert.equal(await page.getAttribute('#families button[data-family="wow"]', 'aria-checked'), 'true');
  assert.deepEqual(errors, []);
  await page.close();
});

test('a recovery unit zooms to the telescope beam and colours each of the 1,024 windows by its outcome', async () => {
  const { page, errors } = await openLab();
  await runRecovery(page, 21);
  await page.waitForFunction(() => Number(document.querySelector('#rc-viewport canvas').dataset.fov) < 2.1, null, { timeout: 15000 });
  const { center } = await viewportState(page, 'rc-viewport');
  assert.ok(Math.abs(center[0] - 258.1687) < 0.01 && Math.abs(center[1] - 11.4038) < 0.01, `centred on off-source scan 0016: ${center}`);
  const legend = await page.textContent('#rc-viewport .hud-legend');
  const counts = [...legend.matchAll(/(empty|found|missed|false alarm|decoy flagged|decoy passed) (\d+)/g)].map((m) => Number(m[2]));
  assert.equal(counts.length, 6);
  assert.equal(counts.reduce((a, b) => a + b), 1024);
  assert.match(await page.textContent('#rc-viewport .hud-telemetry'), /Recovery unit 21 · de-Doppler found \d+ of 540 hidden signals/);
  assert.deepEqual(errors, []);
  await page.close();
});

test('observatory mode fills the window and keeps running units until it is closed', async () => {
  const { page, errors } = await openLab();
  await page.click('.tabs button[data-tab="recovery"]');
  await page.waitForFunction(() => /^Ready/.test(document.getElementById('rc-status').textContent), null, { timeout: 30000 });
  await page.click('#rc-viewport .obs-toggle');
  const size = await page.$eval('#rc-viewport .viewport', (el) => [el.getBoundingClientRect().width, el.getBoundingClientRect().height, innerWidth, innerHeight]);
  assert.deepEqual(size.slice(0, 2), size.slice(2), 'fills the window');
  await page.check('#rc-viewport .auto-run input');
  await page.waitForFunction(() => /This session: ([2-9]|\d{2,}) recovery units/.test(document.querySelector('#rc-viewport .hud-stats').textContent), null, { timeout: 30000 });
  assert.equal(await page.isChecked('#rc-loop'), true);
  await page.keyboard.press('Escape');
  assert.equal(await page.$eval('#rc-viewport .viewport', (el) => el.classList.contains('observatory')), false);
  assert.equal(await page.isChecked('#rc-loop'), false, 'leaving observatory mode stops auto-run');
  const done = (await page.textContent('#rc-viewport .hud-stats')).match(/(\d+) recovery units/)[1];
  await page.waitForTimeout(2500);
  assert.equal((await page.textContent('#rc-viewport .hud-stats')).match(/(\d+) recovery units/)[1], done, 'no unit started after it stopped');
  assert.deepEqual(errors, []);
  await page.close();
});

// ---------- the Contributions tab ----------

const pilotFixture = async () => JSON.parse(await readFile(new URL('./fixtures/pilot_status.json', import.meta.url), 'utf8'));
const stagesOf = (page, selector) => page.$$eval(`${selector} .stages li`, (lis) => lis.map((li) => [li.dataset.stage, li.dataset.state]));

test('the Contributions tab shows every entry’s stages, what decided them, and what to do next', async () => {
  const pilot = await pilotFixture();
  // Maintainers' text, shown as text.
  const frank = pilot.submissions.find((s) => s.issue === 109);
  pilot.exclusions[0].reason = ATTACK;
  frank.why = ATTACK;
  frank.exclusion.reason = ATTACK;
  const [old, together, unsent, opened] = await Promise.all([
    makeCard(7), makeCard(9), makeCard(12, { started: '2026-10-29T00:00:00.000Z' }), makeCard(13, { started: '2026-10-30T00:00:00.000Z' }),
  ]);
  const recorded = (issue, by, card) => ({ issue, submitted_by: by, submitted_at: '2026-10-28T00:00:00Z', card_sha256: String(issue), card });
  const results = [
    recorded(50, 'alice', old), // before the check ran such units again
    { ...recorded(53, 'alice', together), recomputed_within: 0 }, { ...recorded(54, 'bob', await makeCard(9, { shift: 0.01 })), recomputed_within: 0.01 },
  ];
  overrides.set('/data/pilot_status.json', JSON.stringify(pilot));
  overrides.set('/data/community_results.json', JSON.stringify({ format: 'eiathome-community-results', version: 1, results }));
  try {
    const seed = ([cards, marks]) => {
      localStorage.setItem('eiathome.results', JSON.stringify(cards));
      localStorage.setItem('eiathome.contributionMarks', JSON.stringify(marks));
    };
    const marks = { [`${opened.spec}#${opened.unit}@${opened.started}`]: { opened: '2026-10-30T01:00:00.000Z' } };
    const { page, errors } = await openLab(seed, [[opened, unsent, old, together], marks]);
    await page.click('.tabs button[data-tab="contributions"]');
    await page.waitForFunction(() => /3 result cards recorded/.test(document.getElementById('ct-status').textContent) && /ledger: 11 events/.test(document.getElementById('ct-status').textContent), null, { timeout: 30000 });
    assert.match(await page.textContent('#ct-status'), /4 result cards kept in this browser\.$/);

    // What would help next: missing shard coverage, then volunteers, recovery units, unsubmitted cards.
    assert.deepEqual(await page.$$eval('#ct-next li', (lis) => lis.map((li) => li.dataset.step)), ['pilot-shards', 'pilot-volunteers', 'recovery-units', 'unsubmitted']);
    const next = await page.$$eval('#ct-next li', (lis) => lis.map((li) => li.textContent));
    assert.match(next[0], /^Checkpoint pilot, round 3: shards 2, 3 and 5 have no contribution yet\./);
    assert.match(next[2], /^Recovery units: 0 of 6 recorded\./);
    assert.equal(next[3], 'In this browser, 1 Track A work unit is computed but not submitted.');

    // The pilot: its rules, the open round's shards (least covered first), each contribution's stages.
    assert.match(await page.textContent('#ct-pilot-summary'), /^The current model is round 2 \(222222222222…\)\. Round 3 is open to shards 2, 3, 4, 5\. 6 contributions recorded, 3 merged into the current model; 2 merges run, 1 rollback\.$/);
    assert.match(await page.textContent('#ct-pilot-rules'), /at most 0\.02 bits per token worse than the current model on validation \(the held-out gate\).*within 0\.02 bits of it with a delta cosine of at least 0\.9.*from at least 2 volunteers.*caps each shard’s influence/);
    assert.deepEqual(await page.$$eval('#ct-shards tbody tr', (trs) => trs.map((tr) => [tr.cells[0].textContent, tr.dataset.coverage])),
      [['2', 'missing'], ['3', 'missing'], ['5', 'missing'], ['4', 'covered']]);
    assert.deepEqual(await page.$$eval('#ct-pilot-entries .entry', (es) => es.map((e) => [Number(e.dataset.issue), e.dataset.stage, e.dataset.state])),
      [[106, 'replicated', 'failed'], [108, 'merge', 'current'], [109, 'merge', 'failed'], [103, 'excluded', 'failed'], [101, 'merge', 'done'], [102, 'merge', 'done']],
      'the unreplicated contribution first, then the one waiting for a merge; complete ones last');
    assert.deepEqual(await stagesOf(page, '#ct-pilot-entries .entry[data-issue="101"]'), [['submitted', 'done'], ['validated', 'done'], ['replicated', 'done'], ['merge', 'done']]);
    const alice = await page.textContent('#ct-pilot-entries .entry[data-issue="101"]');
    assert.match(alice, /1\.5500 bits per token on validation, against the current model’s 1\.6200: within the 0\.02-bit gate, with 0\.0900 to spare/);
    assert.match(alice, /0\.0010 from the contribution \(at most 0\.02 allowed\), and a cosine of 1\.000/);
    assert.match(alice, /In round 2, with weight 0\.250: shard 2 holds its share of the round’s training targets \(225 of 450\), split equally among the 2 contributions merged on it\./);
    assert.match(await page.textContent('#ct-pilot-entries .entry[data-issue="106"]'), /a cosine of 0\.130 .*Not replicated: their deltas point different ways\..*Not offered to a merge/);
    assert.equal(await page.getAttribute('#ct-pilot-entries .entry[data-issue="101"] header a', 'href'), 'https://github.com/davidmdrpi/EIatHome/issues/101');
    // Merges, newest first: the live round, then the one rolled back.
    assert.deepEqual(await page.$$eval('#ct-rounds .entry', (es) => es.map((e) => e.querySelector('.chip').textContent)), ['Accepted, current chain', 'Rolled back']);
    assert.deepEqual(await page.$$eval('#ct-rounds .entry:first-child tbody tr', (trs) => trs.map((tr) => [...tr.cells].map((td) => td.textContent))),
      [['2', '2', '225 of 450', '0.500', '0.250'], ['3', '1', '225 of 450', '0.500', '0.500']], 'each shard holds its share however many contribute to it');
    assert.match(await page.textContent('#ct-rounds .entry:first-child'), /The merged model scores 1\.5200 bits per token on validation, against the current model’s 1\.6200: within the 0\.02-bit gate/);
    assert.match(await page.textContent('#ct-rounds .entry:last-child'), /Rolled back to round 1 by maintainer: a test of rollback\./);
    // Excluded after the live round merged it: the entry and the round both keep the two facts.
    assert.deepEqual(await stagesOf(page, '#ct-pilot-entries .entry[data-issue="103"]'),
      [['submitted', 'done'], ['validated', 'done'], ['replicated', 'done'], ['merge', 'done'], ['excluded', 'failed']]);
    assert.match(await page.textContent('#ct-pilot-entries .entry[data-issue="103"]'), /In round 2, with weight 0\.250.*Excluded from later merges by maintainer: withdrawn after corpus audit\. Its weight stays in the current model until round 2 is rolled back\./);
    assert.match(await page.textContent('#ct-rounds .entry:first-child'), /Excluded from later merges since: shard 2 \(carol\), by maintainer: withdrawn after corpus audit\. It stays in this round until it’s rolled back\./);
    assert.doesNotMatch(await page.textContent('#ct-rounds .entry:last-child'), /Excluded from later merges since/, 'a rolled-back round holds nothing now');
    assert.equal(await page.getAttribute('#ct-pilot-rejected', 'href'), 'https://github.com/davidmdrpi/EIatHome/issues?q=label%3Acheckpoint-rejected');

    // Recorded result cards: unconfirmed first, and who ran each beside what confirms it.
    const units = await page.$$eval('#ct-units tbody tr', (trs) => trs.map((tr) => [tr.cells[0].textContent, tr.dataset.confirmed, tr.cells[2].textContent, tr.cells[3].textContent]));
    assert.deepEqual(units.map(([unit, confirmed, , volunteers]) => [unit, confirmed, volunteers]), [['track-a/v0 #7', 'false', '1'], ['track-a/v0 #9', 'true', '2']]);
    assert.match(units[0][2], /^Not yet: recorded before the check ran such units again$/);
    assert.match(units[1][2], /^Yes: all \d+ metrics match \(largest difference 0\.0100\)$/);

    // This browser's cards: what needs doing first.
    const cards = await page.$$eval('#ct-cards .card-group[data-kind="lab"] .entry', (es) => es.map((e) => [Number(e.dataset.unit), e.dataset.stage, e.dataset.state]));
    assert.deepEqual(cards, [[13, 'submitted', 'current'], [12, 'submitted', 'current'], [7, 'confirmed', 'current'], [9, 'counted', 'done']]);
    assert.match(await page.textContent('#ct-cards .entry[data-unit="13"] li[data-stage="submitted"]'), /^SubmittedNowOpened as a GitHub issue on 2026-10-30: it’s submitted once you post that issue\./);
    assert.deepEqual(await stagesOf(page, '#ct-cards .entry[data-unit="7"]'),
      [['computed', 'done'], ['submitted', 'done'], ['validated', 'done'], ['confirmed', 'current'], ['counted', 'pending']]);
    assert.match(await page.textContent('#ct-cards .entry[data-unit="7"]'), /As issue #50, by alice\..*Recorded in the community results: its settings are unit 7’s in track-a\/v0/);
    assert.match(await page.textContent('#ct-cards .entry[data-unit="9"]'), /The check ran the unit again, and all \d+ metrics match its own.*Counts once in the community results\. alice was the first to run it, of 2 volunteers\./);
    await page.click('#ct-cards .card-group[data-kind="lab"] header button');
    assert.equal(await page.isVisible('#review'), true, 'the group’s button opens the review, to submit');

    assert.equal(await page.evaluate(() => window.__pwned), undefined);
    assert.match(await page.textContent('#ct-pilot-entries .entry[data-issue="109"]'), /Excluded from later merges by maintainer: <img/);
    assert.deepEqual(errors, []);
    await page.close();
  } finally {
    overrides.delete('/data/pilot_status.json');
    overrides.delete('/data/community_results.json');
  }
});

test('the Contributions tab reads the published pilot status, and says when a status can’t be read', async () => {
  const { page, errors } = await openLab();
  await page.click('.tabs button[data-tab="contributions"]');
  await page.waitForFunction(() => /ledger: 0 events/.test(document.getElementById('ct-status').textContent), null, { timeout: 30000 });
  assert.match(await page.textContent('#ct-pilot-summary'), /^The current model is round 1 \(ffbaa49dd114…\)\. Round 2 is open to shards 2, 3, 4, 5\. 0 contributions recorded, 0 merged/);
  assert.match(await page.textContent('#ct-pilot-entries'), /^No contributions yet\. Round 2 is open/);
  assert.match(await page.textContent('#ct-next li[data-step="pilot-shards"]'), /shards 2, 3, 4 and 5 have no contribution yet/);
  assert.equal(await page.$$eval('#ct-shards tbody tr[data-coverage="missing"]', (trs) => trs.length), 4);
  assert.deepEqual(errors, []);
  await page.close();

  overrides.set('/data/pilot_status.json', JSON.stringify({ format: 'something-else' }));
  try {
    const broken = await openLab();
    await broken.page.click('.tabs button[data-tab="contributions"]');
    await broken.page.waitForFunction(() => /Couldn’t load the checkpoint pilot’s status/.test(document.getElementById('ct-status').textContent), null, { timeout: 30000 });
    assert.match(await broken.page.textContent('#ct-pilot-summary'), /^The pilot’s status couldn’t be read: not a eiathome-pilot-status version 1 file/);
    assert.equal(await broken.page.$$eval('#ct-pilot-entries .entry', (es) => es.length), 0);
    assert.deepEqual(broken.errors, []);
    await broken.page.close();
  } finally {
    overrides.delete('/data/pilot_status.json');
  }
});

// Recovery cards to seed a browser's storage with. Storage checks a card's form, not its counts,
// so one real card serves for many unit numbers.
async function storedRecoveryCards(units, started) {
  const real = recoveryCard(units[0], runRecoveryUnit(units[0], await recoveryWindows()).results, { seconds: 0.5, started: started(0) });
  return units.map((unit, i) => ({ ...real, unit, config: recoveryConfig(unit), started: started(i) }));
}
const seedRecoveryCards = (cards) => localStorage.setItem('eiathome.recoveryResults', JSON.stringify(cards));

test('the review lists the cards computed here by what became of them, and submits them', async () => {
  const data = await recoveryWindows();
  const card = (unit, started) => recoveryCard(unit, runRecoveryUnit(unit, data).results, { seconds: 0.5, started });
  const accepted = card(3, '2026-10-28T01:00:00.000Z');
  const waiting = card(4, '2026-10-28T02:00:00.000Z');
  overrides.set('/data/community_results.json', JSON.stringify({ format: 'eiathome-community-results', version: 1, results: [{ issue: 40, submitted_by: 'alice', submitted_at: '2026-10-28T03:00:00Z', card: accepted }] }));
  try {
    const { page, errors } = await openLab(seedRecoveryCards, [waiting, accepted]);
    await page.click('.tabs button[data-tab="recovery"]');
    await page.waitForFunction(() => document.querySelector('#rc-viewport .review').textContent === 'Review and submit (1)', null, { timeout: 30000 });
    assert.match(await page.textContent('#rc-viewport .hud-stats'), /This session: 0 recovery units computed · In this browser: 1 awaiting submission, 1 accepted into community results/);
    await page.click('#rc-viewport .review');
    assert.equal(await page.$eval('#review', (d) => d.open), true);
    const rows = () => page.$$eval('#review-table tbody tr', (trs) => trs.map((tr) => [...tr.cells].map((td) => td.textContent)));
    assert.deepEqual((await rows()).map((r) => [r[0], r[3], r[4]]), [['4', 'Computed here', 'Submit']], 'the list starts with what isn’t accepted yet');
    assert.equal(await page.textContent('#review-view-pending'), 'Not yet accepted (1)');
    await page.click('#review-view-all');
    assert.deepEqual((await rows()).map((r) => [r[0], r[3], r[4]]), [['4', 'Computed here', 'Submit'], ['3', 'Accepted', '']]);
    assert.match(await page.textContent('#review-counts'), /^2 results kept here, 0 computed this session: 1 awaiting submission, 0 opened on GitHub, 1 accepted into community results\./);
    const outcome = await page.textContent('#review-outcome');
    assert.match(outcome, /^Unit 4 measured how well two standard detectors recover synthetic signals hidden in archived telescope data/);
    assert.match(outcome, /the de-Doppler search \(the usual search for drifting signals\) found \d+ of the 540 signals .* the energy detector \(a simpler baseline that measures excess power\) found \d+/);
    assert.match(await page.textContent('#review-keep'), /keeps up to 300 recovery units \(2 now\)/);

    // Submitting opens the card's issue (stubbed here) and marks it.
    await page.context().route('https://github.com/**', (route) => route.fulfill({ status: 200, contentType: 'text/html', body: 'stub' }));
    const [issue] = await Promise.all([page.waitForEvent('popup'), page.click('#review-table tbody tr:first-child a')]);
    assert.deepEqual(extractCard(new URL(issue.url()).searchParams.get('body')), waiting);
    await issue.close();
    await page.waitForFunction(() => document.querySelector('#review-table tbody tr:first-child .chip').textContent === 'Opened on GitHub', null, { timeout: 10000 });
    assert.match(await page.textContent('#review-status'), /^Opened a GitHub issue/);
    assert.match(await page.textContent('#review-opened'), /^1 card opened on GitHub isn’t submitted yet: post each issue to submit it\./);
    assert.equal(await page.textContent('#rc-viewport .review'), 'Review results');
    await page.click('#review-close');
    assert.equal(await page.$eval('#review', (d) => d.open), false);
    assert.deepEqual(errors, []);
    await page.close();
  } finally {
    overrides.clear();
  }
});

test('no card that exists only here is dropped: a full browser pauses auto-run and opens the review', async () => {
  const cards = await storedRecoveryCards(Array.from({ length: 300 }, (_, i) => 1000 + i), (i) => new Date(Date.UTC(2026, 9, 1, 0, i)).toISOString());
  const { page, errors } = await openLab(seedRecoveryCards, cards);
  const kept = () => page.evaluate(() => JSON.parse(localStorage.getItem('eiathome.recoveryResults')).map((c) => c.unit));
  await page.click('.tabs button[data-tab="recovery"]');
  await page.waitForFunction(() => /^Ready/.test(document.getElementById('rc-status').textContent), null, { timeout: 30000 });
  await page.check('#rc-loop');
  await page.fill('#rc-number', '7');
  await page.click('#rc-run');
  await page.waitForFunction(() => document.getElementById('review').open, null, { timeout: 30000 });
  assert.equal(await page.isChecked('#rc-loop'), false, 'auto-run paused');
  assert.match(await page.textContent('#rc-status'), /none of the kept cards is accepted into community results or saved to a file yet, so auto-run has paused/);
  assert.equal((await kept()).length, 301, 'nothing dropped');
  await page.waitForTimeout(1500);
  assert.match(await page.textContent('#rc-viewport .hud-stats'), /This session: 1 recovery unit computed · In this browser: 301 awaiting submission/, 'and no unit started after');

  // A download the page can't confirm (blocked, cancelled, or not yet checked) lets no card go.
  const [file] = await Promise.all([page.waitForEvent('download'), page.click('#review-download')]);
  assert.equal(file.suggestedFilename(), 'eiathome-recovery-results.json');
  assert.equal(await page.isVisible('#review-confirm'), true);
  await page.click('#review-close');
  await page.fill('#rc-number', '8');
  await page.click('#rc-run');
  await page.waitForFunction(() => document.getElementById('rc-status').textContent.includes('none of the kept cards'), null, { timeout: 30000 });
  assert.equal((await kept()).length, 302, 'still nothing dropped');
  assert.equal(await page.$eval('#review', (d) => d.open), true, 'the review opens again');

  // Confirming the file makes the downloaded cards safe to drop, oldest first.
  assert.equal(await page.isVisible('#review-confirm'), true, 'the confirmation is still offered');
  await page.click('#review-saved');
  assert.match(await page.textContent('#review-status'), /^301 cards marked as saved to your file/);
  await page.click('#review-close');
  await page.fill('#rc-number', '9');
  await page.click('#rc-run');
  await page.waitForFunction(() => document.getElementById('rc-status').textContent.startsWith('Unit 9 finished'), null, { timeout: 30000 });
  const units = await kept();
  assert.equal(units.length, 300);
  assert.deepEqual(units.slice(0, 3), [9, 8, 7]);
  assert.ok([1297, 1298, 1299].every((u) => !units.includes(u)), 'the three oldest saved cards made room');
  assert.equal(await page.$eval('#review', (d) => d.open), false);
  assert.deepEqual(errors, []);
  await page.close();
});

test('every kept card can be submitted from the review, beyond the first 50', async () => {
  const cards = await storedRecoveryCards(Array.from({ length: 51 }, (_, i) => 1000 + i), (i) => new Date(Date.UTC(2026, 9, 2, 0, 59 - i)).toISOString());
  const { page, errors } = await openLab(seedRecoveryCards, cards);
  await page.click('.tabs button[data-tab="recovery"]');
  await page.waitForFunction(() => document.querySelector('#rc-viewport .review').textContent === 'Review and submit (51)', null, { timeout: 30000 });
  await page.click('#rc-viewport .review');
  const units = () => page.$$eval('#review-table tbody tr', (trs) => trs.map((tr) => Number(tr.cells[0].textContent)));
  assert.equal((await units()).length, 50);
  assert.ok(!(await units()).includes(1050));
  assert.equal(await page.textContent('#review-more'), 'Showing 50 of 51, newest first.');
  assert.equal(await page.textContent('#review-show-more'), 'Show 1 more');
  await page.click('#review-show-more');
  assert.deepEqual((await units()).slice(-1), [1050]);
  assert.equal(await page.isVisible('#review-show-more'), false);

  // Submit the 51st card; the newer ones stay.
  await page.context().route('https://github.com/**', (route) => route.fulfill({ status: 200, contentType: 'text/html', body: 'stub' }));
  const [issue] = await Promise.all([page.waitForEvent('popup'), page.click('#review-table tbody tr:last-child a')]);
  assert.equal(extractCard(new URL(issue.url()).searchParams.get('body')).unit, 1050);
  await issue.close();
  await page.waitForFunction(() => document.querySelector('#review-table tbody tr:last-child .chip')?.textContent === 'Opened on GitHub', null, { timeout: 10000 });
  assert.equal(await page.evaluate(() => JSON.parse(localStorage.getItem('eiathome.recoveryResults')).length), 51);
  assert.equal(await page.textContent('#rc-viewport .review'), 'Review and submit (50)');
  assert.deepEqual(errors, []);
  await page.close();
});

test('in the claude.ai preview, which blocks downloads, the review offers none to rely on', async () => {
  overrides.set('/', (await readFile(join(WEB, 'index.html'), 'utf8')).replace('<head>', '<head>\n  <meta name="eiathome-host" content="claude-artifact">'));
  try {
    const cards = await storedRecoveryCards([1000], () => '2026-10-02T00:00:00.000Z');
    const { page, errors } = await openLab(seedRecoveryCards, cards);
    await page.click('.tabs button[data-tab="recovery"]');
    await page.waitForFunction(() => document.querySelector('#rc-viewport .review').textContent === 'Review and submit (1)', null, { timeout: 30000 });
    await page.click('#rc-viewport .review');
    assert.equal(await page.isVisible('#review-download'), false);
    assert.equal(await page.isVisible('#review-confirm'), false);
    assert.equal(await page.isVisible('#rc-download-all'), false);
    assert.match(await page.textContent('#review-table tbody tr td:last-child'), /^Submit$/, 'submitting still works');
    assert.deepEqual(errors, []);
    await page.close();
  } finally {
    overrides.clear();
  }
});

test('leaving observatory mode offers the review of the units it computed', async () => {
  const { page, errors } = await openLab();
  await page.click('.tabs button[data-tab="recovery"]');
  await page.waitForFunction(() => /^Ready/.test(document.getElementById('rc-status').textContent), null, { timeout: 30000 });
  await page.click('#rc-viewport .obs-toggle');
  await page.check('#rc-viewport .auto-run input');
  await page.waitForFunction(() => document.querySelector('#rc-viewport .review').textContent.startsWith('Review and submit'), null, { timeout: 30000 });
  assert.equal(await page.isVisible('#rc-viewport .review'), true, 'the review is one click away in the full-window view');
  await page.keyboard.press('Escape');
  await page.waitForFunction(() => document.getElementById('review').open, null, { timeout: 10000 });
  assert.match(await page.textContent('#review-title'), /Your recovery units in this browser/);
  assert.equal(await page.$eval('#rc-viewport .viewport', (el) => el.classList.contains('observatory')), false);

  // Opened over observatory mode, the review closes with Escape and leaves the observatory open.
  await page.click('#review-close');
  await page.click('#rc-viewport .obs-toggle');
  await page.click('#rc-viewport .review');
  await page.keyboard.press('Escape');
  assert.equal(await page.$eval('#review', (d) => d.open), false);
  assert.equal(await page.$eval('#rc-viewport .viewport', (el) => el.classList.contains('observatory')), true);
  assert.deepEqual(errors, []);
  await page.close();
});

// Holds the recovery worker's results until window.__release() delivers them, so a unit can be
// caught while it runs.
function holdRecoveryResults() {
  const held = [];
  window.__release = () => held.splice(0).forEach((deliver) => deliver());
  window.Worker = class extends window.Worker {
    constructor(url, options) {
      super(url, options);
      this.hold = String(url).includes('recovery.worker');
    }
    get onmessage() {
      return super.onmessage;
    }
    set onmessage(fn) {
      super.onmessage = (e) => (this.hold && e.data?.type === 'result' ? held.push(() => fn(e)) : fn(e));
    }
  };
}

test('clicking another beacon while a recovery unit runs moves the view, not the unit', async () => {
  const { page, errors } = await openLab(holdRecoveryResults);
  await page.click('.tabs button[data-tab="recovery"]');
  await page.waitForFunction(() => /^Ready/.test(document.getElementById('rc-status').textContent), null, { timeout: 30000 });
  await page.fill('#rc-number', '7');
  await page.click('#rc-run');
  // Every window scored and the result held back: the unit is still running.
  await page.waitForFunction(() => /1,024 of 1,024 windows scored/.test(document.querySelector('#rc-viewport .hud-telemetry').textContent), null, { timeout: 30000 });
  assert.equal(await page.$eval('#rc-viewport canvas', (c) => c.dataset.job), 'recovery');

  // Pull back until Barnard's Star is in view, and click it.
  const canvas = await page.$('#rc-viewport canvas');
  const box = await canvas.boundingBox();
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.wheel(0, 2500);
  await page.waitForFunction(() => /(^|;)barnard /.test(document.querySelector('#rc-viewport canvas').dataset.beacons), null, { timeout: 10000 });
  const { beacons } = await viewportState(page, 'rc-viewport');
  await page.mouse.click(box.x + beacons.barnard[0], box.y + beacons.barnard[1]);
  // Barnard's Star has two targets 2.8′ apart, the reference and its blind-window pointing, under a
  // pixel apart this far out: the click takes whichever is nearer, so either will do.
  await page.waitForFunction(() => /^Barnard's Star($| · )/.test(document.querySelector('#rc-viewport .hud-title').textContent), null, { timeout: 10000 });
  const taken = await page.textContent('#rc-viewport .hud-title');
  assert.match(await page.textContent('#rc-status'), /^Unit 7: /, 'still running');
  assert.equal(await page.$eval('#rc-viewport canvas', (c) => c.dataset.job), 'recovery', 'the unit stays drawn on its own windows');
  assert.match(await page.textContent('#rc-viewport .hud-telemetry'), /Data from Recovery windows · 2020-07-16/);

  await page.evaluate(() => window.__release());
  await page.waitForFunction(() => document.getElementById('rc-status').textContent.startsWith('Unit 7 finished'), null, { timeout: 30000 });
  assert.equal(await page.$eval('#rc-viewport canvas', (c) => c.dataset.job), 'recovery');
  assert.match(await page.textContent('#rc-viewport .hud-telemetry'), /Data from Recovery windows · 2020-07-16[\s\S]*Recovery unit 7 · de-Doppler found/);
  assert.equal(await page.textContent('#rc-viewport .hud-title'), taken, 'the view stays where it was taken');
  assert.deepEqual(errors, []);
  await page.close();
});

test('auto-run ticked in observatory mode while the windows are still loading starts once they are ready', async () => {
  let release;
  holds.set('/data/recovery/test.i8', new Promise((resolve) => { release = resolve; }));
  try {
    const { page, errors } = await openLab();
    await page.click('.tabs button[data-tab="recovery"]');
    await page.click('#rc-viewport .obs-toggle');
    await page.check('#rc-viewport .auto-run input');
    await page.waitForTimeout(500);
    assert.match(await page.textContent('#rc-status'), /^Loading the windows/, 'the windows are held back');
    assert.equal(await page.isChecked('#rc-loop'), true);
    release();
    await page.waitForFunction(() => /This session: [1-9]\d* recovery unit/.test(document.querySelector('#rc-viewport .hud-stats').textContent), null, { timeout: 30000 });
    await page.keyboard.press('Escape');
    assert.deepEqual(errors, []);
    await page.close();
  } finally {
    holds.delete('/data/recovery/test.i8');
    release?.();
  }
});
