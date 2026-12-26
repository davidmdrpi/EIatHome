import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';

import { AGREEMENT_TOLERANCE, MAX_CARD_BYTES, MAX_ISSUE_URL, agreeingRuns, extractCard, issueLink, submissionText, summarize, validateCard, verifyLabCard } from '../web/js/community.js';
import { parseRecoveryWindows, recoveryCard, runRecoveryUnit } from '../web/js/recovery.js';
import { makeRng } from '../web/js/rng.js';
import { describeDataset } from '../web/js/slices.js';
import { specSlices } from '../web/js/workunits.js';
import { makeCard, publishedSlices } from './fixtures.mjs';

test('a card produced by the spec validates', async () => {
  assert.deepEqual(validateCard(await makeCard(7)), []);
});

test('cards that would not replicate are rejected', async () => {
  const tampered = await makeCard(7);
  tampered.config.epochs = 50;
  assert.match(validateCard(tampered).join(' '), /config/);

  const otherText = await makeCard(7);
  otherText.inputs.rosetta_corpus.sha256 = '0'.repeat(64);
  assert.match(validateCard(otherText).join(' '), /Rosetta corpus/);

  const privateSlices = await makeCard(7, { dataset: { datasetId: 'abc', families: ['voyager'] } });
  assert.match(validateCard(privateSlices, { published: null }).join(' '), /publishes none/);
  assert.match(validateCard(privateSlices, { published: { datasetId: 'def', families: ['voyager'] } }).join(' '), /aren't the ones/);

  const brokenMetric = await makeCard(7);
  brokenMetric.metrics.prediction_gain.tone.gru = 'high';
  assert.match(validateCard(brokenMetric).join(' '), /prediction_gain\.tone/);

  const oldFormat = await makeCard(7);
  oldFormat.version = 1;
  assert.match(validateCard(oldFormat).join(' '), /version/);

  // The Wow! signal joined the Live Lab after track-a/v0 was defined, so a v0 card can't include it.
  const withWow = await makeCard(7);
  withWow.families.push('wow');
  assert.match(validateCard(withWow).join(' '), /families. must be exactly: tone, pulsed, sweep, rosetta, randfsk, noise/);
});

test('a card can’t carry impossible values, or anything its spec doesn’t define', async () => {
  const problems = async (change, options) => {
    const card = await makeCard(7, options);
    change(card);
    return validateCard(card, { published: options?.dataset ?? null }).join(' ');
  };
  // A gain or an R² is at most 1, and errors and losses aren't negative.
  assert.match(await problems((c) => (c.metrics.prediction_gain.tone.gru = 42)), /prediction_gain\.tone.*at most 1/);
  assert.match(await problems((c) => (c.metrics.gru_gain_frames_shuffled.noise = 1.01)), /gru_gain_frames_shuffled\.noise/);
  assert.match(await problems((c) => (c.metrics.drift_probe.r2_synthetic = 7)), /R² values of at most 1/);
  assert.match(await problems((c) => (c.metrics.drift_probe.mae_hz_per_s_synthetic = -0.1)), /errors of at least 0/);
  assert.match(await problems((c) => (c.metrics.final_train_loss = -1)), /final_train_loss/);
  assert.equal(await problems((c) => (c.metrics.drift_probe.r2_synthetic = null)), '', 'a probe value the engine couldn’t compute');
  assert.equal(await problems((c) => (c.metrics.prediction_gain.tone.gru = -30)), '', 'a bad model can be any amount worse');
  // The parameter count follows from the unit's hidden size: 11,424 at 32.
  assert.match(await problems((c) => (c.parameters = 1)), /`parameters` must be 11424/);

  // Unknown fields are refused wherever they are, and never repeated in the reply.
  const dataset = { datasetId: 'abc', families: ['voyager'] };
  const readout = { group: 'carrier', measured_hz_per_s: -0.43, readout_hz_per_s: -0.38, readout_sd: 0.04, untrained_readout_hz_per_s: 0.01 };
  assert.equal(await problems((c) => (c.metrics.drift_probe.voyager = [readout]), { dataset }), '');
  for (const [change, options] of [
    [(c) => (c.note = 'visit example.com')],
    [(c) => (c.inputs.note = 'visit example.com')],
    [(c) => (c.inputs.rosetta_corpus.url = 'visit example.com')],
    [(c) => (c.inputs.slices.url = 'visit example.com'), { dataset }],
    [(c) => (c.metrics.accuracy = 0.9)],
    [(c) => (c.metrics.prediction_gain.wow = { persistence: 0, linear: 0, gru: 0 })],
    [(c) => (c.metrics.prediction_gain.tone.note = 'visit example.com')],
    [(c) => (c.metrics.drift_probe.voyager = [{ ...readout, note: 'visit example.com' }]), { dataset }],
    [(c) => (c.families = c.families.map((f, i) => (i ? f : { f }))), {}],
  ]) {
    const found = await problems(change, options);
    assert.match(found, /has fields its spec doesn't define/, change.toString());
    assert.doesNotMatch(found, /example/);
  }
  assert.match(await problems((c) => (c.metrics.drift_probe.voyager = [{ ...readout, group: '<b>example.com</b>' }]), { dataset }), /needs a group name/);
  assert.match(await problems((c) => (c.inputs.slices.slices = ['see https://example.com']), { dataset }), /list of slice ids/);
  for (const key of ['app', 'tfjs']) assert.match(await problems((c) => (c[key] = 'example.com')), new RegExp(`\`${key}\``));
  assert.match(await problems((c) => (c.started = '1 Jan 2026 (visit example.com)')), /`started`/);
});

test('a missing or mistyped value anywhere in a Track A card is checked, never thrown on', async () => {
  const { card: valid, published } = await publishedCard(7);
  assert.deepEqual(validateCard(valid, { published }), []);
  const paths = (value, prefix = []) =>
    value && typeof value === 'object' ? [prefix, ...Object.keys(value).flatMap((key) => paths(value[key], [...prefix, key]))] : [prefix];
  const optional = /^inputs\.slices$|^metrics\.drift_probe\.(r2|mae|untrained)|^metrics\.drift_probe\.voyager\.\d\.\w+_/; // null means no slices, or no value
  for (const path of paths(valid).filter((p) => p.length)) {
    for (const bad of [null, 'x', ['x'], { x: 1 }]) {
      const card = structuredClone(valid);
      path.slice(0, -1).reduce((o, key) => o[key], card)[path.at(-1)] = bad;
      let errors;
      assert.doesNotThrow(() => (errors = validateCard(card, { published })), `${path.join('.')} = ${JSON.stringify(bad)}`);
      // One slice id for another has the right form: recomputing the unit is what catches it.
      const allowed = (bad === null && optional.test(path.join('.'))) || (bad === 'x' && /^inputs\.slices\.slices\.|group$/.test(path.join('.')))
        || (Array.isArray(bad) && path.join('.') === 'inputs.slices.slices');
      if (!allowed) assert.ok(errors.length, `${path.join('.')} = ${JSON.stringify(bad)} is rejected`);
    }
  }
});

test('a card matches a recomputation of its unit within the tolerance, on the same inputs', async () => {
  const truth = await makeCard(7);
  const off = async (shift) => verifyLabCard(await makeCard(7, { shift, backend: 'webgl', started: '2026-10-27T00:00:00.000Z' }), truth);
  assert.deepEqual(await off(0), []);
  assert.deepEqual(await off(0.015), []);
  assert.match((await off(0.05)).join(' '), /^A recomputation of this unit differs by more than 0\.02 on \d+ metric\(s\), the most on `metrics\..+` \(by 0\.0500\)\. A GPU can compute less precisely: try the WebAssembly backend\.$/);
  assert.match(verifyLabCard(await makeCard(7, { shift: 0.05 }), truth).join(' '), /\(by 0\.0500\)\.$/, 'no GPU to blame');
  const missing = structuredClone(truth);
  missing.metrics.drift_probe.r2_synthetic = null;
  assert.match(verifyLabCard(missing, truth).join(' '), /r2_synthetic` \(missing in one of them\)/);
  const otherInputs = structuredClone(truth);
  otherInputs.inputs.slices = { dataset_id: 'abc', slices: [] };
  assert.match(verifyLabCard(otherInputs, truth).join(' '), /inputs, families or readout groups/);
  const reordered = structuredClone(truth);
  reordered.families.reverse();
  assert.deepEqual(verifyLabCard(reordered, truth), []);
});

test('a card on the published slices must cover each of their families', async () => {
  const published = { datasetId: 'abc', families: ['voyager', 'offsource'] };
  assert.deepEqual(validateCard(await makeCard(7, { dataset: published }), { published }), []);
  const missing = await makeCard(7, { dataset: { datasetId: 'abc', families: ['voyager'] } });
  assert.match(validateCard(missing, { published }).join(' '), /families.*offsource/);
});

test('a card with a field the Live Lab doesn’t write is refused, without naming it', async () => {
  const extra = await makeCard(7);
  extra.note = '<script>alert(1)</script>';
  const errors = validateCard(extra);
  assert.deepEqual(errors, ['The card has fields its spec doesn\'t define.']);
  // A spec that names a property every object has is just an unknown spec.
  const odd = { ...(await makeCard(7)), spec: 'constructor' };
  assert.doesNotThrow(() => validateCard(odd));
  assert.match(validateCard(odd).join(' '), /spec. must be/);
});

test('result cards are read from the first json block of an issue', async () => {
  const card = await makeCard(3);
  assert.deepEqual(extractCard(`Result card.\n\n\`\`\`json\n${JSON.stringify(card)}\n\`\`\`\n`), card);
  assert.throws(() => extractCard('no card here'), /No ```json block/);
  assert.throws(() => extractCard('```json\n{not json}\n```'), /isn't valid JSON/);
  assert.throws(() => extractCard(`\`\`\`json\n"${'x'.repeat(20000)}"\n\`\`\``), /larger than/);
});

// A card as the Live Lab makes it on the published slices: every slice listed, Voyager readouts.
async function publishedCard(unit, extraSlices = 0) {
  const slices = await publishedSlices();
  const published = await describeDataset(slices);
  const card = await makeCard(unit, { dataset: published });
  // A unit lists the slices it read: its spec's families only (specSlices), as the engine does.
  const ids = specSlices(slices).map((s) => s.id);
  const listed = [...ids, ...Array.from({ length: extraSlices }, (_, i) => `${ids[i % ids.length]}-more-${i}`)];
  card.inputs.slices.slices = listed;
  card.metrics.drift_probe.voyager = ['carrier', 'sideband', 'sideband'].map((group) => ({
    group, measured_hz_per_s: -0.4297, readout_hz_per_s: -0.3812, readout_sd: 0.0412, untrained_readout_hz_per_s: 0.0123,
  }));
  return { card, published };
}

const issueBody = (url) => new URL(url).searchParams.get('body');

test('the submit link carries a card on the published slices, and ingestion reads the same card back', async () => {
  const { card, published } = await publishedCard(4);
  const { url, prefilled } = issueLink(card, 'https://github.com/davidmdrpi/EIatHome');
  // Pretty-printed in the link, this card was over GitHub's limit ("Your request URL is too long").
  assert.ok(prefilled);
  assert.ok(url.length <= MAX_ISSUE_URL, `${url.length} characters`);
  const params = new URL(url).searchParams;
  assert.equal(params.get('title'), `Work unit result: ${card.spec} #4`);
  assert.equal(params.get('labels'), null, 'no label: ingestion labels an issue once it is recorded');
  assert.deepEqual(extractCard(params.get('body')), card);
  assert.deepEqual(validateCard(extractCard(params.get('body')), { published }), []);
});

test('a card too long for a link opens an issue with an empty json block to paste it into', async () => {
  // A hundred more slice ids push it over the limit.
  const { card, published } = await publishedCard(4, 100);
  const { url, prefilled } = issueLink(card, 'https://github.com/davidmdrpi/EIatHome');
  assert.equal(prefilled, false);
  assert.ok(url.length <= MAX_ISSUE_URL);
  const body = issueBody(url);
  assert.ok(!body.includes(card.inputs.slices.dataset_id), 'the card itself is not in the link');
  // Unpasted, the card is rejected with a reason; with its submission text pasted, it is read back.
  assert.throws(() => extractCard(body), /isn't valid JSON/);
  const pasted = body.replace('```json\n\n```', `\`\`\`json\n${submissionText(card)}\n\`\`\``);
  assert.notEqual(pasted, body);
  assert.deepEqual(extractCard(pasted), card);
  assert.deepEqual(validateCard(extractCard(pasted), { published }), []);
});

test('the text pasted for a large card is compact, so ingestion accepts a card it would reject pretty-printed', async () => {
  const { card } = await publishedCard(4, 280);
  const bytes = (text) => new TextEncoder().encode(text).length;
  assert.ok(bytes(JSON.stringify(card, null, 2)) > MAX_CARD_BYTES, 'pretty-printed, over the ingestion limit');
  assert.ok(bytes(submissionText(card)) < MAX_CARD_BYTES, 'compact, under it');
  const { url, prefilled } = issueLink(card, 'https://github.com/davidmdrpi/EIatHome');
  assert.equal(prefilled, false);
  // The exact issue a volunteer posts, through the ingestion script.
  const truth = join(mkdtempSync(join(tmpdir(), 'eiathome-truth-')), 'card.json');
  writeFileSync(truth, JSON.stringify(card));
  const issue = (number, text) => ({ number, user: { login: 'alice' }, created_at: '2026-10-26T01:00:00Z',
    body: issueBody(url).replace('```json\n\n```', `\`\`\`json\n${text}\n\`\`\``) });
  const dir = mkdtempSync(join(tmpdir(), 'eiathome-ingest-'));
  const accepted = ingest(dir, issue(20, submissionText(card)), { EIATHOME_FAKE_CARD: truth });
  assert.equal(accepted.status, 'status=accepted', accepted.comment);
  assert.deepEqual(JSON.parse(readFileSync(join(dir, 'results.json'), 'utf8')).results[0].card, card);
  const pretty = ingest(dir, issue(21, JSON.stringify(card, null, 2)));
  assert.equal(pretty.status, 'status=rejected');
  assert.match(pretty.comment, /larger than 16 KB/);
});

test('replication counts volunteers whose runs agree', async () => {
  const run = async (issue, by, unit, shift = 0) => ({ issue, submitted_by: by, card: await makeCard(unit, { shift }) });
  const { units, leaderboard } = summarize([
    await run(1, 'alice', 4),
    await run(2, 'bob', 4, 0.01), // within tolerance
    await run(3, 'alice', 4, 0.5), // alice again: only her first run counts
    await run(4, 'carol', 5),
    await run(5, 'dave', 5, 0.1), // disagrees with carol
    await run(6, 'erin', 6),
  ]);
  const status = Object.fromEntries(units.map((u) => [u.unit, u.status]));
  assert.deepEqual(status, { 4: 'replicated', 5: 'disagree', 6: 'single' });
  assert.equal(units.find((u) => u.unit === 4).volunteers.length, 2);
  assert.deepEqual(leaderboard.find((p) => p.volunteer === 'alice'), { volunteer: 'alice', units: 1, replicated: 1 });
});

test('one run that disagrees can’t undo a replicated unit, but half of the runs can', async () => {
  const run = async (issue, by, shift = 0) => ({ issue, submitted_by: by, card: await makeCard(4, { shift }) });
  const honest = await Promise.all(['ann', 'ben', 'cat', 'dan', 'eve', 'fay', 'gus', 'hal', 'ian'].map((by, i) => run(i + 1, by, 0.001 * i)));
  let { units: [unit], leaderboard } = summarize([await run(0, 'mallory', 0.5), ...honest]);
  assert.equal(unit.status, 'replicated');
  assert.equal(unit.agreeing.length, 9);
  assert.deepEqual(unit.outliers, ['mallory']);
  const replicated = Object.fromEntries(leaderboard.map((p) => [p.volunteer, p.replicated]));
  assert.deepEqual([replicated.ann, replicated.mallory], [1, 0], 'the run that disagrees isn’t counted');

  const status = async (...shifts) => summarize(await Promise.all(shifts.map((shift, i) => run(i, `v${i}`, shift)))).units[0].status;
  assert.equal(await status(0), 'single');
  assert.equal(await status(0, 0.01), 'replicated');
  assert.equal(await status(0, 0.5), 'disagree');
  assert.equal(await status(0, 0, 0.5), 'replicated', 'two of three');
  assert.equal(await status(0, 0, 0.5, 0.5), 'disagree', 'two against two isn’t a majority');
  assert.equal(await status(0, 0.3, 0.6), 'disagree', 'no two agree');
  // Agreement isn't transitive: 0 and 0.03 are both within 0.02 of 0.015, but not of each other.
  assert.equal(AGREEMENT_TOLERANCE, 0.02);
  const chain = await Promise.all([0, 0.015, 0.03].map((shift, i) => run(i, `v${i}`, shift)));
  assert.equal(agreeingRuns(chain).length, 2, 'every two runs of the group agree');
  assert.equal(await status(0, 0.015, 0.03), 'replicated');
  assert.equal(await status(0, 0.015, 0.03, 0.5), 'disagree');
});

test('a majority is found whatever the order of the runs, even when each has a nearer neighbour outside it', async () => {
  // Four runs at the corners of a square on two metrics, all within 0.018 of each other, and two
  // more that are nearer to a corner than the other corners are, and out of reach of the rest.
  const base = await makeCard(4);
  const runs = [[-9, -9], [-9, 9], [9, -9], [9, 9], [-19, 0], [19, 0]].map(([gru, linear], i) => {
    const card = structuredClone(base);
    card.metrics.prediction_gain.tone.gru += gru / 1000;
    card.metrics.prediction_gain.tone.linear += linear / 1000;
    assert.deepEqual([validateCard(card), verifyLabCard(card, base)], [[], []]);
    return { issue: i + 1, submitted_by: `v${i}`, card };
  });
  const orders = (items) => (items.length < 2 ? [items] : items.flatMap((x, i) => orders([...items.slice(0, i), ...items.slice(i + 1)]).map((rest) => [x, ...rest])));
  for (const order of orders([0, 1, 2, 3, 4, 5]).filter((_, i) => i % 7 === 0)) {
    const { units: [unit], leaderboard } = summarize(order.map((i) => runs[i]));
    assert.equal(unit.status, 'replicated', `${order}`);
    assert.deepEqual([...unit.agreeing].sort(), ['v0', 'v1', 'v2', 'v3']);
    assert.deepEqual(leaderboard.filter((p) => p.replicated).map((p) => p.volunteer), ['v0', 'v1', 'v2', 'v3']);
  }
});

test('the agreeing runs are the largest majority there is, with ties to the earliest', () => {
  // One metric per pair that disagrees makes runs with any pattern of agreement.
  const pattern = (n, agree) => {
    const runs = Array.from({ length: n }, (_, id) => ({ id, card: { metrics: {} } }));
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) if (!agree(i, j)) runs.forEach((r) => (r.card.metrics[`${i} ${j}`] = r.id === i ? 0.015 : r.id === j ? -0.015 : 0));
    }
    return runs;
  };
  const rng = makeRng(1);
  for (let round = 0; round < 60; round++) {
    const n = 2 + rng.int(0, 7);
    const density = rng.next();
    const agrees = Array.from({ length: n }, () => Array.from({ length: n }, () => rng.next() < density));
    let best = [];
    for (let mask = 2 ** n - 1; mask > 0; mask--) { // the first bit is the first run, so earlier runs come first
      const group = Array.from({ length: n }, (_, i) => i).filter((i) => mask & (1 << (n - 1 - i)));
      if (group.length > Math.max(best.length, n / 2) && group.every((i) => group.every((j) => i >= j || agrees[i][j]))) best = group;
    }
    assert.deepEqual(agreeingRuns(pattern(n, (i, j) => agrees[i][j])).map((r) => r.id), best);
  }
  // Fifty runs in rings of five, where each disagrees with two of its ring: slow if every group is tried.
  const rings = pattern(50, (i, j) => Math.floor(i / 5) !== Math.floor(j / 5) || [1, 4].includes(j - i));
  const start = performance.now();
  assert.deepEqual(agreeingRuns(rings), [], 'at most two of each ring agree: no majority');
  assert.ok(performance.now() - start < 3000);
});

function ingest(dir, issue, env = {}) {
  const event = join(dir, `event-${issue.number}.json`);
  const comment = join(dir, 'comment.md');
  const output = join(dir, 'output.txt');
  writeFileSync(event, JSON.stringify({ issue }));
  writeFileSync(output, '');
  const run = spawnSync(process.execPath, ['tools/ingest_result.mjs', event, comment, join(dir, 'results.json'), 'web/data/slices'], {
    env: { ...process.env, EIATHOME_TRACK_A: 'tests/fake_track_a_unit.mjs', GITHUB_OUTPUT: output, ...env },
    encoding: 'utf8',
  });
  return { code: run.status, status: readFileSync(output, 'utf8').trim(), comment: readFileSync(comment, 'utf8') };
}

const issueWith = async (number, login, unit, shift = 0, started, dataset) => ({
  number,
  user: { login },
  created_at: '2026-10-26T01:00:00Z',
  body: `Result card from the EI@Home Live Lab.\n\n\`\`\`json\n${JSON.stringify(await makeCard(unit, { shift, started, dataset }), null, 2)}\n\`\`\`\n`,
});

test('the ingestion script records valid cards once and explains rejections', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'eiathome-ingest-'));
  const first = ingest(dir, await issueWith(10, 'alice', 4));
  assert.equal(first.status, 'status=accepted');
  assert.match(first.comment, /1 run\(s\) from 1 volunteer/);

  const again = ingest(dir, await issueWith(10, 'alice', 4));
  assert.equal(again.status, 'status=recorded', 'same issue: stored by an earlier run');
  assert.match(again.comment, /Unit 4 .* is recorded[\s\S]*1 run\(s\) from 1 volunteer/);
  assert.equal(ingest(dir, await issueWith(11, 'mallory', 4)).status, 'status=duplicate', 'identical card copied by someone else');
  assert.match(ingest(dir, await issueWith(12, 'alice', 4, 0, '2026-10-27T00:00:00.000Z')).comment, /already submitted unit 4/);

  const second = ingest(dir, await issueWith(13, 'bob', 4, 0.01, '2026-10-27T00:00:00.000Z'));
  assert.equal(second.status, 'status=accepted');
  assert.match(second.comment, /replicated/);

  const bad = await issueWith(14, 'carol', 4);
  bad.body = bad.body.replace('"epochs": 12', '"epochs": 99');
  const rejected = ingest(dir, bad);
  assert.equal(rejected.status, 'status=rejected');
  assert.match(rejected.comment, /config/);

  const stored = JSON.parse(readFileSync(join(dir, 'results.json'), 'utf8'));
  assert.deepEqual(stored.results.map((r) => [r.issue, r.submitted_by]), [[10, 'alice'], [13, 'bob']]);
});

test('a Track A card is recorded only if a recomputation of its unit gives its metrics', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'eiathome-ingest-'));
  const log = join(dir, 'runs.jsonl');
  const env = { EIATHOME_FAKE_LOG: log, GH_TOKEN: 'secret' };
  const runs = () => (existsSync(log) ? readFileSync(log, 'utf8').trim().split('\n').map((line) => JSON.parse(line)) : []);

  const forged = ingest(dir, await issueWith(50, 'mallory', 4, 0.1), env);
  assert.equal(forged.status, 'status=rejected');
  assert.match(forged.comment, /A recomputation of this unit differs by more than 0\.02 on \d+ metric\(s\)/);
  assert.ok(!existsSync(join(dir, 'results.json')), 'nothing is stored');

  const honest = ingest(dir, await issueWith(51, 'alice', 4, 0.01), env);
  assert.equal(honest.status, 'status=accepted', honest.comment);
  assert.match(honest.comment, /The unit was recomputed, and every metric is within 0\.02 of this card's/);
  const [stored] = JSON.parse(readFileSync(join(dir, 'results.json'), 'utf8')).results;
  assert.equal(stored.recomputed_within, 0.01);

  // On the published slices if the card used them, and never with the workflow's token.
  const published = await describeDataset(await publishedSlices());
  assert.equal(ingest(dir, await issueWith(52, 'bob', 5, 0, undefined, published), env).status, 'status=accepted');
  assert.deepEqual(runs(), [
    { unit: 4, data: '--synthetic', token: false }, { unit: 4, data: '--synthetic', token: false }, { unit: 5, data: '--slices', token: false },
  ]);

  // A duplicate or a card that fails the quick checks isn't worth a recomputation.
  assert.equal(ingest(dir, await issueWith(53, 'alice', 4, 0.01, '2026-10-28T00:00:00.000Z'), env).status, 'status=duplicate');
  const impossible = await issueWith(54, 'carol', 6);
  impossible.body = impossible.body.replace('"backend": "wasm"', '"backend": "abacus"');
  assert.equal(ingest(dir, impossible, env).status, 'status=rejected');
  assert.equal(runs().length, 3);

  // If the recomputation itself fails, the card isn't refused: the issue is retried.
  const failed = ingest(dir, await issueWith(55, 'dave', 8), { ...env, EIATHOME_FAKE_FAIL: '1' });
  assert.equal(failed.status, 'status=error');
  assert.match(failed.comment, /couldn't be recomputed/);
});

test('the reply describes the accepted card’s own dataset, not an older one for the same unit', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'eiathome-ingest-'));
  const older = { datasetId: '0'.repeat(64), families: ['voyager'] };
  const stored = async (issue, by, shift) => ({ issue, submitted_by: by, submitted_at: '2026-10-01T00:00:00Z', card_sha256: String(issue), card: await makeCard(4, { shift, dataset: older }) });
  writeFileSync(join(dir, 'results.json'), JSON.stringify({ format: 'eiathome-community-results', version: 1, results: [await stored(1, 'alice', 0), await stored(2, 'bob', 0.01)] }));

  const current = await describeDataset(await publishedSlices());
  const reply = ingest(dir, await issueWith(30, 'carol', 4, 0, undefined, current));
  assert.equal(reply.status, 'status=accepted');
  assert.match(reply.comment, /1 run\(s\) from 1 volunteer/);
  assert.match(reply.comment, /first run of this unit/);

  const units = summarize(JSON.parse(readFileSync(join(dir, 'results.json'), 'utf8')).results).units;
  assert.deepEqual(units.map((u) => [u.dataset_id, u.runs, u.status]), [[older.datasetId, 2, 'replicated'], [current.datasetId, 1, 'single']]);
});

test('recovery cards are recorded only when a recomputation matches, and kept out of replication', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'eiathome-ingest-'));
  const bytes = readFileSync('web/data/recovery/test.i8');
  const data = await parseRecoveryWindows(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
  const results = runRecoveryUnit(5, data).results;
  const card = (started, change = () => {}) => {
    const c = recoveryCard(5, structuredClone(results), { seconds: 0.6, started });
    change(c);
    return c;
  };
  const issue = (number, login, c) => ({ number, user: { login }, created_at: '2026-10-27T01:00:00Z', body: `Result card from the EI@Home Live Lab.\n\n\`\`\`json\n${JSON.stringify(c)}\n\`\`\`\n` });

  const accepted = ingest(dir, issue(40, 'alice', card('2026-10-27T00:00:00.000Z')));
  assert.equal(accepted.status, 'status=accepted');
  assert.match(accepted.comment, /recomputed on the published windows and its counts match/);
  assert.match(accepted.comment, /combine 1 unit\(s\) from 1 volunteer\(s\)/);

  const forged = ingest(dir, issue(41, 'bob', card('2026-10-27T00:01:00.000Z', (c) => (c.results.false_alarms.dedoppler['0.01'] += 1))));
  assert.equal(forged.status, 'status=rejected');
  assert.match(forged.comment, /recomputation/);

  const repeat = ingest(dir, issue(42, 'bob', card('2026-10-27T00:02:00.000Z')));
  assert.equal(repeat.status, 'status=accepted', 'another volunteer may run the same unit');
  assert.match(repeat.comment, /combine 1 unit\(s\) from 2 volunteer\(s\)/, 'but it counts once');
  assert.match(ingest(dir, issue(43, 'alice', card('2026-10-27T00:03:00.000Z'))).comment, /Each unit counts once/);

  const stored = JSON.parse(readFileSync(join(dir, 'results.json'), 'utf8')).results;
  assert.deepEqual(stored.map((r) => r.issue), [40, 42]);
  assert.deepEqual(summarize(stored).units, [], 'recovery units are not replicated');
});
