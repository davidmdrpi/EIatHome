import assert from 'node:assert/strict';
import { test } from 'node:test';

import { matchedSize, matchedTokenWidth, parameterCount, tokenParameterCount } from '../web/js/models.js';
import { deriveSeed, makeRng } from '../web/js/rng.js';
import { C, FAMILIES, T, WOW_PRINTOUT, makeSnippet, normalise, rosettaStream, rosettaSymbols, symbolsPerLetter, wowIntensities } from '../web/js/signals.js';
import { canonicalOrder, datasetId, describeDataset, parseSlice } from '../web/js/slices.js';
import { holdoutSplits, mjdDate, sessionPools } from '../web/js/splits.js';
import { analyzeSplits, beyondPairs, compressedBitsPerToken, conditionalEntropies, contextGain, controlProfile, fitMarkov, fitNgram, heldOutCrossEntropy, mutualInformation, ngramBits, pairSurrogates, sampleMarkov, shuffleWithin, surrogateDraws, targetCount } from '../web/js/trackb.js';
import { rosettaSplits } from '../web/js/trackb-splits.js';
import { ROSETTA_CORPUS, SPEC_FAMILIES, specSlices, workUnitConfig } from '../web/js/workunits.js';
import { entry, lineSlice, publishedSlices, sha256, sliceBytes } from './fixtures.mjs';

test('the Wow! signal is its six printout readings, in consecutive steps of one channel', () => {
  // 6EQUJ5: 6, 14, 26, 30, 19 and 5 times the noise, read as the middle of each unit.
  assert.equal(WOW_PRINTOUT, '6EQUJ5');
  assert.deepEqual(wowIntensities(), [6.5, 14.5, 26.5, 30.5, 19.5, 5.5]);
  for (const seed of [1, 2, 3, 4]) {
    const { raw, label } = makeSnippet('wow', makeRng(seed));
    const plain = makeSnippet('noise', makeRng(seed)).raw; // the same noise draws, with nothing added
    const added = Array.from(raw, (v, i) => v - plain[i]);
    const lit = added.flatMap((v, i) => (Math.abs(v) > 1e-4 ? [[Math.floor(i / C), i % C, v]] : []));
    assert.deepEqual(lit.map(([t]) => t), [0, 1, 2, 3, 4, 5].map((i) => label.start + i), `seed ${seed}: consecutive steps`);
    assert.ok(lit.every(([, c]) => c === label.channel) && Math.abs(label.channel - C / 2) <= 8, `seed ${seed}: one channel near the middle`);
    lit.forEach(([, , v], i) => assert.ok(Math.abs(v - wowIntensities()[i]) < 1e-4, `seed ${seed}, reading ${i}`));
    assert.ok(label.start >= 0 && label.start + 6 <= T);
  }
});

test('track-a/v0 keeps the families it was defined with, whatever the Live Lab adds', () => {
  assert.deepEqual(SPEC_FAMILIES, ['voyager', 'offsource', 'tone', 'pulsed', 'sweep', 'rosetta', 'randfsk', 'noise']);
  assert.deepEqual(FAMILIES.map((f) => f.id).filter((id) => !SPEC_FAMILIES.includes(id)), ['stars', 'blind-window', 'wow']);
});

// The dataset id of the 21 Voyager and off-source slices published when the random sky sample
// arrived. Slices of later families never enter a track-a/v0 unit, so its cards stay comparable.
const TRACK_A_V0_DATASET = '191562168ed20de0a627c183cbc5011e865541b8db286d194f843d7bfa98d4c1';

test('track-a/v0 units read only their own families’ slices, so new families leave the dataset id alone', async () => {
  const slices = await publishedSlices();
  const described = await describeDataset(slices);
  assert.equal(described.datasetId, TRACK_A_V0_DATASET, 'the Voyager and off-source slices a work unit reads are unchanged');
  assert.deepEqual(described.families, ['voyager', 'offsource']);
  assert.equal(await datasetId(specSlices(slices)), TRACK_A_V0_DATASET);
  const extra = { ...slices[0], id: 'later-family', family: 'blind-window' };
  assert.equal((await describeDataset([...slices, extra])).datasetId, TRACK_A_V0_DATASET, 'a blind window changes nothing a unit reads');
});

test('slice loading verifies the SHA-256 of the bytes', async () => {
  const ones = sliceBytes(() => 1);
  const twos = sliceBytes(() => 2);
  const zeros = '0'.repeat(64);
  await assert.rejects(parseSlice(entry({ id: 'a', digest: zeros }), ones), /don't match the SHA-256/);
  await assert.rejects(parseSlice(entry({ id: 'b', digest: zeros }), twos), /don't match the SHA-256/);

  const loaded = await parseSlice(entry({ id: 'c', digest: sha256(ones) }), ones);
  assert.equal(loaded.sha256, sha256(ones));
  // A window can move 6 channels either way, so a slice needs 64 + 12.
  const cut = (width) => parseSlice({ ...entry({ id: 'e' }), shape: [16, width] }, new ArrayBuffer(16 * width * 4));
  await assert.rejects(cut(75), /e: needs at least 76 channels, has 75/);
  await assert.rejects(cut(76.5), /needs at least 76 channels/);
  const narrow = await cut(76);
  narrow.data.forEach((_, i) => (narrow.data[i] = 1 + (i % 76)));
  for (let seed = 0; seed < 40; seed++) {
    const { raw } = makeSnippet('voyager', makeRng(seed), { slices: [narrow] });
    assert.ok(raw.every((v, i) => v === raw[0] + (i % C)), 'the window stays inside its rows');
  }
  for (const bad of [NaN, Infinity]) await assert.rejects(parseSlice(entry({ id: 'f' }), sliceBytes((i) => (i === 900 ? bad : 1))), /f: holds values that aren't finite numbers/);

  const noDigest = await parseSlice(entry({ id: 'd' }), twos);
  assert.equal(noDigest.sha256, sha256(twos), 'records the computed digest when the manifest has none');
});

test('the published slices verify and credit their observations', async () => {
  const slices = await publishedSlices(); // rejects if any file doesn't match its SHA-256
  const ids = new Set(slices.filter((s) => s.family === 'voyager').map((s) => s.id));
  assert.ok(ids.size > 0);
  for (const s of slices) {
    // The archive serves most files over plain HTTP; its record (with the file's MD5) comes along.
    assert.match(s.source.url, s.source.archive ? /^https?:\/\// : /^https:\/\//, `${s.id} links to its observation`);
    assert.ok(Number.isFinite(s.startMjd), `${s.id} records when its scan started`);
    if (s.family === 'offsource') {
      assert.match(s.source.source_name, /OFF/, `${s.id} comes from an off-source scan`);
      assert.ok(ids.has(s.source.window_of), `${s.id} names the Voyager slice whose window it mirrors`);
    }
  }
});

test('slice loading rejects entries without string identifiers', async () => {
  await assert.rejects(parseSlice({ ...entry({ id: 'x' }), id: 42 }, sliceBytes(() => 0)), /missing its "id"/);
});

test('dataset identity covers the bytes and the metadata that changes results', async () => {
  const bytes = lineSlice(2.4);
  const a = await parseSlice(entry({ id: 'a', drift: 2.4 }), bytes);
  const sameAgain = await parseSlice(entry({ id: 'a', drift: 2.4 }), bytes);
  const otherDrift = await parseSlice(entry({ id: 'a', drift: 2.5 }), bytes);
  const otherFamily = await parseSlice(entry({ id: 'a', drift: 2.4, family: 'offsource' }), bytes);
  assert.equal(await datasetId([a]), await datasetId([sameAgain]));
  assert.notEqual(await datasetId([a]), await datasetId([otherDrift]));
  assert.notEqual(await datasetId([a]), await datasetId([otherFamily]));
});

const snippetKey = (x) => Array.from(x, (v) => v.toFixed(5)).join(',');

function voyagerSamples(pool, region, seedLabel, n) {
  const rng = makeRng(deriveSeed(0, seedLabel));
  const samples = [];
  for (let i = 0; i < n; i++) {
    const { raw, label } = makeSnippet('voyager', rng, { region, slices: pool });
    samples.push(`${label.slice}|${label.group}|${label.drift}|${snippetKey(normalise(raw))}`);
  }
  return samples;
}
const snippetsOf = (samples) => samples.map((s) => s.split('|').pop());

const load = (specs) => Promise.all(specs.map(([meta, bytes]) => parseSlice(entry(meta), bytes)));
const DAY_1 = 57650.78;
const DAY_3 = 57652.9;
const DAY_6 = 57655.4;

test('each real family samples only its own slices', async () => {
  const pool = await load([
    [{ id: 'on', tstart: DAY_1 }, lineSlice(2.4, 1)],
    [{ id: 'off', family: 'offsource', group: 'carrier window', tstart: DAY_1 }, sliceBytes((i) => Math.sin(i))],
  ]);
  const rng = makeRng(1);
  for (let i = 0; i < 50; i++) {
    assert.equal(makeSnippet('voyager', rng, { slices: pool }).label.slice, 'on');
    assert.equal(makeSnippet('offsource', rng, { slices: pool }).label.slice, 'off');
  }
  assert.throws(() => makeSnippet('offsource', rng, { slices: pool.filter((s) => s.family === 'voyager') }), /No Off-source slices/);
  await assert.rejects(parseSlice(entry({ id: 'x', family: 'candidate' }), sliceBytes(() => 0)), /family must be one of/);
});

test('Voyager training and evaluation use different sessions when there are several', async () => {
  const slices = await load([
    [{ id: 'a1', tstart: DAY_1 }, lineSlice(2.4, 1)],
    [{ id: 'a2', tstart: DAY_1 }, lineSlice(2.4, 2)],
    [{ id: 'b1', tstart: DAY_3 }, lineSlice(2.4, 3)],
    [{ id: 'c1', tstart: DAY_6 }, lineSlice(2.4, 4)],
  ]);
  const pools = sessionPools(slices);
  assert.equal(pools.heldOut, true);
  assert.equal(pools.sessions, 3);
  const trainStarts = new Set(pools.train.map((s) => s.startMjd));
  for (const s of pools.eval) assert.ok(!trainStarts.has(s.startMjd), 'no session is in both splits');

  const train = new Set(snippetsOf(voyagerSamples(pools.train, 'train', 'train', 400)));
  const overlap = snippetsOf(voyagerSamples(pools.eval, 'eval', 'eval-voyager', 48)).filter((k) => train.has(k)).length;
  assert.equal(overlap, 0, 'no evaluation snippet is identical to a training snippet');
});

test('a renamed copy of the same scan is never treated as held out', async () => {
  const bytes = lineSlice(2.4, 1);
  const slices = await load([
    [{ id: 'original', observationFile: 'original.h5' }, bytes],
    [{ id: 'copy', observationFile: 'renamed-copy.h5' }, bytes],
  ]);
  const pools = sessionPools(slices);
  assert.equal(pools.heldOut, false);
  assert.match(pools.reason, /one observing session/);
});

test('identical bytes stay on one side of the split even when start times disagree', async () => {
  const copied = lineSlice(2.4, 1);
  const slices = await load([
    [{ id: 'scan', tstart: DAY_1 }, copied],
    [{ id: 'copy-with-edited-time', tstart: DAY_6 }, copied],
    [{ id: 'other', tstart: DAY_3 }, lineSlice(2.4, 2)],
  ]);
  const pools = sessionPools(slices);
  assert.equal(pools.heldOut, true);
  const trainHashes = new Set(pools.train.map((s) => s.sha256));
  for (const s of pools.eval) assert.ok(!trainHashes.has(s.sha256), 'no slice content is in both splits');
});

test('scans from the same session stay together', async () => {
  const slices = await load([
    [{ id: 'on-1', tstart: DAY_1 }, lineSlice(2.4, 1)],
    [{ id: 'on-2', tstart: DAY_1 + 10 / 1440 }, lineSlice(2.4, 2)], // ten minutes later
  ]);
  assert.equal(sessionPools(slices).heldOut, false);
});

test('a slice without a start time means nothing is held out', async () => {
  const slices = await load([
    [{ id: 'dated', tstart: DAY_1 }, lineSlice(2.4, 1)],
    [{ id: 'undated', tstart: null }, lineSlice(2.4, 2)],
  ]);
  const pools = sessionPools(slices);
  assert.equal(pools.heldOut, false);
  assert.match(pools.reason, /no start time/);
});

test('manifest order changes neither the sampled inputs nor the dataset id', async () => {
  const [a, b] = await load([
    [{ id: 'a', tstart: DAY_1 }, lineSlice(2.4, 1)],
    [{ id: 'b', tstart: DAY_3 }, lineSlice(2.6, 2)],
  ]);
  const forward = voyagerSamples(canonicalOrder([a, b]), 'eval', 'eval-voyager', 48);
  const reversed = voyagerSamples(canonicalOrder([b, a]), 'eval', 'eval-voyager', 48);
  assert.deepEqual(reversed, forward, 'same slices, labels and windows at every index');
  assert.equal(await datasetId([b, a]), await datasetId([a, b]));
  assert.deepEqual(sessionPools(canonicalOrder([b, a])), sessionPools(canonicalOrder([a, b])));
});

test('Rosetta training and evaluation windows come from different parts of the text', () => {
  const length = rosettaSymbols().length;
  const split = Math.floor(length * 0.7);
  for (const [region, label] of [['train', 'train'], ['eval', 'eval-rosetta']]) {
    const rng = makeRng(deriveSeed(0, label));
    for (let i = 0; i < 200; i++) {
      const { start } = makeSnippet('rosetta', rng, { region }).label;
      if (region === 'train') assert.ok(start + T <= split);
      else assert.ok(start >= split);
    }
  }
});

// The Rosetta symbols as one continuous stream, split 70/10/20 in order.
const textSplits = (tokens) => ({ train: [tokens.subarray(0, 1434)], validation: [tokens.subarray(1434, 1638)], test: [tokens.subarray(1638)] });
const eachSplit = (splits, fn) => Object.fromEntries(Object.entries(splits).map(([name, segments]) => [name, fn(segments)]));

test('held-out cross-entropy does not collapse for shuffled tokens', () => {
  const rng = makeRng(1);
  const shuffled = eachSplit(textSplits(Uint16Array.from(rosettaSymbols().subarray(0, 2048))), (segments) => shuffleWithin(segments, rng));
  const ce = heldOutCrossEntropy(shuffled, 16).map((r) => r.bits);
  for (const bits of ce.slice(1)) assert.ok(bits >= ce[0] - 0.05, `shuffled stays flat: ${ce.map((b) => b.toFixed(2))}`);
  const plugIn = conditionalEntropies(Object.values(shuffled).flat(), 16).map((r) => r.h);
  assert.ok(plugIn[3] < plugIn[0] - 1, 'the plug-in estimate does collapse here, which is why it is no longer the headline');
});

test('held-out cross-entropy finds the structure in English text', () => {
  const text = textSplits(Uint16Array.from(rosettaSymbols().subarray(0, 2048)));
  const ce = heldOutCrossEntropy(text, 16).map((r) => r.bits);
  assert.ok(ce[1] < ce[0] - 0.5, `one token of context helps: ${ce.map((b) => b.toFixed(2))}`);
  const chain = fitMarkov(text, 16);
  const rng = makeRng(2);
  const markov = heldOutCrossEntropy(eachSplit(text, (segments) => sampleMarkov(chain, segments.map((t) => t.length), rng)), 16).map((r) => r.bits);
  assert.ok(ce[3] < markov[3] - 0.2, 'text has structure longer than pairs; a Markov-1 copy does not');
});

test('the Markov-1 surrogate keeps the pair structure of a stream that has nothing else', () => {
  // Streams drawn from random Markov-1 chains (each token leads to at most 4 others), in snippets
  // of 16 as the Live Lab's are. Nothing in them is longer than a pair, so real should come close to
  // its surrogate at 3 tokens of context (on smoother chains it's farther below). Smoothing every pair by one count put the surrogate 0.75 bits
  // higher at K = 16 and 2.1 at K = 32, which read as structure beyond pairs.
  for (const k of [16, 32]) {
    const gaps = Array.from({ length: 12 }, (_, seed) => {
      const rng = makeRng(seed + 1);
      const source = { k, unigram: new Float64Array(k).fill(1), transitions: new Float64Array(k * k) };
      for (let a = 0; a < k; a++) for (let j = 0; j < 4; j++) source.transitions[a * k + rng.int(0, k)] += rng.next() + 0.1;
      const draw = (chain, count) => sampleMarkov(chain, Array(count).fill(16), rng);
      const real = { train: draw(source, 90), validation: draw(source, 13), test: draw(source, 25) };
      const bits = (splits) => heldOutCrossEntropy(splits, k)[3].bits;
      const chain = fitMarkov(real, k);
      const draws = surrogateDraws(targetCount(real.test));
      const surrogate = Array.from({ length: draws }, () => bits({ train: draw(chain, 90), validation: draw(chain, 13), test: draw(chain, 25) }));
      return surrogate.reduce((a, b) => a + b, 0) / draws - bits(real);
    });
    const mean = gaps.reduce((a, b) => a + b, 0) / gaps.length;
    assert.ok(Math.abs(mean) < 0.08, `K = ${k}: mean gap ${mean.toFixed(3)}`);
    assert.ok(Math.max(...gaps.map(Math.abs)) < 0.35, `K = ${k}: ${gaps.map((g) => g.toFixed(2))}`);
  }
});

test('structure longer than pairs shows in English text, and rarely in streams that have only pairs', () => {
  const k = 16;
  const counts = { train: 90, validation: 13, test: 25 };
  const passes = (tokens, rng) => {
    const chain = fitMarkov(tokens, k);
    const surrogates = pairSurrogates(() => eachSplit(tokens, (segments) => sampleMarkov(chain, segments.map((s) => s.length), rng)), k);
    assert.equal(surrogates.length, 19);
    return beyondPairs(heldOutCrossEntropy(tokens, k)) > surrogates.at(-1);
  };
  // Random chains whose tokens lead to a few others, or to all of them unevenly: the smoother ones
  // score well below their surrogate, which isn't structure beyond pairs.
  let falseAlarms = 0;
  for (let seed = 1; seed <= 20; seed++) {
    const rng = makeRng(seed);
    const source = { k, unigram: new Float64Array(k).fill(1), transitions: new Float64Array(k * k) };
    for (let a = 0; a < k; a++) {
      if (seed % 2) for (let j = 0; j < 4; j++) source.transitions[a * k + rng.int(0, k)] += rng.next() + 0.1;
      else for (let j = 0; j < k; j++) source.transitions[a * k + j] = -Math.log(rng.next() + 1e-9);
    }
    const tokens = Object.fromEntries(Object.entries(counts).map(([name, n]) => [name, sampleMarkov(source, Array(n).fill(16), rng)]));
    if (passes(tokens, rng)) falseAlarms += 1;
  }
  assert.ok(falseAlarms <= 3, `${falseAlarms} of 20 streams with only pairs`);
  for (const seed of [1, 2, 3]) assert.ok(passes(textSplits(Uint16Array.from(rosettaSymbols().subarray(0, 2048))), makeRng(seed)), `text, seed ${seed}`);
});

test('the Markov-1 surrogate’s transitions are the n-gram model’s own predictions from one token', () => {
  const text = textSplits(Uint16Array.from(rosettaSymbols().subarray(0, 2048)));
  const k = 16;
  const chain = fitMarkov(text, k);
  const sum = (values) => values.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum(chain.unigram) - 1) < 1e-12);
  const model = fitNgram(text, k, 1);
  for (const [a, b] of [[4, 6], [6, 5], [2, 0], [0, 15], [15, 15]]) {
    assert.ok(Math.abs(sum(chain.transitions.subarray(a * k, (a + 1) * k)) - 1) < 1e-12);
    const { bits } = ngramBits(model, [Uint16Array.of(a, b)])[1];
    assert.ok(Math.abs(-Math.log2(chain.transitions[a * k + b]) - bits) < 1e-9, `${a} then ${b}`);
  }
  // tests/test_llm_surrogates.py checks the Python chain against the same numbers.
  const small = fitMarkov({ train: [[0, 1, 2, 0, 1, 2, 0, 1], [1, 2, 0, 0]], validation: [[0, 1, 2, 0, 1]] }, 4);
  assert.deepEqual([...small.unigram].map((p) => p.toFixed(6)), ['0.413265', '0.331633', '0.250000', '0.005102']);
  assert.deepEqual([...small.transitions].map((p) => p.toFixed(6)), [
    '0.259604', '0.725390', '0.014706', '0.000300',
    '0.031790', '0.025510', '0.942308', '0.000392',
    '0.954867', '0.025510', '0.019231', '0.000392',
    '0.413265', '0.331633', '0.250000', '0.005102',
  ]);
});

test('surrogate scores are means over enough draws to score 2,000 test tokens, up to 10', async () => {
  assert.deepEqual([45, 200, 384, 1999, 2000, 9000, 0].map(surrogateDraws), [10, 10, 6, 2, 1, 1, 10]);
  const rng = makeRng(3);
  const frames = (count) => Array.from({ length: count }, () => Float32Array.from({ length: 16 * 8 }, () => rng.gauss()));
  const r = await analyzeSplits({ train: frames(20), validation: frames(5), test: frames(20) }, { k: 6, dim: 8, rng: makeRng(9) });
  assert.equal(r.draws, 7, '300 test tokens');
  assert.deepEqual(r.crossEntropy.real, r.streamCrossEntropy.real);
  for (const name of ['shuffled', 'markov']) {
    // The stream shown and trained on is one draw, and its own scores are kept beside the means.
    assert.deepEqual(r.streamCrossEntropy[name], heldOutCrossEntropy(r.streams[name], 6));
    assert.notEqual(r.crossEntropy[name][3].bits, r.streamCrossEntropy[name][3].bits);
    assert.ok(Math.abs(r.crossEntropy[name][3].bits - r.streamCrossEntropy[name][3].bits) < 0.3);
    assert.equal(r.crossEntropy[name][3].targets, 300);
  }
});

test('shuffled letters keep each letter’s two tokens, and leave the other surrogates as they were', async () => {
  const text = 'abcdefgh '.repeat(40);
  const symbols = Uint16Array.from(rosettaSymbols(text));
  const pairs = (tokens) => Array.from({ length: tokens.length / 2 }, (_, i) => `${tokens[2 * i]},${tokens[2 * i + 1]}`);
  const [out] = shuffleWithin([symbols], makeRng(4), [symbolsPerLetter(text)]);
  assert.notDeepEqual(pairs(out), pairs(symbols));
  assert.deepEqual(pairs(out).sort(), pairs(symbols).sort(), 'the same letters');

  const { frameSplits, letters: runs } = rosettaSplits(64, 1);
  const run = (letters) => analyzeSplits(frameSplits, { k: 16, dim: C, rng: makeRng(9), letters });
  const [plain, r] = [await run(null), await run({ runs, rng: makeRng(1) })];
  assert.deepEqual(Object.keys(plain.streams), ['real', 'shuffled', 'markov']);
  for (const table of ['streams', 'entropy', 'crossEntropy', 'streamCrossEntropy', 'compression']) {
    const { letters, ...others } = r[table];
    assert.ok(letters);
    assert.deepEqual(others, plain[table], table);
  }
  for (const split of ['train', 'validation', 'test']) assert.deepEqual(pairs(r.streams.letters[split][0]).sort(), pairs(r.streams.real[split][0]).sort(), 'no letter leaves its split');
});

test('letters outside ASCII are shuffled whole too', () => {
  const text = 'Où est l’été ? 9 €, déjà vu 🙂 '.repeat(15);
  const decode = (tokens) => new TextDecoder('utf-8', { fatal: true }).decode(Uint8Array.from({ length: tokens.length / 2 }, (_, i) => (tokens[2 * i] << 4) | tokens[2 * i + 1]));
  const symbols = Uint16Array.from(rosettaSymbols(text));
  assert.deepEqual([...new Set(symbolsPerLetter(text))].sort(), [2, 4, 6, 8]);
  const shuffled = decode(shuffleWithin([symbols], makeRng(4), [symbolsPerLetter(text)])[0]); // throws if a letter came apart
  assert.notEqual(shuffled, text);
  assert.deepEqual([...shuffled].sort(), [...text].sort());

  // Over a stream that repeats the text, the runs end where the letters do and at the splits' edges.
  const { letters, wrapped } = rosettaSplits(100, 1, text);
  assert.equal(wrapped, true);
  const ends = (runs) => runs.map((_, i) => runs.slice(0, i + 1).reduce((x, y) => x + y));
  const lengths = Array(3).fill(symbolsPerLetter(text)).flat();
  const expected = new Set([...ends(lengths).filter((end) => end < 100 * T), 70 * T, 80 * T, 100 * T]);
  assert.deepEqual(ends(['train', 'validation', 'test'].flatMap((name) => letters[name][0])), [...expected].sort((x, y) => x - y));
});

test('the Rosetta text runs to its last symbol before it repeats', () => {
  const tones = (text, nSnippets) => {
    const { snippets, wrapped } = rosettaStream(makeRng(5), nSnippets, text);
    const read = snippets.flatMap((x) => Array.from({ length: T }, (_, t) => {
      const frame = x.subarray(t * C, (t + 1) * C);
      return (frame.indexOf(Math.max(...frame)) - 8) / 3; // tones are 3 channels apart from channel 8
    }));
    return { read, wrapped };
  };
  const text = `${'a'.repeat(1016)}${'b'.repeat(8)}`;
  const exact = tones(text, 128); // 1,024 letters fill 128 snippets exactly
  assert.equal(exact.wrapped, false);
  assert.deepEqual(exact.read, [...rosettaSymbols(text)], 'every symbol once, the last snippet included');
  const short = tones(text.slice(1), 128); // one letter short: the last snippet ends with the first letter
  assert.equal(short.wrapped, true);
  assert.deepEqual(short.read, [...rosettaSymbols(text.slice(1)), ...rosettaSymbols('a')]);
});

test('at the Live Lab’s defaults, most of what context finds in Rosetta text is letter coding, and the letters’ order adds the rest', async () => {
  const { frameSplits, letters: runs } = rosettaSplits(128, 1);
  const { crossEntropy } = await analyzeSplits(frameSplits, { k: 16, dim: C, rng: makeRng(9), letters: { runs, rng: makeRng(1) } });
  const [text, letters, shuffled] = ['real', 'letters', 'shuffled'].map((name) => contextGain(crossEntropy[name]));
  assert.ok(shuffled < 0.05, `${shuffled}`);
  assert.ok(letters > 0.5 * text, `letter coding alone saves ${letters.toFixed(2)} of ${text.toFixed(2)} bits`);
  assert.ok(text > letters + 0.15, `the order of the letters adds ${(text - letters).toFixed(2)} bits`);
});

test('Track B fits its tokenizer and surrogates on the training split only', async () => {
  const frames = (seed, count) => {
    const rng = makeRng(seed);
    return Array.from({ length: count }, () => Float32Array.from({ length: 16 * 8 }, () => rng.gauss()));
  };
  const run = (test) => analyzeSplits({ train: frames(1, 20), validation: frames(2, 5), test }, { k: 6, dim: 8, rng: makeRng(9) });
  const a = await run(frames(3, 5));
  const b = await run(frames(4, 5).map((f) => f.map((v) => v * 3 + 1))); // different test data
  assert.deepEqual(b.centroids, a.centroids, 'test frames never reach the codebook');
  for (const stream of ['real', 'shuffled', 'markov']) {
    for (const split of ['train', 'validation']) assert.deepEqual(b.streams[stream][split], a.streams[stream][split], `${stream} ${split}`);
  }
  assert.notDeepEqual(b.streams.real.test, a.streams.real.test);
});

test('Track B scores the sample on its own with the same codebook and n-gram model, and nothing else changes', async () => {
  const frames = (seed, count) => {
    const rng = makeRng(seed);
    return Array.from({ length: count }, () => Float32Array.from({ length: 16 * 8 }, () => rng.gauss()));
  };
  const splits = { train: frames(1, 20), validation: frames(2, 5), test: frames(3, 5) };
  const control = frames(4, 3);
  const run = (probe) => analyzeSplits(splits, { k: 6, dim: 8, rng: makeRng(9), control, probe });
  const plain = await run(null);
  const [probeA, probeB] = [frames(5, 1)[0], frames(6, 1)[0].map((v) => v * 2 + 1)];
  const a = await run(probeA);
  const b = await run(probeB);
  assert.equal(plain.probe, null);
  for (const r of [a, b]) {
    const { probe, ...rest } = r;
    const { probe: _, ...base } = plain;
    assert.deepEqual(rest, base, 'the codebook, streams, scores and control are those of a run without a sample');
    assert.equal(probe.tokens.length, 16, 'one token per frame');
    const model = fitNgram(r.streams.real, 6);
    const segment = Uint16Array.from(probe.tokens);
    assert.deepEqual(probe.crossEntropy.map((e) => e.bits), model.betas.map((beta, L) => heldOutCrossEntropy({ ...r.streams.real, test: [segment] }, 6)[L].bits), 'scored like a test segment');
    assert.equal(probe.crossEntropy[0].targets, 15);
  }
  assert.notDeepEqual(a.probe.crossEntropy, b.probe.crossEntropy, 'another sample, other scores');
});

test('changing only the Rosetta test text leaves training and validation untouched', async () => {
  const text = 'abcdefghijklmnopqrstuvwxyz '.repeat(120);
  const before = rosettaSplits(128, 1, text).frameSplits;
  // Every symbol from the first test frame onward changes (two 4-bit symbols per character).
  const testStart = (before.train[0].length + before.validation[0].length) / C;
  const after = rosettaSplits(128, 1, text.slice(0, testStart / 2) + 'z'.repeat(text.length - testStart / 2)).frameSplits;
  assert.deepEqual(after.train, before.train);
  assert.deepEqual(after.validation, before.validation, 'no validation frame is normalized together with test frames');
  assert.notDeepEqual(after.test, before.test);

  const analyze = (frameSplits) => analyzeSplits(frameSplits, { k: 16, dim: C, rng: makeRng(5) });
  const [a, b] = [await analyze(before), await analyze(after)];
  assert.deepEqual(b.streams.real.validation, a.streams.real.validation);
  assert.deepEqual(b.crossEntropy.real.map((r) => r.beta), a.crossEntropy.real.map((r) => r.beta), 'smoothing is chosen without the test split');
});

test('the n-gram model is fitted on the same data as the token model: the training split', () => {
  const tokens = (n, offset) => Array.from({ length: n }, (_, i) => Uint16Array.from({ length: 16 }, (_, j) => (i + j + offset) % 4));
  const model = fitNgram({ train: tokens(5, 0), validation: tokens(7, 1) }, 4);
  assert.equal(model.tables[0].context.get(0), 5 * 16, 'counts come from training tokens only');
});

test('compression never spans a segment boundary', async () => {
  const segment = Uint16Array.from({ length: 16 }, (_, i) => i);
  const one = await compressedBitsPerToken([segment]);
  assert.equal(await compressedBitsPerToken(Array(100).fill(segment)), one, 'repeating a segment is no cheaper per token');
});

test('statistics never look across a segment boundary, and each target is scored once', () => {
  const pairs = Array.from({ length: 50 }, () => Uint16Array.of(0, 1));
  assert.equal(mutualInformation(pairs, 2, 1), 0, 'within each segment, 0 is always followed by 1');
  assert.ok(mutualInformation([Uint16Array.from(pairs.flatMap((p) => [...p]))], 2, 1) > 0.9, 'joined into one stream, 1 -> 0 pairs would appear');

  const segments = (n, length) => Array.from({ length: n }, (_, i) => Uint16Array.from({ length }, (_, j) => (i + j) % 5));
  const splits = { train: segments(12, 16), validation: segments(3, 16), test: [...segments(2, 16), Uint16Array.of(3), segments(1, 7)[0]] };
  const expected = 2 * 15 + 0 + 6;
  assert.equal(targetCount(splits.test), expected);
  for (const row of heldOutCrossEntropy(splits, 5)) assert.equal(row.targets, expected, `context ${row.context}`);
});

test('the shuffled surrogate keeps each segment’s tokens', () => {
  const segments = [Uint16Array.of(1, 2, 3, 4, 5, 6), Uint16Array.of(7, 7, 8)];
  const shuffled = shuffleWithin(segments, makeRng(3));
  shuffled.forEach((s, i) => assert.deepEqual([...s].sort(), [...segments[i]].sort()));
});

test('real-data token statistics hold out whole scans, or whole sessions once there are three', async () => {
  const scan = (id, tstart, seed, family = 'voyager') => [{ id, family, group: family === 'voyager' ? 'carrier' : 'carrier window', tstart }, lineSlice(2.4, seed)];
  const minutes = (m) => m / 1440;
  const oneSession = await load([
    scan('s1', DAY_1, 1), scan('s1-off', DAY_1 + minutes(5), 2, 'offsource'),
    scan('s2', DAY_1 + minutes(10), 3), scan('s3', DAY_1 + minutes(20), 4),
  ]);
  const byScan = holdoutSplits(oneSession, 'voyager');
  assert.equal(byScan.unit, 'scan');
  assert.equal(byScan.independent, false);
  assert.deepEqual(['train', 'validation', 'test'].map((n) => byScan[n].map((s) => s.id)), [['s1'], ['s2'], ['s3']]);

  const copy = await parseSlice(entry({ id: 's3-copy', tstart: DAY_1 + minutes(15) }), lineSlice(2.4, 4)); // same bytes as s3
  const withCopy = holdoutSplits([...oneSession, copy], 'voyager');
  const where = (id) => ['train', 'validation', 'test'].filter((n) => withCopy[n].some((s) => s.id === id || s.sha256 === oneSession[3].sha256));
  assert.deepEqual(where('s3'), ['test'], 'a copy stays in its original’s split and isn’t counted twice');
  assert.equal(withCopy.test.length, 1);

  const sessions = holdoutSplits(await load([scan('a', DAY_1, 1), scan('b', DAY_3, 2), scan('c', DAY_6, 3)]), 'voyager');
  assert.deepEqual([sessions.unit, sessions.independent], ['session', true]);

  // Two sessions are too few to hold out whole sessions, so whole scans are held out, and the
  // split says which sessions each part draws on (as with Voyager in 2016 and 2020).
  const two = holdoutSplits(await load([scan('a', DAY_1, 1), scan('b', DAY_6, 2), scan('c', DAY_6 + minutes(10), 3), scan('d', DAY_6 + minutes(20), 4)]), 'voyager');
  assert.deepEqual([two.unit, two.independent, two.units], ['scan', false, 4]);
  assert.deepEqual(two.sessions.map(mjdDate), ['2016-09-19', '2016-09-24']);
  assert.deepEqual(two.sessionsOf, { train: [0, 1], validation: [1], test: [1] }, 'the held-out scans share the later session with a training scan');
  assert.deepEqual(byScan.sessions.length, 1);

  assert.match(holdoutSplits(await load([scan('a', DAY_1, 1), scan('b', DAY_1 + minutes(10), 2)]), 'voyager').error, /at least 3 scans/);
  assert.match(holdoutSplits(await load([scan('a', null, 1), scan('b', DAY_3, 2), scan('c', DAY_6, 3)]), 'voyager').error, /no start time/);
});

test('the token transformer is sized to within 3% of the token GRU, for every vocabulary size', () => {
  for (const k of [8, 16, 32]) {
    const ratio = tokenParameterCount('transformer', matchedTokenWidth(k, 32), k, 32) / tokenParameterCount('gru', 32, k, 32);
    assert.ok(Math.abs(ratio - 1) < 0.03, `K = ${k}: ${ratio.toFixed(3)}`);
  }
});

test('LSTM and attention are sized to within 3% of the GRU parameter count', () => {
  for (const hidden of [16, 32, 64, 128]) {
    const target = parameterCount('gru', hidden);
    for (const arch of ['lstm', 'attention']) {
      const ratio = parameterCount(arch, matchedSize(arch, hidden)) / target;
      assert.ok(Math.abs(ratio - 1) < 0.03, `${arch} at GRU size ${hidden}: ${ratio.toFixed(3)}`);
    }
  }
  assert.equal(parameterCount('gru', 32), 11424, 'matches what TensorFlow.js reports for the default GRU');
});

test('the work-unit Rosetta corpus is pinned by its hash', () => {
  const digest = sha256(new TextEncoder().encode(ROSETTA_CORPUS.text).buffer);
  assert.equal(digest, ROSETTA_CORPUS.sha256, 'editing the built-in text changes track-a/v0: define a new spec instead');
  assert.equal(workUnitConfig(5).rosettaCorpus, ROSETTA_CORPUS.id);
});

test('the control profile says where another family’s frames fall on this codebook', () => {
  // Three centroids of two values: a flat one, and two with a peak.
  const centroids = Float32Array.from([0.1, 0.2, 5, 0.1, 0.3, 4]);
  const control = [Uint8Array.from([0, 0, 0, 2]), Uint8Array.from([0, 1])];
  const train = [Uint8Array.from([0, 1, 1, 2, 0, 0])];
  const p = controlProfile(control, train, centroids, 3, 2);
  assert.deepEqual(p, { token: 0, frames: 6, share: 4 / 6, typesUsed: 3, trainShare: 3 / 6, trainCommonest: true, flattest: true });
  const other = controlProfile([Uint8Array.from([1, 1, 2])], train, centroids, 3, 2);
  assert.deepEqual([other.token, other.trainCommonest, other.flattest], [1, false, false]);
});
