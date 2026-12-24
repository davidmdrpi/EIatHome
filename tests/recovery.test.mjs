// web/js/recovery.js: the recovery work unit's injections, dealer, detectors and cards. The
// Python port (tracks/recovery/browser.py) is checked against it in tests/test_recovery_browser.py.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { extractCard, issueLink, validateCard } from '../web/js/community.js';
import {
  DETECTORS, KINDS, RECOVERY_DATA, RECOVERY_SPEC, RECOVERY_SPECS, STRENGTHS, combine, dedoppler, deal, design, draw, driftTrials, emptyWindowFlags, energy,
  parseRecoveryWindows, recoveryCard, recoveryConfig, render, runRecoveryUnit, verifyRecoveryCard,
} from '../web/js/recovery.js';
import { makeRng } from '../web/js/rng.js';

const F = 49;
const C = 64;
const MARGIN = recoveryConfig(0).margin;
const file = (name) => readFileSync(new URL(`../web/data/recovery/${name}`, import.meta.url));
const buffer = (bytes) => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
let loaded;
const published = () => (loaded ??= parseRecoveryWindows(buffer(file('test.i8'))));

function noise(n, seed) {
  const rng = makeRng(seed);
  return Float32Array.from({ length: n * F * C }, () => rng.gauss());
}

const card = (unit, results, spec) => recoveryCard(unit, results, { seconds: 0.6, started: '2026-10-27T00:00:00.000Z', spec });

test('each spec pins the published windows and the thresholds set on the calibration scan', async () => {
  const data = await published();
  const indexes = { 'recovery/v0': 'index.json', 'recovery/v1': 'index-v1.json' };
  assert.deepEqual(Object.keys(RECOVERY_SPECS), Object.keys(indexes));
  for (const [spec, name] of Object.entries(indexes)) {
    const index = JSON.parse(file(name));
    assert.equal(RECOVERY_DATA.url, `data/recovery/${index.file}`);
    assert.equal(RECOVERY_DATA.sha256, index.sha256);
    assert.deepEqual(RECOVERY_DATA.shape, index.shape);
    assert.equal(RECOVERY_DATA.step, index.step);
    assert.deepEqual(RECOVERY_SPECS[spec].thresholds, index.thresholds);
    assert.deepEqual([data.n, data.frames, data.channels], index.shape);
    assert.match(index.detectors.dedoppler.drift_trials, new RegExp(` ${RECOVERY_SPECS[spec].driftStep} / frames apart`));
  }

  const altered = Uint8Array.from(file('test.i8'));
  altered[1000] ^= 1;
  await assert.rejects(parseRecoveryWindows(altered.buffer), /SHA-256/);
  await assert.rejects(parseRecoveryWindows(altered.buffer.slice(1)), /file size/);
});

test('every class is drawn at its strength, inside the window, from a seeded generator', () => {
  for (const kind of KINDS) {
    for (const strength of STRENGTHS) {
      for (let seed = 0; seed < 10; seed++) {
        const spec = draw(makeRng(seed), kind, strength, F, C);
        assert.deepEqual(draw(makeRng(seed), kind, strength, F, C), spec, 'seeded');
        const s = render(spec, F, C);
        assert.ok(Math.abs(Math.hypot(...s) - strength) < 1e-9, `${kind}: norm is the strength`);
        const frames = Array.from({ length: F }, (_, t) => [...s.subarray(t * C, (t + 1) * C)]);
        const lit = frames.map((row) => row.flatMap((v, c) => (v ? [c] : [])));
        if (kind === 'pulse') {
          assert.deepEqual(lit.map((cs) => cs.length).filter(Boolean), [C], 'one frame, every channel');
          continue;
        }
        assert.ok(lit.flat().every((c) => c >= MARGIN && c <= C - 1 - MARGIN), `${kind}: inside the window's margins`);
        if (kind === 'stationary') assert.ok(lit.every((cs) => cs.join() === lit[0].join()), 'a zero-drift line stays put');
        if (kind === 'intermittent') assert.ok(lit.some((cs) => !cs.length) && lit.some((cs) => cs.length), 'on and off');
        if (kind === 'sidebands' || kind === 'wideband') assert.ok(lit.every((cs) => cs.length >= 3), `${kind}: several channels per frame`);
      }
    }
  }
  assert.ok(render({ kind: 'none', strength: 0 }, F, C).every((v) => v === 0));
});

test('the dealer gives detectors only windows in shuffled order, and the key rebuilds every one', () => {
  const n = KINDS.length * STRENGTHS.length * 2 + 20;
  const backgrounds = noise(n, 1);
  const cells = design(2, n);
  const { windows, key } = deal(backgrounds, n, F, C, cells, 5);
  assert.deepEqual(key.map((k) => k.background).sort((a, b) => a - b), [...Array(n).keys()], 'each background once');
  for (let p = 0; p < n; p++) {
    const s = render(key[p], F, C);
    const rebuilt = Float32Array.from({ length: F * C }, (_, j) => backgrounds[key[p].background * F * C + j] + s[j]);
    assert.deepEqual(windows.subarray(p * F * C, (p + 1) * F * C), rebuilt);
  }
  const tally = (pick) => key.reduce((m, k) => m.set(pick(k), (m.get(pick(k)) ?? 0) + 1), new Map());
  assert.equal(tally((k) => k.kind).get('none'), 20);
  assert.ok([...tally((k) => `${k.kind} ${k.strength}`)].every(([cell, count]) => cell.startsWith('none') || count === 2));
  // The design lists the signals first; dealt, they're spread through the order and the backgrounds.
  assert.ok(key.slice(0, n - 20).some((k) => k.kind === 'none'), 'the dealing order is shuffled');
  assert.ok(key.some((k, p) => k.background !== p), 'so is the background each window gets');
  assert.deepEqual(deal(backgrounds, n, F, C, cells, 5).key, key);
  assert.notDeepEqual(deal(backgrounds, n, F, C, cells, 6).key, key);
});

test('the de-Doppler search equals a brute-force search over straight tracks, without wrapping', () => {
  const n = 4;
  const windows = noise(n, 2);
  for (const { driftStep } of Object.values(RECOVERY_SPECS)) {
    const brute = Array.from({ length: n }, (_, w) => {
      let best = -Infinity;
      for (const drift of driftTrials(F, driftStep)) {
        for (let s = 0; s < C; s++) {
          const channels = Array.from({ length: F }, (_, t) => s + Math.round(drift * t));
          if (channels.some((c) => c < 0 || c >= C)) continue;
          best = Math.max(best, channels.reduce((sum, c, t) => sum + windows[w * F * C + t * C + c], 0));
        }
      }
      return best / Math.sqrt(F);
    });
    dedoppler(windows, n, F, C, { driftStep }).forEach((v, w) => assert.ok(Math.abs(v - brute[w]) < 1e-9));
  }
  assert.equal(driftTrials(F, 4).length, 99);
  assert.equal(driftTrials(F, 1).length, 393);
  assert.deepEqual(driftTrials(F), driftTrials(F, 1), 'the current spec’s grid is the default');
  // A zero-drift tone on whole channels, with no noise, scores its strength.
  const tone = Float32Array.from(render({ kind: 'stationary', strength: 10, drift: 0, start: 20, width: 1 }, F, C));
  assert.ok(Math.abs(dedoppler(tone, 1, F, C)[0] - 10) < 1e-5);
});

test('v1’s drift grid keeps most of a drifting line’s strength, wherever its drift falls between trials', () => {
  // Lines one channel wide in each frame, with no noise: the score over the strength is the share
  // the search keeps.
  const kept = (driftStep) => {
    const shares = [];
    for (let i = 0; i <= 40; i++) {
      const drift = -0.5 + i / 40;
      const line = new Float32Array(F * C);
      for (let t = 0; t < F; t++) line[t * C + Math.round(32 + drift * t)] = 10 / Math.sqrt(F);
      shares.push(dedoppler(line, 1, F, C, { driftStep })[0] / 10);
    }
    return Math.min(...shares);
  };
  assert.ok(kept(4) < 0.6, `v0 keeps ${kept(4)} at worst`);
  assert.ok(kept(1) > 0.75, `v1 keeps ${kept(1)} at worst`);
});

test('both specs deal a unit the same signals, and a card is recomputed under its own spec', async () => {
  const data = await published();
  const [v0, v1] = ['recovery/v0', 'recovery/v1'].map((spec) => runRecoveryUnit(3, data, { spec }));
  assert.deepEqual(v1.key, v0.key, 'the same signals in the same windows');
  assert.deepEqual(v1.scores.energy, v0.scores.energy);
  assert.notDeepEqual(v1.results, v0.results);
  assert.deepEqual(runRecoveryUnit(3, data).results, v1.results, 'new units run v1');
  const old = card(3, v0.results, 'recovery/v0');
  assert.equal(old.spec, 'recovery/v0');
  assert.ok(!('drift_step' in old.config), 'v0 cards keep the config they were made with');
  assert.deepEqual([validateCard(old), verifyRecoveryCard(old, data)], [[], []]);
  assert.match(validateCard({ ...old, spec: 'recovery/v1' }).join(' '), /config/, 'one spec’s counts can’t be passed off as another’s');
  assert.match(verifyRecoveryCard(card(3, v0.results), data).join(' '), /recomputation/);
  // Each spec's units add up on their own.
  const both = [old, card(3, v1.results), card(4, runRecoveryUnit(4, data).results)];
  assert.equal(combine(both).units, 2);
  assert.equal(combine(both, 'recovery/v0').units, 1);
  assert.deepEqual(combine(both, 'recovery/v0').results.recovery, v0.results.recovery);
});

test('the energy score is standardized: zero mean and unit spread in Gaussian noise', () => {
  const n = 400;
  const scores = [...energy(noise(n, 3), n, F, C)];
  const mean = scores.reduce((a, b) => a + b) / n;
  const sd = Math.sqrt(scores.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1));
  assert.ok(Math.abs(mean) < 0.2 && Math.abs(sd - 1) < 0.15, `mean ${mean}, sd ${sd}`);
});

test('a unit is reproducible and different from other units, and its card passes the checks', async () => {
  const data = await published();
  const { results, key } = runRecoveryUnit(3, data);
  assert.deepEqual(runRecoveryUnit(3, data).results, results);
  assert.notDeepEqual(runRecoveryUnit(4, data).key, key);
  assert.equal(results.signal_free, 1024 - KINDS.length * STRENGTHS.length * 18);
  assert.equal(key.filter((k) => k.kind === 'tone' && k.strength === 10).length, 18);
  const valid = card(3, results);
  assert.deepEqual(validateCard(valid), []);
  assert.deepEqual(verifyRecoveryCard(valid, data), []);
  // De-Doppler, the matched filter for drifting lines, finds every strong tone.
  assert.deepEqual(results.recovery.dedoppler['0.01'].tone.slice(-2), [18, 18]);
});

test('cards that would not reproduce are rejected, by their form or by recomputation', async () => {
  const data = await published();
  const { results } = runRecoveryUnit(3, data);
  const tampered = (change) => {
    const c = structuredClone(card(3, results));
    change(c);
    return c;
  };
  assert.match(validateCard(tampered((c) => (c.config.per_cell = 20))).join(' '), /config/);
  assert.match(validateCard(tampered((c) => (c.extra = {}))).join(' '), /fields its spec doesn't define/);
  assert.match(validateCard(tampered((c) => (c.config.thresholds.dedoppler['0.01'] = 4))).join(' '), /config/);
  assert.match(validateCard(tampered((c) => (c.inputs.windows_sha256 = '0'.repeat(64)))).join(' '), /background windows/);
  assert.match(validateCard(tampered((c) => (c.results.recovery.energy['0.01'].fsk[2] = 19))).join(' '), /recovery/);
  assert.match(validateCard(tampered((c) => (c.results.both['0.01'].tone[0] = 18))).join(' '), /consistent/);
  assert.match(validateCard(tampered((c) => (c.results.extra = 1))).join(' '), /signal_free, false_alarms/);
  // Fields the spec doesn't define, and text where a version or a date belongs, aren't recorded.
  assert.match(validateCard(tampered((c) => (c.note = 'see example.com'))).join(' '), /fields its spec doesn't define/);
  assert.match(validateCard(tampered((c) => (c.inputs.note = 'x'))).join(' '), /fields its spec doesn't define/);
  assert.match(validateCard(tampered((c) => (c.app = 'example.com'))).join(' '), /`app`/);
  assert.match(validateCard(tampered((c) => (c.started = '1 Jan 2026 (see example.com)'))).join(' '), /`started`/);
  // Possible counts, but not this unit's: only recomputing the unit catches it.
  const plausible = tampered((c) => (c.results.false_alarms.dedoppler['0.01'] += 1));
  assert.deepEqual(validateCard(plausible), []);
  assert.match(verifyRecoveryCard(plausible, data).join(' '), /recomputation/);
});

test('combining units adds their counts, once per unit number', async () => {
  const data = await published();
  const [a, b] = [card(3, runRecoveryUnit(3, data).results), card(8, runRecoveryUnit(8, data).results)];
  const combined = combine([a, b, structuredClone(a)]);
  assert.equal(combined.units, 2);
  assert.equal(combined.perCell, 36);
  assert.equal(combined.signalFree, 2 * a.results.signal_free);
  assert.equal(combined.results.false_alarms.energy['0.001'], a.results.false_alarms.energy['0.001'] + b.results.false_alarms.energy['0.001']);
  assert.deepEqual(combined.results.recovery.dedoppler['0.01'].fsk, a.results.recovery.dedoppler['0.01'].fsk.map((k, i) => k + b.results.recovery.dedoppler['0.01'].fsk[i]));
  assert.deepEqual(combine([]), { units: 0, perCell: 0, signalFree: 0, results: null });
});

test('every unit draws its empty windows from the published windows, whose flags are fixed', async () => {
  const data = await published();
  const empty = emptyWindowFlags(data);
  assert.deepEqual(Object.keys(empty), Object.keys(DETECTORS));
  for (const name of Object.keys(DETECTORS)) {
    assert.ok(empty[name]['0.001'] <= empty[name]['0.01'] && empty[name]['0.01'] <= 0.03 * data.n, `${name}: ${JSON.stringify(empty[name])}`);
  }
});

test('a recovery card fits in the submit link, and ingestion reads it back', async () => {
  const c = card(3, runRecoveryUnit(3, await published()).results);
  const { url, prefilled } = issueLink(c, 'https://github.com/davidmdrpi/EIatHome');
  assert.ok(prefilled);
  assert.deepEqual(extractCard(new URL(url).searchParams.get('body')), c);
  assert.equal(new URL(url).searchParams.get('title'), `Work unit result: ${RECOVERY_SPEC} #3`);
});
