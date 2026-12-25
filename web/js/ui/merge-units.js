// The Work units tab: merge units (js/merge.js).

import { issueLink, validateCard } from '../community.js';
import { ARMS, isMergeCard, MERGE_SPEC_V1, MERGES_V1 } from '../merge.js';
import { fmt } from '../plots.js';
import { MAX_UNIT } from '../workunits.js';
import { $, BACKEND_NAMES, download, fillTable, makeRow, onCopy, onSubmit, pct, randomUnit, REPO, store } from './common.js';
import { session, targetForFamily, viewports } from './observatory.js';
import { keep, markCards, openReview, pauseForReview, refreshContributions } from './review.js';
import { engine, setRunning } from './workers.js';

export const mg = {
  card: null,
  issue: null,
  results: [].concat(store.get('mergeResults', [])).filter((card) => isMergeCard(card) && !validateCard(card).length),
};

const MERGE_NAMES = { average: 'Plain average', dare_average: 'DARE, then the average', ties: 'TIES', dare_ties: 'DARE, then TIES', dare_ties_all: 'DARE, then TIES over all workers' };
const ARM_NAMES = { seeds: 'Seeds, all the text', shards: 'Shards, from θ₀', warm_shards: 'Shards, from the warm start' };
export const isV1 = (card) => card.spec === MERGE_SPEC_V1;
// A v0 card is v1's seeds arm alone.
export const keptBits = (card, arm = 'seeds') => (isV1(card) ? card.metrics[arm].test.workers[card.arms[arm].best_worker] : card.metrics.test_bits.seeds[card.best_seed]);
export const mergedBits = (card, arm, merge) => (isV1(card) ? card.metrics[arm].test[merge] : card.metrics.test_bits[merge]);

export function mergeStatus(text, error = false) {
  $('mg-status').textContent = text;
  $('mg-status').classList.toggle('error', error);
}

function runMerge(unit) {
  $('mg-number').value = unit;
  $('mg-progress').value = 0;
  setRunning('merge');
  mergeStatus(`Unit ${unit}: starting from the anchor…`);
  viewports.lab?.startJob('merge', targetForFamily('rosetta'), `Merge unit ${unit} · ${MERGE_SPEC_V1}: training the token transformer from θ₀…`, 'Rosetta text, sent as FSK from this browser');
  engine.postMessage({ type: 'merge', unit });
}

export function onMergeProgress(msg) {
  if (msg.merging) {
    mergeStatus(`Unit ${msg.unit}: ${msg.label}…`);
    return;
  }
  const done = (msg.job + msg.epoch / msg.epochs) / msg.jobs;
  $('mg-progress').value = done;
  mergeStatus(`Unit ${msg.unit}: training ${msg.label} (${msg.job + 1} of ${msg.jobs}), epoch ${msg.epoch} of ${msg.epochs}…`);
  viewports.lab?.telemetry(`Merge unit ${msg.unit} · ${msg.label} · epoch ${msg.epoch} of ${msg.epochs}`, done);
}

export function onMergeResult(card) {
  setRunning(null);
  mg.card = card;
  $('mg-progress').value = 1;
  mergeStatus(`Unit ${card.unit} finished in ${card.seconds} s on ${BACKEND_NAMES[card.backend] ?? card.backend}.`);
  mg.issue = issueLink(card, REPO);
  $('mg-submit').href = mg.issue.url;
  $('mg-submit-text').hidden = true;
  const full = keep('merge', card);
  session.merge += 1;
  renderMerge();
  renderMergeHistory();
  viewports.lab?.finishJob(`Merge unit ${card.unit} · done in ${card.seconds} s · shards: their average ${fmt(mergedBits(card, 'shards', 'average'))} bits, the kept worker ${fmt(keptBits(card, 'shards'))}`);
  if (full) pauseForReview('merge');
  refreshContributions();
}

function renderMerge() {
  const card = mg.card;
  $('mg-result').hidden = !card;
  if (!card) return;
  $('mg-summary').textContent = mergeOutcome(card);
  const m = card.metrics;
  $('mg-baselines').textContent = `For scale: θ₀, untrained, scores ${fmt(m.theta0)} bits per token; token counts alone (unigram) ${fmt(m.unigram)}; the warm start, after ${card.warm_best_epoch} of ${card.config.warm.epochs} epochs on all the text, ${fmt(m.warm.test)}.`;
  const cell = (value, kept) => (kept ? `${fmt(value)} ✓` : fmt(value));
  const rows = [
    ...[0, 1, 2, 3].map((i) => [`Worker ${i + 1}`, ...ARMS.map((a) => cell(m[a].test.workers[i], i === card.arms[a].best_worker))]),
    ['Kept worker (best on validation)', ...ARMS.map((a) => fmt(keptBits(card, a)))],
    ...MERGES_V1.map((name) => [MERGE_NAMES[name], ...ARMS.map((a) => fmt(m[a].test[name]))]),
    ['Sign agreement across workers', ...ARMS.map((a) => pct(m[a].signs.agree))],
  ];
  fillTable($('mg-table'), ['Test bits per token', ...ARMS.map((a) => ARM_NAMES[a])], rows);
  $('mg-card').textContent = JSON.stringify(card, null, 2);
}

export function renderMergeHistory() {
  const pair = (card, arm) => (isV1(card) ? `${fmt(keptBits(card, arm))} · ${fmt(mergedBits(card, arm, 'average'))}` : '–');
  $('mg-history').tBodies[0].replaceChildren(
    ...mg.results.map((card) => makeRow([card.unit, card.spec.split('/')[1], fmt(keptBits(card)), pair(card, 'shards'), pair(card, 'warm_shards'), BACKEND_NAMES[card.backend] ?? card.backend, card.seconds])),
  );
}

// What a merge unit measured, in plain words.
export function mergeOutcome(card) {
  if (!isV1(card)) return mergeOutcomeV0(card);
  const m = card.metrics;
  const arm = (a) => {
    const kept = keptBits(card, a);
    const best = Math.min(...m[a].test.workers);
    const average = m[a].test.average;
    const verdict = average < best ? 'beats every one of its workers' : average < kept ? 'beats the kept worker, though not the best one on test' : 'doesn’t beat the kept worker';
    return `their plain average scores ${fmt(average)} against ${fmt(kept)} for the worker you’d keep without merging, so it ${verdict}`;
  };
  return `Unit ${card.unit} trained a token transformer on Rosetta text in three ways and merged each set of 4 runs. ` +
    `With 4 seeds on all the text, ${arm('seeds')}. With 4 shards, each a quarter of the text, from θ₀, ${arm('shards')}; from a short warm start, ${arm('warm_shards')}. ` +
    `A worker on all the text scores ${fmt(keptBits(card))}. DARE then TIES with TIES’s own mean scores ${fmt(m.shards.test.dare_ties)} on the shards; with the mean over all workers, ${fmt(m.shards.test.dare_ties_all)}.`;
}

function mergeOutcomeV0(card) {
  const { test_bits: t, signs } = card.metrics;
  const kept = t.seeds[card.best_seed];
  const mean = t.seeds.reduce((a, b) => a + b, 0) / t.seeds.length;
  const bytes = Math.max(...card.payload_bytes);
  return `Unit ${card.unit} trained a token transformer on Rosetta text ${t.seeds.length} times from the same pinned start, with different seeds, and merged the runs. ` +
    `On held-out text, the plain weight average scores ${fmt(t.average)} bits per token, against ${fmt(kept)} for the seed you’d keep without merging (the best on validation) and ${fmt(mean)} for the mean seed; token counts alone (unigram) score ${fmt(t.unigram)}. ` +
    `DARE (dropping 90% of each seed’s weight changes) then averaging scores ${fmt(t.dare_average)}, TIES ${fmt(t.ties)}, and DARE then TIES ${fmt(t.dare_ties)}. ` +
    `The seeds changed ${pct(signs.agree)} of the weights they all changed in the same direction (mean cosine ${fmt(signs.cosine)}); a DARE delta would take at most ${bytes.toLocaleString()} bytes to send.`;
}

export function wireMerge() {
  $('mg-random').onclick = () => ($('mg-number').value = randomUnit());
  $('mg-run').onclick = () => runMerge(Math.min(MAX_UNIT, Math.max(0, Math.floor(Number($('mg-number').value) || 0))));
  $('mg-stop').onclick = () => {
    mergeStatus('Stopping…');
    engine.postMessage({ type: 'stop' });
  };
  $('mg-download').onclick = () => mg.card && download(`eiathome-merge-unit${mg.card.unit}.json`, mg.card);
  const submitMerge = onSubmit(() => ({ card: mg.card, issue: mg.issue }), 'mg-submit-text', mergeStatus);
  $('mg-submit').onclick = () => {
    submitMerge();
    markCards([mg.card], 'opened');
  };
  $('mg-copy').onclick = onCopy(() => mg.card, 'mg-card', mergeStatus);
  $('mg-review').onclick = () => openReview('merge');
}
