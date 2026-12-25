// The Recovery tab: recovery units, this browser's and the community's (js/recovery.js).

import { isRecoveryCard, issueLink, validateCard } from '../community.js';
import { lineChart } from '../plots.js';
import { combine, DECOYS, KINDS, RECOVERY_SPEC, SIGNALS, STRENGTHS, wilson } from '../recovery.js';
import { OUTCOMES } from '../skymap.js';
import { MAX_UNIT } from '../workunits.js';
import { $, download, element, fillTable, legend, onConfirmedClick, onCopy, onSubmit, pct, randomUnit, REPO, store } from './common.js';
import { session, viewports } from './observatory.js';
import { keep, markCards, pauseForReview, refreshContributions, saveMarks } from './review.js';

const KIND_LABELS = {
  tone: 'Drifting tone',
  intermittent: 'Intermittent tone',
  wideband: 'Wideband signal',
  sidebands: 'Carrier with sidebands',
  fsk: 'Frequency-shift keying',
  stationary: 'Zero-drift line (decoy)',
  pulse: 'Broadband pulse (decoy)',
};
const RECOVERY_SERIES = [
  { id: 'dedoppler', name: 'de-Doppler search', color: '--series-1' },
  { id: 'energy', name: 'Energy detector', color: '--series-2' },
];
const rateLabel = (rate) => pct(Number(rate), rate === '0.001' ? 1 : 0);

export const rc = {
  worker: null,
  ready: false,
  windows: 0,
  empty: null, // flags per detector and rate on the windows with nothing injected
  running: false,
  stopLoop: false,
  autoStart: false, // observatory auto-run asked for before the windows were ready
  timer: null,
  card: null,
  issue: null,
  results: [].concat(store.get('recoveryResults', [])).filter((card) => isRecoveryCard(card) && !validateCard(card).length),
  community: null, // the community's recovery results, once loaded
  communityFailed: false,
};

export function recoveryStatus(text, error = false) {
  $('rc-status').textContent = text;
  $('rc-status').classList.toggle('error', error);
}

export function setRecoveryRunning(running, looping = false) {
  rc.running = running;
  $('rc-run').disabled = running || !rc.ready;
  $('rc-random').disabled = running;
  $('rc-stop').disabled = !running && !looping;
}

export function startRecovery() {
  if (rc.worker) return;
  recoveryStatus('Loading the windows (3.2 MB) and checking their SHA-256…');
  rc.worker = new Worker(new URL('../recovery.worker.js', import.meta.url), { type: 'module' });
  rc.worker.onmessage = ({ data }) => onRecoveryMessage(data);
  rc.worker.onerror = (event) => recoveryStatus(`The recovery worker couldn't start (${event.message || 'unknown error'}).`, true);
}

function onRecoveryMessage(msg) {
  if (msg.type === 'error') {
    recoveryStatus(`Couldn't load the windows: ${msg.message}.`, true);
  } else if (msg.type === 'ready') {
    Object.assign(rc, { ready: true, windows: msg.windows, empty: msg.empty });
    setRecoveryRunning(rc.running);
    recoveryStatus(`Ready: ${msg.windows.toLocaleString()} windows loaded, matching the spec’s SHA-256.`);
    renderCombined();
    if (rc.autoStart && $('rc-loop').checked && !rc.running) runRecovery(randomUnit());
    rc.autoStart = false;
  } else if (msg.type === 'progress') {
    viewports.recovery?.telemetry(`Recovery unit ${msg.unit} · de-Doppler search · ${Math.round(msg.fraction * 1024).toLocaleString()} of 1,024 windows scored`, msg.fraction);
    viewports.recovery?.scanned(msg.cells);
  } else if (msg.type === 'result') {
    onRecoveryResult(msg.card, msg.outcomes);
  }
}

export function runRecovery(unit) {
  clearTimeout(rc.timer);
  rc.stopLoop = false;
  $('rc-number').value = unit;
  setRecoveryRunning(true);
  recoveryStatus(`Unit ${unit}: dealing the windows and scoring them…`);
  viewports.recovery?.startJob('recovery', 'recovery', `Recovery unit ${unit} · dealing 756 hidden signals into 1,024 windows…`);
  rc.worker.postMessage({ type: 'unit', unit });
}

function onRecoveryResult(card, outcomes = []) {
  rc.card = card;
  rc.issue = issueLink(card, REPO);
  $('rc-submit').href = rc.issue.url;
  $('rc-submit-text').hidden = true;
  const full = keep('recovery', card);
  recoveryStatus(`Unit ${card.unit} finished in ${card.seconds} s.`);
  $('rc-unit-panel').hidden = false;
  $('rc-card').textContent = JSON.stringify(card, null, 2);
  renderRecoveryUnit();
  renderCombined();
  session.recovery += 1;
  const totals = recoveryTotals(card.results, card.config.per_cell, '0.01');
  viewports.recovery?.outcomes(outcomes, OUTCOMES.map((outcome, i) => ({ outcome, count: outcomes.filter((c) => c === i).length })), 'Each cell is one frequency window of this one pointing, in order along the band (the layout is illustrative, not positions on the sky). De-Doppler at 1% false alarms:');
  viewports.recovery?.finishJob(`Recovery unit ${card.unit} · de-Doppler found ${totals.found.dedoppler} of ${totals.signals} hidden signals, the energy detector ${totals.found.energy} · ${card.seconds} s`);
  if (full) pauseForReview('recovery');
  refreshContributions();
  const again = $('rc-loop').checked && !rc.stopLoop;
  setRecoveryRunning(false, again);
  if (again) rc.timer = setTimeout(() => $('rc-loop').checked && !rc.stopLoop && !rc.running && runRecovery(randomUnit()), 1000);
}

// Signals found and decoys flagged in total, per detector, and the signals' paired outcomes.
export function recoveryTotals(results, perCell, rate) {
  const sum = (kinds, table) => kinds.reduce((total, kind) => total + table[kind].reduce((a, b) => a + b, 0), 0);
  const [a, b] = RECOVERY_SERIES.map((s) => s.id);
  const found = Object.fromEntries(RECOVERY_SERIES.map((s) => [s.id, sum(SIGNALS, results.recovery[s.id][rate])]));
  const both = sum(SIGNALS, results.both[rate]);
  return {
    signals: SIGNALS.length * STRENGTHS.length * perCell,
    decoys: DECOYS.length * STRENGTHS.length * perCell,
    found,
    flagged: Object.fromEntries(RECOVERY_SERIES.map((s) => [s.id, sum(DECOYS, results.recovery[s.id][rate])])),
    both,
    onlyFirst: found[a] - both,
    onlySecond: found[b] - both,
  };
}

// What the volunteer's computation tested, and what it found.
function recoverySummary(card, rate) {
  const { results } = card;
  const t = recoveryTotals(results, card.config.per_cell, rate);
  const fa = results.false_alarms;
  return `Unit ${card.unit} tested whether two standard detectors find weak signals in real data without extra false alarms, at thresholds that flag ${rateLabel(rate)} of empty windows on a separate scan. Of the ${t.signals} signals hidden, the de-Doppler search found ${t.found.dedoppler} (${pct(t.found.dedoppler / t.signals)}) and the energy detector ${t.found.energy} (${pct(t.found.energy / t.signals)}): ${t.both} by both, ${t.onlyFirst} by de-Doppler alone and ${t.onlySecond} by energy alone. On the ${results.signal_free} windows left empty, the de-Doppler search raised ${fa.dedoppler[rate]} false alarms and the energy detector ${fa.energy[rate]}.`;
}

function recoveryCharts(box, results, perCell, rate) {
  if (!box.childElementCount) {
    box.replaceChildren(
      ...KINDS.map((kind) => {
        const fig = document.createElement('figure');
        const canvas = document.createElement('canvas');
        canvas.dataset.height = '150';
        canvas.setAttribute('aria-label', `${KIND_LABELS[kind]}: ${DECOYS.includes(kind) ? 'flagged' : 'found'} by strength`);
        fig.append(element('figcaption', KIND_LABELS[kind]), canvas);
        return fig;
      }),
    );
    legend(box, RECOVERY_SERIES);
  }
  [...box.querySelectorAll('canvas')].forEach((canvas, j) => {
    const kind = KINDS[j];
    const series = RECOVERY_SERIES.map((s) => {
      const counts = results.recovery[s.id][rate][kind];
      const intervals = counts.map((k) => wilson(k, perCell));
      return {
        name: s.name,
        color: s.color,
        points: STRENGTHS.map((x, i) => [x, counts[i] / perCell]),
        band: STRENGTHS.map((x, i) => [x, ...intervals[i]]),
        describe: (i) => `${counts[i]} of ${perCell} (95%: ${pct(intervals[i][0])}–${pct(intervals[i][1])})`,
      };
    });
    lineChart(canvas, series, { xLabel: 'SNR', yLabel: DECOYS.includes(kind) ? 'flagged' : 'found', yMin: 0, yMax: 1, logX: true, xTicks: STRENGTHS, markers: true, xFormat: String, yFormat: (v) => pct(v) });
  });
}

function recoveryTable(table, results, perCell, signalFree, rate) {
  const t = recoveryTotals(results, perCell, rate);
  const cell = (k, n) => {
    const [low, high] = wilson(k, n);
    return `${k.toLocaleString()} of ${n.toLocaleString()}: ${pct(k / n, 1)} (95%: ${pct(low, 1)}–${pct(high, 1)})`;
  };
  fillTable(table, ['', ...RECOVERY_SERIES.map((s) => s.name)], [
    ['False alarms: empty windows flagged', ...RECOVERY_SERIES.map((s) => cell(results.false_alarms[s.id][rate], signalFree))],
    ['Signals found', ...RECOVERY_SERIES.map((s) => cell(t.found[s.id], t.signals))],
    ['Signals found by this detector only', cell(t.onlyFirst, t.signals), cell(t.onlySecond, t.signals)],
    ['Decoys flagged', ...RECOVERY_SERIES.map((s) => cell(t.flagged[s.id], t.decoys))],
  ]);
}

export function renderRecoveryUnit() {
  if (!rc.card || $('rc-unit-panel').hidden) return;
  const rate = $('rc-rate').value;
  const { results, config } = rc.card;
  $('rc-unit-title').textContent = `Unit ${rc.card.unit}`;
  $('rc-summary').textContent = recoverySummary(rc.card, rate);
  recoveryCharts($('rc-unit-charts'), results, config.per_cell, rate);
  recoveryTable($('rc-unit-table'), results, config.per_cell, results.signal_free, rate);
}

export function renderCombined() {
  const rate = $('rc-rate').value;
  const fromBrowser = $('rc-source').value === 'browser';
  const status = $('rc-combined-status');
  const clear = () => {
    const box = $('rc-combined-charts');
    if (box.previousElementSibling?.classList.contains('legend')) box.previousElementSibling.remove();
    box.replaceChildren();
    $('rc-combined-table').replaceChildren();
  };
  const e = rc.empty;
  $('rc-empty-note').textContent = e
    ? `With nothing injected, the de-Doppler search flags ${e.dedoppler[rate]} of the ${rc.windows.toLocaleString()} windows at this threshold and the energy detector ${e.energy[rate]}. Every unit’s empty windows are drawn from these, so however many units are combined, their false alarms approach ${pct(e.dedoppler[rate] / rc.windows, 1)} and ${pct(e.energy[rate] / rc.windows, 1)}.`
    : '';
  if (!fromBrowser && !rc.community) {
    clear();
    status.textContent = rc.communityFailed ? "Couldn't load community results." : 'Loading community results…';
    return;
  }
  const runs = fromBrowser ? rc.results.map((card) => ({ card })) : rc.community;
  // Each spec's search has its own drift grid and thresholds, so only one spec's units add up.
  const current = runs.filter((r) => r.card.spec === RECOVERY_SPEC);
  const count = (n, noun) => `${n.toLocaleString()} ${noun}${n === 1 ? '' : 's'}`;
  const earlier = runs.length - current.length;
  const leftOut = earlier ? ` ${count(earlier, 'card')} from an earlier spec ${earlier === 1 ? 'is' : 'are'} left out.` : '';
  const { units, perCell, signalFree, results } = combine(current.map((r) => r.card));
  if (!units) {
    clear();
    status.textContent = (fromBrowser ? 'No recovery units run in this browser yet.' : 'No recovery units submitted yet. Run one and submit its card to be the first.') + leftOut;
    return;
  }
  const volunteers = new Set(current.map((r) => r.submitted_by)).size;
  status.textContent = (fromBrowser
    ? `${count(units, 'unit')} run in this browser: ${perCell.toLocaleString()} injections of each class at each strength.`
    : `${count(units, 'unit')} from ${count(volunteers, 'volunteer')}, each recomputed when submitted: ${perCell.toLocaleString()} injections of each class at each strength.`) + leftOut;
  if ($('tab-recovery').hidden) return;
  recoveryCharts($('rc-combined-charts'), results, perCell, rate);
  recoveryTable($('rc-combined-table'), results, perCell, signalFree, rate);
}

export function wireRecovery() {
  $('rc-random').onclick = () => ($('rc-number').value = randomUnit());
  $('rc-run').onclick = () => runRecovery(Math.min(MAX_UNIT, Math.max(0, Math.floor(Number($('rc-number').value) || 0))));
  $('rc-stop').onclick = () => {
    rc.stopLoop = true;
    clearTimeout(rc.timer);
    setRecoveryRunning(rc.running);
    recoveryStatus(rc.running ? 'Stopping after this unit…' : 'Stopped.');
  };
  $('rc-rate').onchange = () => {
    renderRecoveryUnit();
    renderCombined();
  };
  $('rc-source').onchange = renderCombined;
  $('rc-download').onclick = () => rc.card && download(`eiathome-recovery-unit${rc.card.unit}.json`, rc.card);
  const submitRecovery = onSubmit(() => ({ card: rc.card, issue: rc.issue }), 'rc-submit-text', recoveryStatus);
  $('rc-submit').onclick = () => {
    submitRecovery();
    markCards([rc.card], 'opened');
  };
  $('rc-copy').onclick = onCopy(() => rc.card, 'rc-card', recoveryStatus);
  $('rc-download-all').onclick = () => download('eiathome-recovery-results.json', rc.results);
  $('rc-clear').onclick = onConfirmedClick($('rc-clear'), () => {
    rc.results = [];
    store.set('recoveryResults', []);
    renderCombined();
    saveMarks();
    refreshContributions();
    recoveryStatus('Deleted the recovery cards stored in this browser.');
  });
}
