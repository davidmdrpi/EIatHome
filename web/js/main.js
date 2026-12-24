import { ANCHOR } from './anchor.js';
import { AGREEMENT_TOLERANCE, isRecoveryCard, issueLink, submissionText, summarize, validateCard } from './community.js';
import { STATUSES, acceptedCards, cardKey, cardStatus, keepCard, pruneMarks, safeToDrop, tally } from './contributions.js';
import { STATE_LABELS, cardLifecycle, communityIndex, nextSteps, openShards, pilotLifecycle, pilotStatusProblems, roundShards, roundText, sortLifecycles } from './lifecycle.js';
import { architectureLabel, tokenArchitectureLabel } from './models.js';
import { ARMS, MERGES_V1, MERGE_SPEC_V1, isMergeCard } from './merge.js';
import { possessive } from './format.js';
import { fmt, heatmap, lineChart, scatterPanel } from './plots.js';
import { DECOYS, KINDS, RECOVERY_DATA, RECOVERY_SPEC, SIGNALS, STRENGTHS, combine, wilson } from './recovery.js';
import { deriveSeed, makeRng } from './rng.js';
import { forWorkers, loadPublishedSlices, loadSliceFiles } from './slices.js';
import { SCAN_GAP_DAYS, groups, mjdDate, sessions } from './splits.js';
import { C, FAMILIES, ROSETTA_TEXT, T, driftToHzPerS, familyById, makeSnippet, normalise, shuffleFrames } from './signals.js';
import { describeSample, pickSample, pointingId, sampleDetail, sampleLines, sampleOrder, sampleTitle, splitNote, trackAScoreText, trackASplit } from './sample.js';
import { GREEN_BANK, OUTCOMES, SkyMap, constellationAt, horizonToEquatorial, loadSky, siderealHours } from './skymap.js';
import { contextGain } from './trackb.js';
import { centralWindow } from './trackb-splits.js';
import { MAX_UNIT, SPEC, specSlices, workUnitConfig } from './workunits.js';

const REPO = 'https://github.com/davidmdrpi/EIatHome';
const BACKEND_NAMES = { webgpu: 'WebGPU', webgl: 'WebGL', wasm: 'WebAssembly', cpu: 'plain JS' };
const $ = (id) => document.getElementById(id);

// In the private claude.ai preview the viewer owns the theme and file downloads are blocked.
const PREVIEW = document.querySelector('meta[name="eiathome-host"]')?.content === 'claude-artifact';

// Tables are built with textContent, so text from slice manifests or browser storage is
// always shown literally and never parsed as HTML.
function makeRow(cells, tag = 'td') {
  const tr = document.createElement('tr');
  for (const value of cells) {
    const cell = document.createElement(tag);
    if (tag === 'th') cell.scope = 'col';
    cell.textContent = String(value ?? '');
    tr.append(cell);
  }
  return tr;
}

function fillTable(table, header, rows) {
  const head = document.createElement('thead');
  head.append(makeRow(header, 'th'));
  const body = document.createElement('tbody');
  body.append(...rows.map((cells) => makeRow(cells)));
  table.replaceChildren(head, body);
}

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

// Browser storage is a convenience only: everything works without it.
const store = {
  get(key, fallback) {
    try {
      const value = localStorage.getItem(`eiathome.${key}`);
      return value === null ? fallback : JSON.parse(value);
    } catch {
      return fallback;
    }
  },
  set(key, value) {
    try {
      localStorage.setItem(`eiathome.${key}`, JSON.stringify(value));
    } catch {
      // storage unavailable: ignore
    }
  },
};

const state = {
  family: 'tone',
  sample: null, // the random sky sample's slice, while its family is selected
  pendingTokens: null, // the family whose token model the sample trains once Track A is done
  runFocus: null, // the sample Track A's last run showed, as { id, title } (see sampleCaption)
  slices: [],
  sliceSource: null, // 'site' | 'files' | null
  running: null, // 'lab' | 'unit' | 'tokens' | 'merge' | null
  losses: [],
  lastEpoch: null,
  lastProbe: null,
  trainedFamily: null,
  trackb: null,
  card: null,
  issue: null, // the card's GitHub issue link: { url, prefilled }
  stopLoop: false,
  text: store.get('rosettaText', ''),
  results: store.get('results', []),
  theme: store.get('theme', 'auto'),
};

// ---------- workers ----------

let engine;
let tokens;
let analyzeId = 0;

function startEngine() {
  engine?.terminate();
  setChip('Starting…');
  engine = new Worker(new URL('./engine.worker.js', import.meta.url), { type: 'module' });
  engine.onmessage = ({ data }) => onEngineMessage(data);
  engine.onerror = (event) => {
    setChip('Engine failed to start');
    labStatus(`The training engine couldn't start (${event.message || 'unknown error'}).`, true);
  };
  engine.postMessage({ type: 'init', backend: $('backend').value });
  if (state.slices.length) engine.postMessage({ type: 'slices', slices: forWorkers(state.slices) });
  if (state.text) engine.postMessage({ type: 'text', text: state.text });
}

function startTokens() {
  tokens = new Worker(new URL('./trackb.worker.js', import.meta.url), { type: 'module' });
  tokens.onmessage = ({ data }) => onTrackB(data);
}

function broadcast(msg) {
  engine.postMessage(msg);
  tokens.postMessage(msg);
}

function setChip(text) {
  $('backend-status').textContent = text;
}

function labStatus(text, error = false) {
  $('lab-status').textContent = text;
  $('lab-status').classList.toggle('error', error);
}

function unitStatus(text, error = false) {
  $('wu-status').textContent = text;
  $('wu-status').classList.toggle('error', error);
}

function onEngineMessage(msg) {
  switch (msg.type) {
    case 'ready':
      setChip(`Computing on ${BACKEND_NAMES[msg.backend] ?? msg.backend} · TF.js ${msg.version}`);
      break;
    case 'epoch':
      state.losses.push([msg.epoch, msg.loss]);
      state.lastEpoch = msg;
      labStatus(`${architectureLabel(msg.arch)}, ${msg.parameters.toLocaleString()} parameters · epoch ${msg.epoch} of ${msg.epochs} · ${Math.round(msg.ms)} ms per epoch on ${BACKEND_NAMES[msg.backend] ?? msg.backend}`);
      viewports.lab?.telemetry(`Track A · ${architectureLabel(msg.arch)} · epoch ${msg.epoch} of ${msg.epochs} · loss ${fmt(msg.loss, 4)} · ${Math.round(msg.ms)} ms per epoch`, msg.epoch / msg.epochs);
      renderLab();
      break;
    case 'trained':
      state.lastProbe = msg.probe;
      state.lastUntrainedProbe = msg.untrainedProbe;
      if (msg.stopped) state.pendingTokens = null;
      setRunning(null);
      if (msg.stopped) labStatus('Stopped.');
      else if (msg.reconstruction)
        labStatus(
          `Done: ${architectureLabel(msg.arch)}, ${msg.parameters.toLocaleString()} parameters. ${msg.reconstruction} So the ${familyById[state.trainedFamily].label} score measures how well the model reconstructs data it trained on, not how well it generalizes.`,
        );
      else labStatus(`Done: ${architectureLabel(msg.arch)}, ${msg.parameters.toLocaleString()} parameters. Compare it with the baselines, then try another signal or model.`);
      viewports.lab?.finishJob(msg.stopped ? 'Track A · stopped' : `Track A · done: ${architectureLabel(msg.arch)}, ${msg.parameters.toLocaleString()} parameters. See its prediction gains below.`);
      renderProbe();
      continueSample();
      break;
    case 'wu-progress':
      $('wu-progress').value = msg.epoch / msg.epochs;
      unitStatus(`Unit ${msg.unit}: epoch ${msg.epoch} of ${msg.epochs}, training loss ${fmt(msg.loss, 3)}`);
      viewports.lab?.telemetry(`Work unit ${msg.unit} · ${SPEC} · epoch ${msg.epoch} of ${msg.epochs} · loss ${fmt(msg.loss, 3)}`, msg.epoch / msg.epochs);
      break;
    case 'wu-result':
      onWorkUnitResult(msg.card);
      break;
    case 'wu-stopped':
      setRunning(null);
      unitStatus(`Unit ${msg.unit} stopped.`);
      viewports.lab?.finishJob(`Work unit ${msg.unit} · stopped`);
      break;
    case 'token-lm-progress':
      $('tb-lm-status').textContent = `Training on the ${STREAM_NAMES[msg.stream]} stream (${tokenArchitectureLabel(msg.arch)}): epoch ${msg.epoch} of ${msg.epochs}…`;
      viewports.lab?.telemetry(`Track B · token ${tokenArchitectureLabel(msg.arch)} on the ${STREAM_NAMES[msg.stream]} stream · epoch ${msg.epoch} of ${msg.epochs}`, msg.epoch / msg.epochs);
      break;
    case 'token-lm-result':
      setRunning(null);
      state.tokenLm = msg.stopped ? null : { ...msg, analysis: state.tokenLmFor };
      $('tb-lm-status').textContent = msg.stopped
        ? 'Stopped.'
        : `Done: ${tokenArchitectureLabel(msg.arch)}, ${msg.parameters.toLocaleString()} parameters${msg.fromAnchor ? `, trained from the anchor’s θ₀ (${ANCHOR.id})` : ''}. Lower is better; compare the real stream with its surrogates.`;
      viewports.lab?.finishJob(msg.stopped ? 'Track B · token model stopped' : `Track B · token ${tokenArchitectureLabel(msg.arch)} trained. Its held-out scores are in the Track B panel.`);
      renderTokenModel();
      break;
    case 'merge-progress':
      onMergeProgress(msg);
      break;
    case 'merge-result':
      onMergeResult(msg.card);
      break;
    case 'merge-stopped':
      setRunning(null);
      mergeStatus(`Unit ${msg.unit} stopped.`);
      viewports.lab?.finishJob(`Merge unit ${msg.unit} · stopped`);
      break;
    case 'error':
      state.pendingTokens = null;
      viewports.lab?.finishJob(`Stopped: ${msg.message}`);
      if (state.running === 'unit') unitStatus(msg.message, true);
      else if (state.running === 'merge') mergeStatus(msg.message, true);
      else if (state.running === 'tokens') {
        $('tb-lm-status').textContent = msg.message;
        $('tb-lm-status').classList.add('error');
      } else labStatus(msg.message, true);
      setRunning(null);
      break;
  }
}

function setRunning(mode) {
  state.running = mode;
  const busy = mode !== null;
  $('train').disabled = busy;
  $('wu-run').disabled = busy;
  $('tb-lm').disabled = busy;
  $('mg-run').disabled = busy;
  $('stop').disabled = mode !== 'lab';
  $('wu-stop').disabled = mode !== 'unit';
  $('mg-stop').disabled = mode !== 'merge';
  $('tb-lm-stop').disabled = mode !== 'tokens';
  $('backend').disabled = busy;
  $('sample').disabled = busy || !state.slices.length;
}

// ---------- Live Lab ----------

// Real families need loaded slices of their own.
const familyAvailable = (id) => !familyById[id].real || state.slices.some((s) => s.family === id);

function renderFamilies() {
  const box = $('families');
  box.replaceChildren(
    ...FAMILIES.map((f) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.setAttribute('role', 'radio');
      b.textContent = f.label;
      b.dataset.family = f.id;
      b.setAttribute('aria-checked', String(f.id === state.family));
      if (!familyAvailable(f.id)) {
        b.disabled = true;
        b.title = `No ${f.label} slices loaded yet. See the Data tab.`;
      }
      b.onclick = () => selectFamily(f.id);
      return b;
    }),
  );
  $('family-about').textContent = familyById[state.family].about;
}

// fromMap: the viewport already selected the clicked pointing, so don't slew elsewhere.
// sample: the random sky sample's slice, of this family (see randomSample); any other selection
// clears it.
function selectFamily(id, { fromMap = false, sample = null } = {}) {
  state.family = id;
  setSample(sample);
  renderFamilies();
  // A sample's pointing gets a flight: out to its part of the sky, then into the beam.
  if (!fromMap) viewports.lab?.[sample ? 'fly' : 'select'](labTarget(id));
  if (!state.running) renderPreview();
  analyzeTokens();
}

// ---------- random sky sample ----------

const SAMPLE_HINT = 'One click picks a random real slice, shows where the telescope pointed on the sky map, and runs Track A and Track B on its family. Or pick a signal yourself:';

function setSample(slice) {
  state.sample = slice;
  if (!slice) state.pendingTokens = null;
  const status = $('sample-status');
  const target = slice ? pointingId(slice) : null;
  const d = slice ? describeSample(slice) : null;
  const lines = d ? sampleLines(d) : null;
  // The window the models see, as the sky map's card and Section 1 show it: as observed.
  const frames = slice ? centralWindow(slice) : null;
  viewports.lab?.setSample(target, d && { lines, frames: { values: frames, rows: T, cols: C }, freqMhz: d.freqMhz ?? undefined });
  status.dataset.slice = slice?.id ?? '';
  status.dataset.target = target ?? '';
  renderSampleCard();
  if (!slice) {
    status.textContent = SAMPLE_HINT;
    return;
  }
  const family = familyById[slice.family];
  const count = state.slices.filter((s) => s.family === slice.family).length;
  status.textContent = `Sample ${slice.id}: ${lines[0]}. Track A and Track B learn from all ${count.toLocaleString()} ${family.label} slices; the waterfalls and the rows marked “This sample” show this one.`;
}

// Section 1's card: the sample's spectrogram, as observed, with its target, frequency,
// telescope, drift and peak SNR.
function renderSampleCard() {
  const slice = state.sample;
  $('sample-card').hidden = !slice;
  if (!slice) return;
  const d = describeSample(slice);
  const frames = centralWindow(slice);
  $('sample-title').textContent = sampleTitle(d);
  $('sample-detail').textContent = sampleDetail(d);
  heatmap($('sample-wf'), frames, T, C, { range: [-1, Math.max(3, ...frames)], label: 'power (asinh)', firstRow: 0 });
}

// One click: a random real slice (never the one already shown), its pointing on the sky map with
// the slice in its card, then Track A on its family, Track B's tokens, and once Track A is done,
// the token model.
function randomSample() {
  if (state.running) return;
  const slice = pickSample(state.slices, state.sample?.id);
  if (!slice) {
    $('sample-status').textContent = 'No real-data slices are loaded yet. See the Data tab.';
    return;
  }
  selectFamily(slice.family, { sample: slice });
  state.pendingTokens = slice.family;
  startTraining();
}

// The sample's last step: the token model, once Track A is done and Track B's tokens are ready:
// the analysis of the latest request (analyzeId), the one with this sample's tokens. An earlier
// analysis of the same family (the previous sample's) won't do.
function continueSample() {
  const family = state.pendingTokens;
  if (!family || state.running || state.trackb?.family !== family || state.trackb.id !== analyzeId) return;
  state.pendingTokens = null;
  startTokenModel();
}

// Where a family's computations point on the map: the sample's own pointing while the sample
// is selected, else the family's (targetForFamily).
function labTarget(id) {
  const own = state.sample?.family === id ? pointingId(state.sample) : null;
  return own && viewports.lab?.target(own) ? own : targetForFamily(id);
}

// The sample's slice, as the waterfall shows it: its central window, normalized, in the order
// Shuffle frames gives it (the training worker uses the same one).
function sampleFrames(seed) {
  if (state.sample?.family !== state.family) return null;
  const x = centralWindow(state.sample);
  return $('shuffle').checked ? shuffleFrames(x, sampleOrder(seed, state.sample.id)) : x;
}

// The waterfall's caption for the sample: before training (focus null), as the checkbox stands
// and named from the selected sample; during and after training, as the run was configured and
// named as it was when the run started (state.runFocus).
function sampleCaption(focus) {
  const shuffled = focus ? focus.shuffled : $('shuffle').checked;
  const title = focus ? (state.runFocus?.id === focus.id ? state.runFocus.title : focus.id) : sampleTitle(describeSample(state.sample));
  return `Actual: ${title}${shuffled ? ', frames shuffled' : ''}${focus ? ` (${splitNote(trackASplit(focus))})` : ''}`;
}

// Before training: show a sample of the chosen family.
function renderPreview() {
  const seed = Number($('seed').value) || 0;
  const rng = makeRng(deriveSeed(seed, `preview-${state.family}`));
  let x = sampleFrames(seed);
  $('wf-actual-caption').textContent = x ? sampleCaption(null) : 'Actual';
  if (!x) {
    try {
      x = normalise(makeSnippet(state.family, rng, { slices: forWorkers(state.slices), region: 'eval', text: state.text || undefined }).raw);
    } catch {
      return;
    }
    if ($('shuffle').checked) x = shuffleFrames(x, rng.permutation(T));
  }
  const frames = x.slice(2 * C);
  heatmap($('wf-actual'), frames, T - 2, C, { range: [-1, Math.max(3, ...frames)], label: 'power (asinh)' });
  for (const id of ['wf-pred', 'wf-resid']) {
    const canvas = $(id);
    const ctx = canvas.getContext('2d');
    canvas.width = canvas.clientWidth;
    canvas.height = 190;
    canvas.style.height = '190px';
    ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--ink-muted');
    ctx.font = '12px system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Train to see predictions', canvas.width / 2, 95);
    canvas._hover = null;
  }
}

function renderLab() {
  const e = state.lastEpoch;
  if (!e) return;
  const { actual, predicted, residual, rows, focus } = e.example;
  $('wf-actual-caption').textContent = focus ? sampleCaption(focus) : 'Actual';
  const top = Math.max(3, ...actual);
  heatmap($('wf-actual'), actual, rows, C, { range: [-1, top], label: 'power (asinh)' });
  heatmap($('wf-pred'), predicted, rows, C, { range: [-1, top], label: 'predicted' });
  const r = Math.min(3, Math.max(0.5, ...residual.map(Math.abs)));
  heatmap($('wf-resid'), residual, rows, C, { kind: 'diverging', range: [-r, r], label: 'residual' });

  lineChart($('loss'), [{ name: 'training loss', color: '--series-1', points: state.losses }], {
    xLabel: 'epoch',
    yLabel: 'training loss (mean squared error)',
    markers: state.losses.length < 25,
    yFormat: (v) => fmt(v, 3),
  });

  const body = $('gains').tBodies[0];
  body.replaceChildren(
    ...FAMILIES.filter((f) => e.gains[f.id]).map((f) => {
      const g = e.gains[f.id];
      let name = f.label;
      if (f.id === state.trainedFamily) name += e.reconstruction ? ' (trained on; not held out)' : ' (trained on)';
      const tr = makeRow([name, fmt(g.persistence), fmt(g.linear), fmt(g.gru), fmt(e.shuffledGains[f.id])]);
      if (f.id !== state.trainedFamily) return [tr];
      tr.className = 'current';
      // The sample, scored on its own, right under its family's held-out average.
      const s = e.sample;
      if (!s) return [tr];
      const own = makeRow([`This sample (${s.id}) · ${splitNote(trackASplit(s))}`, fmt(s.persistence), fmt(s.linear), fmt(s.gru), fmt(s.shuffled)]);
      own.className = 'this-sample';
      return [tr, own];
    }).flat(),
  );
  renderSampleScoreA(e);
  $('gains-note').hidden = !e.reconstruction;
  $('gains-model').textContent = architectureLabel(e.arch);
  renderMap();
}

// Track A's callout: the sample's GRU gain and residual error against its family's averages over
// held-out snippets.
function renderSampleScoreA(e) {
  const box = $('sample-score-a');
  const s = e?.sample;
  box.hidden = !s;
  if (!s) return;
  const text = trackAScoreText({
    sample: s,
    gain: e.gains[state.trainedFamily].gru,
    family: familyById[state.trainedFamily]?.label ?? 'its family',
    model: architectureLabel(e.arch),
    reconstruction: e.reconstruction, // the family's split: nothing held out, so not "held-out" snippets
  });
  box.replaceChildren(element('b', `This sample (${s.id})`), document.createTextNode(text));
  box.dataset.slice = s.id;
}

function renderMap() {
  const e = state.lastEpoch;
  if (!e) return;
  const { points, families } = e.map;
  const xs = [];
  const ys = [];
  for (let i = 0; i < families.length; i++) {
    xs.push(points[2 * i]);
    ys.push(points[2 * i + 1]);
  }
  const span = (v) => {
    const lo = Math.min(...v);
    const hi = Math.max(...v);
    const m = (hi - lo) * 0.06 || 1;
    return [lo - m, hi + m];
  };
  const bounds = [...span(xs), ...span(ys)];
  const box = $('map');
  const present = FAMILIES.filter((f) => families.includes(f.id));
  if (box.dataset.families !== present.map((f) => f.id).join()) {
    box.dataset.families = present.map((f) => f.id).join();
    box.replaceChildren(
      ...present.map((f) => {
        const fig = document.createElement('figure');
        fig.innerHTML = `<figcaption>${f.label}</figcaption><canvas data-height="110" aria-label="Hidden states: ${f.label} highlighted"></canvas>`;
        return fig;
      }),
    );
  }
  [...box.querySelectorAll('canvas')].forEach((canvas, j) => {
    const f = present[j];
    scatterPanel(canvas, points, families, f.id, bounds, (i) => `${f.label}<br>PC1 ${fmt(points[2 * i])}, PC2 ${fmt(points[2 * i + 1])}`);
  });
}

function renderProbe() {
  const box = $('probe');
  const p = state.lastProbe;
  const u = state.lastUntrainedProbe;
  if (!p) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  const parts = [
    element('h3', 'Drift probe'),
    element(
      'p',
      `A linear model reads drift rate from the model’s hidden state, trained on synthetic tones only. On held-out tones: R² = ${fmt(p.r2)}, mean error ${fmt(p.maeHzPerS, 3)} Hz/s.`,
      'small',
    ),
  ];
  if (u) {
    parts.push(
      element('p', `Control: the same model before training (same architecture and seed) gives R² = ${fmt(u.r2)}, mean error ${fmt(u.maeHzPerS, 3)} Hz/s. The difference is what training added.`, 'small'),
    );
  }
  if (p.voyager) {
    const table = document.createElement('table');
    fillTable(
      table,
      ['Voyager', 'Probe readout (Hz/s)', 'Untrained GRU (Hz/s)', 'Measured (Hz/s)'],
      p.voyager.map((v, i) => [v.group, `${fmt(v.readout, 3)} ± ${fmt(v.sd, 3)}`, fmt(u?.voyager?.[i]?.readout, 3), fmt(v.measured, 3)]),
    );
    const wrap = element('div', undefined, 'table-wrap');
    wrap.append(table);
    parts.push(wrap);
  }
  box.replaceChildren(...parts);
}

function startTraining() {
  const config = {
    target: state.family,
    arch: $('arch').value,
    hidden: Number($('hidden').value),
    epochs: Math.min(60, Math.max(1, Number($('epochs').value) || 15)),
    nTrain: Number($('ntrain').value),
    batch: 64,
    lr: 3e-3,
    seed: Number($('seed').value) || 0,
    mixNoise: $('mix-noise').checked,
    shuffle: $('shuffle').checked,
    // The waterfall shows the random sky sample, when it's of the family being trained on.
    focus: state.sample?.family === state.family ? state.sample.id : null,
  };
  // What the waterfall's caption calls the sample, kept with the run: the loaded slices can be
  // replaced while it runs or after, and its epochs are still drawn.
  state.runFocus = config.focus ? { id: config.focus, title: sampleTitle(describeSample(state.sample)) } : null;
  state.losses = [];
  state.lastEpoch = null;
  state.lastProbe = null;
  state.lastUntrainedProbe = null;
  state.trainedFamily = config.target;
  renderProbe();
  setRunning('lab');
  labStatus('Building snippets and baselines…');
  viewports.lab?.startJob('train', labTarget(config.target), `Track A · ${architectureLabel(config.arch)} learning ${familyById[config.target].label}: building snippets…`, dataSource(config.target));
  engine.postMessage({ type: 'train', config });
}

// ---------- Track B ----------

function analyzeTokens() {
  if (!familyAvailable(state.family)) return;
  const id = ++analyzeId;
  $('tb-status').textContent = 'Tokenizing…';
  if (!state.running) viewports.lab?.startJob('analysis', labTarget(state.family), `Track B · tokenizing ${familyById[state.family].label} into radio tokens…`, dataSource(state.family));
  $('tb-status').classList.remove('error');
  tokens.postMessage({
    type: 'analyze',
    id,
    family: state.family,
    k: $('k').value === 'peak' ? 'peak' : Number($('k').value),
    nFrames: Number($('nframes').value),
    seed: Number($('seed').value) || 0,
    text: state.text || undefined,
    sample: state.sample?.family === state.family ? state.sample.id : null,
  });
}

function onTrackB(msg) {
  if (msg.id !== analyzeId) return; // a newer request superseded this one
  if (msg.type === 'error') {
    $('tb-status').textContent = msg.message;
    $('tb-status').classList.add('error');
    // Never leave another family's analysis behind for the token model to train on.
    state.trackb = null;
    state.tokenLm = null;
    state.pendingTokens = null;
    for (const id of ['tb-tiles', 'tb-entropy-table', 'tb-plugin-table']) $(id).replaceChildren();
    $('tb-notes').textContent = '';
    renderTokenModel();
    renderSampleScoreB();
    return;
  }
  state.trackb = msg;
  if (!state.running) viewports.lab?.finishJob(`Track B · ${msg.nTokens.toLocaleString()} tokens of ${familyById[msg.family].label}, ${msg.used} of ${msg.k} token types used`);
  if (state.tokenLm?.analysis !== msg) {
    state.tokenLm = null; // the token model belongs to the previous token stream
    if (state.running !== 'tokens') $('tb-lm-status').textContent = '';
  }
  $('tb-status').textContent =
    `${familyById[msg.family].label}: ${msg.nTokens.toLocaleString()} tokens, ${msg.used} of ${msg.k} token types used. ` +
    `Held out: ${msg.evaluation.description}; ${msg.sizes.test.targets.toLocaleString()} test tokens scored. ` +
    `First training tokens: ${msg.preview.map((t) => t.toString(36)).join(' ')}`;
  renderTrackB();
  continueSample();
}

const STREAMS = [
  { id: 'real', name: 'real', color: '--series-1' },
  { id: 'shuffled', name: 'shuffled', color: '--series-2' },
  { id: 'markov', name: 'Markov-1', color: '--series-3' },
  { id: 'letters', name: 'letters shuffled', color: '--series-4' }, // Rosetta only
];
const streamsOf = (r) => STREAMS.filter((s) => r.crossEntropy[s.id]);

function legend(beforeCanvas, series) {
  let el = beforeCanvas.previousElementSibling;
  if (!el?.classList.contains('legend')) {
    el = document.createElement('div');
    el.className = 'legend';
    beforeCanvas.before(el);
  }
  el.innerHTML = series.map((s) => `<span><span class="key" style="background:var(${s.color})"></span>${s.name}</span>`).join('');
}

function renderTrackB() {
  const r = state.trackb;
  if (!r) return;
  const streams = streamsOf(r);
  $('tb-tiles').innerHTML = streams.map(
    (s) => `<div class="tile"><div class="label">Compressed size, ${s.name}</div><div class="value">${fmt(r.compression[s.id])} bits/token</div></div>`,
  ).join('');

  const entropySeries = streams.map((s) => ({
    name: s.name,
    color: s.color,
    points: r.crossEntropy[s.id].map((e) => [e.context, e.bits]),
  }));
  legend($('tb-entropy'), entropySeries);
  lineChart($('tb-entropy'), entropySeries, { xLabel: 'tokens of context', yLabel: 'bits per token (held out)', markers: true, yMin: 0 });
  const rows = streams.map((s) => [s.name, ...r.crossEntropy[s.id].map((e) => fmt(e.bits)), r.sizes.test.targets.toLocaleString()]);
  if (r.control) rows.push([controlName(r), ...r.control.crossEntropy.map((e) => fmt(e.bits)), r.control.targets.toLocaleString()]);
  if (r.sample) rows.push([sampleRowName(r.sample), ...r.sample.crossEntropy.map((e) => fmt(e.bits)), r.sample.crossEntropy[0].targets.toLocaleString()]);
  fillTable($('tb-entropy-table'), ['Context', ...r.crossEntropy.real.map((e) => e.context), 'Tokens scored'], rows);
  if (r.sample) $('tb-entropy-table').tBodies[0].lastElementChild.className = 'this-sample';
  renderSampleScoreB();
  const note = r.control?.profile ? controlNote(r) : r.crossEntropy.letters ? lettersNote(r) : '';
  $('tb-control-note').textContent = note;
  $('tb-control-note').hidden = !note;
  fillTable(
    $('tb-plugin-table'),
    ['Context', ...r.entropy.real.map((e) => e.n - 1)],
    streams.map((s) => [s.name, ...r.entropy[s.id].map((e) => `${fmt(e.h)}${e.reliable ? '' : '*'}`)]),
  );

  const two = STREAMS.slice(0, 2);
  const miSeries = two.map((s) => ({ name: s.name, color: s.color, points: r.mi.lags.map((d, i) => [d, r.mi[s.id][i]]) }));
  legend($('tb-mi'), miSeries);
  lineChart($('tb-mi'), miSeries, { xLabel: 'distance d', yLabel: 'bits', yMin: 0, yFormat: (v) => fmt(v, 2) });

  for (const [canvasId, key] of [['tb-zipf1', 'unigram'], ['tb-zipf2', 'bigram']]) {
    const series = two.map((s) => ({ name: s.name, color: s.color, points: r.zipf[key][s.id].map((f, i) => [i + 1, f]) }));
    legend($(canvasId), series);
    // Draw "real" last so it stays visible where the curves coincide.
    lineChart($(canvasId), [...series].reverse(), { xLabel: 'rank', yLabel: 'frequency', logX: true, logY: true, yFormat: (v) => v.toPrecision(2) });
  }
  $('tb-notes').textContent = r.notes.join(' ');
}

const STREAM_NAMES = Object.fromEntries(STREAMS.map((s) => [s.id, s.name]));

// Where the sample's window sits in Track B's split (named as in Track A's): a training window's
// tokens were counted.
const sampleRowName = (s) => `This sample (${s.id}) · ${splitNote(s.split)}`;

// Track B's callout: the sample's tokens, scored by the n-gram model (and the token model, once
// trained) against the family's held-out test tokens.
function renderSampleScoreB() {
  const box = $('sample-score-b');
  const r = state.trackb;
  const s = r?.sample;
  box.hidden = !s;
  if (!s) return;
  const family = familyById[r.family].label;
  const ngram = (bits) => `${fmt(bits[3].bits)} bits per token with 3 tokens of context`;
  const parts = [
    `, ${splitNote(s.split)}: its ${s.tokens.length} tokens (${s.tokens.map((t) => t.toString(36)).join(' ')}) cost ${ngram(s.crossEntropy)} under the n-gram model, ` +
      `against ${fmt(r.crossEntropy.real[3].bits)} for the held-out test tokens of ${family} (${fmt(s.crossEntropy[0].bits)} against ${fmt(r.crossEntropy.real[0].bits)} with no context).`,
  ];
  const m = state.tokenLm;
  if (m?.focus && m.analysis === r) parts.push(` The token ${tokenArchitectureLabel(m.arch)}: ${fmt(m.focus.bits)} bits per token, against ${fmt(m.results.real.bits)} on the test split.`);
  box.replaceChildren(element('b', `This sample (${s.id})`), document.createTextNode(parts.join('')));
  box.dataset.slice = s.id;
}

// The other real family's frames, tokenized and scored with this family's models.
const controlName = (r) => `${familyById[r.control.family].label} (control)`;

// Why the control row sits where it does: how its frames fall on this family's codebook, and
// what context adds for it and for this family.
function controlNote(r) {
  const p = r.control.profile;
  const name = familyById[r.control.family].label;
  const own = familyById[r.family].label;
  const control = r.control.crossEntropy.map((e) => e.bits);
  const real = r.crossEntropy.real.map((e) => e.bits);
  const inTraining = p.trainCommonest ? `${possessive(own)} commonest training token (${pct(p.trainShare)})` : `${pct(p.trainShare)} of ${possessive(own)} training tokens`;
  const parts = [
    p.share >= 0.5
      ? `${pct(p.share)} of ${possessive(name)} ${p.frames} frames land on one token type${p.flattest ? ', the codebook’s flattest frame (the one plain noise is nearest)' : ''}. It is also ${inTraining}.`
      : `${possessive(name)} ${p.frames} frames use ${p.typesUsed} of the ${r.k} token types. The commonest takes ${pct(p.share)} of them and is ${inTraining}.`,
  ];
  if (control[0] < real[0]) {
    parts.push(`Frames concentrated on few token types are cheap to predict, so ${name} costs less than ${own} with no context (${fmt(control[0])} against ${fmt(real[0])} bits), with no structure behind it.`);
  }
  const gain = (bits) => bits[0] - Math.min(...bits.slice(1));
  const says = (bits) => {
    const best = Math.min(...bits.slice(1));
    return gain(bits) > 0.005 ? `improves by ${fmt(gain(bits))} bits at best (${fmt(bits[0])} → ${fmt(best)})` : `doesn’t improve (${fmt(bits[0])} bits with none, ${fmt(best)} at best)`;
  };
  const drift = r.family === 'voyager' && gain(real) > 0.3 ? ', as its carrier and sidebands drift steadily across the window from frame to frame' : '';
  parts.push(`Context is the test. With up to ${real.length - 1} tokens of it, ${name} ${says(control)}, ${gain(real) > 0.005 ? 'while' : 'and'} ${own} ${says(real)}${drift}.`);
  return parts.join(' ');
}

// How much of what context finds in the Rosetta text is language, and how much is only the coding
// of each letter as two tokens, which the same letters in random order keep.
function lettersNote(r) {
  const { real, letters } = r.crossEntropy;
  const [text, coding] = [contextGain(real), contextGain(letters)];
  const says = (scores) => `${fmt(contextGain(scores))} bits at best (${fmt(scores[0].bits)} → ${fmt(scores[0].bits - contextGain(scores))})`;
  const parts = ['Is it language? Each letter is sent as two tokens, and the first narrows down the second, so context helps whatever the letters say. “Letters shuffled” sends the same letters in random order: the coding stays, and spelling, words and grammar go.'];
  if (text <= 0.005) parts.push('Here context doesn’t help even with the text itself.');
  else {
    parts.push(`With up to ${real.length - 1} tokens of context, the text improves by ${says(real)} and its shuffled letters by ${coding > 0.005 ? says(letters) : 'nothing'}.`);
    parts.push(text - coding > 0.005
      ? `So ${pct(Math.max(0, coding) / text)} of the improvement is letter coding, and the order of the letters adds the other ${fmt(text - Math.max(0, coding))} bits.`
      : 'So all of the improvement is letter coding, and none of it shows language.');
  }
  return parts.join(' ');
}

function startTokenModel() {
  if (state.running) return;
  if (!state.trackb) {
    $('tb-lm-status').textContent = 'Analyze tokens first.';
    return;
  }
  const r = state.trackb;
  state.tokenLmFor = r;
  state.tokenLm = null;
  renderTokenModel();
  $('tb-lm-status').classList.remove('error');
  $('tb-lm-status').textContent = 'Starting…';
  setRunning('tokens');
  viewports.lab?.startJob('tokens', labTarget(r.family), `Track B · training a token ${tokenArchitectureLabel($('tb-lm-arch').value)}…`, dataSource(r.family));
  engine.postMessage({
    type: 'token-lm',
    arch: $('tb-lm-arch').value,
    k: r.k,
    splits: r.streams,
    control: r.control?.segments ?? null,
    centroids: r.centroids,
    seed: Number($('seed').value) || 0,
    anchor: r.tokenizer === 'peak',
    focus: r.sample?.tokens ?? null,
  });
}

function renderTokenModel() {
  const m = state.tokenLm;
  const r = state.trackb;
  const show = Boolean(m && r && m.analysis === r);
  $('tb-lm-sample').hidden = !show || !m.sample;
  if (!show) {
    $('tb-lm-table').replaceChildren();
    return;
  }
  const tableRows = STREAMS.filter((s) => m.results[s.id]).map((s) => [
    s.name,
    fmt(m.results[s.id].bits),
    fmt(r.streamCrossEntropy[s.id][3].bits), // on the draw this model trained on
    fmt(r.streamCrossEntropy[s.id][0].bits),
    m.results[s.id].targets.toLocaleString(),
    `${m.results[s.id].bestEpoch} of ${m.epochs}`,
  ]);
  if (m.control && r.control) {
    tableRows.push([controlName(r), fmt(m.control.bits), fmt(r.control.crossEntropy[3].bits), fmt(r.control.crossEntropy[0].bits), m.control.targets.toLocaleString(), 'real model']);
  }
  const sample = m.focus && r.sample;
  if (sample) tableRows.push([sampleRowName(r.sample), fmt(m.focus.bits), fmt(r.sample.crossEntropy[3].bits), fmt(r.sample.crossEntropy[0].bits), m.focus.targets.toLocaleString(), 'real model']);
  fillTable($('tb-lm-table'), ['Stream (held out, bits per token)', `Token ${tokenArchitectureLabel(m.arch)}`, 'n-gram, 3 tokens of context', 'No context', 'Tokens scored', 'Best epoch'], tableRows);
  if (sample) $('tb-lm-table').tBodies[0].lastElementChild.className = 'this-sample';
  renderSampleScoreB();
  if (m.sample) {
    const { real, generated, rows } = m.sample;
    $('tb-lm-real-caption').textContent = `The real next ${rows} tokens`;
    $('tb-lm-generated-caption').textContent = `The model’s ${rows}-token continuation (sampled)`;
    const top = Math.max(3, ...real, ...generated);
    const options = { range: [-1, top], label: 'power (asinh)', rowLabel: 'token', firstRow: 1 };
    heatmap($('tb-lm-real'), real, rows, C, options);
    heatmap($('tb-lm-generated'), generated, rows, C, options);
  }
}

// ---------- work units ----------

function runUnit(unit) {
  state.stopLoop = false;
  $('wu-number').value = unit;
  $('wu-progress').value = 0;
  setRunning('unit');
  unitStatus(`Unit ${unit}: building snippets…`);
  viewports.lab?.startJob('unit', targetForFamily('voyager'), `Work unit ${unit} · ${SPEC}: trains on synthetic tones, tests on every signal…`, unitDataSource());
  engine.postMessage({ type: 'workunit', unit });
}

const randomUnit = () => Math.floor(Math.random() * (MAX_UNIT + 1));

function onWorkUnitResult(card) {
  setRunning(null);
  state.card = card;
  $('wu-progress').value = 1;
  unitStatus(`Unit ${card.unit} finished in ${card.seconds} s on ${BACKEND_NAMES[card.backend] ?? card.backend}.`);
  $('wu-card-panel').hidden = false;
  $('wu-card').textContent = JSON.stringify(card, null, 2);
  state.issue = issueLink(card, REPO);
  $('wu-submit').href = state.issue.url;
  $('wu-submit-text').hidden = true;
  const full = keep('lab', card);
  renderHistory();
  session.units += 1;
  viewports.lab?.finishJob(`Work unit ${card.unit} · done in ${card.seconds} s · GRU gain on tones ${fmt(card.metrics?.prediction_gain?.tone?.gru)}`);
  if (full) pauseForReview('lab');
  refreshContributions();
  // The loop is checked again when the timer fires: it may have been turned off meanwhile.
  if ($('wu-loop').checked && !state.stopLoop) setTimeout(() => $('wu-loop').checked && !state.stopLoop && !state.running && runUnit(randomUnit()), 1000);
}

function renderHistory() {
  $('wu-history').tBodies[0].replaceChildren(
    ...state.results.map((card) => {
      const g = card.metrics?.prediction_gain ?? {};
      return makeRow([
        card.unit,
        card.config?.hidden,
        fmt(g.tone?.gru),
        fmt(g.noise?.gru),
        fmt(card.metrics?.drift_probe?.r2_synthetic),
        BACKEND_NAMES[card.backend] ?? card.backend,
        card.seconds,
      ]);
    }),
  );
}

function download(name, data) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }));
  const a = Object.assign(document.createElement('a'), { href: url, download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// The submit link opens the issue in a new tab. The card also goes on the clipboard: a card too
// long for a link is pasted from there, and so is any card GitHub drops while the volunteer signs
// in. Compact, like the link: pretty-printed, a card ingestion accepts can exceed its size limit.
function onSubmit(current, boxId, say) {
  return () => {
    const { card, issue } = current();
    const text = submissionText(card);
    const copied = navigator.clipboard ? navigator.clipboard.writeText(text) : Promise.reject(new Error('no clipboard'));
    copied.then(
      () => say(issue.prefilled
        ? 'Opened a GitHub issue with the card filled in. The card is also on your clipboard, in case GitHub asks you to sign in first.'
        : 'This card is too long to fill in automatically, so it’s on your clipboard: paste it into the empty json block of the GitHub issue.'),
      () => {
        if (issue.prefilled) return say('Opened a GitHub issue with the card filled in.');
        const box = $(boxId);
        box.value = text;
        box.hidden = false;
        box.select();
        say('This card is too long to fill in automatically, and your browser blocked copying, so the text to paste is selected below: press Ctrl+C or ⌘C and paste it into the empty json block of the GitHub issue.', true);
      },
    );
  };
}

function onCopy(current, preId, say) {
  return () => {
    navigator.clipboard.writeText(JSON.stringify(current(), null, 2)).then(
      () => say('Result card copied.'),
      () => {
        getSelection().selectAllChildren($(preId));
        say('Your browser blocked copying, so the card is selected: press Ctrl+C or ⌘C.');
      },
    );
  };
}

// Two-step confirmation on the page itself (some hosts block confirm() dialogs).
function onConfirmedClick(button, action) {
  let timer;
  const label = button.textContent;
  return () => {
    if (!button.dataset.armed) {
      button.dataset.armed = 'yes';
      button.textContent = 'Click again to delete all';
      timer = setTimeout(() => {
        delete button.dataset.armed;
        button.textContent = label;
      }, 4000);
      return;
    }
    clearTimeout(timer);
    delete button.dataset.armed;
    button.textContent = label;
    action();
  };
}

// ---------- merge units (merge.js) ----------

const mg = {
  card: null,
  issue: null,
  results: [].concat(store.get('mergeResults', [])).filter((card) => isMergeCard(card) && !validateCard(card).length),
};

const MERGE_NAMES = { average: 'Plain average', dare_average: 'DARE, then the average', ties: 'TIES', dare_ties: 'DARE, then TIES', dare_ties_all: 'DARE, then TIES over all workers' };
const ARM_NAMES = { seeds: 'Seeds, all the text', shards: 'Shards, from θ₀', warm_shards: 'Shards, from the warm start' };
const isV1 = (card) => card.spec === MERGE_SPEC_V1;
// A v0 card is v1's seeds arm alone.
const keptBits = (card, arm = 'seeds') => (isV1(card) ? card.metrics[arm].test.workers[card.arms[arm].best_worker] : card.metrics.test_bits.seeds[card.best_seed]);
const mergedBits = (card, arm, merge) => (isV1(card) ? card.metrics[arm].test[merge] : card.metrics.test_bits[merge]);

function mergeStatus(text, error = false) {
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

function onMergeProgress(msg) {
  if (msg.merging) {
    mergeStatus(`Unit ${msg.unit}: ${msg.label}…`);
    return;
  }
  const done = (msg.job + msg.epoch / msg.epochs) / msg.jobs;
  $('mg-progress').value = done;
  mergeStatus(`Unit ${msg.unit}: training ${msg.label} (${msg.job + 1} of ${msg.jobs}), epoch ${msg.epoch} of ${msg.epochs}…`);
  viewports.lab?.telemetry(`Merge unit ${msg.unit} · ${msg.label} · epoch ${msg.epoch} of ${msg.epochs}`, done);
}

function onMergeResult(card) {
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

function renderMergeHistory() {
  const pair = (card, arm) => (isV1(card) ? `${fmt(keptBits(card, arm))} · ${fmt(mergedBits(card, arm, 'average'))}` : '–');
  $('mg-history').tBodies[0].replaceChildren(
    ...mg.results.map((card) => makeRow([card.unit, card.spec.split('/')[1], fmt(keptBits(card)), pair(card, 'shards'), pair(card, 'warm_shards'), BACKEND_NAMES[card.backend] ?? card.backend, card.seconds])),
  );
}

// What a merge unit measured, in plain words.
function mergeOutcome(card) {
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

// ---------- observatory viewport ----------

const viewports = { lab: null, recovery: null };
const session = { units: 0, recovery: 0, merge: 0 }; // units computed since the page opened
let skyData = null;

const plural = (n, word) => `${n.toLocaleString()} ${word}${n === 1 ? '' : 's'}`;
// What the volunteer's compute became: units computed this session, and of the cards kept in
// this browser, how many await submission and how many the community results accepted.
const sessionStats = (kind) => {
  const t = tally(keptCards(kind), contributions.marks, contributions.accepted);
  const computed = kind === 'recovery' ? plural(session.recovery, 'recovery unit') : plural(session.units, 'Track A work unit');
  return `This session: ${computed} computed · In this browser: ${t.awaiting.toLocaleString()} awaiting submission, ${t.accepted.toLocaleString()} accepted into community results`;
};

// The compass direction of position b seen from a, for short labels ("Off N").
function compass(a, b) {
  const east = ((((b.ra_hours - a.ra_hours + 12) % 24) + 24) % 24 - 12) * 15 * Math.cos((a.dec_deg * Math.PI) / 180);
  const north = b.dec_deg - a.dec_deg;
  return Math.abs(north) >= Math.abs(east) ? (north > 0 ? 'N' : 'S') : east > 0 ? 'E' : 'W';
}

const skyFields = ({ ra_hours, dec_deg, constellation, distance_label, epoch, telescope }) => ({ ra_hours, dec_deg, constellation, distance_label, epoch, telescope });

// Where the telescope pointed for the loaded slices (manifest version 2): one target per
// family, position and date (pointingId in sample.js). Off-source scans and blind windows are
// drawn dashed: nothing detected chose them.
const POINTING_KINDS = { offsource: 'off', 'blind-window': 'off' };

function pointings() {
  const seen = new Map();
  for (const s of state.slices) {
    const id = pointingId(s);
    if (!id || !familyById[s.family]) continue;
    const sky = s.source.sky;
    const freq = Number(s.source.centre_freq_mhz);
    if (!seen.has(id)) {
      seen.set(id, { id, family: s.family, kind: POINTING_KINDS[s.family] ?? 'signal', date: String(sky.epoch ?? '').slice(0, 10), name: sky.target ?? null, ...skyFields(sky), freq_mhz: Number.isFinite(freq) ? freq : undefined });
    }
  }
  const list = [...seen.values()];
  for (const t of list) {
    // What the reticle calls it: the target, else Voyager 1 or Off-source.
    t.name ??= t.family === 'blind-window' ? 'On-target scans' : familyById[t.family].label;
    if (t.family === 'offsource') {
      const on = list.find((o) => o.family === 'voyager' && o.date === t.date);
      t.label = `Off-source · ${t.date}`;
      t.short = on ? `Off ${compass(on, t)}` : 'Off-source';
    } else if (t.family === 'blind-window') {
      // Named for the target whose scan they come from, like its hits.
      t.label = `${t.name} · blind windows · ${t.date}`;
      t.short = `${t.name} · blind`;
    } else {
      t.label = `${t.name} · ${t.date}`;
      t.short = `${t.name} ${t.date.slice(0, 4)}`;
    }
  }
  return list;
}

// Synthetic signals don't come from the sky: their marker sits low over the Green Bank horizon,
// where a local transmitter would be, and moves with the time of day.
function localTarget() {
  const [ra, dec] = horizonToEquatorial(12, 160, GREEN_BANK.lat, siderealHours(new Date(), GREEN_BANK.lon));
  return {
    id: 'local',
    kind: 'local',
    label: 'Synthetic signals',
    short: 'Local (synthetic)',
    ra_hours: ra / 15,
    dec_deg: dec,
    constellation: skyData ? constellationAt(ra, dec, skyData.boundaries) : null,
    distance_label: 'Generated in this browser, not received',
    note: 'Marked low over the Green Bank horizon, where a local transmitter would be',
  };
}

const recoveryTarget = () => ({ id: 'recovery', kind: 'off', label: 'Recovery windows · 2020-07-16', short: 'Recovery windows', ...RECOVERY_DATA.sky });
const near = (a, b) => Math.abs(a.ra_hours - b.ra_hours) < 1e-3 && Math.abs(a.dec_deg - b.dec_deg) < 1e-2;

function refreshTargets() {
  const references = (skyData?.references ?? []).map((r) => ({ ...r, kind: 'reference', short: r.label }));
  const all = pointings();
  viewports.lab?.setTargets([...all, localTarget(), ...references]);
  viewports.recovery?.setTargets([...all.filter((t) => !near(t, RECOVERY_DATA.sky)), recoveryTarget(), ...references]);
}

// What a real family's loaded slices span, for the map's "Data from" line: every observing
// session, not just the one its beacon marks. null when one session (the beacon's label says it).
function dataSource(id) {
  if (familyById[id]?.source) return familyById[id].source;
  const dated = state.slices.filter((s) => s.family === id && Number.isFinite(s.startMjd));
  const byDate = sessions(dated).map((g) => mjdDate(Math.min(...g.map((s) => s.startMjd))));
  if (byDate.length < 2) return null;
  const scans = groups(dated, SCAN_GAP_DAYS).length;
  return `Data from ${familyById[id].label} · ${byDate.slice(0, -1).join(', ')} and ${byDate.at(-1)}: ${scans} scans in ${byDate.length} observing sessions`;
}

// A work unit trains on synthetic tones and tests on every family of its spec, the loaded real
// ones too.
function unitDataSource() {
  const dates = [...new Set(specSlices(state.slices).filter((s) => Number.isFinite(s.startMjd)).map((s) => mjdDate(s.startMjd)))].sort();
  const real = dates.length ? `, with real data from ${dates.slice(0, -1).join(', ')}${dates.length > 1 ? ' and ' : ''}${dates.at(-1)}` : '';
  return `Trains on synthetic tones; tests on every family${real}`;
}

// The target a family's computations point at: its latest pointing (for off-source, the one the
// recovery windows come from, if loaded); for a reconstructed signal, where it came from (the
// first of the sky data's references for it); or the local marker for synthetic signals.
function targetForFamily(id) {
  const reference = skyData?.references?.find((r) => r.family === id);
  if (reference) return reference.id;
  if (!familyById[id]?.real) return 'local';
  const own = pointings().filter((t) => t.family === id).sort((a, b) => b.date.localeCompare(a.date) || Number(near(b, RECOVERY_DATA.sky)) - Number(near(a, RECOVERY_DATA.sky)));
  return own[0]?.id ?? null;
}

function onSkySelect(t) {
  if (state.running) return;
  if (t.family && t.family !== state.family && familyAvailable(t.family)) selectFamily(t.family, { fromMap: true });
  else if (t.kind === 'local' && familyById[state.family].real) selectFamily('tone', { fromMap: true });
}

function startViewports() {
  viewports.lab = new SkyMap($('lab-viewport'), {
    onSelect: onSkySelect,
    autoRunLabel: 'Auto-run Track A work units',
    onAutoRun: (on) => {
      $('wu-loop').checked = on;
      if (on && !state.running) runUnit(randomUnit());
    },
    onReview: () => openReview('lab'),
    onObservatory: (on) => !on && offerReview('lab'),
  });
  viewports.recovery = new SkyMap($('rc-viewport'), {
    autoRunLabel: 'Auto-run recovery units',
    onAutoRun: (on) => {
      $('rc-loop').checked = on;
      rc.autoStart = on && !rc.ready; // started once the windows are ready, if still ticked then
      if (on && rc.ready && !rc.running) runRecovery(randomUnit());
      if (!on) {
        clearTimeout(rc.timer);
        setRecoveryRunning(rc.running);
      }
    },
    onReview: () => openReview('recovery'),
    onObservatory: (on) => !on && offerReview('recovery'),
  });
  refreshContributions();
  loadSky()
    .then((sky) => {
      skyData = sky;
      refreshTargets();
      viewports.lab.select(targetForFamily(state.family), 60);
      viewports.recovery.select('recovery', 60);
    })
    .catch(() => {}); // the viewport reports it
}

// ---------- recovery units ----------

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
const pct = (v, digits = 0) => `${(100 * v).toFixed(digits)}%`;
const rateLabel = (rate) => pct(Number(rate), rate === '0.001' ? 1 : 0);

const rc = {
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

function recoveryStatus(text, error = false) {
  $('rc-status').textContent = text;
  $('rc-status').classList.toggle('error', error);
}

function setRecoveryRunning(running, looping = false) {
  rc.running = running;
  $('rc-run').disabled = running || !rc.ready;
  $('rc-random').disabled = running;
  $('rc-stop').disabled = !running && !looping;
}

function startRecovery() {
  if (rc.worker) return;
  recoveryStatus('Loading the windows (3.2 MB) and checking their SHA-256…');
  rc.worker = new Worker(new URL('./recovery.worker.js', import.meta.url), { type: 'module' });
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

function runRecovery(unit) {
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
function recoveryTotals(results, perCell, rate) {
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

function renderRecoveryUnit() {
  if (!rc.card || $('rc-unit-panel').hidden) return;
  const rate = $('rc-rate').value;
  const { results, config } = rc.card;
  $('rc-unit-title').textContent = `Unit ${rc.card.unit}`;
  $('rc-summary').textContent = recoverySummary(rc.card, rate);
  recoveryCharts($('rc-unit-charts'), results, config.per_cell, rate);
  recoveryTable($('rc-unit-table'), results, config.per_cell, results.signal_free, rate);
}

function renderCombined() {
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

// ---------- your contributions ----------

// What happened to the cards computed here (see contributions.js): marks record when a card was
// saved to a file or opened as a GitHub issue; accepted holds the community results' cards.
const contributions = {
  marks: store.get('contributionMarks', {}),
  accepted: new Set(),
  kind: 'lab', // whose cards the review shows: 'lab' (Track A work units), 'recovery' or 'merge'
  view: 'pending', // 'pending' (not yet accepted) or 'all'
  shown: 0, // rows listed before "Show more"
  pendingSave: null, // cards downloaded but not yet confirmed saved: { kind, cards }
  offered: { lab: 0, recovery: 0, merge: 0 }, // units computed when the review was last offered
  checked: 0, // when the community results were last loaded
};
const KEEP = { lab: 200, recovery: 300, merge: 200 };
const KIND_NAMES = { lab: 'Track A work units', recovery: 'recovery units', merge: 'merge units' };
const STORE_KEYS = { lab: 'results', recovery: 'recoveryResults', merge: 'mergeResults' };
const DOWNLOAD_NAMES = { lab: 'eiathome-results.json', recovery: 'eiathome-recovery-results.json', merge: 'eiathome-merge-results.json' };
const REVIEW_SHOWN = 50;
// What cardOutcome() reports for each kind of card.
const MEASURED = { lab: 'GRU gain: drifting tones', recovery: 'Signals found at 1% false alarms', merge: 'Held-out bits: average · kept worker' };
const keptCards = (kind) => ({ lab: state.results, recovery: rc.results, merge: mg.results })[kind];
const computedThisSession = (kind) => ({ lab: session.units, recovery: session.recovery, merge: session.merge })[kind];
const statusOf = (card) => cardStatus(card, contributions.marks, contributions.accepted);

// Keeps a new card without dropping one that exists nowhere else. Returns true when the kept
// cards are over their limit because none could be dropped.
function keep(kind, card) {
  const replaces = kind === 'recovery' ? (c) => c.spec === card.spec && c.unit === card.unit : undefined; // one card per recovery unit
  const { cards, full } = keepCard(keptCards(kind), card, KEEP[kind], (c) => safeToDrop(c, contributions.marks, contributions.accepted), replaces);
  if (kind === 'recovery') rc.results = cards;
  else if (kind === 'merge') mg.results = cards;
  else state.results = cards;
  store.set(STORE_KEYS[kind], cards);
  saveMarks();
  return full;
}

function saveMarks() {
  contributions.marks = pruneMarks(contributions.marks, [state.results, rc.results, mg.results]);
  store.set('contributionMarks', contributions.marks);
}

function markCards(cards, what) {
  const now = new Date().toISOString();
  for (const card of cards) {
    if (card) contributions.marks[cardKey(card)] = { ...contributions.marks[cardKey(card)], [what]: now };
  }
  saveMarks();
  refreshContributions();
}

// The review buttons, the HUD's contribution counts and, if it's open, the review.
function refreshContributions() {
  for (const kind of ['lab', 'recovery']) {
    const t = tally(keptCards(kind), contributions.marks, contributions.accepted);
    viewports[kind]?.setReview(t.total ? (t.awaiting ? `Review and submit (${t.awaiting.toLocaleString()})` : 'Review results') : null, t.awaiting > 0);
    viewports[kind]?.setStats(sessionStats(kind));
  }
  const merges = tally(mg.results, contributions.marks, contributions.accepted);
  $('mg-review').textContent = merges.awaiting ? `Review and submit (${merges.awaiting.toLocaleString()})` : 'Review results';
  $('mg-review').disabled = !merges.total;
  if ($('review').open) renderReview();
  renderContributionsTab();
}

// Every kept card exists nowhere else: stop auto-run rather than drop one, and show the review.
function pauseForReview(kind) {
  const box = { lab: $('wu-loop'), recovery: $('rc-loop') }[kind]; // merge units don't auto-run
  const looping = Boolean(box?.checked);
  if (box) box.checked = false;
  viewports[kind]?.setAutoRun(false);
  const say = { lab: unitStatus, recovery: recoveryStatus, merge: mergeStatus }[kind];
  say(`This browser keeps up to ${KEEP[kind]} ${KIND_NAMES[kind]}, and none of the kept cards is accepted into community results or saved to a file yet${looping ? ', so auto-run has paused' : ''}. Submit or download some to make room: no card is dropped until it’s accepted or saved.`);
  openReview(kind);
}

function openReview(kind) {
  contributions.kind = kind;
  contributions.offered[kind] = computedThisSession(kind);
  const { total, accepted } = tally(keptCards(kind), contributions.marks, contributions.accepted);
  contributions.view = total > accepted ? 'pending' : 'all';
  contributions.shown = REVIEW_SHOWN;
  $('review-status').textContent = '';
  $('review-submit-text').hidden = true;
  $('review-confirm').hidden = contributions.pendingSave?.kind !== kind;
  renderReview();
  if (!$('review').open) $('review').showModal();
}

// Leaving observatory mode ends a viewing session: offer the review if units computed since it
// was last offered left cards to submit. Deferred, so the Escape that closed the observatory
// doesn't also close the review.
function offerReview(kind) {
  const computed = computedThisSession(kind);
  const { awaiting } = tally(keptCards(kind), contributions.marks, contributions.accepted);
  if (computed > contributions.offered[kind] && awaiting) setTimeout(() => openReview(kind));
}

function reviewStatus(text, error = false) {
  $('review-status').textContent = text;
  $('review-status').classList.toggle('error', error);
}

function renderReview() {
  const kind = contributions.kind;
  const cards = keptCards(kind);
  const t = tally(cards, contributions.marks, contributions.accepted);
  const thisSession = computedThisSession(kind);
  $('review-title').textContent = `Your ${KIND_NAMES[kind]} in this browser`;
  $('review-counts').textContent = cards.length
    ? `${plural(t.total, 'result')} kept here, ${thisSession.toLocaleString()} computed this session: ${t.awaiting.toLocaleString()} awaiting submission, ${t.opened.toLocaleString()} opened on GitHub, ${t.accepted.toLocaleString()} accepted into community results.`
    : 'No results in this browser yet.';
  // Opening an issue is a draft: say so wherever cards are still only opened.
  $('review-opened').hidden = !t.opened;
  $('review-opened').textContent = t.opened
    ? `${plural(t.opened, 'card')} opened on GitHub ${t.opened === 1 ? 'isn’t' : 'aren’t'} submitted yet: post each issue to submit it. Its status changes to Accepted once the automatic check records it; use “Check for accepted cards” to look again.`
    : '';
  const outcome = { lab: workUnitOutcome, recovery: recoveryOutcome, merge: mergeOutcome }[kind];
  $('review-outcome').textContent = cards.length ? outcome(cards[0]) : 'Run a unit to see what it measures.';
  const pending = cards.filter((c) => statusOf(c) !== 'accepted');
  const listed = contributions.view === 'pending' ? pending : cards;
  $('review-view-pending').textContent = `Not yet accepted (${pending.length.toLocaleString()})`;
  $('review-view-all').textContent = `All (${cards.length.toLocaleString()})`;
  $('review-view-pending').setAttribute('aria-pressed', String(contributions.view === 'pending'));
  $('review-view-all').setAttribute('aria-pressed', String(contributions.view === 'all'));
  const measured = MEASURED[kind];
  fillTable($('review-table'), ['Unit', 'Started', measured, 'Status', ''], []);
  $('review-table').tBodies[0].append(...listed.slice(0, contributions.shown).map((card) => reviewRow(kind, card)));
  const shown = Math.min(listed.length, contributions.shown);
  $('review-more').textContent = listed.length ? `Showing ${shown.toLocaleString()} of ${listed.length.toLocaleString()}, newest first.` : 'Nothing to list here.';
  $('review-show-more').hidden = shown >= listed.length;
  $('review-show-more').textContent = `Show ${Math.min(REVIEW_SHOWN, listed.length - shown).toLocaleString()} more`;
  const full = kind === 'merge' ? 'this review opens after each new unit' : 'auto-run pauses';
  $('review-keep').textContent = `This browser keeps up to ${KEEP[kind]} ${KIND_NAMES[kind]} (${cards.length.toLocaleString()} now). To make room it drops only cards that are accepted, or that you downloaded and confirmed saving; if every kept card is neither, ${full} until you submit or save some.`;
}

function reviewRow(kind, card) {
  const status = statusOf(card);
  const started = new Date(card.started);
  const tr = makeRow([card.unit, Number.isNaN(started.getTime()) ? '' : started.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' }), cardOutcome(kind, card)]);
  const chip = document.createElement('td');
  chip.append(element('span', STATUSES[status], `chip ${status}`));
  const action = document.createElement('td');
  if (status !== 'accepted') {
    const issue = issueLink(card, REPO);
    const a = link(status === 'opened' ? 'Open again' : 'Submit', issue.url);
    a.className = 'button';
    a.onclick = () => {
      onSubmit(() => ({ card, issue }), 'review-submit-text', reviewStatus)();
      setTimeout(() => markCards([card], 'opened')); // after the link opens: marking redraws the table
    };
    action.append(a);
  }
  tr.append(chip, action);
  return tr;
}

function cardOutcome(kind, card) {
  if (kind === 'merge') return isV1(card) ? `shards ${fmt(mergedBits(card, 'shards', 'average'))} · kept ${fmt(keptBits(card, 'shards'))}` : `seeds ${fmt(card.metrics.test_bits.average)} · kept ${fmt(keptBits(card))}`;
  if (kind === 'recovery') {
    const t = recoveryTotals(card.results, card.config.per_cell, '0.01');
    return `de-Doppler ${t.found.dedoppler} of ${t.signals} · energy ${t.found.energy}`;
  }
  const g = card.metrics?.prediction_gain?.tone ?? {};
  return `${fmt(g.gru)} (linear ${fmt(g.linear)})`;
}

// What a recovery unit measured, in plain words, with the two detectors side by side.
function recoveryOutcome(card) {
  const t = recoveryTotals(card.results, card.config.per_cell, '0.01');
  const fa = card.results.false_alarms;
  return `Unit ${card.unit} measured how well two standard detectors recover synthetic signals hidden in archived telescope data: ${(t.signals + t.decoys).toLocaleString()} signals and interference-like decoys, injected into real windows of a Green Bank off-source scan (2020-07-16). ` +
    `At thresholds that flag 1% of empty windows, the de-Doppler search (the usual search for drifting signals) found ${t.found.dedoppler} of the ${t.signals} signals (${pct(t.found.dedoppler / t.signals)}), and the energy detector (a simpler baseline that measures excess power) found ${t.found.energy} (${pct(t.found.energy / t.signals)}). ` +
    `The energy detector caught ${t.onlySecond} that the de-Doppler search missed, against ${t.onlyFirst} the other way. On the ${card.results.signal_free} windows left empty they raised ${fa.dedoppler['0.01']} and ${fa.energy['0.01']} false alarms.`;
}

// What a Track A work unit measured, against its baselines.
function workUnitOutcome(card) {
  const g = card.metrics?.prediction_gain ?? {};
  const line = (id) => g[id] && `${familyById[id].label} ${fmt(g[id].gru)} (linear ${fmt(g[id].linear)}, persistence ${fmt(g[id].persistence)})`;
  const real = ['voyager', 'offsource'].map(line).filter(Boolean);
  return `Unit ${card.unit} trained a small GRU (hidden size ${card.config?.hidden}) on noise and synthetic drifting tones, then measured how well it predicts each signal’s next frame against two simple baselines: a linear predictor, and persistence (the next frame repeats this one). ` +
    `A prediction gain of 0 is no better than predicting the average frame; 1 is perfect. Drifting tones: ${line('tone') ?? 'not measured'}.${real.length ? ` Real data it never trained on: ${real.join('; ')}.` : ''}`;
}

// ---------- community results ----------

const STATUS_LABELS = { single: 'One volunteer so far', replicated: 'Replicated', disagree: 'Runs disagree' };
const GITHUB_LOGIN = /^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$/;

function link(text, href) {
  const a = element('a', text);
  a.href = href;
  a.target = '_blank';
  a.rel = 'noopener';
  return a;
}

function volunteerCell(login) {
  const td = document.createElement('td');
  td.append(GITHUB_LOGIN.test(login) ? link(login, `https://github.com/${login}`) : document.createTextNode(login));
  return td;
}

async function loadCommunity() {
  const status = $('community-status');
  let store;
  try {
    const response = await fetch('data/community_results.json', { cache: 'no-cache' });
    if (!response.ok) throw new Error(String(response.status));
    store = await response.json();
  } catch {
    status.textContent = "Couldn't load community results.";
    rc.communityFailed = true;
    ledgers.communityFailed = true;
    renderCombined();
    renderContributionsTab();
    return;
  }
  const all = Array.isArray(store.results) ? store.results : [];
  ledgers.community = all;
  ledgers.communityFailed = false;
  contributions.accepted = acceptedCards(all);
  contributions.checked = Date.now();
  refreshContributions();
  rc.community = all.filter((r) => isRecoveryCard(r.card) && !validateCard(r.card).length);
  renderCombined();
  const results = all.filter((r) => !isRecoveryCard(r.card));
  if (!results.length) {
    status.textContent = 'No community results yet. Run a unit and submit its card to be the first.';
    return;
  }
  const { units, leaderboard } = summarize(results);
  const replicated = units.filter((u) => u.status === 'replicated').length;
  status.textContent = `${results.length} result cards for ${units.length} units from ${leaderboard.length} volunteers. ${replicated} of ${units.length} units replicated.`;

  fillTable($('community-units'), ['Unit', 'Spec', 'Data', 'Runs', 'Volunteers', 'Backends', 'Status', 'Issues'], []);
  $('community-units').tBodies[0].append(
    ...units.map((u) => {
      // Runs on different slice datasets are separate groups: name the dataset by its id's first characters.
      const data = u.dataset_id ? `slices ${u.dataset_id.slice(0, 8)}` : 'synthetic only';
      const tr = makeRow([u.unit, u.hidden == null ? u.spec : `${u.spec}, hidden ${u.hidden}`, data, u.runs, u.volunteers.length, u.backends.map((b) => BACKEND_NAMES[b] ?? b).join(', '), `${STATUS_LABELS[u.status]}${u.outliers.length ? ` (${u.agreeing.length} of ${u.volunteers.length} agree)` : ''}`]);
      if (u.dataset_id) tr.cells[2].title = `Dataset ${u.dataset_id}`;
      const issues = document.createElement('td');
      u.issues.filter(Number.isInteger).forEach((n, i) => {
        if (i) issues.append(', ');
        issues.append(link(`#${n}`, `${REPO}/issues/${n}`));
      });
      tr.append(issues);
      return tr;
    }),
  );
  fillTable($('community-volunteers'), ['Volunteer', 'Units run', 'Units replicated'], []);
  $('community-volunteers').tBodies[0].append(
    ...leaderboard.map((p) => {
      const tr = document.createElement('tr');
      tr.append(volunteerCell(p.volunteer), ...makeRow([p.units, p.replicated]).children);
      return tr;
    }),
  );
  $('community-tables').hidden = false;
}

// ---------- contributions ----------

// What the Contributions tab reads: the community results (loadCommunity) and the checkpoint
// pilot's status, which `python -m tracks.llm.pilot export` makes from its ledger.
const ledgers = { community: null, communityFailed: false, pilot: null, pilotProblem: null, expanded: {} };
const GROUP_SHOWN = 6;
const KIND_TITLES = { lab: 'Track A work units', merge: 'Merge units', recovery: 'Recovery units' };

async function loadPilotStatus() {
  try {
    const response = await fetch('data/pilot_status.json', { cache: 'no-cache' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const status = await response.json();
    const problems = pilotStatusProblems(status);
    if (problems.length) throw new Error(problems.join('; '));
    ledgers.pilot = status;
    ledgers.pilotProblem = null;
  } catch (err) {
    ledgers.pilot = null;
    ledgers.pilotProblem = err.message;
  }
  renderContributionsTab();
}

const issueAnchor = (n) => link(`#${n}`, `${REPO}/issues/${n}`);

// One entry: a title, where it stands, and each stage with its state and what decided it.
function lifecycleEntry(title, life, details = []) {
  const article = element('article', null, 'entry');
  article.dataset.stage = life.stage;
  article.dataset.state = life.state;
  const head = document.createElement('header');
  const at = life.stages.find((s) => s.id === life.stage);
  head.append(...[title].flat(), element('span', life.state === 'done' ? 'Complete' : `${at.name}: ${STATE_LABELS[life.state]}`, `chip ${life.state}`));
  const stages = element('ol', null, 'stages');
  for (const s of life.stages) {
    const li = document.createElement('li');
    li.dataset.stage = s.id;
    li.dataset.state = s.state;
    li.append(element('span', s.name, 'stage-name'), element('span', STATE_LABELS[s.state], 'stage-state'), element('span', s.text, 'stage-text'));
    stages.append(li);
  }
  article.append(head, stages, ...details);
  return article;
}

function renderContributionsTab() {
  if ($('tab-contributions').hidden) return;
  const index = ledgers.community ? communityIndex(ledgers.community) : null;
  const pilot = ledgers.pilot;
  const awaiting = Object.fromEntries(['lab', 'merge', 'recovery'].map((kind) => [kind, tally(keptCards(kind), contributions.marks, contributions.accepted).awaiting]));

  const read = [
    ledgers.communityFailed ? 'Couldn’t load the community results.' : ledgers.community ? `${plural(ledgers.community.length, 'result card')} recorded in the community results.` : 'Loading the community results…',
    ledgers.pilotProblem ? `Couldn’t load the checkpoint pilot’s status (${ledgers.pilotProblem}).` : pilot ? `The checkpoint pilot’s ledger: ${plural(pilot.ledger.events, 'event')} (SHA-256 ${pilot.ledger.sha256.slice(0, 12)}…).` : 'Loading the checkpoint pilot’s status…',
    `${plural(['lab', 'merge', 'recovery'].reduce((n, kind) => n + keptCards(kind).length, 0), 'result card')} kept in this browser.`,
  ];
  $('ct-status').textContent = read.join(' ');

  const steps = nextSteps({ index, pilot, awaiting });
  $('ct-next').replaceChildren(...steps.map((step) => {
    const li = element('li', step.text);
    li.dataset.step = step.id;
    return li;
  }));
  $('ct-next-empty').hidden = steps.length > 0 || !index || !pilot;

  renderPilotContributions(pilot);
  renderRecordedUnits(index);
  renderBrowserCards(index);
}

function renderPilotContributions(pilot) {
  $('ct-pilot-rejected').href = `${REPO}/issues?q=${encodeURIComponent('label:checkpoint-rejected')}`;
  for (const id of ['ct-pilot-rules', 'ct-shards-title']) $(id).hidden = !pilot;
  if (!pilot) {
    $('ct-pilot-summary').textContent = ledgers.pilotProblem ? `The pilot’s status couldn’t be read: ${ledgers.pilotProblem}.` : 'Loading…';
    for (const id of ['ct-shards', 'ct-pilot-entries', 'ct-rounds']) $(id).replaceChildren();
    return;
  }
  const { rules, open, current } = pilot;
  const merged = pilot.submissions.filter((s) => s.stage === 'merged').length;
  $('ct-pilot-summary').textContent = `The current model is round ${current.round} (${current.weights_sha256.slice(0, 12)}…). Round ${open.round} is open to shards ${open.shards.map((s) => s.index).join(', ')}. ` +
    `${plural(pilot.submissions.length, 'contribution')} recorded, ${merged} merged into the current model; ${plural(pilot.rounds.length, 'merge')} run, ${plural(pilot.rollbacks.length, 'rollback')}.`;
  $('ct-pilot-rules').textContent = `The rules, from the pilot’s code: a worker or merge may score at most ${rules.gate_bits} bits per token worse than the current model on validation (the held-out gate); ` +
    `a contribution is replicated when the coordinator’s own run of its shard and seed lands within ${rules.replication.validation_bits} bits of it with a delta cosine of at least ${rules.replication.cosine}; ` +
    `a merge (${rules.merge}) needs eligible contributions from at least ${rules.min_volunteers} volunteers, and ${rules.influence}, which caps each shard’s influence however many contribute to it.`;
  $('ct-shards-title').textContent = `Round ${open.round}: shard coverage, the least covered first`;
  fillTable($('ct-shards'), ['Shard', 'Training targets', 'Eligible contributions', 'Volunteers', 'Coverage'],
    openShards(pilot).map((s) => [s.index, s.training_targets, s.contributions, s.volunteers, s.contributions ? 'covered' : 'missing: no contribution yet']));
  for (const row of $('ct-shards').tBodies[0].rows) row.dataset.coverage = row.cells[2].textContent === '0' ? 'missing' : 'covered';

  const lives = sortLifecycles(pilot.submissions.map((sub) => pilotLifecycle(sub, pilot)).map((life) => ({ ...life, card: { started: life.sub.submitted_at } })));
  $('ct-pilot-entries').replaceChildren(...(lives.length
    ? lives.map((life) => {
      const sub = life.sub;
      const title = [element('b', `Round ${sub.round}, shard ${sub.shard}`), issueAnchor(sub.issue), document.createTextNode(` by ${sub.volunteer}`)];
      const artifact = element('p', null, 'muted small');
      artifact.append('Artifact ', link(`${sub.id.slice(0, 16)}…`, `${REPO}/blob/main/${sub.artifact}`), ` (${sub.bytes.toLocaleString()} bytes).`);
      const entry = lifecycleEntry(title, life, [artifact]);
      entry.dataset.issue = sub.issue;
      return entry;
    })
    : [element('p', `No contributions yet. Round ${open.round} is open: tracks/llm/PILOT.md shows how to train a shard and submit it.`, 'muted')]));

  $('ct-rounds').replaceChildren(...(pilot.rounds.length
    ? [...pilot.rounds].reverse().map((round) => {
      const box = element('article', null, 'entry');
      box.dataset.round = round.round;
      box.dataset.decision = round.decision;
      const head = document.createElement('header');
      const state = round.rolled_back ? 'failed' : round.decision === 'accepted' ? 'done' : 'failed';
      head.append(element('b', `Round ${round.round}`), element('span', round.rolled_back ? 'Rolled back' : round.decision === 'accepted' ? (round.live ? 'Accepted, current chain' : 'Accepted') : 'Rejected', `chip ${state}`));
      const { total, shards } = roundShards(round);
      const table = document.createElement('table');
      fillTable(table, ['Shard', 'Contributions merged', 'Training targets', 'Shard weight (cap)', 'Each contribution'],
        shards.map((s) => [s.shard, s.contributions, `${s.training_targets} of ${total}`, fmt(s.weight, 3), fmt(s.weight / s.contributions, 3)]));
      const wrap = element('div', null, 'table-wrap');
      wrap.append(table);
      const who = Object.entries(round.volunteer_weights).sort((a, b) => b[1] - a[1]).map(([v, w]) => `${v} ${fmt(w, 3)}`).join(', ');
      const outcomes = round.contributors.filter((c) => c.weight === 0).map((c) => `shard ${c.shard} (${c.volunteer ?? c.submission.slice(0, 12)}): ${c.status}${c.reason ? `, ${c.reason}` : ''}`);
      // Excluded after this round merged them: still in it while it's live.
      const excluded = round.live
        ? round.contributors.filter((c) => c.weight > 0).flatMap((c) => pilot.exclusions.filter((x) => x.submission === c.submission && x.event > round.event)
          .map((x) => `shard ${c.shard} (${c.volunteer ?? c.submission.slice(0, 12)}), by ${x.by}: ${x.reason}`))
        : [];
      const after = excluded.length ? ` Excluded from later merges since: ${excluded.join('; ')}. ${excluded.length === 1 ? 'It stays' : 'They stay'} in this round until it’s rolled back.` : '';
      box.append(head, element('p', roundText(round, pilot.rules)), wrap,
        element('p', `Each volunteer’s total weight: ${who}. The cap is per shard, not per volunteer, so a volunteer on several shards holds each of their shares.${outcomes.length ? ` Not merged: ${outcomes.join('; ')}.` : ''}${after}`, 'muted small'));
      return box;
    })
    : [element('p', `No merge yet: round ${open.round} needs eligible contributions from at least ${rules.min_volunteers} volunteers.`, 'muted')]));
}

const UNIT_STATUS = { single: 'Not replicated yet', disagree: 'Runs disagree', replicated: 'Replicated' };

function renderRecordedUnits(index) {
  $('ct-cards-rejected').href = `${REPO}/issues?q=${encodeURIComponent('label:work-unit-rejected')}`;
  if (!index) {
    $('ct-units-summary').textContent = ledgers.communityFailed ? 'The community results couldn’t be loaded.' : 'Loading…';
    $('ct-units').replaceChildren();
    return;
  }
  const order = { single: 0, disagree: 1, replicated: 2 };
  const units = [...index.units.values()].sort((a, b) => order[a.status] - order[b.status] || a.spec.localeCompare(b.spec) || a.unit - b.unit);
  const counts = Object.fromEntries(Object.keys(order).map((k) => [k, units.filter((u) => u.status === k).length]));
  $('ct-units-summary').textContent = units.length || index.recovery.length
    ? `${plural(units.length, 'unit')} with recorded runs: ${counts.single} not replicated yet, ${counts.disagree} disagreeing, ${counts.replicated} replicated, listed in that order. ` +
      `Plus ${plural(index.recovery.length, 'recovery unit')}, each recomputed exactly on the published windows when it was recorded and combined on the Recovery tab.`
    : 'No result cards are recorded yet. Run a unit on the Work units or Recovery tab and submit its card to be the first.';
  fillTable($('ct-units'), ['Unit', 'Data', 'Volunteers', 'Status', 'What decides it', 'Issues'], []);
  $('ct-units').tBodies[0].append(...units.map((u) => {
    const criterion = u.status === 'single'
      ? `Needs a different volunteer’s run within ${AGREEMENT_TOLERANCE} on all ${u.metrics} metrics`
      : u.status === 'replicated'
        ? `${u.outliers.length ? `${u.agreeing.length} of ${u.volunteers.length} agree` : 'Agree'} within ${AGREEMENT_TOLERANCE} on all ${u.metrics} metrics (largest difference ${fmt(u.spread, 4)})`
        : `Apart by more than ${AGREEMENT_TOLERANCE} on ${u.over.length} of ${u.metrics} metrics: ${u.over.slice(0, 3).map((w) => `${w.metric} ${Number.isFinite(w.spread) ? fmt(w.spread, 3) : 'missing'}`).join(', ')}`;
    const tr = makeRow([`${u.spec} #${u.unit}`, u.dataset_id ? `slices ${u.dataset_id.slice(0, 8)}` : 'synthetic only', u.volunteers.length, UNIT_STATUS[u.status], criterion]);
    tr.dataset.status = u.status;
    const issues = document.createElement('td');
    u.issues.filter(Number.isInteger).forEach((n, i) => issues.append(...(i ? [', '] : []), issueAnchor(n)));
    tr.append(issues);
    return tr;
  }));
}

function renderBrowserCards(index) {
  const groups = ['lab', 'merge', 'recovery'].filter((kind) => keptCards(kind).length);
  const total = groups.reduce((n, kind) => n + keptCards(kind).length, 0);
  $('ct-cards-summary').textContent = total
    ? `${plural(total, 'card')} kept here, the ones that need something first: not submitted, then waiting to be recorded, then recorded but not replicated, then disagreeing; complete ones last.${index ? '' : ' Their recorded stages appear once the community results load.'}`
    : 'No result cards in this browser yet. Run a unit on the Work units or Recovery tab.';
  $('ct-cards').replaceChildren(...groups.map((kind) => {
    const lives = sortLifecycles(keptCards(kind).map((card) => cardLifecycle(card, { marks: contributions.marks, index: index ?? communityIndex([]) })));
    const group = element('section', null, 'card-group');
    group.dataset.kind = kind;
    const head = document.createElement('header');
    const t = tally(keptCards(kind), contributions.marks, contributions.accepted);
    head.append(element('h3', `${KIND_TITLES[kind]} (${lives.length.toLocaleString()})`));
    const review = element('button', t.awaiting ? `Review and submit (${t.awaiting.toLocaleString()})` : 'Review results');
    review.type = 'button';
    review.onclick = () => openReview(kind);
    head.append(review);
    const shown = ledgers.expanded[kind] ? lives.length : GROUP_SHOWN;
    const list = element('div', null, 'entries');
    list.append(...lives.slice(0, shown).map((life) => {
      const title = [element('b', `${life.card.spec} #${life.card.unit}`), element('span', `${MEASURED[kind]}: ${cardOutcome(kind, life.card)}`, 'muted small')];
      const entry = lifecycleEntry(title, life);
      entry.dataset.unit = life.card.unit;
      return entry;
    }));
    group.append(head, list);
    if (lives.length > GROUP_SHOWN) {
      const more = element('button', ledgers.expanded[kind] ? `Show the first ${GROUP_SHOWN}` : `Show all ${lives.length.toLocaleString()}`);
      more.type = 'button';
      more.onclick = () => {
        ledgers.expanded[kind] = !ledgers.expanded[kind];
        renderContributionsTab();
      };
      group.append(more);
    }
    return group;
  }));
}

// ---------- data ----------

function setSlices(slices, source) {
  // The published slices load in the background; never let them replace files the volunteer dropped.
  if (source === 'site' && state.sliceSource === 'files') return;
  state.slices = slices;
  state.sliceSource = source;
  broadcast({ type: 'slices', slices: forWorkers(slices) });
  refreshTargets();
  $('sample').disabled = Boolean(state.running) || !slices.length;
  if (state.sample && !slices.includes(state.sample)) setSample(null);
  if (familyAvailable(state.family)) renderFamilies();
  else selectFamily('tone');
  const status = $('slice-status');
  if (!slices.length) {
    status.textContent = 'No real-data slices are published with this site yet. Maintainers create them with tools/extract_slices.py; you can also drop slice files below.';
  } else {
    const real = FAMILIES.filter((f) => f.real && familyAvailable(f.id));
    const counts = real.map((f) => `${slices.filter((s) => s.family === f.id).length} ${f.label}`).join(', ');
    const files = new Set(slices.map((s) => s.source?.file ?? 'unknown file'));
    const origin = files.size === 1 ? `source: ${[...files][0]}` : `from ${files.size} scans`;
    const labels = real.map((f) => f.label);
    const buttons = labels.length > 1 ? `${labels.slice(0, -1).join(', ')} and ${labels.at(-1)}` : labels[0];
    status.textContent = `${slices.length} slices loaded ${source === 'site' ? 'from this site' : 'from your files'} (${counts}; ${origin}). The ${buttons} ${real.length > 1 ? 'buttons are' : 'button is'} now enabled, and so is the random sky sample.`;
  }
  if (slices.length) {
    fillTable(
      $('slice-table'),
      ['Slice', 'Family', 'Signal or window', 'Scan start (MJD)', 'Size', 'Drift (Hz/s)', 'Peak SNR', 'SHA-256 (verified)'],
      slices.map((s) => [
        s.id,
        familyById[s.family].label,
        s.group,
        Number.isFinite(s.startMjd) ? s.startMjd.toFixed(5) : 'unknown',
        `${T} × ${s.width}`,
        fmt(driftToHzPerS(s.driftChannelsPerStep, s.foffHz, s.tsamp), 3),
        fmt(Number(s.source?.snr), 1),
        `${s.sha256.slice(0, 12)}…`,
      ]),
    );
  } else {
    $('slice-table').replaceChildren();
  }
}

async function handleSliceFiles(files) {
  try {
    setSlices(await loadSliceFiles(files), 'files');
  } catch (err) {
    $('slice-status').textContent = `Couldn't load those files: ${err.message}`;
  }
}

// ---------- theme, tabs, resize ----------

function applyTheme() {
  if (PREVIEW) return;
  if (state.theme === 'auto') delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = state.theme;
  $('theme').textContent = `Theme: ${state.theme}`;
}

function redraw() {
  renderSampleCard();
  if (state.lastEpoch) renderLab();
  else renderPreview();
  renderTrackB();
  renderTokenModel();
  if (!$('tab-recovery').hidden) {
    renderRecoveryUnit();
    renderCombined();
  }
}

function showTab(name) {
  for (const b of document.querySelectorAll('.tabs button')) b.setAttribute('aria-selected', String(b.dataset.tab === name));
  for (const s of document.querySelectorAll('.tab')) s.hidden = s.id !== `tab-${name}`;
  if (name === 'lab') redraw();
  if (name === 'recovery') {
    startRecovery();
    renderRecoveryUnit();
    renderCombined();
  }
  if (name === 'contributions') {
    if (ledgers.pilotProblem) loadPilotStatus();
    renderContributionsTab();
  }
}

// ---------- wiring ----------

function init() {
  if (PREVIEW) {
    for (const id of ['theme', 'wu-download', 'wu-download-all', 'mg-download', 'rc-download', 'rc-download-all', 'review-download']) $(id).hidden = true;
  }
  applyTheme();
  $('backend').value = store.get('backend', 'auto');
  $('wu-spec').textContent = SPEC;
  $('wu-number').max = MAX_UNIT;
  $('mg-spec').textContent = MERGE_SPEC_V1;
  $('mg-anchor').textContent = ANCHOR.id;
  $('mg-number').max = MAX_UNIT;
  $('rc-spec').textContent = RECOVERY_SPEC;
  $('rc-number').max = MAX_UNIT;
  $('rosetta-text').value = state.text || ROSETTA_TEXT;

  startTokens();
  startEngine();
  startViewports();
  renderFamilies();
  renderHistory();
  renderMergeHistory();

  for (const b of document.querySelectorAll('.tabs button')) b.onclick = () => (location.hash = b.dataset.tab);
  window.addEventListener('hashchange', () => showTab(location.hash.slice(1) || 'lab'));
  showTab(location.hash.slice(1) || 'lab');

  $('backend').onchange = () => {
    store.set('backend', $('backend').value);
    startEngine();
  };
  $('theme').onclick = () => {
    state.theme = { auto: 'light', light: 'dark', dark: 'auto' }[state.theme];
    store.set('theme', state.theme);
    applyTheme();
    redraw();
  };
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', redraw);

  $('sample').onclick = randomSample;
  $('train').onclick = startTraining;
  $('stop').onclick = () => engine.postMessage({ type: 'stop' });
  $('shuffle').onchange = () => !state.running && renderPreview();
  $('seed').onchange = () => {
    if (!state.running) renderPreview();
    analyzeTokens();
  };
  $('analyze').onclick = analyzeTokens;
  $('tb-lm').onclick = startTokenModel;
  $('tb-lm-stop').onclick = () => {
    $('tb-lm-status').textContent = 'Stopping…';
    engine.postMessage({ type: 'stop' });
  };
  $('k').onchange = analyzeTokens;
  $('nframes').onchange = analyzeTokens;

  $('wu-random').onclick = () => ($('wu-number').value = randomUnit());
  $('wu-run').onclick = () => runUnit(Math.min(MAX_UNIT, Math.max(0, Math.floor(Number($('wu-number').value) || 0))));
  $('wu-stop').onclick = () => {
    state.stopLoop = true;
    engine.postMessage({ type: 'stop' });
  };
  $('wu-download').onclick = () => state.card && download(`eiathome-${state.card.spec.replace('/', '-')}-unit${state.card.unit}.json`, state.card);
  const submitUnit = onSubmit(() => ({ card: state.card, issue: state.issue }), 'wu-submit-text', unitStatus);
  $('wu-submit').onclick = () => {
    submitUnit();
    markCards([state.card], 'opened');
  };
  $('wu-copy').onclick = onCopy(() => state.card, 'wu-card', unitStatus);
  $('wu-download-all').onclick = () => download('eiathome-results.json', state.results);
  $('wu-clear').onclick = onConfirmedClick($('wu-clear'), () => {
    state.results = [];
    store.set('results', []);
    renderHistory();
    saveMarks();
    refreshContributions();
    unitStatus('Deleted the results stored in this browser.');
  });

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
  $('review-close').onclick = () => $('review').close();
  // A download can be blocked or cancelled without the page knowing, so the cards count as saved
  // (and can make room for new ones) only once the volunteer confirms having the file.
  $('review-download').onclick = () => {
    const kind = contributions.kind;
    const cards = [...keptCards(kind)];
    download(DOWNLOAD_NAMES[kind], cards);
    contributions.pendingSave = { kind, cards };
    $('review-confirm').hidden = false;
    reviewStatus(`Asked your browser to download ${plural(cards.length, 'card')}. They count as saved only once you confirm you have the file.`);
  };
  $('review-saved').onclick = () => {
    const pending = contributions.pendingSave;
    contributions.pendingSave = null;
    $('review-confirm').hidden = true;
    if (!pending) return;
    markCards(pending.cards, 'saved');
    reviewStatus(`${plural(pending.cards.length, 'card')} marked as saved to your file. They can now make room for new results; they stay listed until they need to.`);
  };
  $('review-view-pending').onclick = () => {
    contributions.view = 'pending';
    contributions.shown = REVIEW_SHOWN;
    renderReview();
  };
  $('review-view-all').onclick = () => {
    contributions.view = 'all';
    contributions.shown = REVIEW_SHOWN;
    renderReview();
  };
  $('review-show-more').onclick = () => {
    contributions.shown += REVIEW_SHOWN;
    renderReview();
  };
  $('review-refresh').onclick = async () => {
    reviewStatus('Checking the community results…');
    const before = contributions.checked;
    await loadCommunity();
    if (contributions.checked === before) return reviewStatus('Couldn’t load the community results. Try again in a moment.', true);
    const { accepted } = tally(keptCards(contributions.kind), contributions.marks, contributions.accepted);
    reviewStatus(`Checked the community results: ${plural(accepted, 'card')} from this browser accepted. A posted card appears a few minutes after its issue is checked.`);
  };
  // Back from GitHub: look again for accepted cards, at most once a minute, if any were opened.
  document.addEventListener('visibilitychange', () => {
    if (document.hidden || Date.now() - contributions.checked < 60000) return;
    if ([state.results, rc.results, mg.results].some((cards) => cards.some((c) => statusOf(c) === 'opened'))) loadCommunity();
  });

  $('slice-files').onchange = (e) => handleSliceFiles(e.target.files);
  const drop = $('drop');
  drop.addEventListener('dragover', (e) => {
    e.preventDefault();
    drop.classList.add('over');
  });
  drop.addEventListener('dragleave', () => drop.classList.remove('over'));
  drop.addEventListener('drop', (e) => {
    e.preventDefault();
    drop.classList.remove('over');
    handleSliceFiles(e.dataTransfer.files);
  });

  $('rosetta-apply').onclick = () => {
    const text = $('rosetta-text').value;
    state.text = text === ROSETTA_TEXT ? '' : text;
    store.set('rosettaText', state.text);
    broadcast({ type: 'text', text: state.text });
    const symbols = new TextEncoder().encode(text).length * 2;
    $('rosetta-status').textContent = `Using ${state.text ? 'your' : 'the default'} text: ${symbols.toLocaleString()} symbols.${symbols < 2048 ? ' Short texts repeat in Track B, which adds artificial structure.' : ''}`;
    if (state.family === 'rosetta') analyzeTokens();
  };
  $('rosetta-reset').onclick = () => {
    $('rosetta-text').value = ROSETTA_TEXT;
    $('rosetta-apply').onclick();
  };

  let resizeTimer;
  new ResizeObserver(() => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(redraw, 150);
  }).observe(document.querySelector('main'));

  renderPreview();
  analyzeTokens();
  loadCommunity();
  loadPilotStatus();
  loadPublishedSlices()
    .then((slices) => setSlices(slices, 'site'))
    .catch((err) => {
      $('slice-status').textContent = `Couldn't load the published slices: ${err.message}`;
    });
}

init();
