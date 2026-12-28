// The Live Lab tab: the signal buttons, the random sky sample and Track A's plots, gains and drift
// probe. Its Track B panel is in track-b.js and its sky map in observatory.js.

import { architectureLabel } from '../models.js';
import { fmt, heatmap, lineChart, scatterPanel } from '../plots.js';
import { deriveSeed, makeRng } from '../rng.js';
import { describeSample, pickSample, pointingId, sampleDetail, sampleLines, sampleOrder, sampleTitle, splitNote, trackAScoreText, trackASplit } from '../sample.js';
import { C, FAMILIES, familyById, makeSnippet, normalise, shuffleFrames, T } from '../signals.js';
import { forWorkers } from '../slices.js';
import { centralWindow } from '../trackb-splits.js';
import { $, element, fillTable, makeRow, scrollable, state, store } from './common.js';
import { dataSource, showUsing, targetForFamily, viewports } from './observatory.js';
import { analyzeId, analyzeTokens, startTokenModel } from './track-b.js';
import { engine, setRunning, startEngine } from './workers.js';

export function labStatus(text, error = false) {
  $('lab-status').textContent = text;
  $('lab-status').classList.toggle('error', error);
}

// Real families need loaded slices of their own.
export const familyAvailable = (id) => !familyById[id].real || state.slices.some((s) => s.family === id);

export function renderFamilies() {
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
export function selectFamily(id, { fromMap = false, sample = null } = {}) {
  state.family = id;
  setSample(sample);
  renderFamilies();
  // A sample's pointing gets a flight: out to its part of the sky, then into the beam.
  if (!fromMap) viewports.lab?.[sample ? 'fly' : 'select'](labTarget(id));
  showUsing();
  if (!state.running) renderPreview();
  analyzeTokens();
}

// ---------- random sky sample ----------

const SAMPLE_HINT = 'One click picks a random real slice, shows where the telescope pointed on the sky map, and runs Track A and Track B on its family. Or pick a signal yourself:';

export function setSample(slice) {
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
export function renderSampleCard() {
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
export function continueSample() {
  const family = state.pendingTokens;
  if (!family || state.running || state.trackb?.family !== family || state.trackb.id !== analyzeId) return;
  state.pendingTokens = null;
  startTokenModel();
}

// Where a family's computations point on the map: the sample's own pointing while the sample
// is selected, else the family's (targetForFamily).
export function labTarget(id) {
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
export function renderPreview() {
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

export function renderLab() {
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

export function renderProbe() {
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
    scrollable(wrap);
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

export function wireLab() {
  $('sample').onclick = randomSample;
  $('train').onclick = startTraining;
  $('stop').onclick = () => engine.postMessage({ type: 'stop' });
  $('shuffle').onchange = () => !state.running && renderPreview();
  $('seed').onchange = () => {
    if (!state.running) renderPreview();
    analyzeTokens();
  };
  $('backend').onchange = () => {
    store.set('backend', $('backend').value);
    startEngine();
  };
}
