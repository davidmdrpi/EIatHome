// The Live Lab tab's Track B panel: radio tokens against their surrogates, and the token model.

import { possessive } from '../format.js';
import { tokenArchitectureLabel } from '../models.js';
import { fmt, heatmap, lineChart } from '../plots.js';
import { splitNote } from '../sample.js';
import { C, familyById } from '../signals.js';
import { contextGain } from '../trackb.js';
import { $, element, fillTable, legend, pct, state } from './common.js';
import { continueSample, familyAvailable, labTarget } from './live-lab.js';
import { dataSource, viewports } from './observatory.js';
import { engine, setRunning, tokens } from './workers.js';

export let analyzeId = 0;

export function analyzeTokens() {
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

export function onTrackB(msg) {
  if (msg.id !== analyzeId) return; // a newer request superseded this one
  if (msg.type === 'error') {
    $('tb-status').textContent = msg.message;
    $('tb-status').classList.add('error');
    // Never leave another family's analysis behind for the token model to train on.
    state.trackb = null;
    state.tokenLm = null;
    state.pendingTokens = null;
    for (const id of ['tb-tiles', 'tb-entropy-table', 'tb-plugin-table']) $(id).replaceChildren();
    for (const id of ['tb-notes', 'tb-pairs-note']) $(id).textContent = '';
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

export function renderTrackB() {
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
  $('tb-pairs-note').textContent = pairsNote(r);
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

export const STREAM_NAMES = Object.fromEntries(STREAMS.map((s) => [s.id, s.name]));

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

// Whether the stream has structure longer than pairs of tokens. Its gap to the Markov-1 row can't
// say: that surrogate is a slightly blurred copy, so even a stream with only pairs beats it.
const FEW_TARGETS = 200; // below this, streams with only pairs pass up to 1 time in 7 (docs/experiments.md, 4.4)
export function pairsNote({ pairs, sizes }) {
  const { real, surrogates, letters } = pairs;
  const [low, high] = [surrogates[0], surrogates.at(-1)];
  const saves = (bits) => (bits > 0.005 ? `save ${fmt(bits)} bits` : bits < -0.005 ? `cost ${fmt(-bits)} bits` : 'change nothing');
  const few = sizes.test.targets < FEW_TARGETS;
  const parts = [`Is there structure longer than pairs? Next to one token of context, two or three ${saves(real)} here. On ${surrogates.length} Markov-1 streams, which have only pairs, the change is between ${fmt(low)} and ${fmt(high)} bits saved.`];
  if (real > high) {
    parts.push(`This stream beats all ${surrogates.length}, which a stream with only pairs does about 1 time in ${surrogates.length + 1}${few ? ', or up to 1 in 7 on a test split this small' : ''}.`);
    if (letters > 0.005) parts.push(`Its shuffled letters save ${fmt(letters)}, so that much comes from sending each letter as two tokens.`);
  } else parts.push('This stream is no better than those, so this run shows nothing beyond pairs.');
  if (few) parts.push(`With only ${sizes.test.targets} test tokens, the test misses all but strong structure.`);
  parts.push('Don’t read the gap between the real and Markov-1 rows as this: the Markov-1 stream is a slightly blurred copy, so even a stream with only pairs beats it.');
  return parts.join(' ');
}

// How much of what context finds in the Rosetta text is language, and how much is only the coding
// of each letter as two tokens, which the same letters in random order keep.
function lettersNote(r) {
  const { real, letters } = r.crossEntropy;
  const [text, coding] = [contextGain(real), contextGain(letters)];
  const says = (scores) => `${fmt(contextGain(scores))} bits at best (${fmt(scores[0].bits)} → ${fmt(scores[0].bits - contextGain(scores))})`;
  const parts = [`Is it language? Each letter is sent as two tokens${r.longLetters ? ' (or four to eight outside ASCII, such as é)' : ''}, and the first narrows down the ${r.longLetters ? 'rest' : 'second'}, so context helps whatever the letters say. “Letters shuffled” sends the same letters in random order: the coding stays, and spelling, words and grammar go.`];
  if (text <= 0.005) parts.push('Here context doesn’t help even with the text itself.');
  else {
    parts.push(`With up to ${real.length - 1} tokens of context, the text improves by ${says(real)} and its shuffled letters by ${coding > 0.005 ? says(letters) : 'nothing'}.`);
    parts.push(text - coding > 0.005
      ? `So ${pct(Math.max(0, coding) / text)} of the improvement is letter coding, and the order of the letters adds the other ${fmt(text - Math.max(0, coding))} bits.`
      : 'So all of the improvement is letter coding, and none of it shows language.');
  }
  return parts.join(' ');
}

export function startTokenModel() {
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

export function renderTokenModel() {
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

export function wireTrackB() {
  $('analyze').onclick = analyzeTokens;
  $('tb-lm').onclick = startTokenModel;
  $('tb-lm-stop').onclick = () => {
    $('tb-lm-status').textContent = 'Stopping…';
    engine.postMessage({ type: 'stop' });
  };
  $('k').onchange = analyzeTokens;
  $('nframes').onchange = analyzeTokens;
}
