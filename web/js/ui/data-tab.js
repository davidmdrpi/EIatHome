// The Data tab: real-data slices, from this site or the volunteer's files, and the Rosetta text.

import { fmt } from '../plots.js';
import { driftToHzPerS, FAMILIES, familyById, MIN_TEXT_BYTES, ROSETTA_TEXT, T, textLongEnough } from '../signals.js';
import { forWorkers, loadSliceFiles } from '../slices.js';
import { $, fillTable, state, store } from './common.js';
import { familyAvailable, renderFamilies, selectFamily, setSample } from './live-lab.js';
import { refreshTargets } from './observatory.js';
import { analyzeTokens } from './track-b.js';
import { broadcast } from './workers.js';

export function setSlices(slices, source) {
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

export function wireData() {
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
    if (!textLongEnough(text)) {
      $('rosetta-status').textContent = `That text is too short, so nothing changed. It needs at least ${MIN_TEXT_BYTES} characters, so that training and evaluation each get a stretch of their own.`;
      return;
    }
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
}
