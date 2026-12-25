// The page's two workers, the training engine and Track B's, and what the page does with the
// engine's messages.

import { ANCHOR } from '../anchor.js';
import { architectureLabel, tokenArchitectureLabel } from '../models.js';
import { fmt } from '../plots.js';
import { familyById } from '../signals.js';
import { forWorkers } from '../slices.js';
import { SPEC } from '../workunits.js';
import { $, BACKEND_NAMES, state } from './common.js';
import { continueSample, labStatus, renderLab, renderProbe } from './live-lab.js';
import { mergeStatus, onMergeProgress, onMergeResult } from './merge-units.js';
import { showUsing, viewports } from './observatory.js';
import { onTrackB, renderTokenModel, STREAM_NAMES } from './track-b.js';
import { onWorkUnitResult, unitStatus } from './work-units.js';

export let engine;
export let tokens;

export function startEngine() {
  engine?.terminate();
  setChip('Starting…');
  engine = new Worker(new URL('../engine.worker.js', import.meta.url), { type: 'module' });
  engine.onmessage = ({ data }) => onEngineMessage(data);
  engine.onerror = (event) => {
    setChip('Engine failed to start');
    labStatus(`The training engine couldn't start (${event.message || 'unknown error'}).`, true);
  };
  engine.postMessage({ type: 'init', backend: $('backend').value });
  if (state.slices.length) engine.postMessage({ type: 'slices', slices: forWorkers(state.slices) });
  if (state.text) engine.postMessage({ type: 'text', text: state.text });
}

export function startTokens() {
  tokens = new Worker(new URL('../trackb.worker.js', import.meta.url), { type: 'module' });
  tokens.onmessage = ({ data }) => onTrackB(data);
}

export function broadcast(msg) {
  engine.postMessage(msg);
  tokens.postMessage(msg);
}

function setChip(text) {
  $('backend-status').textContent = text;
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

export function setRunning(mode) {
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
  showUsing();
}
