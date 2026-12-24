// The Work units tab: Track A work units.

import { issueLink } from '../community.js';
import { fmt } from '../plots.js';
import { MAX_UNIT, SPEC } from '../workunits.js';
import { $, BACKEND_NAMES, download, makeRow, onConfirmedClick, onCopy, onSubmit, randomUnit, REPO, state, store } from './common.js';
import { session, targetForFamily, unitDataSource, viewports } from './observatory.js';
import { keep, markCards, pauseForReview, refreshContributions, saveMarks } from './review.js';
import { engine, setRunning } from './workers.js';

export function unitStatus(text, error = false) {
  $('wu-status').textContent = text;
  $('wu-status').classList.toggle('error', error);
}

export function runUnit(unit) {
  state.stopLoop = false;
  $('wu-number').value = unit;
  $('wu-progress').value = 0;
  setRunning('unit');
  unitStatus(`Unit ${unit}: building snippets…`);
  viewports.lab?.startJob('unit', targetForFamily('voyager'), `Work unit ${unit} · ${SPEC}: trains on synthetic tones, tests on every signal…`, unitDataSource());
  engine.postMessage({ type: 'workunit', unit });
}

export function onWorkUnitResult(card) {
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

export function renderHistory() {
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

export function wireUnits() {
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
}
