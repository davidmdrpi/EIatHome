// The page's entry point: theme, tabs and start-up. Each tab's code is in ui/.

import { ANCHOR } from './anchor.js';
import { MERGE_SPEC_V1 } from './merge.js';
import { RECOVERY_SPEC } from './recovery.js';
import { ROSETTA_TEXT } from './signals.js';
import { loadPublishedSlices } from './slices.js';
import { $, PREVIEW, scrollable, state, store } from './ui/common.js';
import { loadCommunity } from './ui/community-results.js';
import { ledgers, loadPilotStatus, renderContributionsTab } from './ui/contributions-tab.js';
import { setSlices, wireData } from './ui/data-tab.js';
import { renderFamilies, renderLab, renderPreview, renderSampleCard, wireLab } from './ui/live-lab.js';
import { renderMergeHistory, wireMerge } from './ui/merge-units.js';
import { startViewports } from './ui/observatory.js';
import { renderCombined, renderRecoveryUnit, startRecovery, wireRecovery } from './ui/recovery-tab.js';
import { wireReview } from './ui/review.js';
import { analyzeTokens, renderTokenModel, renderTrackB, wireTrackB } from './ui/track-b.js';
import { renderHistory, wireUnits } from './ui/work-units.js';
import { startEngine, startTokens } from './ui/workers.js';
import { MAX_UNIT, SPEC } from './workunits.js';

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

function init() {
  if (PREVIEW) {
    for (const id of ['theme', 'wu-download', 'wu-download-all', 'mg-download', 'rc-download', 'rc-download-all', 'review-download']) $(id).hidden = true;
  }
  applyTheme();
  document.querySelectorAll('.table-wrap').forEach(scrollable);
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

  $('theme').onclick = () => {
    state.theme = { auto: 'light', light: 'dark', dark: 'auto' }[state.theme];
    store.set('theme', state.theme);
    applyTheme();
    redraw();
  };
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', redraw);

  wireLab();
  wireTrackB();
  wireUnits();
  wireMerge();
  wireRecovery();
  wireReview();
  wireData();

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
