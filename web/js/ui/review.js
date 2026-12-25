// The result cards kept in this browser and the dialog that reviews them, from any tab
// (js/contributions.js has the rules).

import { issueLink } from '../community.js';
import { cardKey, cardStatus, keepCard, pruneMarks, safeToDrop, STATUSES, tally } from '../contributions.js';
import { fmt } from '../plots.js';
import { familyById } from '../signals.js';
import { $, download, element, fillTable, link, makeRow, onSubmit, pct, plural, REPO, state, store } from './common.js';
import { loadCommunity } from './community-results.js';
import { renderContributionsTab } from './contributions-tab.js';
import { isV1, keptBits, mergedBits, mergeOutcome, mergeStatus, mg } from './merge-units.js';
import { session, sessionStats, viewports } from './observatory.js';
import { rc, recoveryStatus, recoveryTotals } from './recovery-tab.js';
import { unitStatus } from './work-units.js';

// What happened to the cards computed here (see contributions.js): marks record when a card was
// saved to a file or opened as a GitHub issue; accepted holds the community results' cards.
export const contributions = {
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
export const MEASURED = { lab: 'GRU gain: drifting tones', recovery: 'Signals found at 1% false alarms', merge: 'Held-out bits: average · kept worker' };
export const keptCards = (kind) => ({ lab: state.results, recovery: rc.results, merge: mg.results })[kind];
const computedThisSession = (kind) => ({ lab: session.units, recovery: session.recovery, merge: session.merge })[kind];
const statusOf = (card) => cardStatus(card, contributions.marks, contributions.accepted);

// Keeps a new card without dropping one that exists nowhere else. Returns true when the kept
// cards are over their limit because none could be dropped.
export function keep(kind, card) {
  const replaces = kind === 'recovery' ? (c) => c.spec === card.spec && c.unit === card.unit : undefined; // one card per recovery unit
  const { cards, full } = keepCard(keptCards(kind), card, KEEP[kind], (c) => safeToDrop(c, contributions.marks, contributions.accepted), replaces);
  if (kind === 'recovery') rc.results = cards;
  else if (kind === 'merge') mg.results = cards;
  else state.results = cards;
  store.set(STORE_KEYS[kind], cards);
  saveMarks();
  return full;
}

export function saveMarks() {
  contributions.marks = pruneMarks(contributions.marks, [state.results, rc.results, mg.results]);
  store.set('contributionMarks', contributions.marks);
}

export function markCards(cards, what) {
  const now = new Date().toISOString();
  for (const card of cards) {
    if (card) contributions.marks[cardKey(card)] = { ...contributions.marks[cardKey(card)], [what]: now };
  }
  saveMarks();
  refreshContributions();
}

// The review buttons, the HUD's contribution counts and, if it's open, the review.
export function refreshContributions() {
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
export function pauseForReview(kind) {
  const box = { lab: $('wu-loop'), recovery: $('rc-loop') }[kind]; // merge units don't auto-run
  const looping = Boolean(box?.checked);
  if (box) box.checked = false;
  viewports[kind]?.setAutoRun(false);
  const say = { lab: unitStatus, recovery: recoveryStatus, merge: mergeStatus }[kind];
  say(`This browser keeps up to ${KEEP[kind]} ${KIND_NAMES[kind]}, and none of the kept cards is accepted into community results or saved to a file yet${looping ? ', so auto-run has paused' : ''}. Submit or download some to make room: no card is dropped until it’s accepted or saved.`);
  openReview(kind);
}

export function openReview(kind) {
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
export function offerReview(kind) {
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

export function cardOutcome(kind, card) {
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

export function wireReview() {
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
}
