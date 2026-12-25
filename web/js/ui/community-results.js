// The Work units tab: the community results table, which the Recovery and Contributions tabs read
// too.

import { isRecoveryCard, summarize, validateCard } from '../community.js';
import { acceptedCards } from '../contributions.js';
import { $, BACKEND_NAMES, fillTable, link, makeRow, REPO } from './common.js';
import { ledgers, renderContributionsTab } from './contributions-tab.js';
import { rc, renderCombined } from './recovery-tab.js';
import { contributions, refreshContributions } from './review.js';

const STATUS_LABELS = { single: 'One volunteer so far', replicated: 'Replicated', disagree: 'Runs disagree' };
const GITHUB_LOGIN = /^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$/;

function volunteerCell(login) {
  const td = document.createElement('td');
  td.append(GITHUB_LOGIN.test(login) ? link(login, `https://github.com/${login}`) : document.createTextNode(login));
  return td;
}

export async function loadCommunity() {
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
