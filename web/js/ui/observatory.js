// The sky maps on the Live Lab and Recovery tabs: where the telescope pointed for the loaded
// slices, and which pointing each computation shows. The map itself is js/skymap.js.

import { tally } from '../contributions.js';
import { bandText, places, placesSummary, usingText } from '../places.js';
import { RECOVERY_DATA } from '../recovery.js';
import { pointingId } from '../sample.js';
import { familyById } from '../signals.js';
import { constellationAt, GREEN_BANK, horizonToEquatorial, loadSky, siderealHours, SkyMap } from '../skymap.js';
import { groups, mjdDate, SCAN_GAP_DAYS, sessions } from '../splits.js';
import { SPEC_FAMILIES, specSlices } from '../workunits.js';
import { $, element, makeRow, plural, randomUnit, state } from './common.js';
import { familyAvailable, selectFamily } from './live-lab.js';
import { rc, runRecovery, setRecoveryRunning } from './recovery-tab.js';
import { contributions, keptCards, offerReview, openReview, refreshContributions } from './review.js';
import { runUnit } from './work-units.js';

export const viewports = { lab: null, recovery: null };
export const session = { units: 0, recovery: 0, merge: 0 }; // units computed since the page opened
let skyData = null;
// What the volunteer's compute became: units computed this session, and of the cards kept in
// this browser, how many await submission and how many the community results accepted.
export const sessionStats = (kind) => {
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
// drawn dashed: nothing detected chose them. So are hits from a patch of empty sky.
const POINTING_KINDS = { offsource: 'off', 'blind-window': 'off' };

function pointings() {
  const seen = new Map();
  for (const s of state.slices) {
    const id = pointingId(s);
    if (!id || !familyById[s.family]) continue;
    const sky = s.source.sky;
    const freq = Number(s.source.centre_freq_mhz);
    if (!seen.has(id)) {
      seen.set(id, { id, family: s.family, kind: POINTING_KINDS[s.family] ?? (/^Empty sky/.test(sky.distance_label) ? 'off' : 'signal'), date: String(sky.epoch ?? '').slice(0, 10), name: sky.target ?? null, ...skyFields(sky), freq_mhz: Number.isFinite(freq) ? freq : undefined });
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

export function refreshTargets() {
  const references = (skyData?.references ?? []).map((r) => ({ ...r, kind: 'reference', short: r.label }));
  const all = pointings();
  viewports.lab?.setTargets([...all, localTarget(), ...references]);
  viewports.recovery?.setTargets([...all.filter((t) => !near(t, RECOVERY_DATA.sky)), recoveryTarget(), ...references]);
  const windows = RECOVERY_DATA.sky.distance_label;
  viewports.recovery?.setUsing(['recovery'], `Every recovery unit searches this one place: ${windows[0].toLowerCase()}${windows.slice(1)}`);
  searched = places(state.slices);
  renderPlaces();
  showUsing();
}

// ---------- which places the data comes from ----------

let searched = []; // the places of the loaded slices (places.js)

// The families the page is working with: a running unit's own, else the selected signal.
function familiesInUse() {
  if (state.running === 'unit') return SPEC_FAMILIES.filter((id) => familyById[id].real);
  return [state.running === 'merge' ? 'rosetta' : state.family];
}

// Lights the places the data in use comes from, on the whole-sky map and in the table under it.
export function showUsing() {
  const families = familiesInUse();
  const lit = pointings().filter((t) => families.includes(t.family)).map((t) => t.id);
  const references = (skyData?.references ?? []).filter((r) => families.includes(r.family)).map((r) => r.id);
  viewports.lab?.setUsing([...lit, ...references], usingText(families, searched));
  [...$('places-table').tBodies[0].rows].forEach((tr, i) => {
    const inUse = searched[i].pointings.some((t) => families.includes(t.family));
    tr.classList.toggle('in-use', inUse);
    tr.cells[tr.cells.length - 1].textContent = inUse ? 'Yes' : '';
  });
}

function renderPlaces() {
  $('places').hidden = !searched.length;
  $('places-summary').textContent = placesSummary(searched);
  $('places-table').tBodies[0].replaceChildren(
    ...searched.map((p) => {
      const tr = makeRow(['', p.constellation, p.what, p.telescopes.join(', '), p.dates.join(', '), bandText(p.mhz), p.samples, '']);
      const go = element('button', p.name, 'place');
      go.type = 'button';
      go.title = `Show ${p.name} on the map`;
      go.onclick = () => showPlace(p);
      tr.cells[0].append(go);
      return tr;
    }),
  );
}

// Goes to a place from the table: its pointing of the selected signal if it has one, else of a
// detection rather than a control, else the latest.
function showPlace(p) {
  const rank = (t) => (t.family === state.family ? 0 : POINTING_KINDS[t.family] ? 2 : 1);
  const [best] = [...p.pointings].sort((a, b) => rank(a) - rank(b) || b.date.localeCompare(a.date));
  const t = viewports.lab?.target(best.id);
  if (!t) return;
  viewports.lab.choose(t, 35);
  viewports.lab.canvas.scrollIntoView({ block: 'nearest' });
}

// What a real family's loaded slices span, for the map's "Data from" line: every observing
// session, not just the one its beacon marks. null when one session (the beacon's label says it).
export function dataSource(id) {
  if (familyById[id]?.source) return familyById[id].source;
  const dated = state.slices.filter((s) => s.family === id && Number.isFinite(s.startMjd));
  const byDate = sessions(dated).map((g) => mjdDate(Math.min(...g.map((s) => s.startMjd))));
  if (byDate.length < 2) return null;
  const scans = groups(dated, SCAN_GAP_DAYS).length;
  // More dates than fit over the map: the table under it lists them all, place by place.
  if (byDate.length > 3) return `Data from ${familyById[id].label}: ${scans} scans in ${byDate.length} observing sessions, ${byDate[0].slice(0, 4)} to ${byDate.at(-1).slice(0, 4)}`;
  return `Data from ${familyById[id].label} · ${byDate.slice(0, -1).join(', ')} and ${byDate.at(-1)}: ${scans} scans in ${byDate.length} observing sessions`;
}

// A work unit trains on synthetic tones and tests on every family of its spec, the loaded real
// ones too.
export function unitDataSource() {
  const dates = [...new Set(specSlices(state.slices).filter((s) => Number.isFinite(s.startMjd)).map((s) => mjdDate(s.startMjd)))].sort();
  const real = dates.length ? `, with real data from ${dates.slice(0, -1).join(', ')}${dates.length > 1 ? ' and ' : ''}${dates.at(-1)}` : '';
  return `Trains on synthetic tones; tests on every family${real}`;
}

// The target a family's computations point at: its latest pointing (for off-source, the one the
// recovery windows come from, if loaded); for a reconstructed signal, where it came from (the
// first of the sky data's references for it); or the local marker for synthetic signals.
export function targetForFamily(id) {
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

export function startViewports() {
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
