// Community results: validation of submitted result cards, and replication summaries.
// Used by tools/ingest_result.mjs (in a GitHub Action) and by the Live Lab's Work units tab.

import { UNKNOWN_FIELDS, isIsoDate, isVersion, sameJSON, unknownFields } from './cards.js';
import { isMergeCard, validateMergeCard } from './merge.js';
import { parameterCount } from './models.js';
import { isRecoverySpec, validateRecoveryCard } from './recovery.js';
import { REAL_FAMILIES } from './signals.js';
import { MAX_UNIT, RESULT_CARD_VERSION, ROSETTA_CORPUS, SPEC, SPEC_FAMILIES, workUnitConfig } from './workunits.js';

export const RESULTS_FORMAT = 'eiathome-community-results';
export const MAX_CARD_BYTES = 16 * 1024;
// Two runs of the same unit agree when every metric is within this absolute tolerance.
// Different backends (WebAssembly, WebGPU, WebGL) take different floating-point paths. The same
// tolerance decides whether a Track A card matches the ingestion's recomputation of its unit.
export const AGREEMENT_TOLERANCE = 0.02;
const BACKENDS = ['wasm', 'webgpu', 'webgl', 'cpu'];
// Bounds a metric can't cross whatever the data: a gain or an R² is 1 minus a ratio that's never
// negative; errors, spreads and losses are never negative.
const atMostOne = (v) => Number.isFinite(v) && v <= 1;
const notNegative = (v) => Number.isFinite(v) && v >= 0;
const orNull = (check) => (v) => v === null || check(v);
const isId = (v) => typeof v === 'string' && /^[\w.-]{1,200}$/.test(v);
const isGroup = (v) => typeof v === 'string' && /^[a-z0-9 ]{1,30}$/.test(v);

// GitHub refuses longer request URLs ("Whoa there! Your request URL is too long"): 8,180
// characters worked and 8,280 didn't. Stay well below, with room for a sign-in redirect.
export const MAX_ISSUE_URL = 7500;
const ISSUE_INTRO = 'Result card from the EI@Home Live Lab.';
// No backticks in the comment: extractCard reads the first json block.
const PASTE_BODY = `${ISSUE_INTRO}\n\n<!-- This card was too long to fill in automatically, so the Live Lab copied it to your clipboard. Paste it on the empty line of the json block below, then submit. -->\n\n\`\`\`json\n\n\`\`\`\n`;

// The text a card is submitted as, in the issue link or pasted into the issue: compact JSON.
// Pretty-printing adds about 40%, enough to push a card past MAX_CARD_BYTES or the link limit.
export const submissionText = (card) => JSON.stringify(card);

// A link that opens a new result issue in repo, with the card's submission text in the body.
// prefilled is false when that's too long for a link: the body then has an empty json block to
// paste the submission text into. It applies no label: ingestion finds result issues by title,
// and labels them itself once they're recorded or rejected (tools/ingest_issues.mjs).
export function issueLink(card, repo) {
  const title = `Work unit result: ${card.spec} #${card.unit}`;
  const link = (body) => `${repo}/issues/new?${new URLSearchParams({ title, body })}`;
  const url = link(`${ISSUE_INTRO}\n\n\`\`\`json\n${submissionText(card)}\n\`\`\`\n`);
  return url.length <= MAX_ISSUE_URL ? { url, prefilled: true } : { url: link(PASTE_BODY), prefilled: false };
}

// The first ```json block of an issue body, parsed. Throws a readable error otherwise.
export function extractCard(body) {
  const match = /```json\s*([\s\S]*?)```/.exec(String(body ?? ''));
  if (!match) throw new Error('No ```json block with a result card was found.');
  if (new TextEncoder().encode(match[1]).length > MAX_CARD_BYTES) throw new Error(`The result card is larger than ${MAX_CARD_BYTES / 1024} KB.`);
  try {
    return JSON.parse(match[1]);
  } catch {
    throw new Error("The result card isn't valid JSON.");
  }
}

// The dataset a card used: its slices' dataset id, or null for synthetic data only. Runs of a
// unit are compared only within one dataset.
export const cardDataset = (card) => card?.inputs?.slices?.dataset_id ?? null;

// Recovery units (recovery.js, any of its specs) are checked by recomputation and combined, not replicated.
export const isRecoveryCard = (card) => isRecoverySpec(card?.spec);

// Track A units (workunits.js): recomputed at ingestion, then replicated.
export const isLabCard = (card) => card?.spec === SPEC;

const PROBE_CHECKS = {
  r2_synthetic: atMostOne, mae_hz_per_s_synthetic: notNegative, untrained_r2_synthetic: atMostOne, untrained_mae_hz_per_s_synthetic: notNegative,
};
const READOUT_CHECKS = {
  measured_hz_per_s: Number.isFinite, readout_hz_per_s: Number.isFinite, readout_sd: notNegative, untrained_readout_hz_per_s: Number.isFinite,
};
const plain = (keys) => Object.fromEntries(keys.map((k) => [k, null]));

// The fields of a track-a/v0 card on these families. config is compared whole.
const labShape = (families) => ({
  ...plain(['format', 'version', 'spec', 'unit', 'app', 'tfjs', 'backend', 'parameters', 'started', 'seconds']),
  config: undefined,
  families: [null],
  inputs: { rosetta_corpus: plain(['id', 'sha256']), slices: { dataset_id: null, slices: [null] } },
  metrics: {
    prediction_gain: Object.fromEntries(families.map((f) => [f, plain(['persistence', 'linear', 'gru'])])),
    gru_gain_frames_shuffled: plain(families),
    final_train_loss: null,
    drift_probe: { ...plain(Object.keys(PROBE_CHECKS)), voyager: [plain(['group', ...Object.keys(READOUT_CHECKS)])] },
  },
});

// Checks a card against its spec. Returns a list of problems (empty means valid). This checks the
// card's form and what is possible, not its numbers: see verifyLabCard and verifyRecoveryCard.
// published: the slices this site publishes, as { datasetId, families } (see describeDataset
// in slices.js), or null if none.
export function validateCard(card, { published = null } = {}) {
  const errors = [];
  const fail = (message) => errors.push(message);
  if (!card || typeof card !== 'object' || Array.isArray(card)) return ['The card is not a JSON object.'];
  if (isRecoveryCard(card)) return validateRecoveryCard(card);
  if (isMergeCard(card)) return validateMergeCard(card);
  if (card.format !== 'eiathome-result') fail('`format` must be "eiathome-result".');
  if (card.version !== RESULT_CARD_VERSION) fail(`\`version\` must be ${RESULT_CARD_VERSION}. Re-run the unit in the current Live Lab.`);
  if (card.spec !== SPEC) fail(`\`spec\` must be "${SPEC}".`);
  if (!Number.isInteger(card.unit) || card.unit < 0 || card.unit > MAX_UNIT) fail(`\`unit\` must be a whole number from 0 to ${MAX_UNIT}.`);
  else if (JSON.stringify(card.config) !== JSON.stringify(workUnitConfig(card.unit))) fail("`config` doesn't match the spec for this unit.");

  const corpus = card.inputs?.rosetta_corpus;
  if (corpus?.id !== ROSETTA_CORPUS.id || corpus?.sha256 !== ROSETTA_CORPUS.sha256) fail("The Rosetta corpus doesn't match the spec.");
  const slices = card.inputs?.slices;
  const usedPublished = slices != null && published != null && slices.dataset_id === published.datasetId;
  if (slices != null) {
    if (typeof slices.dataset_id !== 'string' || !Array.isArray(slices.slices) || !slices.slices.every(isId)) {
      fail('`inputs.slices` needs the dataset id and the list of slice ids.');
    }
    if (!published) fail('The card used real-data slices, but this site publishes none, so nobody could replicate it.');
    else if (!usedPublished) fail("The card used real-data slices that aren't the ones this site publishes, so nobody could replicate it.");
  }

  if (!BACKENDS.includes(card.backend)) fail(`\`backend\` must be one of ${BACKENDS.join(', ')}.`);
  if (!isVersion(card.tfjs)) fail('`tfjs` must be a version like 4.22.0.');
  if (!isVersion(card.app)) fail('`app` must be a version like 0.5.0.');
  if (Number.isInteger(card.unit)) {
    const parameters = parameterCount('gru', workUnitConfig(card.unit).hidden);
    if (card.parameters !== parameters) fail(`\`parameters\` must be ${parameters}, the count for this unit's GRU.`);
  }
  if (!Number.isFinite(card.seconds) || card.seconds < 0) fail('`seconds` must be a non-negative number.');
  if (!isIsoDate(card.started)) fail('`started` must be an ISO 8601 date in UTC, like 2026-10-26T00:00:00.000Z.');

  const families = card.families;
  const expected = SPEC_FAMILIES.filter((f) => !REAL_FAMILIES.includes(f) || (usedPublished && published.families.includes(f)));
  if (!Array.isArray(families) || families.length !== expected.length || !expected.every((f) => families.includes(f))) {
    fail(`\`families\` must be exactly: ${expected.join(', ')}.`);
  }
  if (unknownFields(card, labShape(expected))) fail(UNKNOWN_FIELDS);
  const m = card.metrics;
  if (!m || typeof m !== 'object') {
    fail('`metrics` is missing.');
  } else {
    for (const f of expected) {
      const g = m.prediction_gain?.[f];
      if (!g || !['persistence', 'linear', 'gru'].every((key) => atMostOne(g[key]))) fail(`\`metrics.prediction_gain.${f}\` needs persistence, linear and gru gains: numbers, at most 1.`);
      if (!atMostOne(m.gru_gain_frames_shuffled?.[f])) fail(`\`metrics.gru_gain_frames_shuffled.${f}\` must be a gain: a number, at most 1.`);
    }
    if (!notNegative(m.final_train_loss)) fail('`metrics.final_train_loss` must be a non-negative number.');
    const probe = m.drift_probe;
    if (!probe || !Object.entries(PROBE_CHECKS).every(([key, check]) => orNull(check)(probe[key]))) {
      fail('`metrics.drift_probe` needs R² values of at most 1 and errors of at least 0 (or null).');
    }
    if (probe?.voyager !== undefined && !(Array.isArray(probe.voyager) && probe.voyager.every((v) => isGroup(v?.group) && Object.entries(READOUT_CHECKS).every(([key, check]) => orNull(check)(v[key]))))) {
      fail('`metrics.drift_probe.voyager` needs a group name and numeric readouts for each group.');
    }
  }
  return errors;
}

// Every numeric metric of a card, keyed by path, for comparing two runs.
export function metricValues(card) {
  const values = {};
  const walk = (value, path) => {
    if (Number.isFinite(value)) values[path] = value;
    else if (value && typeof value === 'object') for (const [key, inner] of Object.entries(value)) walk(inner, path ? `${path}.${key}` : key);
  };
  walk(card.metrics, '');
  return values;
}

// How far apart runs are on each metric: [{ metric, spread }], widest first. A metric some run
// lacks has an infinite spread.
export function spreads(cards) {
  const values = cards.map(metricValues);
  const keys = [...new Set(values.flatMap(Object.keys))];
  return keys
    .map((metric) => {
      const xs = values.map((v) => v[metric]);
      return { metric, spread: xs.every(Number.isFinite) ? Math.max(...xs) - Math.min(...xs) : Infinity };
    })
    .sort((a, b) => b.spread - a.spread || (a.metric < b.metric ? -1 : 1));
}

// The widest gap between two runs, over their metrics.
export const farthest = (a, b) => spreads([a, b])[0]?.spread ?? 0;

export const agree = (a, b, tolerance = AGREEMENT_TOLERANCE) => farthest(a, b) <= tolerance;

// Compares a Track A card with a recomputation of its unit (tools/track_a_unit.mjs): the same
// inputs, families and readout groups exactly, and every metric within the tolerance. Returns a
// list of problems.
export function verifyLabCard(card, recomputed) {
  const setup = (c) => ({
    spec: c.spec, unit: c.unit, config: c.config, parameters: c.parameters, inputs: c.inputs, families: [...c.families].sort(),
    groups: c.metrics.drift_probe?.voyager?.map((v) => v.group) ?? null,
  });
  if (!sameJSON(setup(card), setup(recomputed))) return ["The card's inputs, families or readout groups aren't the ones a recomputation of this unit used."];
  const apart = spreads([card, recomputed]).filter((w) => w.spread > AGREEMENT_TOLERANCE);
  if (!apart.length) return [];
  return [`A recomputation of this unit differs by more than ${AGREEMENT_TOLERANCE} on ${apart.length} metric(s), the most on \`metrics.${apart[0].metric}\`${Number.isFinite(apart[0].spread) ? ` (by ${apart[0].spread.toFixed(4)})` : ' (missing in one of them)'}.${
    card.backend === 'webgl' || card.backend === 'webgpu' ? ' A GPU can compute less precisely: try the WebAssembly backend.' : ''}`];
}

// The group a card's run is replicated within: its spec, unit and dataset.
export const unitKey = (card) => `${card.spec}#${card.unit}|${cardDataset(card) ?? 'synthetic'}`;

// The largest group of runs in which every two agree, if it's more than half of them; otherwise
// []. Agreement isn't transitive, so this is an exact search: growing a group from a run and its
// nearest neighbours can miss a majority. Of groups the same size it takes the one with the
// earliest runs. Runs are { card }, and the group keeps their order.
export function agreeingRuns(runs) {
  const agrees = runs.map((a) => runs.map((b) => a === b || agree(a.card, b.card)));
  let largest = [];
  let toBeat = Math.floor(runs.length / 2);
  // candidates: the later runs that agree with everyone in the group.
  const grow = (group, candidates) => {
    if (group.length > toBeat) {
      largest = group;
      toBeat = group.length;
    }
    // At most one run can join from any set in which no two agree, so the number of such sets that
    // hold candidates k and later limits how many of them can join.
    const sets = [];
    const limit = [];
    for (let k = candidates.length - 1; k >= 0; k--) {
      const home = sets.find((set) => set.every((i) => !agrees[i][candidates[k]]));
      if (home) home.push(candidates[k]);
      else sets.push([candidates[k]]);
      limit[k] = sets.length;
    }
    candidates.forEach((i, k) => {
      if (group.length + limit[k] > toBeat) grow([...group, i], candidates.slice(k + 1).filter((j) => agrees[i][j]));
    });
  };
  grow([], runs.map((_, i) => i));
  return largest.map((i) => runs[i]);
}

// Replication status per unit, and per-volunteer counts, for the units that are replicated
// (not recovery units). results: [{ issue, submitted_by, submitted_at, card }]
//
// Each volunteer's first run of a unit counts. A unit is replicated when at least two of those
// runs, and more than half of them, agree with each other, so one bad card can't undo a
// replicated unit. `agreeing` and `outliers` name the volunteers on each side.
export function summarize(results) {
  const byUnit = new Map();
  for (const r of results.filter((r) => !isRecoveryCard(r.card))) {
    const key = unitKey(r.card);
    if (!byUnit.has(key)) byUnit.set(key, []);
    byUnit.get(key).push(r);
  }
  const units = [...byUnit.values()].map((runs) => {
    const volunteers = [...new Set(runs.map((r) => r.submitted_by))];
    // one run per volunteer: their first submission
    const firstRuns = volunteers.map((v) => runs.find((r) => r.submitted_by === v));
    const group = agreeingRuns(firstRuns).map((r) => r.submitted_by);
    const replicated = group.length > 1;
    const status = firstRuns.length === 1 ? 'single' : replicated ? 'replicated' : 'disagree';
    const { spec, unit, config } = runs[0].card;
    return {
      spec,
      unit,
      hidden: config.hidden,
      dataset_id: cardDataset(runs[0].card),
      runs: runs.length,
      volunteers,
      backends: [...new Set(runs.map((r) => r.card.backend))].sort(),
      status,
      agreeing: replicated ? group : [],
      outliers: replicated ? volunteers.filter((v) => !group.includes(v)) : [],
      issues: runs.map((r) => r.issue),
    };
  });
  units.sort((a, b) => a.spec.localeCompare(b.spec) || a.unit - b.unit || (a.dataset_id ?? '').localeCompare(b.dataset_id ?? ''));

  const people = new Map();
  for (const u of units) {
    for (const v of u.volunteers) {
      const p = people.get(v) ?? { volunteer: v, units: 0, replicated: 0 };
      p.units += 1;
      if (u.agreeing.includes(v)) p.replicated += 1;
      people.set(v, p);
    }
  }
  const leaderboard = [...people.values()].sort((a, b) => b.units - a.units || b.replicated - a.replicated || (a.volunteer < b.volunteer ? -1 : 1));
  return { units, leaderboard };
}
