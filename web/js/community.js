// Community results: validation of submitted result cards, and which units they confirm.
// Used by tools/ingest_result.mjs (in a GitHub Action) and by the Live Lab's Work units tab.

import { UNKNOWN_FIELDS, isIsoDate, isVersion, sameJSON, unknownFields } from './cards.js';
import { isMergeCard, validateMergeCard } from './merge.js';
import { parameterCount } from './models.js';
import { isRecoverySpec, validateRecoveryCard } from './recovery.js';
import { REAL_FAMILIES } from './signals.js';
import { MAX_UNIT, RESULT_CARD_VERSION, ROSETTA_CORPUS, SPEC, SPEC_FAMILIES, workUnitConfig } from './workunits.js';

export const RESULTS_FORMAT = 'eiathome-community-results';
export const MAX_CARD_BYTES = 16 * 1024;
// How far a card's metric may be from the check's own run of its unit: 0.02, or 2% if that's more.
// Different backends (WebAssembly, WebGPU, WebGL) take different floating-point paths, and long
// training runs magnify that. Above 5, a merge scores worse than guessing among its 33 tokens (5.04
// bits): it has broken the model, and by how much depends on the last digits, so 10% is allowed.
// On three merge units, WebGL came within 3.8% of WebAssembly on scores above 5, and within 0.5% (and
// 0.021) on the rest.
export const AGREEMENT_TOLERANCE = 0.02;
export function tolerance(value) {
  const size = Math.abs(value);
  return size > 5 ? size * 0.1 : Math.max(AGREEMENT_TOLERANCE, size * 0.02);
}
export const TOLERANCE_TEXT = '0.02 or 2%, whichever is larger (10% for a score above 5, which is worse than guessing)';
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
// unit are grouped only within one dataset.
export const cardDataset = (card) => card?.inputs?.slices?.dataset_id ?? null;

// Recovery units (recovery.js, any of its specs) are recomputed exactly and combined.
export const isRecoveryCard = (card) => isRecoverySpec(card?.spec);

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
// card's form and what is possible, not its numbers: see verifyLabCard, verifyMergeCard and
// verifyRecoveryCard.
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
    if (!published) fail("The card used real-data slices, but this site publishes none, so it can't be run again.");
    else if (!usedPublished) fail("The card used real-data slices that aren't the ones this site publishes, so it can't be run again.");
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

// Compares a card with the check's own run of its unit (tools/run_unit.mjs): `setup` exactly, and
// every metric within its tolerance. Returns a list of problems.
function compareWithRerun(card, rerun, setup, mismatch) {
  if (!sameJSON(setup(card), setup(rerun))) return [mismatch];
  const own = metricValues(rerun);
  const apart = spreads([card, rerun]).filter((w) => !(w.spread <= tolerance(own[w.metric])));
  if (!apart.length) return [];
  return [`${apart.length} metric(s) differ from a recomputation of this unit by more than ${TOLERANCE_TEXT}, the farthest being \`metrics.${apart[0].metric}\`${Number.isFinite(apart[0].spread) ? ` (by ${apart[0].spread.toFixed(4)})` : ' (missing in one of them)'}.${
    card.backend === 'webgl' || card.backend === 'webgpu' ? ' A GPU can compute less precisely: try the WebAssembly backend.' : ''}`];
}

// A Track A card: the same inputs, families and readout groups.
export const verifyLabCard = (card, rerun) => compareWithRerun(card, rerun, (c) => ({
  spec: c.spec, unit: c.unit, config: c.config, parameters: c.parameters, inputs: c.inputs, families: [...c.families].sort(),
  groups: c.metrics.drift_probe?.voyager?.map((v) => v.group) ?? null,
}), "The card's inputs, families or readout groups aren't the ones a recomputation of this unit used.");

// A merge card, whose settings and inputs all follow from its spec and unit.
export const verifyMergeCard = (card, rerun) => compareWithRerun(card, rerun, (c) => ({
  spec: c.spec, unit: c.unit, config: c.config, parameters: c.parameters, inputs: c.inputs, targets: c.targets,
}), "The card's settings or inputs aren't the ones a recomputation of this unit used.");

// The group a card's run belongs to: its spec, unit and dataset.
export const unitKey = (card) => `${card.spec}#${card.unit}|${cardDataset(card) ?? 'synthetic'}`;

// The recorded Track A and merge units, and each volunteer's tally (recovery units are combined
// instead, in recovery.js). results: [{ issue, submitted_by, submitted_at, recomputed_within, card }]
//
// Two separate facts about a unit:
// - confirmed: the check ran it again, and the card's every metric was within its tolerance
//   (recomputed_within is the widest gap). That is what makes a result right.
// - volunteers: who submitted a run. That shows who took part and says nothing more about the
//   result: a run is the same arithmetic wherever it's done, so a card copied from someone else's
//   can't be told from an honest one.
// `first` counts the units a volunteer was the first to submit, which a copy never is.
export function summarize(results) {
  const byUnit = new Map();
  for (const r of results.filter((r) => !isRecoveryCard(r.card))) {
    const key = unitKey(r.card);
    if (!byUnit.has(key)) byUnit.set(key, []);
    byUnit.get(key).push(r);
  }
  const units = [...byUnit].map(([key, runs]) => {
    const { spec, unit, config } = runs[0].card;
    const gaps = runs.map((r) => r.recomputed_within).filter(Number.isFinite);
    return {
      key,
      spec,
      unit,
      hidden: config.hidden,
      dataset_id: cardDataset(runs[0].card),
      runs: runs.length,
      volunteers: [...new Set(runs.map((r) => r.submitted_by))],
      backends: [...new Set(runs.map((r) => r.card.backend))].sort(),
      metrics: Object.keys(metricValues(runs[0].card)).length,
      confirmed: gaps.length > 0,
      apart: gaps.length ? Math.max(...gaps) : null,
      issues: runs.map((r) => r.issue),
    };
  });
  units.sort((a, b) => a.spec.localeCompare(b.spec) || a.unit - b.unit || (a.dataset_id ?? '').localeCompare(b.dataset_id ?? ''));

  const people = new Map();
  for (const u of units) {
    for (const [i, v] of u.volunteers.entries()) {
      const p = people.get(v) ?? { volunteer: v, units: 0, first: 0 };
      p.units += 1;
      if (i === 0) p.first += 1;
      people.set(v, p);
    }
  }
  const leaderboard = [...people.values()].sort((a, b) => b.first - a.first || b.units - a.units || (a.volunteer < b.volunteer ? -1 : 1));
  return { units, leaderboard };
}
