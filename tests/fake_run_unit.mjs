// Stands in for tools/run_unit.mjs in the ingestion tests (EIATHOME_RUN_UNIT), which would take 10
// to 50 seconds a card. The unit's "true" result is the fixture card with no shift, or the card in
// the file EIATHOME_FAKE_CARD names. Takes the real tool's arguments, and writes what TF.js would to
// stdout first: only the last line is the card.
import { appendFileSync, readFileSync } from 'node:fs';

import { MERGE_SPEC, MERGE_SPEC_V1 } from '../web/js/merge.js';
import { describeDataset } from '../web/js/slices.js';
import { SPEC } from '../web/js/workunits.js';
import { makeCard, makeMergeCard, makeMergeCardV1, publishedSlices } from './fixtures.mjs';

const [spec, number, data, folder] = process.argv.slice(2);
const unit = Number(number);
const makers = {
  [SPEC]: async () => makeCard(unit, { dataset: data === '--slices' ? await describeDataset(await publishedSlices()) : null }),
  [MERGE_SPEC]: () => makeMergeCard(unit),
  [MERGE_SPEC_V1]: () => makeMergeCardV1(unit),
};
const asked = spec === SPEC ? data === '--synthetic' || (data === '--slices' && folder) : data === undefined;
if (!Object.hasOwn(makers, spec) || !/^\d+$/.test(number) || !asked) process.exit(2);
if (process.env.EIATHOME_FAKE_LOG) {
  appendFileSync(process.env.EIATHOME_FAKE_LOG, `${JSON.stringify({ spec, unit, data, token: 'GH_TOKEN' in process.env || 'GITHUB_TOKEN' in process.env })}\n`);
}
if (process.env.EIATHOME_FAKE_FAIL) process.exit(1);
const card = process.env.EIATHOME_FAKE_CARD ? JSON.parse(readFileSync(process.env.EIATHOME_FAKE_CARD, 'utf8')) : await makers[spec]();
console.log('a notice from TensorFlow.js');
console.log(JSON.stringify(card));
