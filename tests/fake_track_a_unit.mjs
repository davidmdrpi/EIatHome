// Stands in for tools/track_a_unit.mjs in the ingestion tests (EIATHOME_TRACK_A), which would take
// about 10 seconds a card. The unit's "true" result is makeCard(unit) with no shift, or the card in
// the file EIATHOME_FAKE_CARD names. Takes the real tool's arguments, and writes what TF.js would to
// stdout first: only the last line is the card.
import { appendFileSync, readFileSync } from 'node:fs';

import { describeDataset } from '../web/js/slices.js';
import { makeCard, publishedSlices } from './fixtures.mjs';

const [unit, data, folder] = process.argv.slice(2);
if (!/^\d+$/.test(unit) || !(data === '--synthetic' || (data === '--slices' && folder))) process.exit(2);
if (process.env.EIATHOME_FAKE_LOG) {
  appendFileSync(process.env.EIATHOME_FAKE_LOG, `${JSON.stringify({ unit: Number(unit), data, token: 'GH_TOKEN' in process.env || 'GITHUB_TOKEN' in process.env })}\n`);
}
if (process.env.EIATHOME_FAKE_FAIL) process.exit(1);
const card = process.env.EIATHOME_FAKE_CARD
  ? JSON.parse(readFileSync(process.env.EIATHOME_FAKE_CARD, 'utf8'))
  : await makeCard(Number(unit), { dataset: data === '--slices' ? await describeDataset(await publishedSlices()) : null });
console.log('a notice from TensorFlow.js');
console.log(JSON.stringify(card));
