#!/usr/bin/env node
// Runs recovery work units (web/js/recovery.js) on the published windows, outside a browser.
//
//   node tools/recovery_unit.mjs 12             # unit 12's results
//   node tools/recovery_unit.mjs 12 --details   # and each dealt window's spec and scores
//   node tools/recovery_unit.mjs 0 999          # units 0 to 999, their counts added up
//   node tools/recovery_unit.mjs 12 --spec recovery/v0   # under an earlier spec
//
// tests/test_recovery_browser.py uses --details to check the Python port against this.

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { RECOVERY_SPEC, combine, isRecoverySpec, parseRecoveryWindows, runRecoveryUnit } from '../web/js/recovery.js';

const args = process.argv.slice(2);
const details = args.includes('--details');
const spec = args.includes('--spec') ? args[args.indexOf('--spec') + 1] : RECOVERY_SPEC;
const [first, last = first] = args.filter((a, i) => !a.startsWith('--') && args[i - 1] !== '--spec').map(Number);
if (!Number.isInteger(first) || !Number.isInteger(last) || last < first || !isRecoverySpec(spec)) {
  console.error('Usage: node tools/recovery_unit.mjs <first unit> [<last unit>] [--details] [--spec recovery/v1]');
  process.exit(2);
}

const bytes = readFileSync(fileURLToPath(new URL('../web/data/recovery/test.i8', import.meta.url)));
const data = await parseRecoveryWindows(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));

if (first === last) {
  const { results, key, scores } = runRecoveryUnit(first, data, { spec });
  const out = details ? { spec, unit: first, results, key, scores: Object.fromEntries(Object.entries(scores).map(([k, v]) => [k, [...v]])) } : { spec, unit: first, results };
  console.log(JSON.stringify(out));
} else {
  const cards = [];
  for (let unit = first; unit <= last; unit++) cards.push({ spec, unit, results: runRecoveryUnit(unit, data, { spec }).results });
  console.log(JSON.stringify({ spec, first, last, ...combine(cards, spec) }));
}
