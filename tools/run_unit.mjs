#!/usr/bin/env node
// Runs one Track A or merge work unit in Node, with the Live Lab's own engine
// (web/js/engine.worker.js) and its vendored TensorFlow.js on the WebAssembly backend, and prints
// its result card as JSON on the last line. It needs no install and no browser, and gives the
// metrics Chromium gives. A Track A unit takes about 10 to 25 seconds, by its hidden size, and a
// merge unit about 50.
//
//   node tools/run_unit.mjs track-a/v0 12                     # on the published slices
//   node tools/run_unit.mjs track-a/v0 12 --slices <folder>   # on the slices of this folder's index.json
//   node tools/run_unit.mjs track-a/v0 12 --synthetic         # on synthetic signals only, as a card with no slices
//   node tools/run_unit.mjs trackb-merge/v1 12                # or trackb-merge/v0; merge units read no slices
//
// tools/ingest_result.mjs runs this for every Track A and merge card submitted, and records the
// card only if its metrics match.

import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { MERGE_SPEC, MERGE_SPEC_V1, v0Card } from '../web/js/merge.js';
import { parseSlice } from '../web/js/slices.js';
import { MAX_UNIT, SPEC } from '../web/js/workunits.js';

const [spec, number, option, path] = process.argv.slice(2);
const unit = /^\d+$/.test(number ?? '') ? Number(number) : NaN;
const merge = spec === MERGE_SPEC || spec === MERGE_SPEC_V1;
const folder = option === '--slices' ? path : fileURLToPath(new URL('../web/data/slices/', import.meta.url));
if (!(unit <= MAX_UNIT) || !(merge ? option === undefined : spec === SPEC && folder && [undefined, '--slices', '--synthetic'].includes(option))) {
  console.error(`Usage: node tools/run_unit.mjs ${SPEC} <unit> [--slices <folder> | --synthetic]\n       node tools/run_unit.mjs ${MERGE_SPEC} | ${MERGE_SPEC_V1} <unit>`);
  process.exit(2);
}

// TensorFlow.js prints a banner and notices with console.log and console.warn. Only the card goes to stdout.
console.log = console.error;

// The engine is a web worker: give it the worker's globals, and a fetch that reads local files. The
// WebAssembly backend takes Node's branch, which expects a CommonJS module's globals.
const require = createRequire(import.meta.url);
const TFJS = new URL('../web/vendor/tfjs/', import.meta.url);
Object.assign(globalThis, { self: globalThis, require, __dirname: fileURLToPath(TFJS) });
for (const name of ['fs', 'path', 'os', 'perf_hooks']) globalThis[name] = require(`node:${name}`);
globalThis.fetch = async (url) => {
  const address = String(url?.url ?? url);
  if (!address.startsWith('file:')) throw new Error('A work unit reads local files only.');
  return new Response(readFileSync(fileURLToPath(address)), { headers: { 'content-type': address.endsWith('.wasm') ? 'application/wasm' : 'application/octet-stream' } });
};

// Resolves with the engine's next message of a type, and rejects if it reports an error.
let waiting = null;
globalThis.postMessage = (message) => {
  if (message.type === 'error') waiting?.reject(new Error(message.message));
  else if (message.type === waiting?.type) waiting.resolve(message);
};
const ask = (data, type) => new Promise((resolve, reject) => {
  waiting = { type, resolve, reject };
  self.onmessage({ data });
});

async function readSlices() {
  const manifest = JSON.parse(readFileSync(join(folder, 'index.json'), 'utf8'));
  return Promise.all(manifest.slices.map((entry) => {
    const bytes = readFileSync(join(folder, entry.file));
    return parseSlice(entry, bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
  }));
}

try {
  await import('../web/js/engine.worker.js');
  const { backend } = await ask({ type: 'init', backend: 'wasm' }, 'ready');
  if (backend !== 'wasm') throw new Error(`the WebAssembly backend didn't start (got ${backend})`);
  if (!merge && option !== '--synthetic') self.onmessage({ data: { type: 'slices', slices: await readSlices() } });
  const { card } = await (merge ? ask({ type: 'merge', unit }, 'merge-result') : ask({ type: 'workunit', unit }, 'wu-result'));
  process.stdout.write(`${JSON.stringify(spec === MERGE_SPEC ? v0Card(card) : card)}\n`, () => process.exit(0));
} catch (err) {
  console.error(`Unit ${unit} didn't run: ${err.message}`);
  process.exit(1);
}
