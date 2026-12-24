#!/usr/bin/env node
// Runs one Track A work unit in Node, with the Live Lab's own engine (web/js/engine.worker.js) and
// its vendored TensorFlow.js on the WebAssembly backend, and prints its result card as JSON on the
// last line. It needs no install and no browser. A unit takes about 10 to 25 seconds, by its
// hidden size, and gives the metrics Chromium gives.
//
//   node tools/track_a_unit.mjs 12                       # on the published slices
//   node tools/track_a_unit.mjs 12 --slices <folder>     # on the slices of this folder's index.json
//   node tools/track_a_unit.mjs 12 --synthetic           # on synthetic signals only, as a card with no slices
//
// tools/ingest_result.mjs runs this for every Track A card submitted, and records the card only if
// its metrics match.

import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { parseSlice } from '../web/js/slices.js';
import { MAX_UNIT } from '../web/js/workunits.js';

const args = process.argv.slice(2);
const unit = /^\d+$/.test(args[0] ?? '') ? Number(args[0]) : NaN;
const synthetic = args[1] === '--synthetic';
const folder = args[1] === '--slices' ? args[2] : fileURLToPath(new URL('../web/data/slices/', import.meta.url));
if (!(unit <= MAX_UNIT) || !folder || (args.length > 1 && !synthetic && args[1] !== '--slices')) {
  console.error('Usage: node tools/track_a_unit.mjs <unit> [--slices <folder> | --synthetic]');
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
  if (!synthetic) self.onmessage({ data: { type: 'slices', slices: await readSlices() } });
  const { card } = await ask({ type: 'workunit', unit }, 'wu-result');
  process.stdout.write(`${JSON.stringify(card)}\n`, () => process.exit(0));
} catch (err) {
  console.error(`Unit ${unit} didn't run: ${err.message}`);
  process.exit(1);
}
