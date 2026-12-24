// Test fixtures: synthetic micro-slices in the published format (not real data), plus a loader
// for the real slices committed in web/data/slices.
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { canonicalOrder, parseSlice } from '../web/js/slices.js';

export const ROWS = 16;
export const WIDTH = 256;

export function sliceBytes(valueAt) {
  const view = new DataView(new ArrayBuffer(ROWS * WIDTH * 4));
  for (let i = 0; i < ROWS * WIDTH; i++) view.setFloat32(i * 4, valueAt(i), true);
  return view.buffer;
}

// A drifting line on a deterministic background, so every channel offset gives a different window.
export const lineSlice = (drift, seed = 1) =>
  sliceBytes((i) => {
    const t = Math.floor(i / WIDTH);
    const c = i % WIDTH;
    const line = Math.abs(c - (WIDTH / 2 - drift * (ROWS / 2 - t))) < 1 ? 40 : 0;
    return line + Math.sin(i * 0.37 * seed) + ((i * seed) % 7) / 7;
  });

export const sha256 = (buffer) => createHash('sha256').update(new Uint8Array(buffer)).digest('hex');

const PUBLISHED = fileURLToPath(new URL('../web/data/slices/', import.meta.url));

// The slices this site publishes, loaded and verified the way the Live Lab loads them.
export async function publishedSlices() {
  const manifest = JSON.parse(readFileSync(join(PUBLISHED, 'index.json'), 'utf8'));
  const slices = await Promise.all(
    manifest.slices.map((e) => {
      const bytes = readFileSync(join(PUBLISHED, e.file));
      return parseSlice(e, bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
    }),
  );
  return canonicalOrder(slices);
}

export function entry({ id, family = 'voyager', group = 'carrier', file = `${id}.bin`, digest, observationFile = 'obs-a.h5', tstart = 57650.78, drift = 2.4 }) {
  return {
    id,
    family,
    group,
    file,
    dtype: 'float32-le',
    shape: [ROWS, WIDTH],
    ...(digest === undefined ? {} : { sha256: digest }),
    source: { file: observationFile, tstart_mjd: tstart, foff_hz: -2.7939677238464355, tsamp_s: 18.253611008, drift_channels_per_step: drift, snr: 50 },
  };
}

// Write a manifest plus .bin files to a temporary folder; returns the file paths.
export function writeSliceFolder(slices) {
  const dir = mkdtempSync(join(tmpdir(), 'eiathome-slices-'));
  const manifest = { format: 'eiathome-slices', version: 1, slices: [] };
  const paths = [];
  slices.forEach(({ meta, bytes }, i) => {
    const file = `slice-${i}.bin`;
    writeFileSync(join(dir, file), new Uint8Array(bytes));
    manifest.slices.push({ ...entry(meta), file, sha256: sha256(bytes) });
    paths.push(join(dir, file));
  });
  writeFileSync(join(dir, 'index.json'), JSON.stringify(manifest));
  return [join(dir, 'index.json'), ...paths];
}

// A result card that passes validation for `unit`; `shift` nudges every metric. With
// `dataset` ({ datasetId, families }, see describeDataset), the card used those slices.
export async function makeCard(unit, { backend = 'wasm', shift = 0, started = '2026-10-26T00:00:00.000Z', dataset = null } = {}) {
  const { workUnitConfig, ROSETTA_CORPUS, RESULT_CARD_VERSION, SPEC, APP_VERSION } = await import('../web/js/workunits.js');
  const { parameterCount } = await import('../web/js/models.js');
  const config = workUnitConfig(unit);
  const families = [...(dataset?.families ?? []), 'tone', 'pulsed', 'sweep', 'rosetta', 'randfsk', 'noise'];
  const gain = (base) => ({ persistence: -0.5 + shift, linear: 0.2 + shift, gru: base + shift });
  return {
    format: 'eiathome-result',
    version: RESULT_CARD_VERSION,
    spec: SPEC,
    unit,
    config,
    app: APP_VERSION,
    tfjs: '4.22.0',
    backend,
    parameters: parameterCount('gru', config.hidden),
    families,
    inputs: { rosetta_corpus: { id: ROSETTA_CORPUS.id, sha256: ROSETTA_CORPUS.sha256 }, slices: dataset ? { dataset_id: dataset.datasetId, slices: [] } : null },
    started,
    seconds: 20.4,
    metrics: {
      prediction_gain: Object.fromEntries(families.map((f) => [f, gain(f === 'tone' ? 0.4 : 0)])),
      gru_gain_frames_shuffled: Object.fromEntries(families.map((f) => [f, -0.1 + shift])),
      final_train_loss: 0.72 + shift,
      drift_probe: { r2_synthetic: 0.76 + shift, mae_hz_per_s_synthetic: 0.12, untrained_r2_synthetic: 0.2, untrained_mae_hz_per_s_synthetic: 0.3 },
    },
  };
}
