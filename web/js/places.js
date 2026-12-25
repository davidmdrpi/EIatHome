// Where the loaded real data came from: the places the telescopes pointed, how much sky their
// beams covered, and how each is described in the table under the sky map. No DOM, so tests run
// it in Node.

import { located, pointingId } from './sample.js';
import { familyById } from './signals.js';
import { targetBeam } from './skymap.js';

const MOON_AREA = Math.PI * (0.518 / 2) ** 2; // square degrees, at its mean apparent diameter

// What to call a slice's place: its target; for Voyager's scans, Voyager 1; for an off-source
// scan, the empty patch it says it is.
export function placeName(slice) {
  const sky = slice.source.sky;
  if (sky.target) return sky.target;
  if (slice.family === 'offsource') return sky.distance_label ?? familyById.offsource.label;
  return slice.family === 'voyager' ? 'Voyager 1' : (slice.source.source_name ?? familyById[slice.family].label);
}

const sorted = (values) => [...new Set(values)].sort();

// One entry per named place, by name: { name, what, constellation, telescopes, dates, mhz:
// [lowest, highest], samples, pointings: [{ id, family, date }], beams: [{ key, arcmin }] }.
// Something that moves (Voyager 1, a comet) is one place with several beams.
export function places(slices) {
  const byName = new Map();
  for (const s of slices) {
    if (!located(s) || !familyById[s.family]) continue;
    const sky = s.source.sky;
    const name = placeName(s);
    if (!byName.has(name)) byName.set(name, { name, what: sky.distance_label && sky.distance_label !== name ? sky.distance_label : '', constellations: [], telescopes: [], dates: [], freqs: [], samples: 0, pointings: new Map(), beams: new Map() });
    const p = byName.get(name);
    const date = String(sky.epoch ?? '').slice(0, 10);
    const freq = Number(s.source.centre_freq_mhz);
    p.samples += 1;
    // Voyager 1 recedes: what's said of a place is what its latest scan says.
    if (p.dates.every((d) => d < date) && sky.distance_label && sky.distance_label !== name) p.what = sky.distance_label;
    if (sky.constellation) p.constellations.push(sky.constellation);
    if (sky.telescope) p.telescopes.push(sky.telescope);
    if (date) p.dates.push(date);
    if (Number.isFinite(freq)) p.freqs.push(freq);
    p.pointings.set(pointingId(s), { id: pointingId(s), family: s.family, date });
    // The widest beam that looked here: the lowest frequency's.
    const key = `${sky.ra_hours.toFixed(4)},${sky.dec_deg.toFixed(3)}`;
    const beam = targetBeam({ kind: 'signal', telescope: sky.telescope, freq_mhz: freq })?.arcmin ?? 0;
    p.beams.set(key, Math.max(beam, p.beams.get(key) ?? 0));
  }
  return [...byName.values()]
    .map(({ constellations, freqs, pointings, beams, ...p }) => ({
      ...p,
      constellation: sorted(constellations).join(', '),
      telescopes: sorted(p.telescopes),
      dates: sorted(p.dates),
      mhz: freqs.length ? [Math.min(...freqs), Math.max(...freqs)] : null,
      pointings: [...pointings.values()],
      beams: [...beams].map(([key, arcmin]) => ({ key, arcmin })),
    }))
    .sort((a, b) => a.name.localeCompare(b.name, 'en', { ignorePunctuation: true, numeric: true }));
}

// The sky the beams took in, at most (as if none overlapped): square degrees, and full Moons.
export function skyCoverage(list) {
  const squareDegrees = list.reduce((sum, p) => sum + p.beams.reduce((s, b) => s + Math.PI * (b.arcmin / 120) ** 2, 0), 0);
  return { squareDegrees, moons: squareDegrees / MOON_AREA };
}

const FRACTIONS = [[0.1, 'a tenth'], [0.2, 'a fifth'], [0.25, 'a quarter'], [1 / 3, 'a third'], [0.5, 'half'], [2 / 3, 'two thirds'], [0.75, 'three quarters']];

// An area in full Moons, in words: "about half the area of the full Moon".
export function moonText(moons) {
  if (moons < 0.05) return 'under a twentieth of the area of the full Moon';
  if (moons >= 1.5) return `about ${Math.round(moons)} times the area of the full Moon`;
  if (moons >= 0.875) return 'about the area of the full Moon';
  const [, word] = FRACTIONS.reduce((best, f) => (Math.abs(f[0] - moons) < Math.abs(best[0] - moons) ? f : best));
  return `about ${word} ${word === 'half' ? '' : 'of '}the area of the full Moon`;
}

export function placesSummary(list) {
  if (!list.length) return '';
  const count = list.length === 1 ? '1 place' : `${list.length} places`;
  return `Where the real data comes from: ${count}. Together the telescope beams covered ${moonText(skyCoverage(list).moons)}.`;
}

// 1.42 GHz, or 1.14–2.28 GHz for a range that differs once rounded.
export function bandText(mhz) {
  if (!mhz) return '';
  const [lo, hi] = mhz.map((f) => (f / 1000).toFixed(2));
  return lo === hi ? `${lo} GHz` : `${lo}–${hi} GHz`;
}

// The line under the whole-sky map: which places the selected signals' data comes from.
export function usingText(families, list) {
  const chosen = families.map((id) => familyById[id]).filter(Boolean);
  const label = chosen.map((f) => f.label).join(' and ');
  if (chosen.length === 1 && chosen[0].id === 'wow') return 'The Wow! signal came from one of these two fields';
  const real = chosen.filter((f) => f.real);
  if (!real.length) return `${label}: made in this browser, so it has no place on the sky`;
  const lit = list.filter((p) => p.pointings.some((t) => families.includes(t.family))).length;
  if (!lit) return `${label}: the loaded data doesn’t say where the telescope pointed`;
  return `${label}: data from ${lit} of ${list.length} places`;
}
