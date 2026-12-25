// The whole-sky map (web/js/skylocator.js) and the places the real data comes from (web/js/places.js).
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { bandText, moonText, places, placesSummary, skyCoverage, usingText } from '../web/js/places.js';
import { footprint, hammer, scaleBar, unhammer } from '../web/js/skylocator.js';
import { angleBetween, camera, vec } from '../web/js/skymap.js';
import { publishedSlices } from './fixtures.mjs';

const close = (a, b, eps, what) => assert.ok(Math.abs(a - b) <= eps, `${what}: ${a} against ${b}`);

test('the whole-sky projection puts 18h in the middle, north up and east left, and inverts', () => {
  assert.deepEqual(hammer(vec(270, 0)).map((x) => Math.round(x * 1e9) / 1e9 + 0), [0, 0]);
  close(hammer(vec(0, 90))[1], 1, 1e-9, 'the north pole is at the top');
  assert.ok(hammer(vec(300, 0))[0] < 0, 'east (greater right ascension) is to the left');
  for (let ra = 0; ra < 360; ra += 11) {
    for (let dec = -85; dec <= 85; dec += 10) {
      const v = vec(ra, dec);
      const [x, y] = hammer(v);
      assert.ok(Math.hypot(x, y) <= 1 + 1e-12, 'inside the ellipse');
      close(angleBetween(v, unhammer(x, y)), 0, 1e-6, `${ra}, ${dec} comes back`);
    }
  }
  assert.equal(unhammer(0.9, 0.9), null, 'outside the map');
});

test('equal areas of sky take equal areas of the map', () => {
  // A small square of sky, by the shoelace formula, at the centre and near the edge.
  const area = (ra, dec) => {
    const d = 0.5;
    const w = d / Math.cos((dec * Math.PI) / 180);
    const p = [[ra - w, dec - d], [ra + w, dec - d], [ra + w, dec + d], [ra - w, dec + d]].map(([a, b]) => hammer(vec(a, b)));
    return Math.abs(p.reduce((s, [x, y], i) => s + x * p[(i + 1) % 4][1] - p[(i + 1) % 4][0] * y, 0)) / 2;
  };
  for (const [ra, dec] of [[270, 60], [110, -30], [180, 10], [20, -70]]) close(area(ra, dec) / area(270, 0), 1, 0.01, `${ra}, ${dec}`);
});

test('the view on the whole-sky map is the edge of what the main map shows', () => {
  const cam = camera(vec(258, 12), 10, 800, 400);
  const edge = footprint(cam);
  assert.deepEqual(edge[0], edge.at(-1), 'closed');
  for (const v of edge) {
    const [x, y] = cam.project(v);
    const onEdge = Math.min(Math.abs(x), Math.abs(y), Math.abs(x - 800), Math.abs(y - 400));
    assert.ok(onEdge < 1e-6, `${x}, ${y}`);
  }
});

test('the scale bar fits, and says what is as long', () => {
  assert.deepEqual(scaleBar(170), { px: 85, angle: '30′', like: 'the width of the full Moon' });
  assert.equal(scaleBar(5.2).angle, '20°');
  for (let fov = 0.5; fov <= 120; fov *= 1.3) {
    const { px } = scaleBar(camera(vec(0, 0), fov, 1200, 340).pxPerDeg);
    assert.ok(px >= 25 && px <= 150, `${px} px at ${fov}°`);
  }
});

test('the places: every located slice in one of them, named, with where and when', async () => {
  const slices = await publishedSlices();
  const list = places(slices);
  assert.equal(list.length, 22);
  assert.equal(list.reduce((n, p) => n + p.samples, 0), slices.length, 'every slice is counted once');
  const by = Object.fromEntries(list.map((p) => [p.name, p]));
  const voyager = by['Voyager 1'];
  assert.deepEqual([voyager.dates, voyager.what, voyager.beams.length], [['2016-09-19', '2020-07-16'], '≈150 AU from the Sun', 2], 'one place that moved, at its latest distance');
  assert.ok(by['Empty sky, 1.0° north of Voyager 1'], 'the off-source positions are places of their own');
  assert.equal(by['Tau Ceti (0.5° north)'].what, 'Empty sky, 0.5° north of Tau Ceti');
  assert.equal(by['Tau Ceti'], undefined, 'no scan of the star itself');
  assert.equal(bandText(by['61 Cygni'].mhz), '1.14–2.28 GHz');
  assert.equal(bandText(by['Proxima Centauri'].mhz), '0.98 GHz');
});

test('how much sky the beams took in, in full Moons', async () => {
  const one = { beams: [{ key: 'a', arcmin: 31.08 }] };
  close(skyCoverage([one]).moons, 1, 1e-9, 'a beam as wide as the Moon');
  assert.equal(moonText(1), 'about the area of the full Moon');
  assert.equal(moonText(0.5), 'about half the area of the full Moon');
  assert.equal(moonText(0.31), 'about a third of the area of the full Moon');
  assert.equal(moonText(0.01), 'under a twentieth of the area of the full Moon');
  assert.equal(moonText(3.2), 'about 3 times the area of the full Moon');
  assert.equal(placesSummary(places(await publishedSlices())), 'Where the real data comes from: 22 places. Together the telescope beams covered about the area of the full Moon.');
  assert.equal(placesSummary([]), '');
});

test('the line under the whole-sky map says where the data in use comes from', async () => {
  const list = places(await publishedSlices());
  assert.equal(usingText(['stars'], list), 'SETI targets: data from 15 of 22 places');
  assert.equal(usingText(['voyager', 'offsource'], list), 'Voyager 1 and Off-source: data from 4 of 22 places');
  assert.equal(usingText(['tone'], list), 'Drifting tone: made in this browser, so it has no place on the sky');
  assert.match(usingText(['wow'], list), /one of these two fields/);
  assert.equal(usingText(['voyager'], []), 'Voyager 1: the loaded data doesn’t say where the telescope pointed');
});
