// The whole-sky map in the corner of the Observatory viewport: every place there is data from,
// those in use lit, and where the view beside it is looking.
//
// The projection is Hammer's, which shows the whole sky at once with every area true, in
// equatorial coordinates: north up, east to the left, 18h of right ascension in the middle, so
// the centre of the Milky Way is near the middle too. The math at the top has no DOM.

const DEG = Math.PI / 180;
const CENTRE_RA = 270;

// A unit vector's place on the map: x and y from -1 to 1, y up, inside the unit circle (the map
// is drawn twice as wide as high, which makes it an ellipse).
export function hammer(v, centreRa = CENTRE_RA) {
  let lon = Math.atan2(v[1], v[0]) - centreRa * DEG;
  lon -= 2 * Math.PI * Math.round(lon / (2 * Math.PI));
  const cosLat = Math.hypot(v[0], v[1]);
  const z = Math.sqrt(1 + cosLat * Math.cos(lon / 2));
  return [(-cosLat * Math.sin(lon / 2)) / z, v[2] / z];
}

// The unit vector at a place on the map, or null outside it.
export function unhammer(x, y, centreRa = CENTRE_RA) {
  const r2 = x * x + y * y;
  if (r2 > 1) return null;
  const z2 = 1 - r2 / 2;
  const z = Math.sqrt(z2);
  const lon = 2 * Math.atan2(-z * Math.SQRT2 * x, 2 * z2 - 1) + centreRa * DEG;
  const sinLat = Math.max(-1, Math.min(1, z * Math.SQRT2 * y));
  const cosLat = Math.sqrt(1 - sinLat * sinLat);
  return [cosLat * Math.cos(lon), cosLat * Math.sin(lon), sinLat];
}

// The outline of a camera's view on the sky: unit vectors round the edge of its canvas.
export function footprint(cam, perSide = 32) {
  const { width: w, height: h } = cam;
  const out = [];
  for (const [x0, y0, x1, y1] of [[0, 0, w, 0], [w, 0, w, h], [w, h, 0, h], [0, h, 0, 0]]) {
    for (let i = 0; i < perSide; i++) out.push(cam.unproject(x0 + ((x1 - x0) * i) / perSide, y0 + ((y1 - y0) * i) / perSide));
  }
  return [...out, out[0]];
}

// Lengths on the sky people can picture, for the map's scale bar.
const LENGTHS = [
  [20, '20°', 'a hand span at arm’s length'],
  [10, '10°', 'a fist at arm’s length'],
  [5, '5°', 'three fingers at arm’s length'],
  [1, '1°', 'a little finger at arm’s length'],
  [0.5, '30′', 'the width of the full Moon'],
  [0.25, '15′', 'half the width of the full Moon'],
  [0.1, '6′', 'a fifth of the width of the full Moon'],
];

// The longest of them that fits in maxPx: { px, angle, like }.
export function scaleBar(pxPerDeg, maxPx = 150) {
  const [deg, angle, like] = LENGTHS.find(([d]) => d * pxPerDeg <= maxPx) ?? LENGTHS.at(-1);
  return { px: deg * pxPerDeg, angle, like };
}

const STYLE = {
  sky: '#070d1c',
  edge: 'rgba(170, 195, 240, 0.45)',
  grid: 'rgba(120, 150, 210, 0.2)',
  star: 'rgba(225, 235, 255, 0.75)',
  place: 'rgba(188, 200, 222, 0.75)',
  using: '#5cc8ff',
  view: '#ffffff',
};

// host: { pickable(): the targets to show, using: Set of target ids, selected, onPick(target),
// onPoint(vector), tip(target or null, x, y, element) }
export class SkyLocator {
  constructor(canvas, host) {
    this.canvas = canvas;
    this.host = host;
    this.ctx = canvas.getContext('2d');
    this.base = null; // the sky behind the dots, drawn once per size
    canvas.addEventListener('pointermove', (e) => {
      const t = this.pick(e.offsetX, e.offsetY);
      canvas.style.cursor = t || this.at(e.offsetX, e.offsetY) ? 'pointer' : 'default';
      host.tip(t, e.offsetX, e.offsetY, canvas);
    });
    canvas.addEventListener('pointerleave', () => host.tip(null));
    canvas.addEventListener('click', (e) => {
      const t = this.pick(e.offsetX, e.offsetY);
      const v = this.at(e.offsetX, e.offsetY);
      if (t) host.onPick(t);
      else if (v) host.onPoint(v);
    });
  }

  // The map's ellipse, inset for its outline: centre and half-axes, in CSS pixels.
  frame() {
    const [w, h] = [this.canvas.clientWidth, this.canvas.clientHeight];
    return { w, h, cx: w / 2, cy: h / 2, rx: w / 2 - 2, ry: h / 2 - 2 };
  }

  place(v) {
    const { cx, cy, rx, ry } = this.frame();
    const [x, y] = hammer(v);
    return [cx + x * rx, cy - y * ry];
  }

  at(px, py) {
    const { cx, cy, rx, ry } = this.frame();
    return unhammer((px - cx) / rx, (cy - py) / ry);
  }

  // The target nearest a point, within 14 pixels. Targets at the same place tie: one in use wins.
  pick(px, py) {
    let best = null;
    let bestD = 14;
    for (const t of this.host.pickable()) {
      const p = this.place(t.v);
      const d = Math.hypot(p[0] - px, p[1] - py) - (this.host.using.has(t.id) ? 0.5 : 0);
      if (d < bestD) [best, bestD] = [t, d];
    }
    return best;
  }

  // The sky itself: its outline, the Milky Way, the brightest stars and a few grid lines.
  drawBase(sky, dpr) {
    const { w, h, cx, cy, rx, ry } = this.frame();
    const base = document.createElement('canvas');
    [base.width, base.height] = [Math.round(w * dpr), Math.round(h * dpr)];
    const ctx = base.getContext('2d');
    ctx.scale(dpr, dpr);
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx, ry, 0, 0, 2 * Math.PI);
    ctx.fillStyle = STYLE.sky;
    ctx.fill();
    ctx.save();
    ctx.clip();
    ctx.globalCompositeOperation = 'lighter';
    for (const m of sky.milky) {
      const [x, y] = this.place(m.v);
      const r = (m.w * ry) / 75;
      const glow = ctx.createRadialGradient(x, y, 0, x, y, r);
      glow.addColorStop(0, `rgba(150, 172, 235, ${0.2 * m.i})`);
      glow.addColorStop(1, 'rgba(150, 172, 235, 0)');
      ctx.fillStyle = glow;
      ctx.fillRect(x - r, y - r, 2 * r, 2 * r);
    }
    ctx.globalCompositeOperation = 'source-over';
    ctx.strokeStyle = STYLE.grid;
    ctx.beginPath();
    for (const dec of [-45, 0, 45]) this.path(ctx, Array.from({ length: 121 }, (_, i) => polar(CENTRE_RA - 179.9 + (i * 359.8) / 120, dec)));
    for (const ra of [90, 180, 270, 360]) this.path(ctx, Array.from({ length: 61 }, (_, i) => polar(CENTRE_RA + ra - 180, -90 + 3 * i)));
    ctx.stroke();
    ctx.fillStyle = STYLE.star;
    for (let i = 0; i < sky.count && sky.mags[i] < 2.4; i++) {
      const [x, y] = this.place([sky.vecs[i * 3], sky.vecs[i * 3 + 1], sky.vecs[i * 3 + 2]]);
      const r = Math.max(0.35, 0.95 - 0.25 * sky.mags[i]);
      ctx.beginPath();
      ctx.arc(x, y, r, 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.restore();
    ctx.strokeStyle = STYLE.edge;
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx, ry, 0, 0, 2 * Math.PI);
    ctx.stroke();
    this.base = { canvas: base, w, h, dpr };

    // One cell per 2 pixels, with the direction it looks in, to shade the view's part of the sky.
    const [cols, rows] = [Math.ceil(w / 2), Math.ceil(h / 2)];
    const mask = document.createElement('canvas');
    [mask.width, mask.height] = [cols, rows];
    const cells = Array.from({ length: cols * rows }, (_, i) => this.at(((i % cols) + 0.5) * 2, (Math.floor(i / cols) + 0.5) * 2));
    this.mask = { canvas: mask, cells, image: new ImageData(cols, rows) };
  }

  // Shades the part of the sky the view shows: a wide one reaches round the edge of this map,
  // where an outline alone wouldn't say which side is in it.
  shadeView(ctx, cam) {
    const { canvas, cells, image } = this.mask;
    const view = [...cam.center, cam.fov, cam.width, cam.height].join();
    if (this.mask.view !== view) { // it stays put for most of a computation's frames
      this.mask.view = view;
      cells.forEach((v, i) => {
        const p = v && cam.project(v);
        const seen = p && p[0] >= 0 && p[1] >= 0 && p[0] <= cam.width && p[1] <= cam.height;
        image.data.set([190, 212, 255, seen ? 52 : 0], i * 4);
      });
      canvas.getContext('2d').putImageData(image, 0, 0);
    }
    ctx.drawImage(canvas, 0, 0, canvas.width * 2, canvas.height * 2);
  }

  // A line of unit vectors, broken where it crosses the edge of the map to the other side.
  path(ctx, points) {
    const { rx } = this.frame();
    let prev = null;
    for (const v of points) {
      const p = this.place(v);
      if (prev && Math.abs(p[0] - prev[0]) < rx / 2) ctx.lineTo(p[0], p[1]);
      else ctx.moveTo(p[0], p[1]);
      prev = p;
    }
  }

  draw(sky, cam) {
    const { canvas, ctx } = this;
    const dpr = window.devicePixelRatio || 1;
    const [w, h] = [canvas.clientWidth, canvas.clientHeight];
    if (!w || !h) return;
    if (!this.base || this.base.w !== w || this.base.h !== h || this.base.dpr !== dpr) {
      this.drawBase(sky, dpr);
      [canvas.width, canvas.height] = [Math.round(w * dpr), Math.round(h * dpr)];
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(this.base.canvas, 0, 0);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const edge = footprint(cam);
    const [cx, cy] = this.place(cam.center);
    const reach = Math.max(...edge.map((v) => Math.hypot(this.place(v)[0] - cx, this.place(v)[1] - cy)));
    if (reach > 9) this.shadeView(ctx, cam);

    // The places: dim, then those in use, lit and larger, so the difference isn't colour alone.
    const { using, selected } = this.host;
    const shown = [];
    for (const lit of [false, true]) {
      for (const t of this.host.pickable()) {
        if (using.has(t.id) !== lit) continue;
        const [x, y] = this.place(t.v);
        ctx.beginPath();
        ctx.arc(x, y, lit ? 4.5 : 2.2, 0, 2 * Math.PI);
        if (lit) {
          ctx.fillStyle = STYLE.sky;
          ctx.fill();
          ctx.beginPath();
          ctx.arc(x, y, 3.2, 0, 2 * Math.PI);
        }
        ctx.fillStyle = lit ? STYLE.using : STYLE.place;
        ctx.fill();
        shown.push(`${t.id} ${Math.round(x)} ${Math.round(y)}${lit ? ' using' : ''}`);
      }
    }
    canvas.dataset.places = shown.join(';'); // for tests, as the main map's beacons

    // Where the view is: its outline, or a ring round it once that's too small to see.
    ctx.strokeStyle = STYLE.view;
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    if (reach > 9) this.path(ctx, edge);
    else {
      ctx.arc(cx, cy, 8, 0, 2 * Math.PI);
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        ctx.moveTo(cx + 8 * dx, cy + 8 * dy);
        ctx.lineTo(cx + 13 * dx, cy + 13 * dy);
      }
    }
    ctx.stroke();
    canvas.dataset.view = reach > 9 ? 'outline' : 'ring';
    if (selected && selected.kind !== 'local' && reach > 9) {
      const [x, y] = this.place(selected.v);
      ctx.beginPath();
      ctx.arc(x, y, 6.5, 0, 2 * Math.PI);
      ctx.stroke();
    }
  }
}

const polar = (raDeg, decDeg) => [Math.cos(decDeg * DEG) * Math.cos(raDeg * DEG), Math.cos(decDeg * DEG) * Math.sin(raDeg * DEG), Math.sin(decDeg * DEG)];
