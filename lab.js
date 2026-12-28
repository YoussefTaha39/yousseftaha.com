'use strict';
/* Draw a digit: runs the network trained by model/train.py on whatever the visitor draws. */
{
  const root = $('#reader'), pad = $('#pad'), ink = pad.getContext('2d'), wires = $('#brain'), wctx = wires.getContext('2d');
  const say = $('#read-say'), list = $('#odds'), DIGITS = 10;
  const NAVY = '#12285f', ORANGE = '#f58220', BLUE = '#1f9fd0', QUIET = '#a9c9dc';
  let model, strokes = [], pixels = new Float32Array(64), acts = null, next = 7, frame = 0, timer = 0;

  const rows = Array.from({ length: DIGITS }, (_, d) => {
    const bar = el('i'), pct = el('span', { textContent: '0%' });
    const li = el('li', {}, el('b', { textContent: d }), el('div', {}, bar), pct);
    list.append(li);
    return { li, bar, pct };
  });

  /* The network: 64 pixels, 32 hidden units, 10 digits. */
  const run = x => {
    const layer = ({ w, b }, a) => w.map((row, i) => row.reduce((s, v, j) => s + v * a[j], b[i]));
    const hidden = layer(model.layers[0], x).map(v => Math.max(0, v));
    const raw = layer(model.layers[1], hidden), top = Math.max(...raw);
    const e = raw.map(v => Math.exp(v - top)), sum = e.reduce((a, b) => a + b);
    return { hidden, odds: e.map(v => v / sum) };
  };

  /* Turn the drawing into the 8x8 format of the training set: crop, centre, draw at 32x32, then average 4x4 blocks. */
  const small = document.createElement('canvas'), sctx = small.getContext('2d', { willReadFrequently: true });
  small.width = small.height = 128;
  const shrink = () => {
    const p = strokes.flat(), xs = p.map(q => q[0]), ys = p.map(q => q[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const k = 108 / Math.max(x1 - x0, y1 - y0, .12), cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    sctx.fillStyle = '#000'; sctx.fillRect(0, 0, 128, 128);
    trace(sctx, strokes, 18, '#fff', (x, y) => [64 + (x - cx) * k, 64 + (y - cy) * k]);
    const d = sctx.getImageData(0, 0, 128, 128).data, out = new Float32Array(64);
    for (let y = 0; y < 128; y++) for (let x = 0; x < 128; x++) out[(y >> 4) * 8 + (x >> 4)] += d[(y * 128 + x) * 4] / 255 / 256;
    return out;
  };
  const trace = (c, lines, width, colour, at) => {
    c.lineWidth = width; c.lineCap = c.lineJoin = 'round'; c.strokeStyle = colour;
    lines.forEach(s => {
      c.beginPath();
      s.forEach((q, i) => c[i ? 'lineTo' : 'moveTo'](...at(...q)));
      if (s.length === 1) c.lineTo(...at(s[0][0] + .001, s[0][1]));
      c.stroke();
    });
  };

  const paintPad = () => {
    const s = pad.width;
    ink.clearRect(0, 0, s, s);
    if (strokes.length) return trace(ink, strokes, s * .075, NAVY, (x, y) => [x * s, y * s]);
    const c = s * .8 / 8, o = s * .1;
    ink.fillStyle = NAVY;
    pixels.forEach((v, i) => { ink.globalAlpha = v; ink.fillRect(o + (i % 8) * c, o + (i >> 3) * c, c + .5, c + .5); });
    ink.globalAlpha = 1;
  };

  /* Pixels, hidden units, and the wires that carried the most weight this time. */
  const paintNet = () => {
    const w = wires.width, h = wires.height, s = w / (wires.clientWidth || 1);
    wctx.clearRect(0, 0, w, h);
    if (!acts) return;
    const box = wires.getBoundingClientRect(), cell = Math.min(w * .3, h * .5) / 8, left = 2 * s, top = (h - cell * 8) / 2;
    const px = i => [left + (i % 8 + .5) * cell, top + ((i >> 3) + .5) * cell];
    const hx = w * .64, hid = i => [hx, h * (i + .5) / 32];
    const out = rows.map(r => { const b = r.li.getBoundingClientRect(); return [w, (b.top + b.height / 2 - box.top) * s]; });
    const links = [];
    model.layers[0].w.forEach((row, i) => acts.hidden[i] > 0 && row.forEach((v, j) => links.push([v * pixels[j], px(j), hid(i)])));
    const late = [];
    model.layers[1].w.forEach((row, d) => row.forEach((v, i) => late.push([v * acts.hidden[i], hid(i), out[d]])));
    [[links, 90], [late, 46]].forEach(([set, n]) => {
      set.sort((a, b) => Math.abs(b[0]) - Math.abs(a[0]));
      const max = Math.abs(set[0]?.[0]) || 1;
      set.slice(0, n).reverse().forEach(([v, a, b]) => {
        const m = (b[0] - a[0]) * .5;
        wctx.globalAlpha = .15 + .75 * Math.abs(v) / max;
        wctx.strokeStyle = v > 0 ? ORANGE : BLUE; wctx.lineWidth = (.6 + 1.9 * Math.abs(v) / max) * s;
        wctx.beginPath(); wctx.moveTo(...a); wctx.bezierCurveTo(a[0] + m, a[1], b[0] - m, b[1], ...b); wctx.stroke();
      });
    });
    wctx.globalAlpha = 1;
    pixels.forEach((v, i) => {
      const [x, y] = px(i), g = cell - 2 * s;
      wctx.fillStyle = '#fff'; wctx.fillRect(x - g / 2, y - g / 2, g, g);
      wctx.globalAlpha = Math.min(1, v); wctx.fillStyle = NAVY; wctx.fillRect(x - g / 2, y - g / 2, g, g); wctx.globalAlpha = 1;
    });
    const big = Math.max(...acts.hidden) || 1, r = Math.min(5.5 * s, h / 32 * .42);
    acts.hidden.forEach((v, i) => {
      wctx.beginPath(); wctx.arc(...hid(i), r, 0, 7);
      wctx.fillStyle = '#fff'; wctx.fill();
      wctx.globalAlpha = v / big; wctx.fillStyle = NAVY; wctx.fill(); wctx.globalAlpha = 1;
      wctx.lineWidth = 1.2 * s; wctx.strokeStyle = v > 0 ? NAVY : QUIET; wctx.stroke();
    });
  };

  const read = truth => {
    if (!model) return;
    acts = run(pixels);
    const best = acts.odds.indexOf(Math.max(...acts.odds));
    rows.forEach(({ li, bar, pct }, d) => {
      const p = acts.odds[d];
      li.classList.toggle('best', d === best);
      bar.style.width = p * 100 + '%';
      pct.textContent = p > .99 ? '99%+' : p > 0 && p < .01 ? '<1%' : Math.round(p * 100) + '%';
    });
    paintNet();
    // Wait for a pause before speaking, so a screen reader is not flooded while someone draws.
    clearTimeout(timer);
    timer = setTimeout(() => {
      const p = acts && acts.odds[best];
      if (!p) return;
      const sure = p > .9 ? `It reads a ${best}.` : p > .6 ? `Probably a ${best}.` : `Not sure. ${best} is its best guess.`;
      say.textContent = truth === undefined ? sure : `${sure} This image, which it never trained on, is labelled ${truth}.`;
    }, 180);
  };
  const clear = () => {
    strokes = []; pixels = new Float32Array(64); acts = null; clearTimeout(timer);
    rows.forEach(({ li, bar, pct }) => { li.classList.remove('best'); bar.style.width = 0; pct.textContent = '0%'; });
    say.textContent = 'Draw a digit from 0 to 9 in the box.';
    paintPad(); paintNet();
  };
  const example = () => {
    const [truth, img] = model.examples[next];
    next = (next + 3) % model.examples.length;
    strokes = []; pixels = Float32Array.from(img, v => v / 16);
    paintPad(); read(truth);
  };

  const at = e => { const b = pad.getBoundingClientRect(); return [(e.clientX - b.left) / b.width, (e.clientY - b.top) / b.height]; };
  const redraw = () => { frame = 0; if (!strokes.length) return; pixels = shrink(); paintPad(); read(); };
  let pen = null;
  pad.addEventListener('pointerdown', e => {
    if (!model || pen !== null || e.button) return;
    pen = e.pointerId; pad.setPointerCapture(pen);
    strokes.push([at(e)]); redraw();
  });
  pad.addEventListener('pointermove', e => {
    if (e.pointerId !== pen) return;
    strokes.at(-1)?.push(at(e));
    frame ||= requestAnimationFrame(redraw);
  });
  ['pointerup', 'pointercancel'].forEach(t => pad.addEventListener(t, e => { if (e.pointerId === pen) pen = null; }));
  $('#pad-clear').onclick = clear;
  $('#pad-example').onclick = example;

  const fit = () => {
    const s = Math.min(devicePixelRatio || 1, 2);
    [pad, wires].forEach(c => { c.width = Math.round(c.clientWidth * s); c.height = Math.round(c.clientHeight * s); });
    paintPad(); paintNet();
  };
  const load = async () => {
    try {
      const r = await fetch('model/digits.json?v=1');
      if (!r.ok) throw new Error(r.status);
      model = await r.json();
    } catch {
      say.textContent = 'The model did not load. Check your connection and reload the page.';
      return;
    }
    $$('button', root).forEach(b => b.disabled = false);
    $('#read-score').textContent = `${(model.right / model.total * 100).toFixed(1)}% (${model.right} of ${model.total})`;
    new ResizeObserver(fit).observe(root);
    fit(); example();
  };
  // The model is only fetched when the visitor gets near it.
  const near = new IntersectionObserver(([e]) => { if (e.isIntersecting) { near.disconnect(); load(); } }, { rootMargin: '600px' });
  near.observe(root);
}
