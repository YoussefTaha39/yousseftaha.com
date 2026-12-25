'use strict';
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const el = (tag, props = {}, ...kids) => {
  const n = Object.assign(document.createElement(tag), props);
  n.append(...kids);
  return n;
};

/* ---------- Menu and current section ---------- */
{
  const btn = $('.menu'), nav = $('#menu');
  const set = open => { nav.classList.toggle('open', open); btn.setAttribute('aria-expanded', open); };
  btn.onclick = () => set(!nav.classList.contains('open'));
  nav.addEventListener('click', e => { if (e.target.closest('a')) set(false); });
  addEventListener('keydown', e => { if (e.key === 'Escape') set(false); });
  const links = $$('#menu a[href^="#"]');
  const seen = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) links.forEach(a => a.classList.toggle('on', a.hash === '#' + e.target.id));
  }), { rootMargin: '-45% 0px -50% 0px' });
  $$('main section').forEach(s => seen.observe(s));
}

/* ---------- Hero: a small neural network (2-14-10-1, tanh, Adam) trained live ---------- */
{
  const hero = $('.hero'), cv = $('#field'), ctx = cv.getContext('2d'), read = $('#read');
  const SIZES = [2, 14, 10, 1];
  let layers, step, pts = [], W = 0, H = 0, cls = 1, budget = 0, acc = 0, visible = true, raf = 0, frame = 0, mouse = null, pattern = 0;

  const initNet = () => {
    step = 0;
    layers = SIZES.slice(1).map((n, l) => {
      const m = SIZES[l], w = new Float32Array(n * (m + 1));
      for (let i = 0; i < w.length; i++) w[i] = (Math.random() * 2 - 1) * (l === 0 ? 1.8 : 1 / Math.sqrt(m) * 1.5);
      return { n, m, w, g: new Float32Array(w.length), v1: new Float32Array(w.length), v2: new Float32Array(w.length), out: new Float32Array(n), d: new Float32Array(n) };
    });
  };
  // Returns the logit: above 0 means orange, below 0 means blue.
  const input = new Float32Array(2);
  const forward = (x, y) => {
    input[0] = x; input[1] = y;
    let a = input;
    for (let l = 0; l < layers.length; l++) {
      const { n, m, w, out } = layers[l], last = l === layers.length - 1;
      for (let i = 0, k = 0; i < n; i++) {
        let s = 0;
        for (let j = 0; j < m; j++) s += w[k++] * a[j];
        s += w[k++];
        out[i] = last ? s : Math.tanh(s);
      }
      a = out;
    }
    return a[0];
  };
  const train = () => {
    for (const L of layers) L.g.fill(0);
    let right = 0;
    for (const p of pts) {
      const z = forward(p.x, p.y), prob = 1 / (1 + Math.exp(-z));
      if ((prob > .5) === (p.c === 1)) right++;
      layers[2].d[0] = prob - p.c;
      for (let l = 2; l >= 0; l--) {
        const L = layers[l], a = l ? layers[l - 1].out : input;
        for (let i = 0, k = 0; i < L.n; i++) {
          for (let j = 0; j < L.m; j++) L.g[k++] += L.d[i] * a[j];
          L.g[k++] += L.d[i];
        }
        if (l) {
          const P = layers[l - 1];
          for (let j = 0; j < P.n; j++) {
            let s = 0;
            for (let i = 0; i < L.n; i++) s += L.d[i] * L.w[i * (L.m + 1) + j];
            P.d[j] = s * (1 - P.out[j] * P.out[j]);
          }
        }
      }
    }
    acc = right / pts.length;
    step++;
    const c1 = 1 - .9 ** step, c2 = 1 - .999 ** step, N = pts.length;
    for (const L of layers) for (let i = 0; i < L.w.length; i++) {
      const g = L.g[i] / N + 8e-4 * L.w[i];
      L.v1[i] = .9 * L.v1[i] + .1 * g;
      L.v2[i] = .999 * L.v2[i] + .001 * g * g;
      L.w[i] -= .022 * (L.v1[i] / c1) / (Math.sqrt(L.v2[i] / c2) + 1e-8);
    }
  };

  // Colour bands from blue through white to orange, like contour lines on a map.
  const BANDS = [[108, 193, 230], [146, 210, 238], [184, 227, 245], [219, 241, 250], [255, 255, 255], [255, 236, 217], [255, 217, 181], [255, 196, 142], [255, 175, 102]];
  const LUT = new Uint32Array(1024);
  for (let i = 0; i < 1024; i++) {
    const p = 1 / (1 + Math.exp(-(i - 512) / 200));
    const [r, g, b] = BANDS[Math.min(8, Math.floor(p * 9))];
    LUT[i] = 255 << 24 | b << 16 | g << 8 | r;
  }
  const GX = 72, GY = 48, grid = new Float32Array((GX + 1) * (GY + 1));
  const off = document.createElement('canvas'), octx = off.getContext('2d');
  let img, px;
  const toX = u => (u * 2 - 1) * 1.5, toY = v => (v * 2 - 1) * 1.1;

  const draw = () => {
    if (!W) return;
    for (let j = 0, k = 0; j <= GY; j++) for (let i = 0; i <= GX; i++) grid[k++] = forward(toX(i / GX), toY(j / GY));
    const w = off.width, h = off.height;
    for (let y = 0, o = 0; y < h; y++) {
      const gy = y / h * GY, j = gy | 0, fy = gy - j, r0 = j * (GX + 1), r1 = r0 + GX + 1;
      for (let x = 0; x < w; x++) {
        const gx = x / w * GX, i = gx | 0, fx = gx - i;
        const a = grid[r0 + i] + (grid[r0 + i + 1] - grid[r0 + i]) * fx;
        const b = grid[r1 + i] + (grid[r1 + i + 1] - grid[r1 + i]) * fx;
        const z = (a + (b - a) * fy) * 50 + 512;
        px[o++] = LUT[z < 0 ? 0 : z > 1023 ? 1023 : z | 0];
      }
    }
    octx.putImageData(img, 0, 0);
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(off, 0, 0, cv.width, cv.height);
    const s = cv.width / W;
    for (const p of pts) {
      ctx.beginPath();
      ctx.arc(p.u * cv.width, p.v * cv.height, (p.mine ? 9 : 6.5) * s, 0, 7);
      ctx.fillStyle = p.c ? '#f58220' : '#1f9fd0';
      ctx.fill();
      ctx.lineWidth = 2.5 * s;
      ctx.strokeStyle = p.mine ? '#12285f' : '#fff';
      ctx.stroke();
    }
  };
  const say = () => {
    if (mouse) {
      const p = 1 / (1 + Math.exp(-forward(toX(mouse.u), toY(mouse.v))));
      read.textContent = `Under your cursor: ${p > .5 ? 'orange' : 'blue'}, ${Math.round(Math.max(p, 1 - p) * 100)}%`;
    } else read.textContent = `Step ${step}, ${Math.round(acc * 100)}% of points correct`;
  };
  const loop = () => {
    raf = 0;
    if (budget <= 0 || !visible || document.hidden) return;
    for (let i = 0; i < 3; i++) train();
    budget -= 3;
    if (frame++ % 2 === 0) draw();
    if (frame % 8 === 0 || budget <= 0) say();
    raf = requestAnimationFrame(loop);
  };
  const run = n => {
    budget = Math.max(budget, n);
    if (calm) { while (budget > 0) { train(); budget--; } draw(); say(); }
    else if (!raf) raf = requestAnimationFrame(loop);
  };

  // Each pattern decides the true class of a point; starting points avoid the text and portrait.
  const PATTERNS = [
    (u, v) => u > .56 + .13 * Math.sin(v * 6 + .6),
    (u, v) => Math.hypot((u - .72) * 1.4, v - .45) < .42,
    (u, v) => (u > .5) === (v > .42),
    (u, v) => Math.sin(u * 9 + v * 2) > 0
  ];
  const seed = () => {
    const box = hero.getBoundingClientRect(), labTop = $('.lab').getBoundingClientRect().top;
    const pad = 14, avoid = $$('.hero-text > *').map(e => {
      const r = document.createRange(); r.selectNodeContents(e); return r.getBoundingClientRect();
    });
    const pr = $('.portrait').getBoundingClientRect();
    avoid.push({ left: pr.left + pr.width * .2, right: pr.right - pr.width * .15, top: pr.top, bottom: pr.bottom });
    avoid.push({ left: pr.left, right: pr.right, top: pr.top + pr.height * .35, bottom: pr.bottom });
    const want = W < 700 ? 44 : 84;
    pts = [];
    for (let t = 0; t < 4000 && pts.length < want; t++) {
      const u = .015 + Math.random() * .97, v = .02 + Math.random() * .96;
      const X = box.left + u * W, Y = box.top + v * H;
      if (Y > labTop - 14) continue;
      if (avoid.some(r => X > r.left - pad && X < r.right + pad && Y > r.top - pad && Y < r.bottom + pad)) continue;
      if (pts.some(p => Math.hypot((p.u - u) * W, (p.v - v) * H) < 30)) continue;
      pts.push({ u, v, x: toX(u), y: toY(v), c: +PATTERNS[pattern](u, v) });
    }
  };
  const size = () => {
    const w = hero.clientWidth, h = hero.clientHeight;
    if (w === W && Math.abs(h - H) < 2) return;
    const first = !W, widthChanged = w !== W;
    W = w; H = h;
    const s = Math.min(devicePixelRatio || 1, 2);
    cv.width = W * s; cv.height = H * s;
    off.width = Math.ceil(W / 2); off.height = Math.ceil(H / 2);
    img = octx.createImageData(off.width, off.height);
    px = new Uint32Array(img.data.buffer);
    if (first || widthChanged) { const mine = pts.filter(p => p.mine); seed(); pts.push(...mine); run(700); }
    draw();
  };
  const at = e => { const r = hero.getBoundingClientRect(); return { u: (e.clientX - r.left) / W, v: (e.clientY - r.top) / H }; };
  hero.addEventListener('click', e => {
    if (e.target.closest('a,button,.lab')) return;
    const { u, v } = at(e);
    pts.push({ u, v, x: toX(u), y: toY(v), c: cls, mine: true });
    draw(); run(350);
  });
  hero.addEventListener('pointermove', e => {
    if (e.pointerType !== 'mouse') return;
    mouse = e.target.closest('a,button,.lab') ? null : at(e); say();
  });
  hero.addEventListener('pointerleave', () => { mouse = null; say(); });
  $$('.pick button').forEach(b => b.onclick = () => {
    cls = +b.dataset.cls;
    $$('.pick button').forEach(x => x.setAttribute('aria-pressed', x === b));
  });
  $('#newdata').onclick = () => { pattern = (pattern + 1) % PATTERNS.length; initNet(); seed(); budget = 0; run(900); };
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; if (visible && budget > 0) run(0); }).observe(hero);
  document.addEventListener('visibilitychange', () => { if (!document.hidden && budget > 0) run(0); });
  initNet();
  (document.fonts ? document.fonts.ready : Promise.resolve()).then(() => new ResizeObserver(size).observe(hero));
}

/* ---------- Projects: list and stage ---------- */
const showProject = (() => {
  const tabs = $$('.tabs [role=tab]'), arts = $$('.stage article');
  const wide = matchMedia('(min-width: 861px)');
  const show = (id, focus) => {
    tabs.forEach(t => {
      const on = t.id === 't-' + id;
      t.setAttribute('aria-selected', on); t.tabIndex = on ? 0 : -1;
      if (on && focus) t.focus();
    });
    arts.forEach(a => a.classList.toggle('on', a.id === 'p-' + id));
  };
  const roles = () => arts.forEach(a => {
    if (wide.matches) { a.setAttribute('role', 'tabpanel'); a.setAttribute('aria-labelledby', 't-' + a.id.slice(2)); }
    else { a.removeAttribute('role'); a.removeAttribute('aria-labelledby'); }
  });
  roles(); wide.addEventListener('change', roles);
  tabs.forEach((t, i) => {
    t.onclick = () => show(t.id.slice(2));
    t.onkeydown = e => {
      const to = { ArrowDown: i + 1, ArrowUp: i - 1, Home: 0, End: tabs.length - 1 }[e.key];
      if (to === undefined) return;
      e.preventDefault();
      show(tabs[(to + tabs.length) % tabs.length].id.slice(2), true);
    };
  });
  show('vision');
  return show;
})();

/* ---------- Skills network ---------- */
{
  const SKILLS = [
    ['python', 'Python', 'i-python'], ['ml', 'Machine learning', 'i-ml'], ['cv', 'Computer vision', 'i-vision'],
    ['nlp', 'NLP and LLMs', 'i-chat'], ['sql', 'SQL databases', 'i-db'], ['web', 'Web apps', 'i-web'],
    ['azure', 'Microsoft Azure', 'i-cloud'], ['aws', 'AWS', 'i-server']
  ];
  // id, label, icon, skills used, link target
  const WORK = [
    ['vision', 'AI Vision & People Analytics', 'i-vision', 'python cv sql'],
    ['heart', 'Heart Disease Prediction', 'i-heart', 'python ml web'],
    ['diabetes', 'Diabetes Prediction', 'i-drop', 'python ml'],
    ['school', 'School Information System', 'i-school', 'python nlp sql web'],
    ['farm', 'Local Farmers Market', 'i-basket', 'python sql web'],
    ['food', 'Restaurant Ordering', 'i-dish', 'python sql'],
    ['hall', 'GU Hall Reservation', 'i-hall', 'sql web'],
    ['depi', 'Microsoft ML training, DEPI', 'i-award', 'python ml cv nlp azure'],
    ['nti', 'ML internship, NTI', 'i-award', 'python ml'],
    ['aws-de', 'AWS Data Engineering', 'i-award', 'aws']
  ];
  const net = $('#net'), svg = $('#wires'), NS = 'http://www.w3.org/2000/svg', wires = [], nodes = {};
  let held = null;
  const make = (side, id, label, icon) => {
    const b = el('button', { type: 'button', innerHTML: `<svg aria-hidden="true"><use href="#${icon}"/></svg>` }, el('span', { textContent: label }));
    b.setAttribute('aria-pressed', false);
    nodes[side + id] = b;
    b.onclick = () => { held = held === side + id ? null : side + id; light(held); announce(); };
    b.onpointerenter = e => { if (e.pointerType === 'mouse') light(side + id); };
    b.onpointerleave = e => { if (e.pointerType === 'mouse') light(held); };
    $(side === 'L' ? '#net-l' : '#net-r').append(el('li', {}, b));
  };
  SKILLS.forEach(s => make('L', s[0], s[1], s[2]));
  WORK.forEach(w => {
    make('R', w[0], w[1], w[2]);
    w[3].split(' ').forEach(s => {
      const p = document.createElementNS(NS, 'path');
      p.setAttribute('pathLength', 1);
      svg.append(p); wires.push({ p, a: 'L' + s, b: 'R' + w[0] });
    });
  });
  const light = key => {
    net.classList.toggle('act', !!key);
    const hit = new Set([key]);
    wires.forEach(w => {
      const on = !!key && (w.a === key || w.b === key);
      w.p.classList.toggle('hit', on);
      if (on) { hit.add(w.a); hit.add(w.b); }
    });
    for (const k in nodes) {
      nodes[k].classList.toggle('hit', hit.has(k));
      nodes[k].setAttribute('aria-pressed', k === held);
    }
  };
  const announce = () => {
    $('#net-say').textContent = held ? nodes[held].textContent + ': ' + wires.filter(w => w.a === held || w.b === held).map(w => nodes[w.a === held ? w.b : w.a].textContent).join(', ') : '';
  };
  const lay = () => {
    const o = net.getBoundingClientRect();
    wires.forEach(w => {
      const a = nodes[w.a].getBoundingClientRect(), b = nodes[w.b].getBoundingClientRect();
      const x1 = a.right - o.left, y1 = a.top + a.height / 2 - o.top, x2 = b.left - o.left, y2 = b.top + b.height / 2 - o.top, m = (x2 - x1) * .5;
      w.p.setAttribute('d', `M${x1} ${y1}C${x1 + m} ${y1} ${x2 - m} ${y2} ${x2} ${y2}`);
    });
  };
  new ResizeObserver(lay).observe(net);
}

/* ---------- Demo: SMOTE on sample data ---------- */
{
  const root = $('#smote'), svg = $('svg', root), btn = $('button', root), out = $('p', root), NS = 'http://www.w3.org/2000/svg';
  let s = 11; const rnd = () => (s = s * 16807 % 2147483647) / 2147483647, n = () => rnd() + rnd() + rnd() - 1.5;
  const dot = (x, y, r, fill, more = {}) => {
    const c = document.createElementNS(NS, 'circle');
    Object.entries({ cx: x, cy: y, r, fill, ...more }).forEach(([k, v]) => c.setAttribute(k, v));
    svg.append(c); return c;
  };
  const MAJ = 72, MIN = 9, rare = [];
  for (let i = 0; i < MAJ; i++) dot(230 + n() * 150, 135 + n() * 75, 6, '#1f9fd0');
  for (let i = 0; i < MIN; i++) rare.push([470 + n() * 105, 130 + n() * 72]);
  let extra = [];
  const status = () => out.textContent = extra.length
    ? `${MAJ} blue and ${MAJ} orange. Each new point sits between two real neighbours.`
    : `${MAJ} blue, only ${MIN} orange. A model could ignore the rare class.`;
  btn.onclick = () => {
    if (extra.length) { extra.forEach(c => c.remove()); extra = []; btn.textContent = 'Balance the classes'; return status(); }
    for (let i = 0; i < MAJ - MIN; i++) {
      const a = rare[i % MIN];
      const near = rare.filter(p => p !== a).sort((p, q) => Math.hypot(p[0] - a[0], p[1] - a[1]) - Math.hypot(q[0] - a[0], q[1] - a[1])).slice(0, 4);
      const b = near[rnd() * 4 | 0], t = rnd(), x = a[0] + (b[0] - a[0]) * t, y = a[1] + (b[1] - a[1]) * t;
      const c = dot(x, y, 5, '#ffc58f', { stroke: '#f58220', 'stroke-width': 1.5 });
      if (!calm) c.animate([{ transform: `translate(${a[0] - x}px,${a[1] - y}px)`, opacity: 0 }, { transform: 'none', opacity: 1 }], { duration: 500, delay: i * 14, fill: 'backwards', easing: 'ease-out' });
      extra.push(c);
    }
    btn.textContent = 'Start over'; status();
  };
  rare.forEach(p => dot(p[0], p[1], 7, '#f58220', { stroke: '#12285f', 'stroke-width': 1.5 }));
  status();
}

/* ---------- Demo: market basket ---------- */
{
  const root = $('#market'), out = $('p', root);
  const GOODS = [['Tomatoes', 'Farm A', 20], ['Dates', 'Farm B', 60], ['Mangoes', 'Farm A', 45], ['Eggs', 'Farm C', 90]].map(([name, farm, price]) => ({ name, farm, price, n: 0 }));
  const paint = () => {
    GOODS.forEach(g => { g.o.textContent = g.n; g.li.classList.toggle('has', g.n > 0); });
    const total = GOODS.reduce((t, g) => t + g.n * g.price, 0), farms = new Set(GOODS.filter(g => g.n).map(g => g.farm)).size;
    out.textContent = total ? `${total} EGP, one checkout for ${farms} ${farms > 1 ? 'farms' : 'farm'}.` : 'Your basket is empty. Add something.';
  };
  GOODS.forEach(g => {
    const b = (t, d, word) => { const x = el('button', { type: 'button', textContent: t, onclick: () => { g.n = Math.max(0, g.n + d); paint(); } }); x.setAttribute('aria-label', `${word} ${g.name}`); return x; };
    g.o = el('output', { textContent: 0 });
    g.li = el('li', {}, el('div', {}, el('b', { textContent: g.name }), el('span', { textContent: `${g.farm}, ${g.price} EGP` })), el('div', { className: 'qty' }, b('−', -1, 'Remove'), g.o, b('+', 1, 'Add')));
    $('ul', root).append(g.li);
  });
  $('.demo-bar button', root).onclick = () => { GOODS.forEach(g => g.n = 0); paint(); };
  paint();
}

/* ---------- Demo: hall booking with conflict detection ---------- */
{
  const root = $('#halls'), box = $('.slots', root), out = $('p', root), TIMES = [9, 10, 11, 12, 13, 14];
  const TAKEN = { A: [10, 11], B: [9, 13], C: [12] };
  const say = (t, bad) => { out.textContent = t; out.classList.toggle('bad', !!bad); };
  const start = 'Blue slots are taken. Pick a time.';
  box.append(el('span'), ...TIMES.map(t => el('span', { textContent: t + ':00' })));
  for (const h in TAKEN) {
    box.append(el('span', { textContent: 'Hall ' + h }));
    TIMES.forEach(t => {
      const taken = TAKEN[h].includes(t), b = el('button', { type: 'button', textContent: taken ? 'Taken' : 'Free', className: taken ? 'taken' : '' });
      const label = () => b.setAttribute('aria-label', `Hall ${h}, ${t}:00, ${b.textContent}`);
      label();
      b.onclick = () => {
        if (taken) {
          b.classList.remove('no'); void b.offsetWidth; b.classList.add('no');
          const free = TIMES.find(x => x > t && !TAKEN[h].includes(x));
          return say(`Conflict: Hall ${h} is taken at ${t}:00.` + (free ? ` Next free slot is ${free}:00.` : ''), true);
        }
        const mine = b.classList.toggle('mine');
        b.textContent = mine ? 'Yours' : 'Free'; label();
        say(mine ? `Hall ${h} booked for ${t}:00.` : `Hall ${h} at ${t}:00 is free again.`);
      };
      box.append(b);
    });
  }
  $('.demo-bar button', root).onclick = () => { $$('.mine', box).forEach(b => b.click()); say(start); };
  say(start);
}

/* ---------- Timeline ---------- */
{
  const g = $('#gantt'), axis = $('.axis', g), rows = $$('details', g), now = $('.now', g);
  const idx = s => { const [y, m] = s.split('-').map(Number); return y * 12 + m - 1; };
  const d = new Date(), from = idx('2024-08'), to = Math.max(idx('2026-12'), d.getFullYear() * 12 + d.getMonth()) + 1, span = to - from;
  const name = i => new Date(Math.floor(i / 12), i % 12, 1).toLocaleDateString('en-GB', { month: 'short', year: 'numeric' });
  rows.forEach(r => {
    r.a = idx(r.dataset.s); r.b = r.dataset.e ? idx(r.dataset.e) + 1 : to;
    const bar = $('.track i', r);
    bar.style.setProperty('--l', (r.a - from) / span * 100 + '%');
    bar.style.setProperty('--n', (r.b - r.a) / span * 100 + '%');
    if (!r.dataset.e) bar.className = 'go';
  });
  for (let y = 2025; y * 12 < to; y++) {
    const s = el('span', { textContent: y }); s.style.left = (y * 12 - from) / span * 100 + '%'; axis.append(s);
  }
  let filter = 'all';
  const dim = m => rows.forEach(r => r.classList.toggle('dim', (filter !== 'all' && !r.classList.contains(filter)) || (m != null && (m < r.a || m >= r.b))));
  $$('.filters button').forEach(b => b.onclick = () => {
    filter = b.dataset.f;
    $$('.filters button').forEach(x => x.setAttribute('aria-pressed', x === b));
    dim();
  });
  g.addEventListener('pointermove', e => {
    if (e.pointerType !== 'mouse') return;
    const r = axis.getBoundingClientRect(), t = (e.clientX - r.left) / r.width;
    if (t < 0 || t >= 1 || innerWidth <= 860) { now.style.display = 'none'; return dim(); }
    const m = from + Math.floor(t * span);
    now.style.display = 'block';
    now.style.left = e.clientX - g.getBoundingClientRect().left + 'px';
    $('b', now).textContent = name(m);
    $('b', now).style.top = e.clientY - g.getBoundingClientRect().top - 42 + 'px';
    dim(m);
  });
  g.addEventListener('pointerleave', () => { now.style.display = 'none'; dim(); });
  if (!calm) {
    g.classList.add('wait');
    const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) { g.classList.remove('wait'); io.disconnect(); } }, { threshold: .15 });
    io.observe(g);
  }
}

/* ---------- Copy email ---------- */
$('#copy').onclick = async e => {
  const b = e.currentTarget;
  try { await navigator.clipboard.writeText('yousseftaha0033@gmail.com'); b.textContent = 'Email copied'; }
  catch { b.textContent = 'Press Ctrl+C'; getSelection().selectAllChildren($('.mail a')); }
  setTimeout(() => b.textContent = 'Copy email', 2500);
};
