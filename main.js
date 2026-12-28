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
    if (e.isIntersecting) links.forEach(a => {
      const on = a.hash === '#' + e.target.id;
      a.classList.toggle('on', on);
      on ? a.setAttribute('aria-current', 'true') : a.removeAttribute('aria-current');
    });
  }), { rootMargin: '-45% 0px -50% 0px' });
  $$('main section').forEach(s => seen.observe(s));
}

/* ---------- Hero: a small neural network (2-14-10-1, tanh, Adam) trained live ---------- */
{
  const hero = $('.hero'), cv = $('#field'), ctx = cv.getContext('2d');
  const SIZES = [2, 14, 10, 1];
  let layers, step, pts = [], W = 0, H = 0, budget = 0, visible = true, raf = 0, frame = 0, pattern = 0;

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
    for (const p of pts) {
      const z = forward(p.x, p.y), prob = 1 / (1 + Math.exp(-z));
      layers[2].d[0] = (prob - p.c);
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
  const BANDS = [[186, 227, 244], [201, 233, 247], [217, 240, 250], [235, 247, 253], [255, 255, 255], [255, 241, 226], [255, 228, 201], [255, 214, 174], [255, 199, 146]];
  const LUT = new Uint32Array(1024);
  for (let i = 0; i < 1024; i++) {
    const p = 1 / (1 + Math.exp(-(i - 512) / 200));
    // Flat bands with a short blend at each edge, so the contours look smooth.
    const q = Math.min(8.999, p * 9), k = q | 0, t = Math.max(0, (q - k - .82) / .18), next = BANDS[Math.min(8, k + 1)];
    const [r, g, b] = BANDS[k].map((c, n) => Math.round(c + (next[n] - c) * t));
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
  };
  const loop = () => {
    raf = 0;
    if (budget <= 0 || !visible || document.hidden) return;
    for (let i = 0; i < 3; i++) train();
    budget -= 3;
    if (frame++ % 2 === 0) draw();
    raf = requestAnimationFrame(loop);
  };
  const run = n => {
    budget = Math.max(budget, n);
    if (calm) { while (budget > 0) { train(); budget--; } draw(); }
    else if (!raf) raf = requestAnimationFrame(loop);
  };

  // Each pattern decides the true class of a point. Orange stays on the portrait's side:
  // right on wide screens, bottom on phones (a runs towards the portrait, b across).
  const PATTERNS = [
    (a, b) => a > .6 + .11 * Math.sin(b * 6 + .6),
    (a, b) => Math.hypot((a - .82) * 1.3, b - .55) < .4,
    (a, b) => a > .86 - .38 * b,
    (a, b) => a > .66 + .1 * Math.cos(b * 9)
  ];
  // These points train the network and are never drawn.
  const seed = () => {
    pts = [];
    for (let i = 0; i < 12; i++) for (let k = 0; k < 9; k++) {
      const u = (i + Math.random()) / 12, v = (k + Math.random()) / 9;
      pts.push({ u, v, x: toX(u), y: toY(v), c: +(W < 700 ? PATTERNS[pattern](v, u) : PATTERNS[pattern](u, v)) });
    }
  };
  const size = () => {
    const w = hero.clientWidth, h = hero.clientHeight;
    if (w === W && Math.abs(h - H) < 2) return;
    const first = !W, widthChanged = w !== W;
    W = w; H = h;
    const s = Math.min(devicePixelRatio || 1, 2);
    cv.width = W * s; cv.height = H * s;
    off.width = W; off.height = H;
    img = octx.createImageData(off.width, off.height);
    px = new Uint32Array(img.data.buffer);
    if (first || widthChanged) { seed(); run(700); }
    draw();
  };
  // Clicking the background gives the network a new shape to learn, so it flows from one to the next.
  hero.addEventListener('click', e => {
    if (e.target.closest('a') || String(getSelection())) return;
    pattern = (pattern + 1) % PATTERNS.length;
    seed(); run(500);
  });
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; if (visible && budget > 0) run(0); }).observe(hero);
  document.addEventListener('visibilitychange', () => { if (!document.hidden && budget > 0) run(0); });
  initNet();
  (document.fonts ? document.fonts.ready : Promise.resolve()).then(() => new ResizeObserver(size).observe(hero));
}

/* ---------- Projects: list and stage. Each project has its own link, such as #p-heart ---------- */
{
  const strip = $('.tabs'), tabs = $$('[role=tab]', strip), arts = $$('.stage article');
  const wide = matchMedia('(min-width: 861px)');
  let current;
  const show = (id, focus) => {
    if (id === current) return;
    tabs.forEach(t => {
      const on = t.id === 't-' + id;
      t.setAttribute('aria-selected', on); t.tabIndex = on ? 0 : -1;
      if (!on) return;
      if (focus) t.focus({ preventScroll: true });
      // On phones the list is a sideways strip, so keep the chosen tab in view.
      strip.scrollTo({ left: t.offsetLeft - strip.offsetLeft - (strip.clientWidth - t.offsetWidth) / 2, behavior: calm ? 'auto' : 'smooth' });
    });
    arts.forEach(a => {
      const on = a.id === 'p-' + id;
      a.classList.toggle('on', on); a.classList.toggle('anim', on && !!current);
    });
    current = id;
  };
  const pick = (id, focus) => { show(id, focus); history.replaceState(null, '', '#p-' + id); };
  const fromHash = hash => arts.find(a => '#' + a.id === hash);

  arts.forEach(a => { a.setAttribute('role', 'tabpanel'); a.setAttribute('aria-labelledby', 't-' + a.id.slice(2)); });
  const turn = () => strip.setAttribute('aria-orientation', wide.matches ? 'vertical' : 'horizontal');
  turn(); wide.addEventListener('change', turn);
  tabs.forEach((t, i) => {
    t.onclick = () => pick(t.id.slice(2));
    t.onkeydown = e => {
      const [next, prev] = wide.matches ? ['ArrowDown', 'ArrowUp'] : ['ArrowRight', 'ArrowLeft'];
      const to = { [next]: i + 1, [prev]: i - 1, Home: 0, End: tabs.length - 1 }[e.key];
      if (to === undefined) return;
      e.preventDefault();
      pick(tabs[(to + tabs.length) % tabs.length].id.slice(2), true);
    };
  });
  // Reveal the project before the browser scrolls to it.
  document.addEventListener('click', e => {
    const a = e.target.closest('a[href^="#p-"]'), art = a && fromHash(a.hash);
    if (art) show(art.id.slice(2));
  });
  const follow = () => {
    const art = fromHash(location.hash);
    if (art) { show(art.id.slice(2)); art.scrollIntoView(); }
  };
  addEventListener('hashchange', follow);
  show('startup');
  // Opened from a project link: go there, and settle once more after loading unless the reader has moved.
  // On a reload or a return visit the browser restores the scroll position itself.
  if (fromHash(location.hash)) {
    const nav = performance.getEntriesByType('navigation')[0];
    if (nav && nav.type !== 'navigate') show(location.hash.slice(3));
    else {
      follow();
      const stay = new AbortController();
      ['wheel', 'touchstart', 'pointerdown', 'keydown'].forEach(t => addEventListener(t, () => stay.abort(), { once: true, passive: true }));
      addEventListener('load', follow, { once: true, signal: stay.signal });
    }
  }
}

/* ---------- Startup project: switch between app screens, and enlarge them ---------- */
{
  const img = $('#startup-shot'), btns = $$('.shots [data-src]'), box = $('#zoom'), big = $('img', box);
  btns.forEach(b => b.onclick = () => {
    btns.forEach(x => x.setAttribute('aria-pressed', x === b));
    img.src = b.dataset.src; img.alt = b.dataset.alt;
  });
  $('.zoom').onclick = img.onclick = () => { big.src = img.src; big.alt = img.alt; box.showModal(); };
  box.onclick = e => { if (e.target === box) box.close(); };
}

/* ---------- Skills network ---------- */
{
  const SKILLS = [
    ['python', 'Python', 'i-python'], ['ml', 'Machine learning', 'i-ml'], ['cv', 'Computer vision', 'i-vision'],
    ['nlp', 'NLP and LLMs', 'i-chat'], ['sql', 'SQL databases', 'i-db'], ['web', 'Web apps', 'i-web'],
    ['azure', 'Microsoft Azure', 'i-cloud'], ['aws', 'AWS', 'i-server']
  ];
  // id, label, icon, skills used, and a link target when it is not a project
  const WORK = [
    ['startup', 'Egyptian Startup Intelligence', 'i-startup', 'python ml nlp sql web'],
    ['vision', 'AI Vision & People Analytics', 'i-vision', 'python cv sql'],
    ['heart', 'Heart Disease Prediction', 'i-heart', 'python ml web'],
    ['diabetes', 'Diabetes Prediction', 'i-drop', 'python ml'],
    ['school', 'School Information System', 'i-school', 'python nlp sql web'],
    ['farm', 'Local Farmers Market', 'i-basket', 'python sql web'],
    ['food', 'Restaurant Ordering', 'i-dish', 'python sql'],
    ['hall', 'GU Hall Reservation', 'i-hall', 'sql web'],
    ['depi', 'Microsoft ML training at DEPI', 'i-award', 'python ml cv nlp azure', '#experience'],
    ['nti', 'ML internship at NTI', 'i-award', 'python ml', '#experience'],
    ['aws-de', 'AWS Data Engineering', 'i-award', 'aws', '#certs']
  ];
  const net = $('#net'), svg = $('#wires'), NS = 'http://www.w3.org/2000/svg', wires = [], nodes = {};
  let held = null;
  const make = (side, id, label, icon) => {
    const b = el('button', { type: 'button', innerHTML: `<svg aria-hidden="true"><use href="#${icon}"/></svg>` }, el('span', { textContent: label }));
    b.setAttribute('aria-pressed', false);
    nodes[side + id] = b;
    b.onclick = () => hold(held === side + id ? null : side + id);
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
  const say = $('#net-say');
  const link = id => {
    const w = WORK.find(w => w[0] === id);
    return el('a', { href: w[4] || '#p-' + id, textContent: w[1] });
  };
  const list = items => items.flatMap((x, i) => i ? [i === items.length - 1 ? ' and ' : ', ', x] : [x]);
  // Pin one node: its wires stay lit and the sentence below spells the links out.
  const hold = key => {
    held = key; light(key); waiting.disconnect();
    if (!key) return say.replaceChildren('Nothing picked. Choose a skill or a piece of work above.');
    const id = key.slice(1), others = wires.filter(w => w.a === key || w.b === key).map(w => w.a === key ? w.b : w.a);
    if (key[0] === 'L') say.replaceChildren(`${nodes[key].textContent}: used in `, ...list(others.map(k => link(k.slice(1)))), '.');
    else say.replaceChildren(link(id), ' uses ', ...list(others.map(k => nodes[k].textContent.replace(/^(Machine|Computer|Web)/, s => s.toLowerCase()))), '.');
  };
  // Start with the lead project traced, once the map is on screen.
  const waiting = new IntersectionObserver(([e]) => { if (e.isIntersecting) hold('Rstartup'); }, { threshold: .3 });
  waiting.observe(net);
  const lay = () => {
    const o = net.getBoundingClientRect();
    wires.forEach(w => {
      const a = nodes[w.a].getBoundingClientRect(), b = nodes[w.b].getBoundingClientRect();
      const x1 = a.right - o.left, y1 = a.top + a.height / 2 - o.top, x2 = b.left - o.left, y2 = b.top + b.height / 2 - o.top, m = (x2 - x1) * .5;
      w.p.setAttribute('d', `M${x1} ${y1}C${x1 + m} ${y1} ${x2 - m} ${y2} ${x2} ${y2}`);
    });
  };
  const ro = new ResizeObserver(lay);
  [net, ...$$('.col', net)].forEach(n => ro.observe(n));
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
