/* All figures for "Can a language model write a neural network by hand?" Depends on lib.js. */
'use strict';
const S = (id) => R.settings[id];
const M = (id, k) => R.settings[id].methods[k];

function seg(el, items, onPick, init) {
  el.innerHTML = ''; items.forEach(([v, label]) => { const b = document.createElement('button'); b.type = 'button'; b.dataset.v = v; b.textContent = label; b.setAttribute('aria-pressed', String(v === init)); el.appendChild(b);
    b.addEventListener('click', () => { $$('button', el).forEach((o) => o.setAttribute('aria-pressed', String(o === b))); onPick(v); }); });
  el.style.flexWrap = 'wrap';
}
const settingSeg = (el, ids, onPick, init, short = true) =>
  seg(el, ids.map((id) => [id, short ? `${SETTING_NAME[id][0].split(' ')[0]}, ${SETTING_NAME[id][1].replace(' per digit', '').replace('10 examples, 20% mislabelled', 'mislabelled')}` : SETTING_NAME[id].join(', ')]), onPick, init);

/* ================================================================ hero */
function paintTriple(cv, W2, { cell, gap, space, vmax, reveal }) {
  const ctx = cv.getContext('2d'); const g = 8 * cell + 7 * gap; ctx.clearRect(0, 0, cv._w, cv._h);
  W2.forEach((w, k) => {
    for (let i = 0; i < 64; i++) {
      const x = k * (g + space) + (i % 8) * (cell + gap), y = Math.floor(i / 8) * (cell + gap); const r = cell * 0.16; const t = reveal ? reveal(k, i) : 1;
      ctx.fillStyle = rgb(MID); roundRect(ctx, x, y, cell, cell, r); ctx.fill(); if (t <= 0) continue;
      const s = cell * (0.3 + 0.7 * Math.min(1, t)); ctx.globalAlpha = Math.min(1, t * 1.3); ctx.fillStyle = rgb(weightRGB(w[i], vmax));
      roundRect(ctx, x + (cell - s) / 2, y + (cell - s) / 2, s, s, r * s / cell); ctx.fill(); ctx.globalAlpha = 1;
    }
    ctx.fillStyle = COL.ink3; ctx.font = '500 11px "IBM Plex Sans"'; ctx.textAlign = 'center'; ctx.fillText(`the ${DIGITS[k]} grid`, k * (g + space) + g / 2, g + 15);
  });
}
function heroFig() {
  const s = S('scratch-3'); const Xt = norm16(s.test_X), yt = s.test_y;
  const narrow = innerWidth < 560; const cell = narrow ? 10 : 15, gap = 2, space = narrow ? 12 : 16; const g = 8 * cell + 7 * gap; const w = 3 * g + 2 * space, h = g + 20;
  const cvs = ['hero-gd', 'hero-agent'].map((id) => { const cv = $(`#${id}`); const dpr = Math.min(3, devicePixelRatio || 1); cv.width = w * dpr; cv.height = h * dpr; cv.style.width = `${w}px`; cv.style.height = `${h}px`; cv.getContext('2d').setTransform(dpr, 0, 0, dpr, 0, 0); cv._w = w; cv._h = h; return cv; });
  const gd = M('scratch-3', 'gd'); const frames = gd.frames.filter((f) => f.step <= gd.best_step).map((f) => f.net);
  const ag = M('scratch-3', 'agent').net; const vg = absMax(gd.net.W2), va = absMax(ag.W2);
  const accG = accuracy(gd.net, Xt, yt), accA = accuracy(ag, Xt, yt);
  let raf;
  const run = () => {
    cancelAnimationFrame(raf); const t0 = performance.now(); const T = REDUCED ? 1 : 3600;
    const tick = (now) => {
      const p = Math.max(0, Math.min(1, (now - t0) / T));
      // gradient descent: glide through its real training frames
      const fp = p * (frames.length - 1); const i0 = Math.floor(fp), i1 = Math.min(frames.length - 1, i0 + 1), f = fp - i0;
      const Wg = frames[i0].W2.map((row, k) => row.map((v, q) => v + (frames[i1].W2[k][q] - v) * f));
      paintTriple(cvs[0], Wg, { cell, gap, space, vmax: vg });
      // the language model: written cell by cell, all three grids at once
      paintTriple(cvs[1], ag.W2, { cell, gap, space, vmax: va, reveal: (k, q) => (p * 1.12 * 64 - q - k * 2) / 5 });
      $('#hero-gd-acc').textContent = fmt(accG * Math.min(1, p * 1.05)); $('#hero-agent-acc').textContent = fmt(accA * Math.min(1, p * 1.05));
      if (p < 1) raf = requestAnimationFrame(tick); else { $('#hero-gd-acc').textContent = fmt(accG); $('#hero-agent-acc').textContent = fmt(accA); }
    };
    raf = requestAnimationFrame(tick);
  };
  $('#hero-replay').addEventListener('click', run);
  const io = new IntersectionObserver((es) => { if (es[0].isIntersecting) { run(); io.disconnect(); } }, { threshold: 0.4 }); io.observe(cvs[0]);
}

/* ================================================================ scrollytelling: how the network scores a digit */
function explainFig() {
  const svg = $('#explain-svg'); const el = svgOf(svg);
  const net = M('scratch-10', 'gd').net; const s = S('scratch-3'); const idx = s.test_y.indexOf(0); const x16 = s.test_X[idx]; const x = x16.map((v) => v / 16);
  const vmax = absMax(net.W2); const prod = net.W2[0].map((w, i) => w * x[i]); const pmax = absMax(prod);
  const scores = net.W2.map((w, k) => w.reduce((a, wi, i) => a + wi * x[i], net.b2[k])); const win = argmax(scores);
  const C = 22, G = 3, SZ = 8 * C + 7 * G; const D0 = [24, 44], T0 = [370, 44], P0 = [197, 272];
  const group = (cls) => el('g', { class: cls });
  const cellsOf = (g, [ox, oy], vals, colorOf, withNum) => vals.map((v, i) => {
    const cx = ox + (i % 8) * (C + G), cy = oy + Math.floor(i / 8) * (C + G);
    const r = el('rect', { x: cx, y: cy, width: C, height: C, rx: 3.5, fill: colorOf(v), class: 'mv' }, undefined, g);
    let t = null; if (withNum) t = el('text', { x: cx + C / 2, y: cy + C / 2 + 3.5, 'text-anchor': 'middle', 'font-size': 9.5, fill: v > 8 ? '#fff' : COL.ink3, class: 'fade nums' }, v, g);
    return { r, t, cx: cx + C / 2, cy: cy + C / 2 };
  });
  const label = (g, x0, y0, t, anchor = 'start') => el('text', { x: x0, y: y0, 'font-size': 12.5, 'font-weight': 500, fill: COL.ink2, 'text-anchor': anchor }, t, g);
  // digit
  const gD = group('fade'); label(gD, D0[0], 30, 'the picture: 64 ink values'); const dCells = cellsOf(gD, D0, x16, (v) => rgb(inkRGB(v)), true);
  // template
  const gT = group('fade'); label(gT, T0[0], 30, "the network's weights for 3"); cellsOf(gT, T0, net.W2[0], (v) => rgb(weightRGB(v, vmax)));
  const gX = group('fade'); el('text', { x: 315, y: 150, 'font-size': 34, fill: COL.ink3, 'text-anchor': 'middle' }, '×', gX);
  // products
  const gP = group('fade'); label(gP, P0[0], 262, 'pixel × weight, cell by cell'); const pCells = cellsOf(gP, P0, prod, (v) => rgb(weightRGB(v, pmax)));
  const SUMXY = [P0[0] + SZ / 2, P0[1] + SZ / 2];
  const gS = group('fade'); el('text', { x: SUMXY[0], y: SUMXY[1] - 8, 'text-anchor': 'middle', 'font-size': 13, fill: COL.ink2 }, 'add all 64 up: score for 3', gS);
  el('text', { x: SUMXY[0], y: SUMXY[1] + 30, 'text-anchor': 'middle', 'font-size': 38, 'font-weight': 600, fill: COL.ink, class: 'num' }, fmt(scores[0]), gS);
  // all three
  const gA = group('fade'); label(gA, 330, 30, 'repeat for 5 and 8; the highest score wins');
  const sx = lin(Math.min(0, ...scores), Math.max(...scores), 0, 170);
  net.W2.forEach((w, k) => {
    const oy = 56 + k * 128; const c = 11, gp = 1.5; w.forEach((v, i) => el('rect', { x: 330 + (i % 8) * (c + gp), y: oy + Math.floor(i / 8) * (c + gp), width: c, height: c, rx: 2, fill: rgb(weightRGB(v, vmax)) }, undefined, gA));
    el('text', { x: 318, y: oy + 52, 'text-anchor': 'end', 'font-size': 22, 'font-weight': 600, fill: k === win ? COL.ink : COL.ink3, 'font-family': 'Source Serif 4' }, DIGITS[k], gA);
    const z0 = 444 + sx(0), z1 = 444 + sx(scores[k]);
    el('rect', { x: Math.min(z0, z1), y: oy + 34, width: Math.max(2, Math.abs(z1 - z0)), height: 18, rx: 3, fill: k === win ? COL.ink : '#c7d0db' }, undefined, gA);
    el('line', { x1: z0, x2: z0, y1: oy + 28, y2: oy + 58, stroke: COL.ink3 }, undefined, gA);
    el('text', { x: Math.max(z0, z1) + 8, y: oy + 48, 'font-size': 13, fill: COL.ink2, class: 'num' }, fmt(scores[k]), gA);
  });
  el('text', { x: 450, y: 56 + win * 128 + 84, class: 'pencil-t' }, `winner: it's a ${DIGITS[win]}`, gA);
  const groups = { gD, gT, gX, gP, gS, gA };
  const set = (st) => {
    const vis = { gD: 1, gT: st >= 2 && st < 5, gX: st >= 3 && st < 5, gP: st >= 3 && st < 5, gS: st === 4, gA: st === 5 };
    for (const k in groups) groups[k].style.opacity = vis[k] ? 1 : 0;
    $$('.nums', svg).forEach((t) => { t.style.opacity = st >= 1 && st <= 3 ? 1 : 0; });
    pCells.forEach((c, i) => { c.r.style.transform = st === 4 ? `translate(${SUMXY[0] - c.cx}px, ${SUMXY[1] - c.cy}px) scale(.15)` : ''; c.r.style.opacity = st === 4 ? 0 : 1; c.r.style.transitionDelay = st === 4 ? `${i * 6}ms` : '0ms'; });
    dCells.forEach((c) => { c.r.style.transform = st === 5 ? 'translate(0,0)' : ''; });
  };
  set(0);
  const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { $$('.scrolly .step').forEach((s2) => s2.classList.toggle('on', s2 === e.target)); set(+e.target.dataset.s); } }), { rootMargin: '-45% 0px -50% 0px' });
  $$('.scrolly .step').forEach((st) => io.observe(st));
}

/* ================================================================ draw a digit */
function padFig() {
  const models = [['gradient descent, 10 examples', M('scratch-10', 'gd').net], ['gradient descent, 3 examples', M('scratch-3', 'gd').net],
    ['ridge regression, 3 examples', M('scratch-3', 'ridge').net], ['the language model, 3 examples', M('scratch-3', 'agent').net]];
  const sel = $('#pad-model'); models.forEach(([n], i) => { const o = document.createElement('option'); o.value = i; o.textContent = n; sel.appendChild(o); }); sel.value = 3;
  const cv = gridCanvas($('#pad'), { cell: 26, gap: 2 }); let x = Array(64).fill(0); let truth = null; const s = S('scratch-3');
  const rows = $('#pad-rows');
  const draw = () => {
    paintGrid(cv, x, { kind: 'digit' }); $('#pad-truth').textContent = truth == null ? 'your drawing' : `a test image of a ${truth}`;
    const net = models[+sel.value][1]; const xs = x.map((v) => v / 16); const z = logits(net, xs); const m = Math.max(...z); const e = z.map((v) => Math.exp(v - m)); const Z = e.reduce((a, b) => a + b, 0);
    const vm = absMax(net.W2); const prods = net.W2.map((w) => w.map((wi, i) => wi * xs[i])); const pm = absMax(prods); const any = x.some((v) => v > 0); const win = argmax(z);
    rows.innerHTML = '';
    net.W2.forEach((w, k) => {
      const row = document.createElement('div'); row.style.cssText = 'display:grid;grid-template-columns:28px auto auto 1fr;gap:14px;align-items:center;margin-bottom:12px';
      row.innerHTML = `<div style="font:600 1.4rem/1 var(--serif);color:${any && k === win ? COL.ink : COL.ink3}">${DIGITS[k]}</div>`;
      const a = gridCanvas(null, { cell: 10, gap: 1.2 }); paintGrid(a, w, { vmax: vm }); const b = gridCanvas(null, { cell: 10, gap: 1.2 }); paintGrid(b, prods[k], { vmax: pm });
      row.appendChild(a); row.appendChild(b);
      const p = e[k] / Z; const bar = document.createElement('div');
      bar.innerHTML = `<div style="height:12px;border-radius:3px;background:#e6ecf2;position:relative;overflow:hidden"><div style="position:absolute;inset:0 auto 0 0;width:${any ? p * 100 : 0}%;background:${any && k === win ? COL.ink : '#aab6c4'};transition:width .25s"></div></div>
        <div class="num" style="font-size:.62rem;color:var(--ink-3);margin-top:4px">score ${fmt(z[k])}, probability ${any ? fmt(p) : '–'}</div>`;
      row.appendChild(bar); rows.appendChild(row);
    });
    const h = document.createElement('div'); h.className = 'num'; h.style.cssText = 'font-size:.6rem;color:var(--ink-3);display:grid;grid-template-columns:28px 88px 88px 1fr;gap:14px;margin-top:-2px';
    h.innerHTML = '<span></span><span>weights</span><span>pixel × weight</span><span></span>'; rows.appendChild(h);
  };
  let mode = 0;
  const at = (ev) => { const r = cv.getBoundingClientRect(); const cx = ((ev.clientX - r.left) / r.width) * 8, cy = ((ev.clientY - r.top) / r.height) * 8;
    for (let p = 0; p < 64; p++) { const d = Math.hypot((p % 8) + 0.5 - cx, Math.floor(p / 8) + 0.5 - cy); const amt = Math.max(0, 1.15 - d) * 9; x[p] = mode > 0 ? Math.min(16, x[p] + amt) : Math.max(0, x[p] - amt * 1.6); }
    truth = null; draw(); };
  cv.addEventListener('pointerdown', (ev) => { mode = ev.button === 2 || ev.shiftKey ? -1 : 1; cv.setPointerCapture(ev.pointerId); at(ev); });
  cv.addEventListener('pointermove', (ev) => { if (mode) at(ev); }); cv.addEventListener('pointerup', () => { mode = 0; }); cv.addEventListener('contextmenu', (e) => e.preventDefault());
  cv.style.cursor = 'crosshair'; cv.style.touchAction = 'none';
  $('#pad-load').onclick = () => { const i = Math.floor(Math.random() * s.test_X.length); x = s.test_X[i].slice(); truth = DIGITS[s.test_y[i]]; draw(); };
  $('#pad-shift').onclick = () => { x = shiftImg(x, 1, 0); draw(); }; $('#pad-clear').onclick = () => { x = Array(64).fill(0); truth = null; draw(); };
  sel.onchange = draw; x = s.test_X[s.test_y.indexOf(1)].slice(); truth = 5; draw();
}

/* ================================================================ gradient descent, live */
function line(el, pts, a) { return el('polyline', { points: pts.map((p) => p.join(',')).join(' '), fill: 'none', ...a }); }
function axes(el, { x0, x1, y0, y1, xs, ys, xticks, yticks, xfmt = String, yfmt = (v) => v.toFixed(1), xlabel, ylabel }) {
  yticks.forEach((t) => { el('line', { x1: x0, x2: x1, y1: ys(t), y2: ys(t), stroke: '#e3e9f0' }); el('text', { x: x0 - 6, y: ys(t) + 4, 'text-anchor': 'end', 'font-size': 11, fill: COL.ink3, class: 'num' }, yfmt(t)); });
  xticks.forEach((t) => el('text', { x: xs(t), y: y0 + 16, 'text-anchor': 'middle', 'font-size': 11, fill: COL.ink3, class: 'num' }, xfmt(t)));
  el('line', { x1: x0, x2: x1, y1: y0, y2: y0, stroke: '#b9c4d1' });
  if (xlabel) el('text', { x: (x0 + x1) / 2, y: y0 + 34, 'text-anchor': 'middle', 'font-size': 11.5, fill: COL.ink2 }, xlabel);
  if (ylabel) el('text', { x: x0, y: y1 - 8, 'font-size': 11.5, fill: COL.ink2 }, ylabel);
}
function gdStep(net, X, y, lr = 1) {
  const gW = [0, 1, 2].map(() => Array(64).fill(0)); const gb = [0, 0, 0]; const n = X.length;
  for (let i = 0; i < n; i++) { const z = logits(net, X[i]); const m = Math.max(...z); const e = z.map((v) => Math.exp(v - m)); const Z = e.reduce((a, v) => a + v, 0);
    for (let k = 0; k < 3; k++) { const p = e[k] / Z - (k === y[i] ? 1 : 0); gb[k] += p / n; for (let q = 0; q < 64; q++) gW[k][q] += (p * X[i][q]) / n; } }
  let moved = 0; for (let k = 0; k < 3; k++) { for (let q = 0; q < 64; q++) { const d = lr * gW[k][q]; if (Math.abs(d) > 1e-3) moved++; net.W2[k][q] -= d; } const d = lr * gb[k]; if (Math.abs(d) > 1e-3) moved++; net.b2[k] -= d; }
  return moved;
}
function gdFig() {
  let id = 'scratch-3', st, timer;
  const cvs = [0, 1, 2].map((k) => { const d = document.createElement('div'); d.className = 'gcell'; const cv = gridCanvas(null, { cell: 13, gap: 1.5 }); d.appendChild(cv); const l = document.createElement('div'); l.className = 'lab'; l.innerHTML = `<span>the ${DIGITS[k]} grid</span>`; d.appendChild(l); $('#gd-grids').appendChild(d); return cv; });
  $('#gd-grids').style.flexDirection = 'column'; $('#gd-grids').style.gap = '10px';
  const reset = () => { clearInterval(timer); timer = null; $('#gd-play').textContent = 'Train'; const s = S(id);
    st = { X: norm16(s.train_X), y: s.train_y, Xv: norm16(s.val_X), yv: s.val_y, net: { kind: 'linear', W2: [0, 1, 2].map(() => Array(64).fill(0)), b2: [0, 0, 0] }, n: 0, moved: 0, hist: [] };
    st.hist.push([0, accuracy(st.net, st.X, st.y), accuracy(st.net, st.Xv, st.yv)]); render(); };
  const step = () => { st.moved = gdStep(st.net, st.X, st.y); st.n++; st.hist.push([st.n, accuracy(st.net, st.X, st.y), accuracy(st.net, st.Xv, st.yv)]); };
  const render = () => {
    const vm = Math.max(0.3, absMax(st.net.W2)); cvs.forEach((cv, k) => paintGrid(cv, st.net.W2[k], { vmax: vm }));
    $('#gd-n').textContent = st.n; $('#gd-moved').textContent = st.moved;
    const svg = $('#gd-chart'); svg.innerHTML = ''; const el = svgOf(svg); const X1 = Math.max(60, st.n);
    const xs = lin(0, X1, 40, 420), ys = lin(0, 1, 186, 18);
    axes(el, { x0: 40, x1: 420, y0: 186, y1: 18, xs, ys, xticks: [0, Math.round(X1 / 2), X1], yticks: [0, 0.5, 1], xlabel: 'gradient steps', ylabel: 'fraction correct' });
    line(el, st.hist.map((h) => [xs(h[0]), ys(h[1])]), { stroke: COL.gd, 'stroke-width': 2, opacity: 0.4 });
    line(el, st.hist.map((h) => [xs(h[0]), ys(h[2])]), { stroke: COL.gd, 'stroke-width': 3 });
    const L = st.hist[st.hist.length - 1];
    el('text', { x: 424, y: ys(L[1]) - 6, 'text-anchor': 'end', 'font-size': 11.5, fill: COL.gd, opacity: 0.8 }, `training images ${fmt(L[1])}`);
    el('text', { x: 424, y: ys(L[2]) + (L[1] - L[2] < 0.08 ? 20 : -6), 'text-anchor': 'end', 'font-size': 11.5, 'font-weight': 600, fill: COL.gd }, `new images ${fmt(L[2])}`);
  };
  seg($('#gd-data'), [['scratch-10', '10 examples'], ['scratch-3', '3 examples'], ['scratch-10-noisy', '10, some mislabelled']], (v) => { id = v; reset(); }, id);
  $('#gd-play').onclick = () => { if (timer) { clearInterval(timer); timer = null; $('#gd-play').textContent = 'Train'; return; }
    $('#gd-play').textContent = 'Pause'; timer = setInterval(() => { if (st.n >= 300) { clearInterval(timer); timer = null; $('#gd-play').textContent = 'Train'; return; } step(); render(); }, 45); };
  $('#gd-step').onclick = () => { step(); render(); }; $('#gd-reset').onclick = reset; reset();
}

/* ================================================================ accuracy is a staircase */
function stairFig() {
  const s = S('scratch-10'); const base = M('scratch-10', 'gd').net; const Xv = norm16(s.val_X), yv = s.val_y; const vm = absMax(base.W2);
  let sel = { k: 0, p: base.W2[0].reduce((bi, v, i, a) => (Math.abs(v) > Math.abs(a[bi]) ? i : bi), 0) }; let curve = [];
  const ds = Array.from({ length: 161 }, (_, i) => -8 + i * 0.1);
  const at = (d) => { const n = clone(base); n.W2[sel.k][sel.p] += d; return n; };
  const compute = () => { curve = ds.map((d) => { const n = at(d); return [d, accuracy(n, Xv, yv), xent(n, Xv, yv)]; }); };
  const cvs = [0, 1, 2].map((k) => { const d = document.createElement('div'); d.className = 'gcell'; const cv = gridCanvas(null, { cell: 13, gap: 1.5 }); cv.style.cursor = 'pointer'; d.appendChild(cv);
    const l = document.createElement('div'); l.className = 'lab'; l.innerHTML = `<span>the ${DIGITS[k]} grid</span>`; d.appendChild(l); $('#stair-grids').appendChild(d);
    cv.addEventListener('click', (ev) => { const r = cv.getBoundingClientRect(); sel = { k, p: Math.min(7, Math.floor(((ev.clientY - r.top) / r.height) * 8)) * 8 + Math.min(7, Math.floor(((ev.clientX - r.left) / r.width) * 8)) }; $('#stair-d').value = 0; compute(); render(); });
    return cv; });
  $('#stair-grids').style.flexDirection = 'column'; $('#stair-grids').style.gap = '10px';
  const render = () => {
    const d = +$('#stair-d').value; $('#stair-v').textContent = (d >= 0 ? '+' : '−') + Math.abs(d).toFixed(2); const n = at(d);
    cvs.forEach((cv, k) => paintGrid(cv, n.W2[k], { vmax: vm, outline: k === sel.k ? sel.p : null }));
    const svg = $('#stair-chart'); svg.innerHTML = ''; const el = svgOf(svg);
    const lo = Math.max(0, Math.floor((Math.min(...curve.map((c) => c[1])) - 0.02) * 20) / 20); const xs = lin(-8, 8, 40, 420), ys = lin(lo, 1, 186, 18);
    const lmin = Math.min(...curve.map((c) => c[2])), lmax = Math.max(...curve.map((c) => c[2])); const yl = lin(lmin, lmax, 182, 22);
    axes(el, { x0: 40, x1: 420, y0: 186, y1: 18, xs, ys, xticks: [-8, -4, 0, 4, 8], yticks: [lo, (lo + 1) / 2, 1], yfmt: (v) => v.toFixed(2), xfmt: (v) => (v > 0 ? `+${v}` : v), xlabel: `change to weight ${sel.p} of the ${DIGITS[sel.k]} grid` });
    line(el, curve.map(([q, a]) => [xs(q), ys(a)]), { stroke: COL.neg, 'stroke-width': 2.6 });
    line(el, curve.map(([q, , l]) => [xs(q), yl(l)]), { stroke: COL.gd, 'stroke-width': 2.2, 'stroke-dasharray': '1 0' });
    el('line', { x1: xs(d), x2: xs(d), y1: 18, y2: 186, stroke: COL.ink, 'stroke-dasharray': '3 4', opacity: 0.5 });
    el('text', { x: 48, y: 32, 'font-size': 11.5, fill: COL.neg, 'font-weight': 600 }, `accuracy ${fmt(accuracy(n, Xv, yv), 3)}`);
    el('text', { x: 416, y: 32, 'text-anchor': 'end', 'font-size': 11.5, fill: COL.gd, 'font-weight': 600 }, `cross-entropy ${fmt(xent(n, Xv, yv), 3)}`);
  };
  $('#stair-d').oninput = render; compute(); render();
}

/* ================================================================ the game */
function gameFig() {
  const s = S('scratch-3'); const X = norm16(s.train_X), y = s.train_y, Xv = norm16(s.val_X), yv = s.val_y, Xt = norm16(s.test_X), yt = s.test_y;
  const BUDGET = 5, VM = 3; let Wt = [0, 1, 2].map(() => Array(64).fill(0)); let tool = 1, painting = false, touched = new Set(); const tries = []; let done = false;
  const net = () => ({ kind: 'linear', W2: Wt, b2: [0, 0, 0] });
  const cvs = [0, 1, 2].map((k) => {
    const d = document.createElement('div'); d.className = 'gcell'; const cv = gridCanvas(null, { cell: innerWidth < 700 ? 22 : 28, gap: 3 }); d.appendChild(cv);
    const l = document.createElement('div'); l.className = 'lab'; l.innerHTML = `<span>weights for <b style="font:600 1rem var(--serif)">${DIGITS[k]}</b></span>`; d.appendChild(l); $('#g-grids').appendChild(d);
    const cellAt = (ev) => { const r = cv.getBoundingClientRect(); return Math.min(7, Math.floor(((ev.clientY - r.top) / r.height) * 8)) * 8 + Math.min(7, Math.floor(((ev.clientX - r.left) / r.width) * 8)); };
    const paint = (ev) => { if (done) return; const i = cellAt(ev); const key = `${k}:${i}`; if (touched.has(key)) return; touched.add(key);
      Wt[k][i] = tool === 0 ? 0 : Math.max(-VM, Math.min(VM, Wt[k][i] + tool)); draw(); };
    cv.addEventListener('pointerdown', (ev) => { painting = true; touched = new Set(); cv.setPointerCapture(ev.pointerId); paint(ev); });
    cv.addEventListener('pointermove', (ev) => { if (painting) paint(ev); }); cv.addEventListener('pointerup', () => { painting = false; });
    return cv;
  });
  const thumbs = X.map((x, i) => { const t = thumb(s.train_X[i], { cap: `${DIGITS[y[i]]}`, cell: 5 }); $('#g-train').appendChild(t); return t; });
  const draw = () => { cvs.forEach((cv, k) => paintGrid(cv, Wt[k], { vmax: VM })); };
  const pips = () => { const el = $('#g-pips'); el.innerHTML = '<span style="margin-right:4px">tests</span>'; const best = tries.length ? Math.max(...tries.map((t) => t.v)) : -1;
    for (let i = 0; i < BUDGET; i++) { const t = tries[i]; const p = document.createElement('span'); p.className = 'pip' + (t ? ' used' : '') + (t && t.v === best ? ' best' : ''); p.textContent = t ? fmt(t.v) : ''; el.appendChild(p); }
    $('#g-test').disabled = done || tries.length >= BUDGET; $('#g-hand').disabled = done || !tries.length; };
  seg($('#g-tool'), [['1', 'Paint red (+)'], ['-1', 'Paint blue (−)'], ['0', 'Erase']], (v) => { tool = +v; }, '1');
  $('#g-avg').onclick = () => { if (done) return; const all = Array(64).fill(0); X.forEach((x) => x.forEach((v, i) => { all[i] += v / X.length; }));
    Wt = [0, 1, 2].map((k) => { const m = Array(64).fill(0); const idx = y.map((c, i) => (c === k ? i : -1)).filter((i) => i >= 0); idx.forEach((i) => X[i].forEach((v, q) => { m[q] += v / idx.length; })); return m.map((v, q) => Math.round((v - all[q]) * 4 * 2) / 2); }); draw(); };
  $('#g-clear').onclick = () => { if (done) return; Wt = [0, 1, 2].map(() => Array(64).fill(0)); draw(); };
  $('#g-test').onclick = () => { if (done || tries.length >= BUDGET) return; const n = net(); const v = accuracy(n, Xv, yv); tries.push({ v, W: clone(Wt) });
    thumbs.forEach((t, i) => { t.classList.remove('ok', 'bad'); t.classList.add(predict(n, X[i]) === y[i] ? 'ok' : 'bad'); }); pips(); if (tries.length >= BUDGET) hand(); };
  const hand = () => { if (!tries.length) return; done = true; const best = tries.reduce((a, b) => (b.v > a.v ? b : a)); const yours = accuracy({ kind: 'linear', W2: best.W, b2: [0, 0, 0] }, Xt, yt);
    const ref = [['you', yours, COL.ink], ['gradient descent', M('scratch-3', 'gd').final.test, COL.gd], ['ridge regression', M('scratch-3', 'ridge').final.test, COL.ridge], ['the language model', M('scratch-3', 'agent').final.test, COL.agent]].sort((a, b) => b[1] - a[1]);
    const rank = ref.findIndex((r) => r[0] === 'you');
    const msg = rank === 0 ? 'You beat everyone, including the language model. Seriously impressive.' : ref[rank - 1][0] === 'the language model' && rank === 1 ? 'Only the language model did better. You beat gradient descent with nine images, which is the point of this whole page.' : yours > M('scratch-3', 'gd').final.test ? 'You beat gradient descent. Knowing what digits look like turns out to be worth a lot.' : 'Gradient descent beat you this time. Try painting the parts that differ between digits, rather than whole digits.';
    $('#g-result').innerHTML = `<div style="font-weight:600;margin-bottom:8px">Your best weights got ${fmt(yours)} of the 214 test digits right.</div>` +
      ref.map(([n, v, c]) => `<div style="display:grid;grid-template-columns:170px 1fr 44px;gap:10px;align-items:center;margin:3px 0"><span>${n}</span><span style="height:10px;border-radius:2px;background:${c};width:${v * 100}%"></span><span class="num">${fmt(v)}</span></div>`).join('') +
      `<p style="margin:10px 0 0">${msg}</p>`;
    $('#g-result').classList.add('show'); pips(); };
  $('#g-hand').onclick = hand; draw(); pips();
}

/* ================================================================ rules diagram */
function rulesFig() {
  const svg = $('#rules-svg'); const el = svgOf(svg);
  const box = (x, y, w, h, title, lines, color) => { el('rect', { x, y, width: w, height: h, rx: 8, fill: '#fff', stroke: color, 'stroke-width': 1.6 });
    el('text', { x: x + 18, y: y + 30, 'font-size': 16, 'font-weight': 600, fill: color }, title); lines.forEach((l, i) => el('text', { x: x + 18, y: y + 56 + i * 20, 'font-size': 13, fill: COL.ink2 }, l)); };
  const arrow = (x1, y1, x2, y2, color, text, ty) => { el('path', { d: `M${x1},${y1} L${x2},${y2}`, stroke: color, 'stroke-width': 1.8, fill: 'none', 'marker-end': `url(#ah-${color.slice(1)})` });
    if (text) el('text', { x: (x1 + x2) / 2, y: ty, 'text-anchor': 'middle', 'font-size': 12.5, fill: color, 'font-weight': 500 }, text); };
  const defs = el('defs'); [COL.agent, COL.ink, COL.neg, '#2e7d4f'].forEach((c) => { const m = el('marker', { id: `ah-${c.slice(1)}`, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' }, undefined, defs); el('path', { d: 'M0,0 L10,5 L0,10 z', fill: c }, undefined, m); });
  box(10, 30, 230, 150, 'the language model', ['reads the 9 training images', 'and every current weight', 'as text, then writes new', 'weights and a note to itself'], COL.agent);
  box(480, 30, 210, 150, 'forward call', ['runs the network once on', 'every training image and', 'every validation image', '(one of twelve)'], COL.ink);
  box(750, 30, 140, 150, 'test set', ['214 images,', 'scored once,', 'at the very end'], '#2e7d4f');
  arrow(242, 62, 476, 62, COL.agent, 'new weights', 54);
  arrow(478, 112, 244, 112, COL.ink, 'every training prediction', 104);
  arrow(478, 160, 244, 160, COL.neg, 'one number: validation accuracy', 152);
  arrow(692, 105, 746, 105, '#2e7d4f', 'best', 97);
  el('text', { x: 40, y: 222, class: 'pencil-t' }, 'it can rewrite as much as it likes between calls');
  el('text', { x: 500, y: 222, class: 'pencil-t' }, 'it never sees a validation image');
}

/* ================================================================ the agent's notebook */
function notebookFig() {
  let id = 'pre-3', cur = 0, view = 'w', timer;
  const draw = () => {
    const s = S(id), A2 = s.methods.agent, calls = A2.calls; cur = Math.max(0, Math.min(calls.length - 1, cur));
    // entries
    const box = $('#nb-entries'); if (box.dataset.id !== id) { box.dataset.id = id; box.innerHTML = ''; let best = -1;
      calls.forEach((c, i) => { const up = c.val > best + 1e-9; const prevBest = best; if (up) best = c.val; const e = document.createElement('div'); e.className = 'entry'; e.tabIndex = 0;
        const tag = i === 0 ? '<span class="flat">first reply</span>' : up ? `<span class="up">new best (+${((c.val - prevBest) * 100).toFixed(1)})</span>` : '<span class="flat">no better</span>';
        e.innerHTML = `<div class="head"><span>Call ${c.call}</span><span class="val">${fmt(c.val, 3)}</span>${tag}${c.call === A2.submitted ? '<span class="up">handed in</span>' : ''}</div><div class="note">${c.notes}</div>` +
          (c.edited_units && c.edited_units.length ? `<div class="tags">rewrote hidden units ${c.edited_units.join(', ')}</div>` : '');
        e.addEventListener('click', () => { cur = i; draw(); }); e.addEventListener('keydown', (ev) => { if (ev.key === 'Enter') { cur = i; draw(); } }); box.appendChild(e); }); }
    $$('.entry', box).forEach((e, i) => e.classList.toggle('on', i === cur)); const on = $$('.entry', box)[cur]; if (on) { const top = on.offsetTop - box.offsetTop; if (top < box.scrollTop || top + on.offsetHeight > box.scrollTop + box.clientHeight) box.scrollTop = top - 12; }
    // chart
    const svg = $('#nb-chart'); svg.innerHTML = ''; const el = svgOf(svg);
    const gdv = s.methods.gd.final.val, rv = s.methods.ridge.final.val; const lo = Math.max(0, Math.floor((Math.min(...calls.map((c) => c.val), gdv, rv) - 0.04) * 20) / 20);
    const xs = lin(1, calls.length, 44, 380), ys = lin(lo, 1, 140, 14);
    axes(el, { x0: 36, x1: 388, y0: 140, y1: 14, xs, ys, xticks: [1, 4, 8, 12], yticks: [lo, (lo + 1) / 2, 1], yfmt: (v) => v.toFixed(2), xlabel: 'call' });
    [[gdv, COL.gd, 'gradient descent'], [rv, COL.ridge, 'ridge']].forEach(([v, c, t], j) => { el('line', { x1: 36, x2: 388, y1: ys(v), y2: ys(v), stroke: c, 'stroke-dasharray': '5 4', 'stroke-width': 1.5 });
      el('text', { x: 394, y: ys(v) + 4 + (Math.abs(gdv - rv) < 0.03 ? (j ? 9 : -5) : 0), 'font-size': 11, fill: c }, `${t} ${fmt(v)}`); });
    let best = -1; let d = ''; calls.forEach((c, i) => { const up = c.val > best + 1e-9; if (up) best = c.val; d += `${i ? 'L' : 'M'}${xs(c.call)},${ys(best)} `;
      el('circle', { cx: xs(c.call), cy: ys(c.val), r: i === cur ? 7 : 5, fill: up ? COL.agent : '#fff', stroke: up ? COL.agent : COL.ink3, 'stroke-width': 1.8 });
      if (c.call === A2.submitted) el('circle', { cx: xs(c.call), cy: ys(c.val), r: 11, fill: 'none', stroke: COL.ink, 'stroke-width': 1.4 }); });
    el('path', { d, fill: 'none', stroke: COL.agent, 'stroke-width': 1.6, opacity: 0.5 });
    el('text', { x: 44, y: 12, 'font-size': 11.5, fill: COL.ink2 }, 'validation accuracy after each call');
    // weights
    const c = calls[cur], prev = cur === 0 ? s.methods.start.net : calls[cur - 1].net; const wv = $('#nb-weights'); wv.innerHTML = '';
    const diff = (a, b) => a.map((r, i) => r.map((v, j) => v - b[i][j]));
    if (c.net.kind === 'linear') {
      const W2 = view === 'd' ? diff(c.net.W2, prev.W2) : c.net.W2; const vm = absMax(W2); const g = document.createElement('div'); g.className = 'gridset';
      W2.forEach((w, k) => g.appendChild(gridEl(w, { vmax: vm, cell: 15, gap: 1.5, label: `${view === 'd' ? 'change to ' : ''}the ${DIGITS[k]} grid` }))); wv.appendChild(g);
    } else {
      const W1 = view === 'd' ? diff(c.net.W1, prev.W1) : c.net.W1; const vm = absMax(W1); const g = document.createElement('div'); g.className = 'gridset'; g.style.gap = '8px';
      W1.forEach((w, j) => { const e = gridEl(w, { vmax: vm, cell: 5.5, gap: 0.8, label: `unit ${j}` }); if (c.edited_units.includes(j)) $('canvas', e).style.boxShadow = `0 0 0 2px ${COL.agent}`; g.appendChild(e); });
      const t = document.createElement('div'); t.style.cssText = 'font:500 .66rem/1.3 var(--sans);color:var(--ink-2);margin:6px 0 8px'; t.textContent = `16 hidden units${view === 'd' ? ' (change since previous call)' : ''}`; wv.appendChild(t); wv.appendChild(g);
      const W2 = view === 'd' ? diff(c.net.W2, prev.W2) : c.net.W2; const h = gridCanvas(null, { rows: 3, cols: 16, cell: 14, gap: 1.5 }); paintGrid(h, W2.flat(), { vmax: absMax(W2) });
      const hl = document.createElement('div'); hl.style.cssText = 'font:500 .66rem/1.3 var(--sans);color:var(--ink-2);margin:12px 0 6px'; hl.textContent = 'output weights: rows 3, 5, 8; one column per hidden unit'; wv.appendChild(hl); wv.appendChild(h);
    }
  };
  settingSeg($('#nb-set'), ORDER, (v) => { id = v; cur = 0; draw(); }, id);
  seg($('#nb-view'), [['w', 'Weights'], ['d', 'What changed']], (v) => { view = v; draw(); }, 'w');
  $('#nb-play').onclick = () => { if (timer) { clearInterval(timer); timer = null; $('#nb-play').textContent = 'Play the run'; return; } $('#nb-play').textContent = 'Pause'; cur = -1;
    timer = setInterval(() => { cur++; draw(); if (cur >= S(id).methods.agent.calls.length - 1) { clearInterval(timer); timer = null; $('#nb-play').textContent = 'Play the run'; } }, 1300); };
  draw();
}

/* ================================================================ dumbbell charts */
function rowsChart(svg, { lo = 0.65, marks, delta }) {
  svg.innerHTML = ''; const el = svgOf(svg); const xs = lin(lo, 1, 300, 800); const rowH = 40; let y = 40;
  [0.7, 0.8, 0.9, 1].filter((t) => t >= lo).forEach((t) => { el('line', { x1: xs(t), x2: xs(t), y1: 26, y2: 340, stroke: '#e3e9f0' }); el('text', { x: xs(t), y: 18, 'text-anchor': 'middle', 'font-size': 11, fill: COL.ink3, class: 'num' }, t.toFixed(1)); });
  ['Blank network', 'Pretrained network'].forEach((grp, gi) => {
    el('text', { x: 10, y: y + 6, 'font-size': 13, 'font-weight': 600, fill: COL.ink }, grp); y += 26;
    ORDER.slice(gi * 3, gi * 3 + 3).forEach((id) => {
      el('text', { x: 24, y: y + 4, 'font-size': 12.5, fill: COL.ink2 }, SETTING_NAME[id][1]); marks(el, id, y, xs);
      if (delta) { const d = delta(id); el('text', { x: 820, y: y + 4, 'font-size': 12.5, 'font-weight': 600, fill: Math.abs(d) < 0.001 ? COL.ink3 : d < 0 ? COL.gd : COL.agent, class: 'num' }, Math.abs(d) < 0.001 ? 'tie' : `${pts(d)} pts`); }
      y += rowH;
    }); y += 10;
  });
}
function wonFig() {
  rowsChart($('#won-chart'), { lo: 0.65, delta: (id) => M(id, 'agent').final.test - M(id, 'gd').final.test,
    marks: (el, id, y, xs) => { const g = M(id, 'gd').final.test, a = M(id, 'agent').final.test, r = M(id, 'ridge').final.test, f = M(id, 'full').final.test;
      el('line', { x1: xs(g), x2: xs(a), y1: y, y2: y, stroke: '#c8d2de', 'stroke-width': 4, 'stroke-linecap': 'round' });
      el('line', { x1: xs(f), x2: xs(f), y1: y - 11, y2: y + 11, stroke: COL.full, 'stroke-width': 2 });
      el('path', { d: `M${xs(r)},${y - 6} L${xs(r) + 6},${y} L${xs(r)},${y + 6} L${xs(r) - 6},${y} Z`, fill: COL.ridge });
      el('circle', { cx: xs(g), cy: y, r: 7, fill: COL.gd }); el('circle', { cx: xs(a), cy: y, r: 7, fill: COL.agent });
      if (id === 'scratch-3') { el('text', { x: xs(g) - 10, y: y - 12, 'text-anchor': 'end', class: 'pencil-t' }, 'gradient descent'); el('text', { x: xs(a) - 30, y: y - 14, 'text-anchor': 'end', class: 'pencil-t' }, 'language model'); el('text', { x: xs(f) + 6, y: y + 24, class: 'pencil-t', 'font-size': 14 }, 'all 235 images'); }
    } });
}
function firstFig() {
  rowsChart($('#first-chart'), { lo: 0.65, delta: (id) => M(id, 'agent').calls[0].test - M(id, 'gd').final.test,
    marks: (el, id, y, xs) => { const g = M(id, 'gd').final.test, f1 = M(id, 'agent').calls[0].test, a = M(id, 'agent').final.test;
      el('line', { x1: xs(f1), x2: xs(a), y1: y, y2: y, stroke: COL.agentLight, 'stroke-width': 3 });
      el('circle', { cx: xs(g), cy: y, r: 7, fill: COL.gd }); el('circle', { cx: xs(f1), cy: y, r: 6.5, fill: '#fff', stroke: COL.agent, 'stroke-width': 2.2 }); el('circle', { cx: xs(a), cy: y, r: 7, fill: COL.agent });
      if (id === 'scratch-3') { el('text', { x: xs(f1) - 4, y: y - 13, 'text-anchor': 'end', class: 'pencil-t' }, 'first reply'); el('text', { x: xs(a) + 4, y: y - 13, class: 'pencil-t' }, 'final'); }
    } });
  const svg = $('#first-chart'); const el = svgOf(svg); el('text', { x: 820, y: 18, 'font-size': 11, fill: COL.ink3 }, 'first reply vs GD');
}

/* ================================================================ templates compared */
function templatesFig() {
  const box = $('#tmpl'); const sim = A.settings['scratch-3'].similarity;
  const cols = [['gradient descent', M('scratch-3', 'gd').net, COL.gd], ['ridge regression', M('scratch-3', 'ridge').net, COL.ridge], ['the language model', M('scratch-3', 'agent').net, COL.agent]];
  box.style.cssText = 'display:grid;grid-template-columns:auto 96px auto 96px auto;align-items:center;justify-content:center;gap:4px';
  const col = ([n, net, c]) => { const d = document.createElement('div'); d.innerHTML = `<div class="k" style="color:${c};margin-bottom:10px;text-align:center">${n}</div>`; const vm = absMax(net.W2);
    net.W2.forEach((w, k) => { const g = gridEl(w, { vmax: vm, cell: 12, gap: 1.5, label: `the ${DIGITS[k]} grid` }); g.style.marginBottom = '10px'; d.appendChild(g); }); return d; };
  const note = (t) => { const d = document.createElement('div'); d.className = 'pencil'; d.style.cssText = 'text-align:center;transform:rotate(-4deg);font-size:1rem'; d.innerHTML = t; return d; };
  box.appendChild(col(cols[0])); box.appendChild(note(`&larr; ${fmt(sim.gd_ridge)} &rarr;<br>nearly the same`)); box.appendChild(col(cols[1]));
  box.appendChild(note(`&larr; ${fmt(sim.ridge_agent)} &rarr;<br>different`)); box.appendChild(col(cols[2]));
}

/* ================================================================ wrong labels */
function labelsFig() {
  let id = 'scratch-10-noisy';
  const draw = () => { const s = S(id); const X = norm16(s.train_X); const methods = [['gd', 'gradient descent', COL.gd], ['gd_head', 'gradient descent, output only', COL.gd], ['ridge', 'ridge regression', COL.ridge], ['agent', 'the language model', COL.agent]].filter(([k]) => s.methods[k]);
    const wrap = $('#labels-grid'); wrap.innerHTML = ''; const t = document.createElement('div'); t.style.cssText = `display:grid;grid-template-columns:170px repeat(${s.flipped.length}, 1fr) 70px;gap:8px 10px;align-items:center;font:400 .7rem/1.3 var(--sans)`;
    t.appendChild(document.createElement('span'));
    s.flipped.forEach((i) => { const c = document.createElement('div'); c.style.textAlign = 'center'; const th = thumb(s.train_X[i], { cell: 6.5 }); th.style.alignItems = 'center'; c.appendChild(th);
      c.insertAdjacentHTML('beforeend', `<div style="color:var(--ink-2);margin-top:4px">labelled ${DIGITS[s.train_y[i]]}<br><b>really ${DIGITS[s.train_y_clean[i]]}</b></div>`); t.appendChild(c); });
    t.insertAdjacentHTML('beforeend', '<span style="color:var(--ink-3)">true digit</span>');
    methods.forEach(([k, n, c]) => { const net = s.methods[k].net; let good = 0; t.insertAdjacentHTML('beforeend', `<span class="k" style="color:${c}">${n}</span>`);
      s.flipped.forEach((i) => { const p = predict(net, X[i]); const ok = p === s.train_y_clean[i]; if (ok) good++;
        t.insertAdjacentHTML('beforeend', `<div style="text-align:center;font-weight:600;color:${ok ? COL.agent : p === s.train_y[i] ? COL.pencil : COL.ink3}">${ok ? '✓' : '✗'} says ${DIGITS[p]}</div>`); });
      t.insertAdjacentHTML('beforeend', `<span class="num" style="font-weight:600">${good} of ${s.flipped.length}</span>`); });
    wrap.appendChild(t); };
  seg($('#lab-set'), [['scratch-10-noisy', 'Blank network'], ['pre-10-noisy', 'Pretrained network']], (v) => { id = v; draw(); }, id); draw();
}

/* ================================================================ shift and noise */
function shiftFig() {
  let id = 'scratch-3', d = [0, 0], sigma = 0;
  const draw = () => { const s = S(id); const r = rng(7); const T = s.test_X.map((x) => shiftImg(x, d[0], d[1]).map((v) => Math.max(0, Math.min(16, v + (sigma ? gauss(r) * sigma * 16 : 0)))));
    const Xt = norm16(T), Xc = norm16(s.test_X); const yt = s.test_y;
    const methods = [['gd', 'gradient descent', COL.gd], ['ridge', 'ridge regression', COL.ridge], ['agent', 'the language model', COL.agent]];
    const svg = $('#sh-chart'); svg.innerHTML = ''; const el = svgOf(svg); const xs = lin(0, 1, 170, 520);
    [0, 0.25, 0.5, 0.75, 1].forEach((t) => { el('line', { x1: xs(t), x2: xs(t), y1: 14, y2: 168, stroke: '#e3e9f0' }); el('text', { x: xs(t), y: 186, 'text-anchor': 'middle', 'font-size': 11, fill: COL.ink3, class: 'num' }, t); });
    el('line', { x1: xs(1 / 3), x2: xs(1 / 3), y1: 14, y2: 168, stroke: COL.ink3, 'stroke-dasharray': '3 3' }); el('text', { x: xs(1 / 3) + 4, y: 166, 'font-size': 11, fill: COL.ink3 }, 'chance');
    methods.forEach(([k, n, c], i) => { const net = s.methods[k].net; const a = accuracy(net, Xt, yt), a0 = accuracy(net, Xc, yt); const y = 30 + i * 48;
      el('text', { x: 160, y: y + 5, 'text-anchor': 'end', 'font-size': 12.5, fill: c, 'font-weight': 600 }, n);
      el('rect', { x: xs(0), y: y - 9, width: xs(a) - xs(0), height: 18, rx: 3, fill: c });
      el('line', { x1: xs(a0), x2: xs(a0), y1: y - 14, y2: y + 14, stroke: COL.ink, 'stroke-width': 1.6 });
      el('text', { x: xs(Math.max(a, a0)) + 8, y: y + 5, 'font-size': 12, fill: COL.ink, class: 'num', 'font-weight': 600 }, fmt(a));
      if (i === 0 && (d[0] || d[1] || sigma)) el('text', { x: xs(a0) + 4, y: y - 16, class: 'pencil-t', 'font-size': 14 }, 'before'); });
    el('text', { x: xs(0.5), y: 204, 'text-anchor': 'middle', 'font-size': 11.5, fill: COL.ink2 }, 'fraction of 214 test digits right');
    const sm = $('#sh-sample'); sm.innerHTML = ''; sm.style.width = '172px'; [0, 1, 2].forEach((k) => s.test_y.map((c, i) => (c === k ? i : -1)).filter((i) => i >= 0).slice(0, 4).forEach((i) => sm.appendChild(thumb(T[i], { cell: 4.2 })))); };
  settingSeg($('#sh-set'), ['scratch-3', 'pre-3', 'scratch-10'], (v) => { id = v; draw(); }, id);
  seg($('#sh-move'), [['0,0', 'none'], ['-1,0', 'left'], ['1,0', 'right'], ['0,-1', 'up'], ['0,1', 'down']], (v) => { d = v.split(',').map(Number); draw(); }, '0,0');
  $('#sh-noise').oninput = (e) => { sigma = +e.target.value; $('#sh-noise-v').textContent = sigma.toFixed(2); draw(); }; draw();
}

/* ================================================================ hidden units */
function unitsFig() {
  let id = 'pre-10', after = true;
  const draw = () => { const W0 = R.pretrained.W1, W1 = M(id, 'agent').net.W1; const changed = W1.map((w, j) => w.some((v, p) => Math.abs(v - W0[j][p]) > 1e-3)); const W = after ? W1 : W0; const vm = absMax(W);
    const box = $('#units'); box.innerHTML = ''; const g = document.createElement('div'); g.className = 'gridset'; g.style.gap = '14px';
    W.forEach((w, j) => { const e = gridEl(w, { vmax: vm, cell: 9, gap: 1, label: `unit ${j}` }); if (changed[j]) $('canvas', e).style.boxShadow = `0 0 0 2px ${COL.agent}`; g.appendChild(e); });
    box.appendChild(g); const trueMax = Math.max(...W.flat().map(Math.abs)); const near = W.flat().filter((v) => Math.abs(v) < 0.05 * trueMax).length / W.flat().length;
    box.insertAdjacentHTML('beforeend', `<p class="pencil" style="margin:14px 0 0">${changed.filter(Boolean).length} of 16 rewritten &middot; ${Math.round(near * 100)}% of these weights are close to zero (under 5% of the largest)</p>`); };
  settingSeg($('#u-set'), ['pre-10', 'pre-3', 'pre-10-noisy'], (v) => { id = v; draw(); }, id);
  seg($('#u-view'), [['0', 'Pretrained'], ['1', "After the model's edits"]], (v) => { after = v === '1'; draw(); }, '1'); draw();
}

/* ================================================================ cost */
function costFig() {
  const s = S('scratch-3'); const X = norm16(s.train_X), y = s.train_y; const net = { kind: 'linear', W2: [0, 1, 2].map(() => Array(64).fill(0)), b2: [0, 0, 0] };
  const t0 = performance.now(); for (let i = 0; i < 300; i++) gdStep(net, X, y); const ms = Math.max(0.1, performance.now() - t0);
  const secs = A.settings['scratch-3'].run_secs; const tok = A.settings['scratch-3'].run_tokens;
  const svg = $('#cost-chart'); const el = svgOf(svg); const xs = (v) => 250 + (Math.log10(v) + 1) / 7 * 600; // 0.1 ms .. 1e6 ms
  [0.1, 1, 10, 100, 1000, 1e4, 1e5, 1e6].forEach((v) => { el('line', { x1: xs(v), x2: xs(v), y1: 20, y2: 150, stroke: '#e3e9f0' }); el('text', { x: xs(v), y: 168, 'text-anchor': 'middle', 'font-size': 11, fill: COL.ink3, class: 'num' }, v >= 1000 ? `${v / 1000} s` : `${v} ms`); });
  [[`gradient descent, 300 steps`, ms, COL.gd, `${ms < 10 ? ms.toFixed(1) : Math.round(ms)} ms`], [`the language model, 12 calls`, secs * 1000, COL.agent, `${Math.round(secs)} s, ${Math.round((tok.in + tok.out) / 1000)}k tokens`]].forEach(([n, v, c, lab], i) => {
    const y = 50 + i * 60; el('text', { x: 240, y: y + 5, 'text-anchor': 'end', 'font-size': 13, fill: c, 'font-weight': 600 }, n);
    el('rect', { x: xs(0.1), y: y - 12, width: xs(v) - xs(0.1), height: 24, rx: 3, fill: c }); const inside = xs(v) > 760; el('text', { x: inside ? xs(v) - 8 : xs(v) + 8, y: y + 5, 'text-anchor': inside ? 'end' : 'start', 'font-size': 12.5, fill: inside ? '#fff' : COL.ink, 'font-weight': 600, class: 'num' }, lab); });
  el('text', { x: 550, y: 192, 'text-anchor': 'middle', 'font-size': 11.5, fill: COL.ink2 }, 'wall-clock time, log scale');
  const ratio = secs * 1000 / ms; el('text', { x: xs(Math.sqrt(ms * secs * 1000)), y: 22, 'text-anchor': 'middle', class: 'pencil-t' }, `about ${ratio > 1e5 ? Math.round(ratio / 1e4) * 1e4 : Math.round(ratio / 100) * 100} times longer`);
}

/* ================================================================ boot */
loadData().then(() => {
  setupGuesses();
  [heroFig, explainFig, padFig, gdFig, stairFig, gameFig, rulesFig, notebookFig, wonFig, firstFig, templatesFig, labelsFig, shiftFig, unitsFig, costFig].forEach((f) => {
    try { f(); } catch (e) { console.error(f.name, e); }
  });
});
