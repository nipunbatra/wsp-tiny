/* Shared helpers: data, maths, grid painting, tiny SVG charts, guess/reveal component. No dependencies. */
'use strict';
const W = window;
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const CSSV = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const COL = { ink: '#18202b', ink2: '#485466', ink3: '#7b8696', rule: '#d9e0e8', pencil: '#dd4a2e', pos: '#b8336a', neg: '#2d5b9a',
  gd: '#c7851a', agent: '#0e8a6e', agentLight: '#8fcab8', ridge: '#7b5ea7', full: '#64748b', start: '#b9c2cd' };
const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;
const DIGITS = [3, 5, 8];
const SETTING_NAME = {
  'scratch-10': ['Blank network', '10 examples per digit'], 'scratch-3': ['Blank network', '3 examples per digit'],
  'scratch-10-noisy': ['Blank network', '10 examples, 20% mislabelled'], 'pre-10': ['Pretrained network', '10 examples per digit'],
  'pre-3': ['Pretrained network', '3 examples per digit'], 'pre-10-noisy': ['Pretrained network', '10 examples, 20% mislabelled'] };
const ORDER = ['scratch-10', 'scratch-3', 'scratch-10-noisy', 'pre-10', 'pre-3', 'pre-10-noisy'];

/* ---------------- maths ---------------- */
const relu = (v) => (v > 0 ? v : 0);
function hidden(net, x) { return net.kind === 'linear' ? x : net.W1.map((w, j) => relu(w.reduce((s, wi, p) => s + wi * x[p], net.b1[j]))); }
function logits(net, x) { const h = hidden(net, x); return net.W2.map((w, k) => w.reduce((s, wi, j) => s + wi * h[j], net.b2[k])); }
const argmax = (a) => a.reduce((bi, v, i) => (v > a[bi] ? i : bi), 0);
const predict = (net, x) => argmax(logits(net, x));
const norm16 = (X) => X.map((r) => r.map((v) => v / 16));
function accuracy(net, X, y) { let c = 0; for (let i = 0; i < X.length; i++) if (predict(net, X[i]) === y[i]) c++; return c / X.length; }
function xent(net, X, y) { let s = 0; X.forEach((x, i) => { const z = logits(net, x); const m = Math.max(...z); s += m + Math.log(z.reduce((a, v) => a + Math.exp(v - m), 0)) - z[y[i]]; }); return s / X.length; }
const clone = (o) => JSON.parse(JSON.stringify(o));
/** Display scale for weights: the 97th percentile of |w|, so a few large weights don't wash out the rest. */
const absMax = (a) => { const v = a.flat(3).map(Math.abs).sort((p, q) => p - q); return Math.max(1e-6, v[Math.min(v.length - 1, Math.floor(v.length * 0.97))]); };
function shiftImg(x, dx, dy) { const o = Array(64).fill(0); for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) { const r2 = r + dy, c2 = c + dx; if (r2 >= 0 && r2 < 8 && c2 >= 0 && c2 < 8) o[r2 * 8 + c2] = x[r * 8 + c]; } return o; }
function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
function gauss(r) { let u = 0, v = 0; while (!u) u = r(); while (!v) v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
const fmt = (v, d = 2) => v.toFixed(d);
const pts = (v) => `${v >= 0 ? '+' : '−'}${Math.abs(v * 100).toFixed(1)}`;

/* ---------------- colour ---------------- */
const hex = (h) => [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];
const MID = [243, 245, 248], POS = hex(COL.pos), NEG = hex(COL.neg), INK = hex(COL.ink), BLANK = [236, 241, 246];
function weightRGB(v, vmax) {
  const t = Math.max(-1, Math.min(1, v / (vmax || 1))); const a = Math.pow(Math.abs(t), 0.62); const end = t >= 0 ? POS : NEG;
  return MID.map((m, i) => Math.round(m + (end[i] - m) * a));
}
function inkRGB(v) { const a = Math.min(1, Math.max(0, v / 16)); return BLANK.map((m, i) => Math.round(m + (INK[i] - m) * Math.pow(a, 0.9))); }
const rgb = (c) => `rgb(${c[0]},${c[1]},${c[2]})`;

/* ---------------- grids on canvas (crisp at any DPR) ---------------- */
/** Make (or resize) a canvas for an n×n grid of `cell` px cells with `gap` px gutters. Returns {cv, ctx, size}. */
function gridCanvas(cv, { n = 8, cell = 24, gap = 2, rows, cols } = {}) {
  rows = rows || n; cols = cols || n; const dpr = Math.min(3, W.devicePixelRatio || 1);
  const w = cols * cell + (cols - 1) * gap, h = rows * cell + (rows - 1) * gap;
  cv = cv || document.createElement('canvas'); cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); cv.style.width = `${w}px`; cv.style.height = `${h}px`;
  const ctx = cv.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); cv._g = { cell, gap, rows, cols, w, h }; return cv;
}
/** Paint values onto a grid canvas. kind: 'weight' (diverging, needs vmax) or 'digit' (0..16 ink). opts.reveal(i) -> 0..1 for staged drawing. */
function paintGrid(cv, values, { kind = 'weight', vmax, reveal, outline, numbers } = {}) {
  const { cell, gap, rows, cols, w, h } = cv._g; const ctx = cv.getContext('2d'); ctx.clearRect(0, 0, w, h);
  const r = Math.max(1.5, cell * 0.16);
  for (let i = 0; i < rows * cols; i++) {
    const x = (i % cols) * (cell + gap), y = Math.floor(i / cols) * (cell + gap); const k = reveal ? reveal(i) : 1;
    ctx.fillStyle = rgb(kind === 'digit' ? BLANK : MID); roundRect(ctx, x, y, cell, cell, r); ctx.fill();
    if (k <= 0) continue;
    const c = kind === 'digit' ? inkRGB(values[i]) : weightRGB(values[i], vmax);
    const s = cell * (0.35 + 0.65 * k); ctx.globalAlpha = Math.min(1, k * 1.4);
    ctx.fillStyle = rgb(c); roundRect(ctx, x + (cell - s) / 2, y + (cell - s) / 2, s, s, r * (s / cell)); ctx.fill(); ctx.globalAlpha = 1;
    if (numbers && k > 0.6) { const v = values[i]; ctx.fillStyle = (kind === 'digit' ? v > 8 : Math.abs(v / (vmax || 1)) > 0.55) ? '#fff' : COL.ink2;
      ctx.font = `500 ${Math.max(8, cell * 0.38)}px "IBM Plex Sans"`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText(numbers(v), x + cell / 2, y + cell / 2 + 0.5); }
  }
  if (outline != null) { const list = Array.isArray(outline) ? outline : [outline]; ctx.strokeStyle = COL.ink; ctx.lineWidth = 2;
    list.forEach((i) => { const x = (i % cols) * (cell + gap), y = Math.floor(i / cols) * (cell + gap); roundRect(ctx, x - 1, y - 1, cell + 2, cell + 2, r + 1); ctx.stroke(); }); }
}
function roundRect(ctx, x, y, w, h, r) { ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r); ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath(); }
/** Labelled grid element: <div class="gcell"><canvas/><div class="lab">..</div></div> */
function gridEl(values, { kind = 'weight', vmax, cell = 16, gap = 1.5, label = '', right = '', outlineCls } = {}) {
  const d = document.createElement('div'); d.className = 'gcell' + (outlineCls ? ` ${outlineCls}` : '');
  const cv = gridCanvas(null, { cell, gap }); paintGrid(cv, values, { kind, vmax }); d.appendChild(cv);
  if (label || right) { const l = document.createElement('div'); l.className = 'lab'; l.innerHTML = `<span>${label}</span><span>${right}</span>`; d.appendChild(l); }
  return d;
}
function thumb(x, { cls = '', cap = '', cell = 4.5 } = {}) {
  const d = document.createElement('div'); d.className = 'thumb ' + cls; const cv = gridCanvas(null, { cell, gap: 0.6 }); paintGrid(cv, x, { kind: 'digit' }); d.appendChild(cv);
  if (cap) { const s = document.createElement('span'); s.innerHTML = cap; d.appendChild(s); } return d;
}

/* ---------------- tiny SVG ---------------- */
const SVGNS = 'http://www.w3.org/2000/svg';
function svgOf(svg) { return (tag, a = {}, text, parent = svg) => { const e = document.createElementNS(SVGNS, tag); for (const k in a) e.setAttribute(k, a[k]); if (text !== undefined) e.textContent = text; parent.appendChild(e); return e; }; }
function lin(d0, d1, r0, r1) { return (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0); }

/* ---------------- make-a-guess / quick-check ---------------- */
/** <div class="guess" data-answer="b" data-unlocks="#fig-id"> .q, .opts button[data-k], .why */
function setupGuesses() {
  $$('.guess').forEach((g) => {
    const ans = g.dataset.answer; const target = g.dataset.unlocks ? $(g.dataset.unlocks) : null;
    if (target) { target.classList.add('awaits', 'hidden'); if (!$('.veil', target)) { const v = document.createElement('div'); v.className = 'veil'; v.innerHTML = 'Make your guess above first.<br>(Or skip it, if you must.)'; target.appendChild(v); } }
    const reveal = () => { g.classList.add('done'); if (target) target.classList.remove('hidden'); g.dispatchEvent(new CustomEvent('revealed', { bubbles: true })); };
    $$('.opts button', g).forEach((b) => b.addEventListener('click', () => {
      if (g.classList.contains('done')) return;
      $$('.opts button', g).forEach((o) => { if (o.dataset.k === ans) o.classList.add('right'); });
      if (b.dataset.k !== ans) b.classList.add('wrong');
      const say = $('.verdict', g); if (say) say.textContent = b.dataset.k === ans ? 'Right.' : 'Not quite.';
      const ex = b.dataset.why ? `<p>${b.dataset.why}</p>` : ''; const slot = $('.picked', g); if (slot) slot.innerHTML = ex;
      reveal();
    }));
    const sk = $('.skip', g); if (sk) sk.addEventListener('click', () => { $$('.opts button', g).forEach((o) => { if (o.dataset.k === ans) o.classList.add('right'); }); reveal(); });
  });
}

/* ---------------- data ---------------- */
let R, A, MORE, SEEDS, MODELS;
async function loadData() {
  const get = (f) => fetch(`data/${f}?v=6.0`).then((x) => x.json());
  const [r, a, m, sd, md] = await Promise.all([get('results.json'), get('analysis.json'), get('more.json').catch(() => null), get('seeds.json').catch(() => null), get('models.json').catch(() => null)]);
  R = r; A = a; MORE = m; SEEDS = sd; MODELS = md; return [R, A, MORE];
}
