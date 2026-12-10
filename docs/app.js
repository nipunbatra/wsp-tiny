/* Programming weights by reading them: interactive article. Plain JS, no dependencies. Data: data/results.json */
'use strict';
const COL = { gd: '#e8772e', gdHead: '#f2b27f', agent: '#14a38b', ridge: '#d9468e', full: '#7c5cd6', start: '#b8b2a7', accent: '#c44536', val: '#2f6db5', soft: '#57606a', muted: '#8c959f' };
const $ = (id) => document.getElementById(id);
const SVGNS = 'http://www.w3.org/2000/svg';
let R; // results
const CL = () => R.classes;

/* ---------------------------------------------------------------- maths */
const relu = (v) => (v > 0 ? v : 0);
function hidden(net, x) {
  if (net.kind === 'linear') return x;
  return net.W1.map((w, j) => relu(w.reduce((s, wi, p) => s + wi * x[p], net.b1[j])));
}
function logits(net, x) { const h = hidden(net, x); return net.W2.map((w, k) => w.reduce((s, wi, j) => s + wi * h[j], net.b2[k])); }
const argmax = (a) => a.reduce((bi, v, i) => (v > a[bi] ? i : bi), 0);
const predict = (net, x) => argmax(logits(net, x));
const scale = (X) => X.map((r) => r.map((v) => v / 16));
function accuracy(net, X, y) { let c = 0; X.forEach((x, i) => { if (predict(net, x) === y[i]) c++; }); return c / X.length; }
function xent(net, X, y) {
  let s = 0;
  X.forEach((x, i) => { const z = logits(net, x); const m = Math.max(...z); const lse = m + Math.log(z.reduce((a, v) => a + Math.exp(v - m), 0)); s += lse - z[y[i]]; });
  return s / X.length;
}

/* ---------------------------------------------------------------- drawing */
function digitCanvas(x, cls = '') {
  const c = document.createElement('canvas'); c.width = 8; c.height = 8; if (cls) c.className = cls;
  const g = c.getContext('2d'); const im = g.createImageData(8, 8);
  x.forEach((v, p) => { const t = 255 - Math.round((v / 16) * 235); im.data.set([t, t, t * 0.98, 255], p * 4); });
  g.putImageData(im, 0, 0); return c;
}
function wColor(v, vmax) {
  const t = Math.max(-1, Math.min(1, v / (vmax || 1)));
  const a = Math.abs(t) ** 0.8;
  const [r, g, b] = t >= 0 ? [200, 56, 44] : [47, 109, 181];
  return [Math.round(255 + (r - 255) * a), Math.round(255 + (g - 255) * a), Math.round(255 + (b - 255) * a)];
}
function paintWeights(c, w, vmax, rows = 8, cols = 8) {
  c.width = cols; c.height = rows; const g = c.getContext('2d'); const im = g.createImageData(cols, rows);
  w.forEach((v, p) => { const [r, gg, b] = wColor(v, vmax); im.data.set([r, gg, b, 255], p * 4); });
  g.putImageData(im, 0, 0);
}
const absMax = (arrs) => Math.max(1e-6, ...arrs.flat(2).map(Math.abs));
function wcell(w, vmax, label, cls = '') {
  const d = document.createElement('div'); d.className = 'wcell ' + cls;
  const c = document.createElement('canvas'); paintWeights(c, w, vmax); d.appendChild(c);
  const s = document.createElement('span'); s.textContent = label; d.appendChild(s); return d;
}
/** Weights of a net as DOM: linear -> 3 templates; mlp -> 16 hidden units + head matrix. `prev` draws a diff instead. */
function netView(el, net, { prev = null, edited = [] } = {}) {
  el.innerHTML = '';
  const sub = (a, b) => (b ? a.map((r, i) => (Array.isArray(r) ? r.map((v, j) => v - b[i][j]) : r - b[i])) : a);
  if (net.kind === 'linear') {
    const W = sub(net.W2, prev && prev.W2); const vm = absMax(W);
    const row = document.createElement('div'); row.className = 'wrow';
    W.forEach((w, k) => row.appendChild(wcell(w, vm, `W['${CL()[k]}']`)));
    el.appendChild(row); return;
  }
  const W1 = sub(net.W1, prev && prev.W1); const vm = absMax(W1);
  const row = document.createElement('div'); row.className = 'wrow';
  W1.forEach((w, j) => row.appendChild(wcell(w, vm, `h${j}`, 'small' + (edited.includes(j) ? ' edited' : ''))));
  el.appendChild(row);
  const W2 = sub(net.W2, prev && prev.W2); const vm2 = absMax(W2);
  const hd = document.createElement('div'); hd.className = 'headmat';
  const c = document.createElement('canvas'); paintWeights(c, W2.flat(), vm2, W2.length, W2[0].length); hd.appendChild(c);
  const s = document.createElement('div'); s.className = 'small'; s.textContent = `head W2: rows ${CL().join(', ')} × 16 hidden units` + (edited.length ? ` · teal outline = hidden unit rewritten in this call` : '');
  hd.appendChild(s); el.appendChild(hd);
}

/* ---------------------------------------------------------------- tiny SVG charts */
function chart(svg, { xmax, ymin = 0, ymax = 1, xlabel = '', ylabel = '', W = 460, H = 230, xticks, yticks = [0, 0.25, 0.5, 0.75, 1], yfmt = (v) => v, y2, mr } = {}) {
  svg.innerHTML = '';
  const m = { l: 46, r: mr ?? (y2 ? 46 : 14), t: 12, b: 38 };
  const X = (v) => m.l + (v / xmax) * (W - m.l - m.r);
  const Y = (v) => H - m.b - ((v - ymin) / (ymax - ymin)) * (H - m.t - m.b);
  const el = (tag, attrs, text) => { const e = document.createElementNS(SVGNS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text !== undefined) e.textContent = text; svg.appendChild(e); return e; };
  yticks.forEach((t) => { el('line', { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: 'grid' }); el('text', { x: m.l - 6, y: Y(t) + 4, 'text-anchor': 'end', class: 'tick' }, yfmt(t)); });
  (xticks || [0, xmax / 2, xmax].map(Math.round)).forEach((t) => el('text', { x: X(t), y: H - m.b + 15, 'text-anchor': 'middle', class: 'tick' }, t));
  el('line', { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: 'axis' });
  el('text', { x: (m.l + W - m.r) / 2, y: H - 6, 'text-anchor': 'middle', class: 'lbl' }, xlabel);
  el('text', { x: 12, y: (m.t + H - m.b) / 2, 'text-anchor': 'middle', class: 'lbl', transform: `rotate(-90 12 ${(m.t + H - m.b) / 2})` }, ylabel);
  const line = (pts, attrs) => el('polyline', { points: pts.map(([a, b]) => `${X(a)},${Y(b)}`).join(' '), fill: 'none', ...attrs });
  return { X, Y, el, line, m, W, H };
}

/* ---------------------------------------------------------------- sections */
function settingOptions(sel, filter = () => true, def) {
  Object.entries(R.settings).filter(([, s]) => filter(s)).forEach(([id, s]) => { const o = document.createElement('option'); o.value = id; o.textContent = s.title; sel.appendChild(o); });
  if (def) sel.value = def;
}

function hero() {
  const s = R.settings['scratch-10'] || Object.values(R.settings)[0];
  const draw = (cv, net, vm) => {
    const g = cv.getContext('2d'); g.clearRect(0, 0, cv.width, cv.height); g.imageSmoothingEnabled = false;
    net.W2.forEach((w, k) => { const c = document.createElement('canvas'); paintWeights(c, w, vm); g.drawImage(c, 6 + k * 140, 6, 128, 128); });
  };
  const gdF = s.methods.gd.frames, ag = [s.methods.start.net, ...s.methods.agent.calls.map((c) => c.net)];
  const vg = absMax(gdF.map((f) => f.net.W2)), va = absMax(ag.map((n) => n.W2));
  let i = 0;
  setInterval(() => { draw($('hero-gd'), gdF[i % gdF.length].net, vg); draw($('hero-agent'), ag[i % ag.length], va); i++; }, 450);
}

function dataViewer() {
  const sel = $('data-setting'); settingOptions(sel);
  const render = () => {
    const s = R.settings[sel.value]; const el = $('data-grid'); el.innerHTML = '';
    CL().forEach((c, k) => {
      const lab = document.createElement('div'); lab.className = 'row-label'; lab.textContent = `given label ${c}`; el.appendChild(lab);
      s.train_X.forEach((x, i) => {
        if (s.train_y[i] !== k) return;
        const cell = document.createElement('div'); cell.className = 'cell';
        const flip = s.train_y[i] !== s.train_y_clean[i];
        cell.appendChild(digitCanvas(x, flip ? 'flip' : ''));
        const t = document.createElement('span'); t.textContent = flip ? `really ${CL()[s.train_y_clean[i]]}` : `#${i}`; cell.appendChild(t);
        el.appendChild(cell);
      });
    });
  };
  sel.onchange = render; render();
}

function liveGD() {
  const sel = $('gd-setting'); settingOptions(sel, (s) => s.kind === 'linear', 'scratch-10');
  let st, timer = null;
  const reset = () => {
    const s = R.settings[sel.value];
    st = { s, X: scale(s.train_X), y: s.train_y, Xv: scale(s.val_X), yv: s.val_y, net: { kind: 'linear', W2: [0, 1, 2].map(() => Array(64).fill(0)), b2: [0, 0, 0] }, step: 0, hist: [], changed: 0 };
    st.hist.push([0, accuracy(st.net, st.X, st.y), accuracy(st.net, st.Xv, st.yv)]);
    stop(); render();
  };
  const lr = () => 10 ** parseFloat($('gd-lr').value);
  const step = () => {
    const { X, y, net } = st; const gW = [0, 1, 2].map(() => Array(64).fill(0)); const gb = [0, 0, 0];
    X.forEach((x, i) => {
      const z = logits(net, x); const m = Math.max(...z); const e = z.map((v) => Math.exp(v - m)); const S = e.reduce((a, v) => a + v, 0);
      e.forEach((ev, k) => { const p = ev / S - (k === y[i] ? 1 : 0); gb[k] += p / X.length; for (let q = 0; q < 64; q++) gW[k][q] += (p * x[q]) / X.length; });
    });
    let ch = 0; const a = lr();
    for (let k = 0; k < 3; k++) { for (let q = 0; q < 64; q++) { const d = a * gW[k][q]; if (Math.abs(d) > 1e-3) ch++; net.W2[k][q] -= d; } const d = a * gb[k]; if (Math.abs(d) > 1e-3) ch++; net.b2[k] -= d; }
    st.step++; st.changed = ch; st.hist.push([st.step, accuracy(net, X, y), accuracy(net, st.Xv, st.yv)]);
  };
  const render = () => {
    const vm = absMax(st.net.W2); const el = $('gd-weights'); el.innerHTML = '';
    st.net.W2.forEach((w, k) => el.appendChild(wcell(w, vm, `W['${CL()[k]}']`)));
    $('gd-stepn').textContent = st.step; $('gd-changed').textContent = st.changed; $('gd-lr-v').textContent = lr().toFixed(2);
    const xmax = Math.max(50, st.step);
    const c = chart($('gd-chart'), { xmax, xlabel: 'gradient step', ylabel: 'accuracy' });
    c.line(st.hist.map((h) => [h[0], h[1]]), { stroke: COL.gd, 'stroke-width': 2, opacity: 0.45 });
    c.line(st.hist.map((h) => [h[0], h[2]]), { stroke: COL.gd, 'stroke-width': 3 });
    const last = st.hist[st.hist.length - 1];
    c.el('text', { x: c.W - 20, y: c.Y(last[1]) - 6, 'text-anchor': 'end', class: 'lbl', fill: COL.gd }, `train ${last[1].toFixed(2)}`);
    c.el('text', { x: c.W - 20, y: c.Y(last[2]) + 16, 'text-anchor': 'end', class: 'lbl' }, `validation ${last[2].toFixed(2)}`);
  };
  const stop = () => { if (timer) clearInterval(timer); timer = null; $('gd-play').textContent = '▶ train'; };
  $('gd-play').onclick = () => { if (timer) return stop(); $('gd-play').textContent = '❚❚ pause'; timer = setInterval(() => { if (st.step >= 400) return stop(); step(); render(); }, 60); };
  $('gd-step').onclick = () => { step(); render(); };
  $('gd-reset').onclick = reset; sel.onchange = reset; $('gd-lr').oninput = () => { $('gd-lr-v').textContent = lr().toFixed(2); };
  reset();
}

function nonDiff() {
  const s = R.settings['scratch-10']; const base = s.methods.gd.net; const Xv = scale(s.val_X), yv = s.val_y;
  let sel = { k: 0, p: 0 };
  { let best = 0; base.W2[0].forEach((v, p) => { if (Math.abs(v) > Math.abs(base.W2[0][best])) best = p; }); sel.p = best; }
  const ds = Array.from({ length: 161 }, (_, i) => -8 + i * 0.1);
  let curve = [];
  const compute = () => {
    curve = ds.map((d) => { const n = { ...base, W2: base.W2.map((r) => r.slice()) }; n.W2[sel.k][sel.p] += d; return [d, accuracy(n, Xv, yv), xent(n, Xv, yv)]; });
  };
  const render = () => {
    const d = parseFloat($('nd-delta').value); $('nd-delta-v').textContent = d.toFixed(2);
    const n = { ...base, W2: base.W2.map((r) => r.slice()) }; n.W2[sel.k][sel.p] += d;
    const vm = absMax(base.W2); const el = $('nd-weights'); el.innerHTML = '';
    n.W2.forEach((w, k) => {
      const cell = wcell(w, vm, `W['${CL()[k]}']`); const cv = cell.querySelector('canvas');
      if (k === sel.k) { const g = cv.getContext('2d'); g.strokeStyle = '#111'; g.lineWidth = 0.25; g.strokeRect((sel.p % 8) + 0.12, Math.floor(sel.p / 8) + 0.12, 0.76, 0.76); }
      cv.onclick = (ev) => { const r = cv.getBoundingClientRect(); const col = Math.floor(((ev.clientX - r.left) / r.width) * 8), row = Math.floor(((ev.clientY - r.top) / r.height) * 8); sel = { k, p: row * 8 + col }; $('nd-delta').value = 0; compute(); render(); };
      el.appendChild(cell);
    });
    const lmax = Math.max(...curve.map((c) => c[2])), lmin = Math.min(...curve.map((c) => c[2]));
    const amin = Math.min(...curve.map((c) => c[1])) - 0.02;
    const ymin = Math.max(0, Math.floor(amin * 20) / 20);
    const c = chart($('nd-chart'), { xmax: 16, ymin, ymax: 1, xlabel: `change added to W['${CL()[sel.k]}'][${sel.p}]`, ylabel: 'validation accuracy', xticks: [], y2: true, yticks: [ymin, (ymin + 1) / 2, 1], yfmt: (v) => v.toFixed(2) });
    const X = (v) => c.X(v + 8);
    [-8, -4, 0, 4, 8].forEach((t) => c.el('text', { x: X(t), y: c.H - c.m.b + 15, 'text-anchor': 'middle', class: 'tick' }, t));
    const yL = (v) => c.Y(ymin + ((v - lmin) / (lmax - lmin || 1)) * (1 - ymin));
    c.el('polyline', { points: curve.map(([d2, a]) => `${X(d2)},${c.Y(a)}`).join(' '), fill: 'none', stroke: COL.val, 'stroke-width': 3 });
    c.el('polyline', { points: curve.map(([d2, , l]) => `${X(d2)},${yL(l)}`).join(' '), fill: 'none', stroke: COL.gd, 'stroke-width': 2.5 });
    c.el('line', { x1: X(d), x2: X(d), y1: c.m.t, y2: c.H - c.m.b, stroke: '#111', 'stroke-dasharray': '4 4' });
    c.el('text', { x: c.m.l + 8, y: c.m.t + 12, class: 'lbl', fill: COL.val }, `accuracy ${accuracy(n, Xv, yv).toFixed(3)}`);
    c.el('text', { x: c.W - c.m.r - 8, y: c.m.t + 12, 'text-anchor': 'end', class: 'lbl', fill: COL.gd }, `cross-entropy ${xent(n, Xv, yv).toFixed(3)}`);
  };
  $('nd-delta').oninput = render; compute(); render();
}

function agentReplay() {
  const sel = $('ag-setting'); settingOptions(sel, () => true, 'pre-10-noisy');
  let i = 0, timer = null;
  const render = () => {
    const s = R.settings[sel.value]; const A = s.methods.agent; const calls = A.calls; i = Math.max(0, Math.min(calls.length - 1, i));
    const c0 = calls[i]; const prev = i === 0 ? s.methods.start.net : calls[i - 1].net;
    $('ag-calln').textContent = c0.call; $('ag-total').textContent = calls.length;
    netView($('ag-weights'), c0.net, { edited: c0.edited_units });
    netView($('ag-diff'), c0.net, { prev, edited: c0.edited_units });
    $('ag-notes').textContent = `“${c0.notes}”`;
    const tr = $('ag-train'); tr.innerHTML = '';
    s.train_X.forEach((x, j) => {
      const ok = c0.train_pred[j] === s.train_y[j]; const cell = document.createElement('div'); cell.className = 'cell';
      cell.appendChild(digitCanvas(x, ok ? 'ok' : 'bad'));
      const flip = s.train_y[j] !== s.train_y_clean[j];
      const t = document.createElement('span'); t.textContent = `${CL()[c0.train_pred[j]]}${flip ? '*' : ''}`; t.title = flip ? `label flipped: given ${CL()[s.train_y[j]]}, really ${CL()[s.train_y_clean[j]]}` : ''; cell.appendChild(t);
      tr.appendChild(cell);
    });
    const vals = calls.map((c) => c.val);
    const lo = Math.max(0, Math.floor((Math.min(...vals, s.methods.gd.final.val, s.methods.ridge.final.val, ...calls.map((c) => c.train)) - 0.05) * 10) / 10);
    const ch = chart($('ag-chart'), { xmax: calls.length + 1, ymin: lo, ymax: 1, xlabel: 'forward call (filled = new best, hollow = tried, not better)', ylabel: 'accuracy', xticks: [1, 4, 8, 12].filter((t) => t <= calls.length), yticks: [lo, (lo + 1) / 2, 1], yfmt: (v) => v.toFixed(2), mr: 118 });
    const hline = (v, color, dash, text) => { ch.el('line', { x1: ch.m.l, x2: ch.W - ch.m.r, y1: ch.Y(v), y2: ch.Y(v), stroke: color, 'stroke-dasharray': dash, 'stroke-width': 2 }); ch.el('text', { x: ch.W - ch.m.r + 6, y: ch.Y(v) + (text.startsWith('ridge') && Math.abs(s.methods.gd.final.val - s.methods.ridge.final.val) < 0.04 ? 12 : -2), 'text-anchor': 'start', class: 'lbl', fill: color, style: 'font-size:11px' }, text); };
    hline(s.methods.gd.final.val, COL.gd, '7 5', `grad. descent ${s.methods.gd.final.val.toFixed(2)}`);
    hline(s.methods.ridge.final.val, COL.ridge, '2 4', `ridge ${s.methods.ridge.final.val.toFixed(2)}`);
    ch.line(calls.map((c) => [c.call, c.train]), { stroke: COL.agent, 'stroke-width': 1.5, opacity: 0.35 });
    let best = -1; let path = '';
    calls.forEach((c) => { const nb = c.val > best + 1e-9; if (nb) best = c.val; path += `${path ? ' L' : 'M'}${ch.X(c.call)},${ch.Y(best)}`;
      ch.el('circle', { cx: ch.X(c.call), cy: ch.Y(c.val), r: c.call === c0.call ? 8 : 6, fill: nb ? COL.agent : '#fff', stroke: nb ? COL.agent : COL.muted, 'stroke-width': 2 });
      if (c.call === A.submitted) ch.el('circle', { cx: ch.X(c.call), cy: ch.Y(c.val), r: 13, fill: 'none', stroke: '#2e9d57', 'stroke-width': 2.5 });
    });
    ch.el('path', { d: path, fill: 'none', stroke: COL.agent, 'stroke-width': 2, opacity: 0.6 });
    ch.el('line', { x1: ch.X(c0.call), x2: ch.X(c0.call), y1: ch.m.t, y2: ch.H - ch.m.b, stroke: '#111', 'stroke-dasharray': '3 4', opacity: 0.5 });
  };
  const stop = () => { clearInterval(timer); timer = null; $('ag-play').textContent = 'play'; };
  $('ag-prev').onclick = () => { i--; render(); }; $('ag-next').onclick = () => { i++; render(); };
  $('ag-play').onclick = () => { if (timer) return stop(); $('ag-play').textContent = 'pause'; if (i >= R.settings[sel.value].methods.agent.calls.length - 1) i = -1; timer = setInterval(() => { i++; render(); if (i >= R.settings[sel.value].methods.agent.calls.length - 1) stop(); }, 1400); };
  sel.onchange = () => { i = 0; render(); };
  document.addEventListener('keydown', (e) => { if (e.target.tagName === 'INPUT') return; const r = $('ag-chart').getBoundingClientRect(); if (r.top > innerHeight || r.bottom < 0) return; if (e.key === 'ArrowRight') { i++; render(); } if (e.key === 'ArrowLeft') { i--; render(); } });
  render();
}

const METHODS = [
  ['start', 'starting weights', COL.start], ['gd', 'gradient descent (best-val checkpoint)', COL.gd], ['gd_head', 'gradient descent, head only', COL.gdHead],
  ['ridge', 'ridge, closed form', COL.ridge], ['agent', 'language model edits', COL.agent], ['full', 'gradient descent, all 235 training images', COL.full]];

function results() {
  const ids = Object.keys(R.settings); const svg = $('res-chart'); svg.innerHTML = '';
  const W = 900, H = 380, m = { l: 46, r: 10, t: 20, b: 64 };
  const el = (tag, a, t) => { const e = document.createElementNS(SVGNS, tag); for (const k in a) e.setAttribute(k, a[k]); if (t !== undefined) e.textContent = t; svg.appendChild(e); return e; };
  const ymin = 0.3; const Y = (v) => H - m.b - ((v - ymin) / (1 - ymin)) * (H - m.t - m.b);
  [0.3, 0.5, 0.7, 0.9, 1].forEach((t) => { el('line', { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: 'grid' }); el('text', { x: m.l - 6, y: Y(t) + 4, 'text-anchor': 'end', class: 'tick' }, t.toFixed(1)); });
  const gw = (W - m.l - m.r) / ids.length;
  ids.forEach((id, gi) => {
    const s = R.settings[id]; const ms = METHODS.filter(([k]) => s.methods[k]); const bw = (gw - 24) / ms.length;
    ms.forEach(([k, , color], bi) => {
      const v = s.methods[k].final.test; const x = m.l + gi * gw + 12 + bi * bw;
      el('rect', { x, y: Y(Math.max(v, ymin)), width: bw - 3, height: Y(ymin) - Y(Math.max(v, ymin)), fill: color, rx: 2 });
      el('text', { x: x + (bw - 3) / 2, y: Y(Math.max(v, ymin)) - 4, 'text-anchor': 'middle', class: 'tick', style: 'font-size:9.5px' }, v.toFixed(2).replace(/^0/, ''));
    });
    const words = s.title.split(' · ');
    el('text', { x: m.l + gi * gw + gw / 2, y: H - m.b + 18, 'text-anchor': 'middle', class: 'lbl', style: 'font-weight:600' }, words[0]);
    el('text', { x: m.l + gi * gw + gw / 2, y: H - m.b + 34, 'text-anchor': 'middle', class: 'lbl' }, (words[1] || '').replace(', 20% wrong labels', ''));
    if (s.noise) el('text', { x: m.l + gi * gw + gw / 2, y: H - m.b + 50, 'text-anchor': 'middle', class: 'lbl', fill: COL.accent }, '20% wrong labels');
  });
  el('text', { x: 14, y: (m.t + H - m.b) / 2, 'text-anchor': 'middle', class: 'lbl', transform: `rotate(-90 14 ${(m.t + H - m.b) / 2})` }, 'test accuracy');
  $('res-legend').innerHTML = METHODS.map(([, n, c]) => `<span><i style="background:${c}"></i>${n}</span>`).join('');
  const rows = ids.map((id) => { const s = R.settings[id], M = s.methods; const d = M.agent.final.test - M.gd.final.test;
    return `<li><b>${s.title}</b>: language model ${M.agent.final.test.toFixed(3)} vs gradient descent ${M.gd.final.test.toFixed(3)} (${d >= 0 ? '+' : ''}${(d * 100).toFixed(1)} points), ridge ${M.ridge.final.test.toFixed(3)}.</li>`; });
  $('res-text').innerHTML = `<ul class="small-list">${rows.join('')}</ul>`;
}

function noiseTable() {
  const out = [];
  Object.entries(R.settings).filter(([, s]) => s.noise).forEach(([id, s]) => {
    const X = scale(s.train_X); const fl = s.flipped;
    const head = fl.map((i) => `<th><canvas data-x="${s.train_X[i].join(',')}"></canvas><br>given ${CL()[s.train_y[i]]}<br>really ${CL()[s.train_y_clean[i]]}</th>`).join('');
    const rows = [['gd', 'gradient descent'], ['gd_head', 'gradient descent, head only'], ['ridge', 'ridge'], ['agent', 'language model']].filter(([k]) => s.methods[k]).map(([k, n]) => {
      const net = s.methods[k].net; let nTrue = 0;
      const cells = fl.map((i) => { const p = predict(net, X[i]); const cls = p === s.train_y_clean[i] ? 'true' : p === s.train_y[i] ? 'wrong' : 'other'; if (cls === 'true') nTrue++; return `<td><span class="pill ${cls}">${CL()[p]}</span></td>`; }).join('');
      return `<tr><td>${n}</td>${cells}<td><b>${nTrue}</b> / ${fl.length}</td></tr>`;
    });
    out.push(`<h4>${s.title}</h4><table><tr><th>final weights</th>${head}<th>true digit</th></tr>${rows.join('')}</table><br>`);
  });
  $('noise-table').innerHTML = out.join('') + `<p class="small"><span class="pill true">true digit</span> <span class="pill wrong">the wrong label it was given</span> <span class="pill other">neither</span></p>`;
  document.querySelectorAll('#noise-table canvas').forEach((c) => { const d = digitCanvas(c.dataset.x.split(',').map(Number)); c.width = 8; c.height = 8; c.getContext('2d').drawImage(d, 0, 0); });
}

fetch('data/results.json').then((r) => r.json()).then((data) => {
  R = data;
  $('budget').textContent = R.budget; const model = Object.keys(R.tokens || {})[0]; if (model) $('model-name').textContent = model;
  $('tokens').textContent = Object.entries(R.tokens || {}).map(([k, v]) => `${k}: ${(v.in / 1000).toFixed(0)}k input, ${(v.out / 1000).toFixed(0)}k output tokens`).join('; ');
  hero(); dataViewer(); liveGD(); nonDiff(); agentReplay(); results(); noiseTable();
});
