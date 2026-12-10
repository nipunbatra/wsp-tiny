/* Programming weights by reading them: interactive article. Plain JS, no dependencies.
   Data: data/results.json (experiments/run_experiments.py) and data/analysis.json (experiments/analysis.py). */
'use strict';
const COL = { gd: '#e8772e', gdHead: '#f2b27f', agent: '#14a38b', agentFirst: '#8fd3c5', ridge: '#d9468e', full: '#7c5cd6', start: '#c9c1b4', accent: '#c44536', val: '#2f6db5', soft: '#55504a', muted: '#8d867c', ink: '#1c1a17' };
const $ = (id) => document.getElementById(id);
const SVGNS = 'http://www.w3.org/2000/svg';
let R, A;
const CL = () => R.classes;

/* ---------------------------------------------------------------- maths */
const relu = (v) => (v > 0 ? v : 0);
function hidden(net, x) { return net.kind === 'linear' ? x : net.W1.map((w, j) => relu(w.reduce((s, wi, p) => s + wi * x[p], net.b1[j]))); }
function logits(net, x) { const h = hidden(net, x); return net.W2.map((w, k) => w.reduce((s, wi, j) => s + wi * h[j], net.b2[k])); }
const argmax = (a) => a.reduce((bi, v, i) => (v > a[bi] ? i : bi), 0);
const predict = (net, x) => argmax(logits(net, x));
const scale = (X) => X.map((r) => r.map((v) => v / 16));
function accuracy(net, X, y) { let c = 0; X.forEach((x, i) => { if (predict(net, x) === y[i]) c++; }); return c / X.length; }
function xent(net, X, y) { let s = 0; X.forEach((x, i) => { const z = logits(net, x); const m = Math.max(...z); s += m + Math.log(z.reduce((a, v) => a + Math.exp(v - m), 0)) - z[y[i]]; }); return s / X.length; }
const cloneNet = (n) => JSON.parse(JSON.stringify(n));

/* ---------------------------------------------------------------- drawing helpers */
function digitCanvas(x, cls = '') {
  const c = document.createElement('canvas'); c.width = 8; c.height = 8; if (cls) c.className = cls;
  paintDigit(c, x); return c;
}
function paintDigit(c, x) {
  const g = c.getContext('2d'); const im = g.createImageData(8, 8);
  x.forEach((v, p) => { const t = 255 - Math.round((Math.min(16, v) / 16) * 232); im.data.set([t, t - 2, t - 6, 255], p * 4); });
  g.putImageData(im, 0, 0);
}
function wColor(v, vmax) {
  const t = Math.max(-1, Math.min(1, v / (vmax || 1))); const a = Math.abs(t) ** 0.8;
  const [r, g, b] = t >= 0 ? [200, 56, 44] : [47, 109, 181];
  return [255 + (r - 255) * a, 253 + (g - 253) * a, 249 + (b - 249) * a].map(Math.round);
}
function paintWeights(c, w, vmax, rows = 8, cols = 8) {
  c.width = cols; c.height = rows; const g = c.getContext('2d'); const im = g.createImageData(cols, rows);
  w.forEach((v, p) => im.data.set([...wColor(v, vmax), 255], p * 4)); g.putImageData(im, 0, 0);
}
const absMax = (arrs) => Math.max(1e-6, ...arrs.flat(3).map(Math.abs));
function wcell(w, vmax, label, cls = '') {
  const d = document.createElement('div'); d.className = 'wcell ' + cls;
  const c = document.createElement('canvas'); paintWeights(c, w, vmax); d.appendChild(c);
  const s = document.createElement('span'); s.textContent = label; d.appendChild(s); return d;
}
function netView(el, net, { prev = null, edited = [] } = {}) {
  el.innerHTML = '';
  const sub = (a, b) => (b ? a.map((r, i) => (Array.isArray(r) ? r.map((v, j) => v - b[i][j]) : r - b[i])) : a);
  if (net.kind === 'linear') {
    const W = sub(net.W2, prev && prev.W2); const vm = absMax(W); const row = document.createElement('div'); row.className = 'wrow';
    W.forEach((w, k) => row.appendChild(wcell(w, vm, `W['${CL()[k]}']`))); el.appendChild(row); return;
  }
  const W1 = sub(net.W1, prev && prev.W1); const vm = absMax(W1); const row = document.createElement('div'); row.className = 'wrow';
  W1.forEach((w, j) => row.appendChild(wcell(w, vm, `h${j}`, 'small' + (edited.includes(j) ? ' edited' : '')))); el.appendChild(row);
  const W2 = sub(net.W2, prev && prev.W2); const hd = document.createElement('div'); hd.className = 'headmat';
  const c = document.createElement('canvas'); paintWeights(c, W2.flat(), absMax(W2), W2.length, W2[0].length); hd.appendChild(c);
  const s = document.createElement('div'); s.className = 'small'; s.textContent = `output layer: rows ${CL().join(', ')} × 16 hidden units`; hd.appendChild(s); el.appendChild(hd);
}
function svgEl(svg) { return (tag, a, t) => { const e = document.createElementNS(SVGNS, tag); for (const k in a) e.setAttribute(k, a[k]); if (t !== undefined) e.textContent = t; svg.appendChild(e); return e; }; }
function chart(svg, { xmax, ymin = 0, ymax = 1, xlabel = '', ylabel = '', W = 460, H = 240, xticks, yticks = [0, 0.25, 0.5, 0.75, 1], yfmt = (v) => v, mr = 14 } = {}) {
  svg.innerHTML = ''; const m = { l: 46, r: mr, t: 12, b: 40 };
  const X = (v) => m.l + (v / xmax) * (W - m.l - m.r); const Y = (v) => H - m.b - ((v - ymin) / (ymax - ymin)) * (H - m.t - m.b);
  const el = svgEl(svg);
  yticks.forEach((t) => { el('line', { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: 'grid' }); el('text', { x: m.l - 6, y: Y(t) + 4, 'text-anchor': 'end', class: 'tick' }, yfmt(t)); });
  (xticks || [0, Math.round(xmax / 2), Math.round(xmax)]).forEach((t) => el('text', { x: X(t), y: H - m.b + 15, 'text-anchor': 'middle', class: 'tick' }, t));
  el('line', { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: 'axis' });
  el('text', { x: (m.l + W - m.r) / 2, y: H - 6, 'text-anchor': 'middle', class: 'lbl' }, xlabel);
  el('text', { x: 12, y: (m.t + H - m.b) / 2, 'text-anchor': 'middle', class: 'lbl', transform: `rotate(-90 12 ${(m.t + H - m.b) / 2})` }, ylabel);
  const line = (pts, a) => el('polyline', { points: pts.map(([p, q]) => `${X(p)},${Y(q)}`).join(' '), fill: 'none', ...a });
  return { X, Y, el, line, m, W, H };
}
/** Grouped bar chart. groups: [{label, sub, bars: [{v, color, name}]}] */
function groupedBars(svg, groups, { W = 900, H = 260, ymin = 0, ymax = 1, yticks, ylabel = 'test accuracy', fmt = (v) => v.toFixed(2).replace(/^0/, '') } = {}) {
  svg.innerHTML = ''; const el = svgEl(svg); const m = { l: 48, r: 8, t: 18, b: 52 };
  const Y = (v) => H - m.b - ((Math.max(v, ymin) - ymin) / (ymax - ymin)) * (H - m.t - m.b);
  (yticks || [ymin, (ymin + ymax) / 2, ymax]).forEach((t) => { el('line', { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: 'grid' }); el('text', { x: m.l - 6, y: Y(t) + 4, 'text-anchor': 'end', class: 'tick' }, t.toFixed(1)); });
  const gw = (W - m.l - m.r) / groups.length;
  groups.forEach((g, gi) => {
    const bw = Math.min(46, (gw - 22) / g.bars.length); const x0 = m.l + gi * gw + (gw - bw * g.bars.length) / 2;
    g.bars.forEach((b, bi) => {
      const x = x0 + bi * bw; const t = el('rect', { x, y: Y(b.v), width: bw - 3, height: Y(ymin) - Y(b.v), fill: b.color, rx: 3 });
      if (b.name) { const ti = document.createElementNS(SVGNS, 'title'); ti.textContent = `${b.name}: ${b.v.toFixed(3)}`; t.appendChild(ti); }
      el('text', { x: x + (bw - 3) / 2, y: Y(b.v) - 4, 'text-anchor': 'middle', class: 'tick', style: 'font-size:10px' }, fmt(b.v));
    });
    el('text', { x: m.l + gi * gw + gw / 2, y: H - m.b + 18, 'text-anchor': 'middle', class: 'lbl', style: 'font-weight:600' }, g.label);
    if (g.sub) el('text', { x: m.l + gi * gw + gw / 2, y: H - m.b + 34, 'text-anchor': 'middle', class: 'lbl', fill: g.subColor || COL.soft }, g.sub);
  });
  el('text', { x: 14, y: (m.t + H - m.b) / 2, 'text-anchor': 'middle', class: 'lbl', transform: `rotate(-90 14 ${(m.t + H - m.b) / 2})` }, ylabel);
}
const legend = (el, items) => { el.innerHTML = items.map(([n, c]) => `<span><i style="background:${c}"></i>${n}</span>`).join(''); };
function settingOptions(sel, filter = () => true, def) {
  Object.entries(R.settings).filter(([, s]) => filter(s)).forEach(([id, s]) => { const o = document.createElement('option'); o.value = id; o.textContent = s.title; sel.appendChild(o); });
  if (def) sel.value = def;
}
const short = (s) => { const [a, b] = s.title.split(' · '); return { label: a, sub: b.replace(', 20% wrong labels', ' · wrong labels') }; };

/* ---------------------------------------------------------------- page chrome */
function chrome() {
  const bar = $('progress'); const links = [...document.querySelectorAll('#toc a[href^="#ch"]')];
  const secs = links.map((a) => document.querySelector(a.getAttribute('href')));
  addEventListener('scroll', () => {
    const h = document.documentElement; bar.style.width = `${(100 * h.scrollTop) / (h.scrollHeight - h.clientHeight)}%`;
    let cur = -1; secs.forEach((s, i) => { if (s.getBoundingClientRect().top < innerHeight * 0.35) cur = i; });
    links.forEach((a, i) => a.classList.toggle('active', i === cur));
  }, { passive: true });
}

/* ---------------------------------------------------------------- hero race */
function hero() {
  const s = R.settings['scratch-3']; const Xt = scale(s.test_X), yt = s.test_y;
  const gdF = s.methods.gd.frames.filter((f) => f.step <= s.methods.gd.best_step).map((f) => f.net);
  const ag = [s.methods.start.net, ...s.methods.agent.calls.slice(0, s.methods.agent.submitted).map((c) => c.net)];
  const draw = (cv, net) => {
    const g = cv.getContext('2d'); g.fillStyle = '#fffdf9'; g.fillRect(0, 0, cv.width, cv.height); g.imageSmoothingEnabled = false;
    const vm = absMax(net.W2);
    net.W2.forEach((w, k) => { const c = document.createElement('canvas'); paintWeights(c, w, vm); g.drawImage(c, 10 + k * 140, 6, 120, 120); });
  };
  const show = (cv, accEl, net) => { draw(cv, net); accEl.textContent = accuracy(net, Xt, yt).toFixed(2); };
  let t = 0; const period = new URLSearchParams(location.search).has('video') ? 1e9 : 48;
  window.heroRestart = () => { t = 0; };
  setInterval(() => {
    const k = t % period; const gi = Math.min(gdF.length - 1, Math.floor(k / 2)); const ai = Math.min(ag.length - 1, Math.floor(k / 3));
    show($('hero-gd'), $('hero-gd-acc'), gdF[gi]); show($('hero-agent'), $('hero-agent-acc'), ag[ai]); t++;
  }, 260);
}

/* ---------------------------------------------------------------- ch1: data + draw-a-digit */
function dataViewer() {
  const sel = $('data-setting'); settingOptions(sel, () => true, 'scratch-10-noisy');
  const render = () => {
    const s = R.settings[sel.value]; const el = $('data-grid'); el.innerHTML = '';
    CL().forEach((c, k) => {
      const lab = document.createElement('div'); lab.className = 'row-label'; lab.textContent = `labelled “${c}”`; el.appendChild(lab);
      s.train_X.forEach((x, i) => {
        if (s.train_y[i] !== k) return; const flip = s.train_y[i] !== s.train_y_clean[i];
        const cell = document.createElement('div'); cell.className = 'cell'; cell.appendChild(digitCanvas(x, flip ? 'flip' : ''));
        const t = document.createElement('span'); t.textContent = flip ? `really ${CL()[s.train_y_clean[i]]}` : ''; cell.appendChild(t); el.appendChild(cell);
      });
    });
  };
  sel.onchange = render; render();
}

function drawDigit() {
  const models = [
    ['gradient descent · 3 shots', R.settings['scratch-3'].methods.gd.net], ['language model · 3 shots', R.settings['scratch-3'].methods.agent.net],
    ['ridge · 3 shots', R.settings['scratch-3'].methods.ridge.net], ['gradient descent · 10 shots', R.settings['scratch-10'].methods.gd.net],
    ['language model · 10 shots', R.settings['scratch-10'].methods.agent.net]];
  const sel = $('dd-model'); models.forEach(([n], i) => { const o = document.createElement('option'); o.value = i; o.textContent = n; sel.appendChild(o); });
  sel.value = 1;
  const pad = $('dd-pad'); const g = pad.getContext('2d'); let x = Array(64).fill(0); let truth = null;
  const test = R.settings['scratch-3'];
  const renderPad = () => {
    g.fillStyle = '#fff'; g.fillRect(0, 0, 240, 240);
    x.forEach((v, p) => { const t = 255 - Math.round((v / 16) * 232); g.fillStyle = `rgb(${t},${t - 2},${t - 6})`; g.fillRect((p % 8) * 30, Math.floor(p / 8) * 30, 30, 30); });
    g.strokeStyle = 'rgba(0,0,0,.06)'; for (let i = 1; i < 8; i++) { g.beginPath(); g.moveTo(i * 30, 0); g.lineTo(i * 30, 240); g.moveTo(0, i * 30); g.lineTo(240, i * 30); g.stroke(); }
    $('dd-truth').textContent = truth === null ? 'your digit' : `a test image of a ${truth}`;
  };
  const renderScores = () => {
    const net = models[+sel.value][1]; const xs = x.map((v) => v / 16); const z = logits(net, xs); const win = argmax(z);
    const m = Math.max(...z); const e = z.map((v) => Math.exp(v - m)); const S = e.reduce((a, b) => a + b, 0);
    const vm = absMax(net.W2); const ev = net.W2.map((w) => w.map((wi, p) => wi * xs[p])); const vme = absMax(ev);
    const el = $('dd-classes'); el.innerHTML = '<div class="dd-head"><span></span><span>template</span><span>evidence</span><span>score → probability</span></div>';
    net.W2.forEach((w, k) => {
      const row = document.createElement('div'); row.className = 'dd-row' + (k === win && x.some((v) => v > 0) ? ' win' : '');
      const c1 = document.createElement('canvas'); paintWeights(c1, w, vm); const c2 = document.createElement('canvas'); paintWeights(c2, ev[k], vme);
      row.innerHTML = `<div class="digit">${CL()[k]}</div>`; row.appendChild(c1); row.appendChild(c2);
      const b = document.createElement('div'); b.innerHTML = `<div class="bar"><i style="width:${(100 * e[k]) / S}%"></i></div><div class="num">score ${z[k].toFixed(2)} · p = ${(e[k] / S).toFixed(2)}</div>`;
      row.appendChild(b); el.appendChild(row);
    });
  };
  const render = () => { renderPad(); renderScores(); };
  let painting = 0;
  const paintAt = (ev) => {
    const r = pad.getBoundingClientRect(); const cx = ((ev.clientX - r.left) / r.width) * 8, cy = ((ev.clientY - r.top) / r.height) * 8;
    for (let p = 0; p < 64; p++) { const d = Math.hypot((p % 8) + 0.5 - cx, Math.floor(p / 8) + 0.5 - cy); const amt = Math.max(0, 1.1 - d) * 9;
      x[p] = painting > 0 ? Math.min(16, x[p] + amt) : Math.max(0, x[p] - amt * 1.5); }
    truth = null; render();
  };
  pad.addEventListener('pointerdown', (ev) => { painting = ev.button === 2 || ev.shiftKey ? -1 : 1; pad.setPointerCapture(ev.pointerId); paintAt(ev); });
  pad.addEventListener('pointermove', (ev) => { if (painting) paintAt(ev); });
  pad.addEventListener('pointerup', () => { painting = 0; }); pad.addEventListener('contextmenu', (e) => e.preventDefault());
  $('dd-load').onclick = () => { const i = Math.floor(Math.random() * test.test_X.length); x = test.test_X[i].slice(); truth = CL()[test.test_y[i]]; render(); };
  $('dd-shift').onclick = () => { const y = Array(64).fill(0); for (let p = 0; p < 64; p++) if (p % 8 < 7) y[p + 1] = x[p]; x = y; render(); };
  $('dd-clear').onclick = () => { x = Array(64).fill(0); truth = null; render(); };
  sel.onchange = render;
  { const i = test.test_y.indexOf(1); x = test.test_X[i].slice(); truth = CL()[1]; }
  render();
}

/* ---------------------------------------------------------------- ch2: live gradient descent */
function liveGD() {
  const sel = $('gd-setting'); settingOptions(sel, (s) => s.kind === 'linear', 'scratch-3');
  let st, timer = null; const lr = () => 10 ** parseFloat($('gd-lr').value);
  const reset = () => { const s = R.settings[sel.value];
    st = { X: scale(s.train_X), y: s.train_y, Xv: scale(s.val_X), yv: s.val_y, net: { kind: 'linear', W2: [0, 1, 2].map(() => Array(64).fill(0)), b2: [0, 0, 0] }, step: 0, hist: [], changed: 0 };
    st.hist.push([0, accuracy(st.net, st.X, st.y), accuracy(st.net, st.Xv, st.yv)]); stop(); render(); };
  const step = () => {
    const { X, y, net } = st; const gW = [0, 1, 2].map(() => Array(64).fill(0)); const gb = [0, 0, 0];
    X.forEach((x, i) => { const z = logits(net, x); const m = Math.max(...z); const e = z.map((v) => Math.exp(v - m)); const S = e.reduce((a, v) => a + v, 0);
      e.forEach((ev, k) => { const p = ev / S - (k === y[i] ? 1 : 0); gb[k] += p / X.length; for (let q = 0; q < 64; q++) gW[k][q] += (p * x[q]) / X.length; }); });
    let ch = 0; const a = lr();
    for (let k = 0; k < 3; k++) { for (let q = 0; q < 64; q++) { const d = a * gW[k][q]; if (Math.abs(d) > 1e-3) ch++; net.W2[k][q] -= d; } const d = a * gb[k]; if (Math.abs(d) > 1e-3) ch++; net.b2[k] -= d; }
    st.step++; st.changed = ch; st.hist.push([st.step, accuracy(net, X, y), accuracy(net, st.Xv, st.yv)]);
  };
  const render = () => {
    const vm = absMax(st.net.W2); const el = $('gd-weights'); el.innerHTML = ''; st.net.W2.forEach((w, k) => el.appendChild(wcell(w, vm, `W['${CL()[k]}']`)));
    $('gd-stepn').textContent = st.step; $('gd-changed').textContent = st.changed; $('gd-lr-v').textContent = lr().toFixed(2);
    const c = chart($('gd-chart'), { xmax: Math.max(50, st.step), xlabel: 'gradient step', ylabel: 'accuracy' });
    c.line(st.hist.map((h) => [h[0], h[1]]), { stroke: COL.gd, 'stroke-width': 2, opacity: 0.4 });
    c.line(st.hist.map((h) => [h[0], h[2]]), { stroke: COL.gd, 'stroke-width': 3 });
    const last = st.hist[st.hist.length - 1];
    c.el('text', { x: c.W - 18, y: c.Y(last[1]) - 7, 'text-anchor': 'end', class: 'lbl', fill: COL.gd }, `training ${last[1].toFixed(2)}`);
    c.el('text', { x: c.W - 18, y: c.Y(last[2]) + 17, 'text-anchor': 'end', class: 'lbl' }, `validation ${last[2].toFixed(2)}`);
  };
  const stop = () => { if (timer) clearInterval(timer); timer = null; $('gd-play').textContent = '▶ train'; };
  $('gd-play').onclick = () => { if (timer) return stop(); $('gd-play').textContent = '❚❚ pause'; timer = setInterval(() => { if (st.step >= 400) return stop(); step(); render(); }, 60); };
  $('gd-step').onclick = () => { step(); render(); }; $('gd-reset').onclick = reset; sel.onchange = reset; $('gd-lr').oninput = () => { $('gd-lr-v').textContent = lr().toFixed(2); };
  reset();
}

/* ---------------------------------------------------------------- ch3: accuracy is a staircase */
function nonDiff() {
  const s = R.settings['scratch-10']; const base = s.methods.gd.net; const Xv = scale(s.val_X), yv = s.val_y;
  let sel = { k: 0, p: base.W2[0].reduce((bi, v, i, a) => (Math.abs(v) > Math.abs(a[bi]) ? i : bi), 0) };
  const ds = Array.from({ length: 161 }, (_, i) => -8 + i * 0.1); let curve = [];
  const withDelta = (d) => { const n = cloneNet(base); n.W2[sel.k][sel.p] += d; return n; };
  const compute = () => { curve = ds.map((d) => { const n = withDelta(d); return [d, accuracy(n, Xv, yv), xent(n, Xv, yv)]; }); };
  const render = () => {
    const d = parseFloat($('nd-delta').value); $('nd-delta-v').textContent = (d >= 0 ? '+' : '') + d.toFixed(2); const n = withDelta(d);
    const vm = absMax(base.W2); const el = $('nd-weights'); el.innerHTML = '';
    n.W2.forEach((w, k) => {
      const cell = wcell(w, vm, `W['${CL()[k]}']`); const cv = cell.querySelector('canvas');
      if (k === sel.k) { const g = cv.getContext('2d'); g.strokeStyle = '#111'; g.lineWidth = 0.22; g.strokeRect((sel.p % 8) + 0.12, Math.floor(sel.p / 8) + 0.12, 0.76, 0.76); }
      cv.onclick = (ev) => { const r = cv.getBoundingClientRect(); sel = { k, p: Math.floor(((ev.clientY - r.top) / r.height) * 8) * 8 + Math.floor(((ev.clientX - r.left) / r.width) * 8) }; $('nd-delta').value = 0; compute(); render(); };
      el.appendChild(cell);
    });
    const lmax = Math.max(...curve.map((q) => q[2])), lmin = Math.min(...curve.map((q) => q[2]));
    const ymin = Math.max(0, Math.floor((Math.min(...curve.map((q) => q[1])) - 0.02) * 20) / 20);
    const c = chart($('nd-chart'), { xmax: 16, ymin, ymax: 1, xlabel: `change added to W['${CL()[sel.k]}'][${sel.p}]`, ylabel: 'validation accuracy', xticks: [], yticks: [ymin, (ymin + 1) / 2, 1], yfmt: (v) => v.toFixed(2), mr: 20 });
    const X = (v) => c.X(v + 8); [-8, -4, 0, 4, 8].forEach((t) => c.el('text', { x: X(t), y: c.H - c.m.b + 15, 'text-anchor': 'middle', class: 'tick' }, t));
    const yL = (v) => c.Y(ymin + ((v - lmin) / (lmax - lmin || 1)) * (1 - ymin));
    c.el('polyline', { points: curve.map(([q, a]) => `${X(q)},${c.Y(a)}`).join(' '), fill: 'none', stroke: COL.val, 'stroke-width': 3 });
    c.el('polyline', { points: curve.map(([q, , l]) => `${X(q)},${yL(l)}`).join(' '), fill: 'none', stroke: COL.gd, 'stroke-width': 2.5 });
    c.el('line', { x1: X(d), x2: X(d), y1: c.m.t, y2: c.H - c.m.b, stroke: '#111', 'stroke-dasharray': '4 4' });
    c.el('text', { x: c.m.l + 8, y: c.m.t + 12, class: 'lbl', fill: COL.val }, `accuracy ${accuracy(n, Xv, yv).toFixed(3)}`);
    c.el('text', { x: c.W - c.m.r - 6, y: c.m.t + 12, 'text-anchor': 'end', class: 'lbl', fill: COL.gd }, `cross-entropy ${xent(n, Xv, yv).toFixed(3)}`);
  };
  $('nd-delta').oninput = render; compute(); render();
}

/* ---------------------------------------------------------------- ch4: the rules diagram */
function rules() {
  const svg = $('rules-svg'); const el = svgEl(svg);
  const box = (x, y, w, h, color, title, lines) => {
    el('rect', { x, y, width: w, height: h, rx: 14, fill: '#fffdf9', stroke: color, 'stroke-width': 2.5 });
    el('text', { x: x + w / 2, y: y + 30, 'text-anchor': 'middle', style: `font: 600 16px 'Work Sans'; fill:${color}` }, title);
    lines.forEach((l, i) => el('text', { x: x + w / 2, y: y + 56 + i * 20, 'text-anchor': 'middle', class: 'lbl' }, l));
  };
  const arrow = (x1, y1, x2, y2, color, label, ly) => {
    el('line', { x1, y1, x2, y2, stroke: color, 'stroke-width': 2.5 });
    const a = Math.atan2(y2 - y1, x2 - x1); el('polygon', { points: `${x2},${y2} ${x2 - 11 * Math.cos(a - 0.4)},${y2 - 11 * Math.sin(a - 0.4)} ${x2 - 11 * Math.cos(a + 0.4)},${y2 - 11 * Math.sin(a + 0.4)}`, fill: color });
    if (label) el('text', { x: (x1 + x2) / 2, y: ly ?? (y1 + y2) / 2 - 8, 'text-anchor': 'middle', class: 'lbl', fill: color, style: 'font-weight:600' }, label);
  };
  box(10, 40, 250, 150, COL.agent, 'the language model', ['reads: the training images', 'and every current weight,', 'as plain numbers', 'writes: new weights + a note']);
  box(450, 40, 220, 150, COL.ink, 'forward service', ['runs the fixed network', 'once over every', 'training and validation image', '1 call of 12']);
  box(740, 40, 150, 150, '#2e9d57', 'test scorer', ['214 held-out', 'images, used once,', 'at the very end']);
  arrow(262, 72, 448, 72, COL.agent, 'new weights');
  arrow(448, 122, 264, 122, COL.ink, 'training: every prediction', 114);
  arrow(448, 170, 264, 170, COL.val, 'validation: one number', 162);
  el('rect', { x: 505, y: 210, width: 110, height: 30, rx: 8, fill: '#eef3fb', stroke: COL.val });
  el('text', { x: 560, y: 230, 'text-anchor': 'middle', class: 'lbl', fill: COL.val }, '🔒 90 val images');
  arrow(672, 115, 738, 115, '#2e9d57', 'best', 107);
  el('text', { x: 135, y: 225, 'text-anchor': 'middle', class: 'lbl' }, 'edits as often as it likes between calls');
  el('text', { x: 450, y: 275, 'text-anchor': 'middle', class: 'lbl', style: 'font-style:italic' }, 'no gradients · no training loop · 12 forward calls');
}

/* ---------------------------------------------------------------- ch5: replay */
function agentReplay() {
  const sel = $('ag-setting'); settingOptions(sel, () => true, 'pre-3'); let i = 0, timer = null;
  const S = () => R.settings[sel.value];
  const render = () => {
    const s = S(); const AG = s.methods.agent; const calls = AG.calls; i = Math.max(0, Math.min(calls.length - 1, i));
    const c0 = calls[i]; const prev = i === 0 ? s.methods.start.net : calls[i - 1].net;
    $('ag-calln').textContent = c0.call; $('ag-total').textContent = calls.length;
    let best = -1; $('ag-strip').innerHTML = '';
    calls.forEach((c, j) => { const nb = c.val > best + 1e-9; if (nb) best = c.val; const b = document.createElement('button');
      b.textContent = c.val.toFixed(2); b.title = `call ${c.call}`; b.className = (nb ? 'best ' : '') + (j === i ? 'cur ' : '') + (c.call === AG.submitted ? 'sub' : '');
      b.onclick = () => { i = j; render(); }; $('ag-strip').appendChild(b); });
    netView($('ag-weights'), c0.net, { edited: c0.edited_units }); netView($('ag-diff'), c0.net, { prev, edited: c0.edited_units });
    $('ag-notes').textContent = `“${c0.notes}”`;
    const tr = $('ag-train'); tr.innerHTML = '';
    s.train_X.forEach((x, j) => { const ok = c0.train_pred[j] === s.train_y[j]; const flip = s.train_y[j] !== s.train_y_clean[j];
      const cell = document.createElement('div'); cell.className = 'cell'; cell.appendChild(digitCanvas(x, ok ? 'ok' : 'bad'));
      const t = document.createElement('span'); t.textContent = `${CL()[c0.train_pred[j]]}${flip ? '*' : ''}`; cell.appendChild(t); tr.appendChild(cell); });
    const lo = Math.max(0, Math.floor((Math.min(...calls.map((c) => Math.min(c.val, c.train)), s.methods.gd.final.val, s.methods.ridge.final.val) - 0.05) * 10) / 10);
    const ch = chart($('ag-chart'), { xmax: calls.length + 1, ymin: lo, ymax: 1, xlabel: 'forward call', ylabel: 'accuracy', xticks: [1, 4, 8, 12].filter((t) => t <= calls.length), yticks: [lo, (lo + 1) / 2, 1], yfmt: (v) => v.toFixed(2), mr: 118 });
    const near = Math.abs(s.methods.gd.final.val - s.methods.ridge.final.val) < 0.04;
    [[s.methods.gd.final.val, COL.gd, '7 5', `grad. descent ${s.methods.gd.final.val.toFixed(2)}`, -2], [s.methods.ridge.final.val, COL.ridge, '2 4', `ridge ${s.methods.ridge.final.val.toFixed(2)}`, near ? 13 : -2]]
      .forEach(([v, c, dash, t, dy]) => { ch.el('line', { x1: ch.m.l, x2: ch.W - ch.m.r, y1: ch.Y(v), y2: ch.Y(v), stroke: c, 'stroke-dasharray': dash, 'stroke-width': 2 });
        ch.el('text', { x: ch.W - ch.m.r + 6, y: ch.Y(v) + dy, class: 'lbl', fill: c, style: 'font-size:11px' }, t); });
    ch.line(calls.map((c) => [c.call, c.train]), { stroke: COL.agent, 'stroke-width': 1.5, opacity: 0.35 });
    ch.el('text', { x: ch.W - ch.m.r + 6, y: ch.Y(calls[calls.length - 1].train) + 4, class: 'lbl', fill: COL.agent, style: 'font-size:11px;opacity:.7' }, 'training');
    best = -1; let path = '';
    calls.forEach((c) => { const nb = c.val > best + 1e-9; if (nb) best = c.val; path += `${path ? ' L' : 'M'}${ch.X(c.call)},${ch.Y(best)}`;
      ch.el('circle', { cx: ch.X(c.call), cy: ch.Y(c.val), r: c.call === c0.call ? 8 : 6, fill: nb ? COL.agent : '#fff', stroke: nb ? COL.agent : COL.muted, 'stroke-width': 2 });
      if (c.call === AG.submitted) ch.el('circle', { cx: ch.X(c.call), cy: ch.Y(c.val), r: 13, fill: 'none', stroke: '#2e9d57', 'stroke-width': 2.5 }); });
    ch.el('path', { d: path, fill: 'none', stroke: COL.agent, 'stroke-width': 2, opacity: 0.55 });
    ch.el('line', { x1: ch.X(c0.call), x2: ch.X(c0.call), y1: ch.m.t, y2: ch.H - ch.m.b, stroke: '#111', 'stroke-dasharray': '3 4', opacity: 0.45 });
  };
  const stop = () => { clearInterval(timer); timer = null; $('ag-play').textContent = 'play'; };
  $('ag-prev').onclick = () => { i--; render(); }; $('ag-next').onclick = () => { i++; render(); };
  $('ag-play').onclick = () => { if (timer) return stop(); $('ag-play').textContent = 'pause'; const n = S().methods.agent.calls.length; if (i >= n - 1) i = -1;
    timer = setInterval(() => { i++; render(); if (i >= n - 1) stop(); }, 1500); };
  sel.onchange = () => { i = 0; render(); };
  document.addEventListener('keydown', (e) => { if (['INPUT', 'SELECT'].includes(e.target.tagName)) return; const r = $('ag-chart').getBoundingClientRect(); if (r.top > innerHeight || r.bottom < 0) return;
    if (e.key === 'ArrowRight') { i++; render(); } if (e.key === 'ArrowLeft') { i--; render(); } });
  render();
}

/* ---------------------------------------------------------------- ch6: results */
const METHODS = [['start', 'starting weights', COL.start], ['gd', 'gradient descent (best checkpoint)', COL.gd], ['gd_head', 'gradient descent, output layer only', COL.gdHead],
  ['ridge', 'ridge, closed form', COL.ridge], ['agent', 'language model', COL.agent], ['full', 'gradient descent, all 235 images', COL.full]];
function results() {
  const ids = Object.keys(R.settings);
  groupedBars($('res-chart'), ids.map((id) => { const s = R.settings[id]; const t = short(s);
    return { label: t.label, sub: t.sub, subColor: s.noise ? COL.accent : COL.soft, bars: METHODS.filter(([k]) => s.methods[k]).map(([k, n, c]) => ({ v: s.methods[k].final.test, color: c, name: n })) }; }),
  { H: 400, ymin: 0.3, yticks: [0.3, 0.5, 0.7, 0.9, 1] });
  legend($('res-legend'), METHODS.map(([, n, c]) => [n, c]));
  const d = (id) => R.settings[id].methods.agent.final.test - R.settings[id].methods.gd.final.test; const pts = (v) => `${v >= 0 ? '+' : ''}${(v * 100).toFixed(1)}`;
  $('win-cards').innerHTML = [
    ['Ten clean labels', `${pts(d('scratch-10'))} / ${pts(d('pre-10'))}`, 'A tie. Ridge is within 2.5 points too: the data already pin the answer down.', COL.soft],
    ['Three labels', `${pts(d('scratch-3'))} / ${pts(d('pre-3'))}`, 'The language model wins big. Gradient descent memorises nine images; the model already knows digits.', COL.agent],
    ['20% wrong labels', `${pts(d('scratch-10-noisy'))} / ${pts(d('pre-10-noisy'))}`, 'The language model wins again, partly by refusing labels it doesn’t believe.', COL.agent],
  ].map(([h, v, p, c]) => `<div class="card"><h4>${h}</h4><div class="big" style="color:${c}">${v}</div><p>points of test accuracy over gradient descent (from scratch / pretrained). ${p}</p></div>`).join('');
}

/* ---------------------------------------------------------------- ch7: findings */
function f1() {
  const ids = Object.keys(R.settings);
  groupedBars($('f1-chart'), ids.map((id) => { const s = R.settings[id]; const t = short(s);
    return { label: t.label, sub: t.sub, subColor: s.noise ? COL.accent : COL.soft, bars: [
      { v: s.methods.gd.final.test, color: COL.gd, name: 'gradient descent' }, { v: s.methods.agent.calls[0].test, color: COL.agentFirst, name: "agent's first call" },
      { v: s.methods.agent.final.test, color: COL.agent, name: 'agent, handed in' }] }; }), { H: 270, ymin: 0.6, yticks: [0.6, 0.8, 1] });
  const lg = document.createElement('div'); lg.className = 'legend'; legend(lg, [['gradient descent (best checkpoint)', COL.gd], ["language model's first call", COL.agentFirst], ['language model, handed in', COL.agent]]);
  $('f1-chart').after(lg);
}
function f2() {
  const s = R.settings['scratch-3']; const el = $('f2');
  [['gradient descent', s.methods.gd.net, COL.gd], ['ridge', s.methods.ridge.net, COL.ridge], ['language model', s.methods.agent.net, COL.agent]].forEach(([n, net, c]) => {
    const col = document.createElement('div'); col.innerHTML = `<h4 style="color:${c}">${n}<br><span class="small">largest |w| = ${absMax(net.W2).toFixed(1)}</span></h4>`;
    const vm = absMax(net.W2); net.W2.forEach((w, k) => { const cell = wcell(w, vm, `W['${CL()[k]}']`); cell.style.marginBottom = '8px'; col.appendChild(cell); }); el.appendChild(col);
  });
}
function noiseTable() {
  const out = [];
  Object.entries(R.settings).filter(([, s]) => s.noise).forEach(([, s]) => {
    const X = scale(s.train_X); const fl = s.flipped;
    const head = fl.map((i) => `<th><canvas data-x="${s.train_X[i].join(',')}"></canvas><br>given ${CL()[s.train_y[i]]}<br>really ${CL()[s.train_y_clean[i]]}</th>`).join('');
    const rows = [['gd', 'gradient descent'], ['gd_head', 'gradient descent, output layer'], ['ridge', 'ridge'], ['agent', 'language model']].filter(([k]) => s.methods[k]).map(([k, n]) => {
      const net = s.methods[k].net; let nTrue = 0;
      const cells = fl.map((i) => { const p = predict(net, X[i]); const cls = p === s.train_y_clean[i] ? 'true' : p === s.train_y[i] ? 'wrong' : 'other'; if (cls === 'true') nTrue++; return `<td><span class="pill ${cls}">${CL()[p]}</span></td>`; }).join('');
      return `<tr${k === 'agent' ? ' style="background:#f4faf8"' : ''}><td>${n}</td>${cells}<td><b>${nTrue}</b> / ${fl.length}</td></tr>`; });
    out.push(`<h4>${s.title}</h4><div style="overflow-x:auto"><table><tr><th>final weights</th>${head}<th>true digit</th></tr>${rows.join('')}</table></div><br>`);
  });
  $('noise-table').innerHTML = out.join('');
  document.querySelectorAll('#noise-table canvas').forEach((c) => { c.width = 8; c.height = 8; paintDigit(c, c.dataset.x.split(',').map(Number)); });
}
function f4() {
  const sel = $('f4-setting'); settingOptions(sel, () => true, 'scratch-3');
  const names = { gd: ['gradient descent', COL.gd], gd_head: ['gradient descent, output layer', COL.gdHead], ridge: ['ridge', COL.ridge], agent: ['language model', COL.agent] };
  const render = () => { const rob = A.settings[sel.value].robust;
    groupedBars($('f4-chart'), [['clean', 'clean'], ['shift', 'shifted one pixel'], ['noise', 'pixel noise']].map(([k, l]) => ({ label: l, bars: Object.keys(rob).map((m) => ({ v: rob[m][k], color: names[m][1], name: names[m][0] })) })),
      { H: 270, ymin: 0, yticks: [0, 0.5, 1] });
    let lg = $('f4-legend'); if (!lg) { lg = document.createElement('div'); lg.id = 'f4-legend'; lg.className = 'legend'; $('f4-chart').after(lg); }
    legend(lg, Object.keys(rob).map((m) => names[m])); };
  sel.onchange = render; render();
}
function f5() {
  const sel = $('f5-setting'); settingOptions(sel, (s) => s.kind === 'mlp', 'pre-10');
  const render = () => { const s = R.settings[sel.value]; const W0 = R.pretrained.W1; const W1 = s.methods.agent.net.W1; const el = $('f5'); el.innerHTML = '';
    const changed = W1.map((w, j) => w.some((v, p) => Math.abs(v - W0[j][p]) > 1e-3));
    const vm = absMax(W0), vm1 = absMax(W1);
    [['pretrained on other digits', W0, vm, false], ['after the language model', W1, vm1, true]].forEach(([t, W, v, mark]) => {
      const h = document.createElement('h4'); h.className = 'mini'; h.textContent = `${t}${mark ? ` · ${changed.filter(Boolean).length} of 16 rewritten` : ''}`; el.appendChild(h);
      const row = document.createElement('div'); row.className = 'wrow'; W.forEach((w, j) => row.appendChild(wcell(w, v, `h${j}`, 'small' + (mark && changed[j] ? ' edited' : '')))); el.appendChild(row); }); };
  sel.onchange = render; render();
}

Promise.all([fetch('data/results.json').then((r) => r.json()), fetch('data/analysis.json').then((r) => r.json())]).then(([res, an]) => {
  R = res; A = an;
  const tok = Object.values(R.tokens || {}).reduce((a, v) => ({ in: a.in + v.in, out: a.out + v.out }), { in: 0, out: 0 });
  $('tok-total').textContent = `about ${Math.round(tok.in / 1000)}k input and ${Math.round(tok.out / 1000)}k output tokens`;
  chrome(); hero(); dataViewer(); drawDigit(); liveGD(); nonDiff(); rules(); agentReplay(); results(); f1(); f2(); noiseTable(); f4(); f5();
});
