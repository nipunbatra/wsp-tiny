/* "Other kinds of network": flowcharts of each approach on one real test image, and the results chart. Depends on lib.js, figures.js. */
'use strict';
const CC = ['#d1495b', '#d68a1c', '#00798c', '#30638e', '#8d6cab', '#4f8f5f', '#c0577f', '#3d405b'];
const ARR = '<svg width="24" height="16" viewBox="0 0 24 16" aria-hidden="true"><path d="M1 8h20M15 2l6 6-6 6" stroke="currentColor" stroke-width="1.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>';
const ARR_D = '<svg width="16" height="22" viewBox="0 0 16 22" aria-hidden="true"><path d="M8 1v18M2 14l6 6 6-6" stroke="currentColor" stroke-width="1.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>';

const inRegion = (w, r, c) => w === 'top' ? r <= 2 : w === 'bottom' ? r >= 1 : w === 'left' ? c <= 2 : w === 'right' ? c >= 1 : true;
function cbmForward(net, x) {
  const vals = [], at = [];
  net.S.forEach((S, m) => { let best = 0, bp = -1;
    for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) { if (!inRegion(net.where[m], r, c)) continue;
      let z = net.d[m]; for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) z += S[i * 5 + j] * x[(r + i) * 8 + c + j];
      if (z > best) { best = z; bp = r * 4 + c; } }
    vals.push(best); at.push(bp); });
  return { vals, at, scores: net.U.map((u, k) => u.reduce((s, w, m) => s + w * vals[m], net.b[k])) };
}
function kernelForward(net, x16) {
  const hits = net.P.map((P, j) => { let best = 0, bs = [0, 0];
    net.shifts.forEach(([dx, dy]) => { const xs = shiftImg(x16, dx, dy).map((v) => v / 16); let d = 0; for (let p = 0; p < 64; p++) d += net.mask[p] * (xs[p] - P[p]) ** 2;
      const k = Math.exp(-net.gamma[j] * d); if (k > best) { best = k; bs = [dx, dy]; } });
    return { j, k: best, shift: bs }; });
  return { hits, scores: net.b.map((b, c) => hits.reduce((s, h) => s + net.A[h.j][c] * h.k, b)) };
}
const shiftWord = ([dx, dy]) => (!dx && !dy ? 'as it is' : `moved ${[dy < 0 ? 'up' : dy > 0 ? 'down' : '', dx < 0 ? 'left' : dx > 0 ? 'right' : ''].filter(Boolean).join(' and ')}`);

/* --------------------------------------------------------------- building blocks */
function fcard(n, title, sub) {
  const el = document.createElement('div'); el.className = 'fcard';
  el.innerHTML = `<h5><span class="n">${n}</span>${title}</h5>${sub ? `<p class="sub">${sub}</p>` : ''}`;
  const body = document.createElement('div'); body.className = 'fbody'; el.appendChild(body); return { el, body };
}
function lane(cards) {
  const l = document.createElement('div'); l.className = 'lane'; l.style.setProperty('--n', cards.length);
  l.style.gridTemplateColumns = cards.map((c) => `minmax(0,${c.w || 1}fr)`).join(' 30px ');
  cards.forEach((c, i) => { if (i) { const a = document.createElement('div'); a.className = 'farr'; a.innerHTML = ARR; l.appendChild(a); } l.appendChild(c.el); });
  return l;
}
function phase(txt, color) { const p = document.createElement('div'); p.className = 'phase'; p.style.color = color; p.textContent = txt; return p; }
function down() { const d = document.createElement('div'); d.className = 'fdown'; d.innerHTML = ARR_D; return d; }
function trainCard(n, set, cls) {
  const c = fcard(n, 'Training images', `${set.train_y.filter((y) => y === 0).length} per class: all it learns from`);
  cls.forEach((nm, k) => { const row = document.createElement('div'); row.className = 'trow';
    row.innerHTML = `<span class="tl">${clsWord(nm)}</span>`; set.train_X.forEach((x, i) => { if (set.train_y[i] === k) row.appendChild(thumb(x, { cell: 4.2 })); }); c.body.appendChild(row); });
  return c;
}
function voteCard(n, title, sub, scores, cls, truth) {
  const c = fcard(n, title, sub); const win = argmax(scores); const lo = Math.min(0, ...scores), hi = Math.max(...scores, 1e-6);
  const right = win === truth;
  scores.forEach((s, k) => { const r = document.createElement('div'); r.className = 'vrow';
    const z0 = ((0 - lo) / (hi - lo)) * 100, z1 = ((s - lo) / (hi - lo)) * 100;
    r.innerHTML = `<span class="vl" style="color:${k === win ? COL.ink : COL.ink3}">${clsWord(cls[k])}</span><span class="vbar"><i style="left:${Math.min(z0, z1)}%;width:${Math.max(1, Math.abs(z1 - z0))}%;background:${k === win ? COL.ink : '#b8c3cf'}"></i></span><span class="num vv">${fmt(s, 1)}</span>`;
    c.body.appendChild(r); });
  const v = document.createElement('p'); v.className = 'verdict ' + (right ? 'ok' : 'bad');
  v.innerHTML = `It says <b>${clsWord(cls[win])}</b>. ${right ? 'Right.' : `Wrong: it is ${/^[aeiou]/.test(clsWord(cls[truth])) ? 'an' : 'a'} ${clsWord(cls[truth])}.`}`; c.body.appendChild(v);
  return c;
}
function bigImage(x16, cell) { const cv = gridCanvas(null, { cell, gap: 1.5 }); paintGrid(cv, x16, { kind: 'digit' }); return cv; }

/* --------------------------------------------------------------- the three approaches */
function approachesFig() {
  if (!MODELS) { $('#approach-fig').style.display = 'none'; return; }
  let ap = 'concept', task = 'digits', ti = 0, mv = [0, 0];
  const NN = innerWidth < 860;
  const box = $('#approach-flow');
  const sets = { digits: () => ({ ...S('scratch-3'), lin: M('scratch-3', 'agent').net }), letters: () => ({ ...MS('letters-3'), lin: MS('letters-3').methods.agent.net }) };
  const pickTest = () => { const T = MODELS.show[task]; const want = ti % T.classes.length; const idx = T.test_y.map((y, i) => (y === want ? i : -1)).filter((i) => i >= 0); return idx[Math.floor(ti / T.classes.length) % idx.length]; };
  const draw = () => {
    const T = MODELS.show[task], cls = T.classes, set = sets[task](); const i = pickTest(); const x16 = shiftImg(T.test_X[i], mv[0], mv[1]); const x = x16.map((v) => v / 16); const truth = T.test_y[i];
    box.innerHTML = '';
    if (ap === 'grid') {
      const net = set.lin; const vm = absMax(net.W2);
      const c2 = fcard(2, 'It writes one weight grid per class', '64 numbers each; red pixels vote for the class, blue against');
      const g = document.createElement('div'); g.className = 'gridset'; g.style.gap = '12px';
      net.W2.forEach((w, k) => g.appendChild(gridEl(w, { vmax: vm, cell: NN ? 8 : 9, gap: 1, label: clsWord(cls[k]) }))); c2.body.appendChild(g);
      box.appendChild(phase('Before the test: what the language model wrote', COL.neg));
      box.appendChild(lane([trainCard(1, set, cls), { ...c2, w: 1.4 }]));
      box.appendChild(down()); box.appendChild(phase('Reading one test image', COL.agent));
      const c3 = fcard(3, 'Each pixel times its weight', 'add up each grid: one score per class');
      const row = document.createElement('div'); row.className = 'imgrow'; row.appendChild(bigImage(x16, NN ? 14 : 16));
      const prods = net.W2.map((w) => w.map((wi, q) => wi * x[q])); const pm = absMax(prods); const pg = document.createElement('div'); pg.className = 'gridset'; pg.style.gap = '8px';
      prods.forEach((p, k) => pg.appendChild(gridEl(p, { vmax: pm, cell: NN ? 6 : 7, gap: 0.8, label: clsWord(cls[k]) }))); row.appendChild(pg); c3.body.appendChild(row);
      box.appendChild(lane([{ ...c3, w: 1.5 }, voteCard(4, 'Highest score wins', 'score = offset + sum of the products', logits(net, x), cls, truth)]));
    } else if (ap === 'kernel') {
      const net = T.proto2; const byCls = cls.map((_, k) => net.P.map((P, j) => j).filter((j) => argmax(net.A[j]) === k));
      const c2 = fcard(2, 'It draws prototype pictures', `${net.P.length} drawings, labelled in its own words`);
      byCls.forEach((js, k) => { const row = document.createElement('div'); row.className = 'trow'; row.innerHTML = `<span class="tl">${clsWord(cls[k])}</span>`;
        js.forEach((j) => { const t = thumb(net.P[j].map((v) => v * 16), { cell: 3.6, cap: `<span class="plab">${net.labels[j]}</span>` }); row.appendChild(t); }); c2.body.appendChild(row); });
      const c3 = fcard(3, '…and designs the comparison', 'which pixels count, and which one-pixel moves still match');
      const kk = document.createElement('div'); kk.className = 'krow';
      const mk = gridCanvas(null, { cell: NN ? 9 : 11, gap: 1.2 }); paintGrid(mk, net.mask.map((v) => Math.min(16, v * 8)), { kind: 'digit' });
      const sg = document.createElement('div'); sg.className = 'shiftgrid'; [-1, 0, 1].forEach((dy) => [-1, 0, 1].forEach((dx) => { const on = net.shifts.some(([a, b]) => a === dx && b === dy); const s = document.createElement('span'); s.className = on ? 'on' : ''; if (!dx && !dy) s.classList.add('mid'); sg.appendChild(s); }));
      const g = net.gamma; kk.innerHTML = '';
      const m1 = document.createElement('div'); m1.appendChild(mk); m1.insertAdjacentHTML('beforeend', '<div class="cap">pixel mask: darker counts more</div>');
      const m2 = document.createElement('div'); m2.appendChild(sg); m2.insertAdjacentHTML('beforeend', `<div class="cap">allowed moves: ${net.shifts.length} of 9</div>`);
      kk.appendChild(m1); kk.appendChild(m2); c3.body.appendChild(kk);
      c3.body.insertAdjacentHTML('beforeend', `<p class="cap">${Math.min(...g) === Math.max(...g) ? `the same width, ${fmt(g[0])}, for every prototype` : `widths from ${fmt(Math.min(...g))} to ${fmt(Math.max(...g))}, one per prototype`}</p>`);
      box.appendChild(phase('Before the test: what the language model wrote', COL.neg));
      box.appendChild(lane([trainCard(1, set, cls), { ...c2, w: 1.3 }, c3]));
      box.appendChild(down()); box.appendChild(phase('Reading one test image', COL.agent));
      const f = kernelForward(net, x16); const top = [...f.hits].sort((a, b) => b.k - a.k).slice(0, 3);
      const c4 = fcard(4, 'Its closest prototypes', 'similarity after the best allowed move');
      const row = document.createElement('div'); row.className = 'imgrow'; row.appendChild(bigImage(x16, NN ? 14 : 16));
      const list = document.createElement('div'); list.className = 'near';
      top.forEach((h) => { const r = document.createElement('div'); r.className = 'nrow'; r.appendChild(thumb(net.P[h.j].map((v) => v * 16), { cell: 4 }));
        r.insertAdjacentHTML('beforeend', `<div><b>${clsWord(cls[argmax(net.A[h.j])])}</b>, “${net.labels[h.j]}”<br><span class="num">${fmt(h.k, 2)}</span> similar, ${shiftWord(h.shift)}</div>`); list.appendChild(r); });
      row.appendChild(list); c4.body.appendChild(row);
      box.appendChild(lane([{ ...c4, w: 1.6 }, voteCard(5, 'Prototypes vote', 'each votes with its similarity', f.scores, cls, truth)]));
    } else {
      const net = T.cbm_v3; const first = T.plans[0].plan.map((p) => p.name); const last = T.plans[T.plans.length - 1];
      const fresh = net.names.map((n) => !first.includes(n));
      const scale = net.S.map((_, m) => Math.max(1e-6, ...set.train_X.map((tx) => cbmForward(net, tx.map((v) => v / 16)).vals[m])));
      const plan = last.plan;
      const c2 = fcard(2, 'A planner names 8 concepts', 'one separate call, before any weights are written');
      const ul = document.createElement('div'); ul.className = 'clist';
      plan.forEach((p, m) => { const pres = cls.filter((k) => p.present[k] >= 0.75).map(clsWord), some = cls.filter((k) => p.present[k] > 0.25 && p.present[k] < 0.75).map(clsWord);
        ul.insertAdjacentHTML('beforeend', `<div class="crow"><i style="background:${CC[m]}"></i><span class="cn">${p.name}${fresh[m] ? ' <em class="newtag">swapped in at call 7</em>' : ''}</span><span class="where">${p.where}</span><span class="pres">${pres.map((k) => `<b>${k}</b>`).join('')}${some.map((k) => `<b class="some">${k}?</b>`).join('')}</span></div>`); });
      c2.body.appendChild(ul);
      const c3 = fcard(3, 'A builder writes a 5×5 stencil for each', '12 forward calls; halfway, the planner reviews and swaps weak concepts');
      const sg = document.createElement('div'); sg.className = 'stencils';
      net.S.forEach((S, m) => { const d = document.createElement('div'); d.className = 'st'; const cv = gridCanvas(null, { rows: 5, cols: 5, cell: NN ? 8 : 9, gap: 1 }); paintGrid(cv, S, { vmax: absMax(S) });
        cv.style.boxShadow = `0 -3px 0 ${CC[m]}`; d.appendChild(cv); sg.appendChild(d); });
      c3.body.appendChild(sg);
      box.appendChild(phase('Before the test: what the language model wrote', COL.neg));
      box.appendChild(lane([trainCard(1, set, cls), { ...c2, w: 1.5 }, c3]));
      box.appendChild(down()); box.appendChild(phase('Reading one test image', COL.agent));
      const f = cbmForward(net, x); const yes = f.vals.map((v, m) => v / scale[m] >= 0.5);
      const c4 = fcard(4, 'Each stencil looks for its pattern', 'boxes: where each concept that answers yes matched best');
      const wrap = document.createElement('div'); wrap.className = 'olay'; const cell = NN ? 18 : 22, gap = 1.5; const cv = bigImage(x16, cell); wrap.appendChild(cv);
      const W = 8 * cell + 7 * gap; const svg = document.createElementNS(SVGNS, 'svg'); svg.setAttribute('viewBox', `0 0 ${W} ${W}`); svg.setAttribute('width', W); svg.setAttribute('height', W); const el = svgOf(svg);
      f.at.forEach((p, m) => { if (!yes[m] || p < 0) return; const r = Math.floor(p / 4), c = p % 4; const o = (m % 4) * 1.2;
        el('rect', { x: c * (cell + gap) + o, y: r * (cell + gap) + o, width: 5 * cell + 4 * gap - 2 * o, height: 5 * cell + 4 * gap - 2 * o, rx: 4, fill: 'none', stroke: CC[m], 'stroke-width': 2.2 }); });
      wrap.appendChild(svg); c4.body.appendChild(wrap);
      const c5 = fcard(5, 'Eight answers', 'bar: value against its largest on the training images');
      net.names.forEach((n, m) => { const q = Math.min(1.2, f.vals[m] / scale[m]);
        c5.body.insertAdjacentHTML('beforeend', `<div class="arow"><i style="background:${CC[m]}"></i><span class="an">${n}</span><span class="abar"><i style="width:${(q / 1.2) * 100}%;background:${CC[m]}"></i></span><span class="pill ${yes[m] ? 'y' : ''}">${yes[m] ? 'yes' : 'no'}</span></div>`); });
      box.appendChild(lane([c4, { ...c5, w: 1.5 }, voteCard(6, 'Answers vote', 'score = offset + weights × answers', f.scores, cls, truth)]));
    }
    $('#approach-move-note').textContent = mv[0] || mv[1] ? `This test image is ${shiftWord(mv)} by one pixel.` : '';
  };
  seg($('#ap-kind'), [['grid', 'Weight grid'], ['kernel', 'Kernel machine'], ['concept', 'Concept network']], (v) => { ap = v; draw(); }, ap);
  seg($('#ap-task'), [['digits', '3, 5, 8'], ['letters', 'a, b, c, d']], (v) => { task = v; ti = 0; draw(); }, task);
  seg($('#ap-move'), [['0,0', 'as it is'], ['-1,0', 'left'], ['1,0', 'right'], ['0,-1', 'up'], ['0,1', 'down']], (v) => { mv = v.split(',').map(Number); draw(); }, '0,0');
  $('#ap-next').onclick = () => { ti++; draw(); };
  draw();
}

/* --------------------------------------------------------------- results: every approach, three draws */
function modelsChart() {
  if (!MODELS) { $('#models-cfig').style.display = 'none'; return; }
  let task = 'digits';
  const draw = () => {
    const svg = $('#models-chart'); svg.innerHTML = ''; const el = svgOf(svg); const N = innerWidth < 760;
    const rows = MODELS.rows; const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
    const all = rows.flatMap((r) => [...r[task].test, ...r[task].shift]); const lo = Math.max(0, Math.floor((Math.min(...all) - 0.02) * 10) / 10);
    const panels = [['test', 'Test images as they are'], ['shift', 'Moved one pixel']];
    const Wd = N ? 360 : 900; const labW = N ? 0 : 300; const pw = N ? 296 : 270, pg = N ? 0 : 30;
    const px = (pi) => (N ? 10 : labW + pi * (pw + pg)); const rowH = N ? 40 : 26;
    let y = 40; const fams = [...new Set(rows.map((r) => r.family))];
    const layout = [];
    fams.forEach((fam) => { layout.push({ head: fam, y }); y += N ? 26 : 24; rows.filter((r) => r.family === fam).forEach((r) => { layout.push({ r, y: y + (N ? 14 : 0) }); y += rowH + (N ? 14 : 0); }); y += 8; });
    const H1 = y; const totalH = N ? H1 * 2 + 50 : H1 + 22;
    svg.setAttribute('viewBox', `0 0 ${Wd} ${totalH}`);
    panels.forEach(([k, title], pi) => {
      const oy = N ? pi * (H1 + 40) : 0; const x0 = N ? 10 : px(pi); const xs = lin(lo, 1, x0, x0 + pw);
      el('text', { x: x0, y: oy + 14, 'font-size': 13, 'font-weight': 600, fill: COL.ink }, title);
      for (let v = Math.ceil(lo * 10) / 10; v <= 1.0001; v += 0.1) { el('line', { x1: xs(v), x2: xs(v), y1: oy + 24, y2: oy + H1 - 6, stroke: '#e3e9f0' }); el('text', { x: xs(v), y: oy + H1 + 8, 'text-anchor': 'middle', 'font-size': 10.5, fill: COL.ink3, class: 'num' }, v.toFixed(1)); }
      layout.forEach((L) => {
        if (L.head) { if (pi === 0 || N) el('text', { x: N ? 0 : 0, y: oy + L.y + 10, 'font-size': 12.5, 'font-weight': 600, fill: COL.ink }, L.head); return; }
        const r = L.r, c = r.who === 'lm' ? COL.agent : COL.gd, yy = oy + L.y + 6;
        if (pi === 0 || N) el('text', N ? { x: 10, y: yy - 13, 'font-size': 11.5, fill: COL.ink2 } : { x: 12, y: yy + 4, 'font-size': 12, fill: COL.ink2 }, r.label);
        r[task][k].forEach((v) => el('circle', { cx: xs(v), cy: yy, r: 3.2, fill: c, opacity: 0.35 }));
        const m = mean(r[task][k]); el('line', { x1: xs(m), x2: xs(m), y1: yy - 8, y2: yy + 8, stroke: c, 'stroke-width': 3, 'stroke-linecap': 'round' });
        el('text', { x: x0 + pw + 4, y: yy + 4, 'font-size': 11, fill: c, 'font-weight': 600, class: 'num' }, fmt(m));
      });
    });
  };
  seg($('#mc-task'), [['digits', 'Digits 3, 5, 8'], ['letters', 'Letters a, b, c, d']], (v) => { task = v; draw(); }, task); draw();
}
