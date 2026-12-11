/* Up-front comparison: three networks x two ways to fill them in, each drawn from the real weights; the rules diagram; chart tooltips.
   Depends on lib.js, figures.js, models.js. */
'use strict';

/* --------------------------------------------------------------- tiny SVG drawing kit */
function svgGrid(el, x, y, vals, { rows = 8, cols = 8, cell = 3, gap = 0.5, kind = 'weight', vmax, opacity = 1, stroke } = {}) {
  const vm = vmax || absMax(vals);
  for (let i = 0; i < rows * cols; i++) {
    const v = vals[i]; const c = kind === 'ink' ? inkRGB(v) : weightRGB(v, vm);
    el('rect', { x: x + (i % cols) * (cell + gap), y: y + Math.floor(i / cols) * (cell + gap), width: cell, height: cell, rx: cell * 0.18, fill: rgb(c), opacity });
  }
  const w = cols * cell + (cols - 1) * gap, h = rows * cell + (rows - 1) * gap;
  if (stroke) el('rect', { x: x - 1.5, y: y - 1.5, width: w + 3, height: h + 3, rx: 3, fill: 'none', stroke, 'stroke-width': 1.4 });
  return [w, h];
}
const arrowDefs = (el, id, color) => { const d = el('defs'); const m = el('marker', { id, viewBox: '0 0 10 10', refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto-start-reverse' }, undefined, d);
  el('path', { d: 'M1,1 L9,5 L1,9', fill: 'none', stroke: color, 'stroke-width': 1.6, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, undefined, m); };
function procBox(el, x, y, w, h, title, sub, color) {
  el('rect', { x, y, width: w, height: h, rx: 9, fill: '#fff', stroke: color, 'stroke-width': 1.5 });
  el('text', { x: x + w / 2, y: y + h / 2 - (sub ? 3 : -4), 'text-anchor': 'middle', 'font-size': 10.5, 'font-weight': 600, fill: color }, title);
  if (sub) el('text', { x: x + w / 2, y: y + h / 2 + 11, 'text-anchor': 'middle', 'font-size': 9, fill: COL.ink3 }, sub);
}

/* --------------------------------------------------------------- three networks, two ways */
function waysFig() {
  if (!MODELS) { $('#ways-fig').style.display = 'none'; return; }
  let task = 'digits';
  const rowsById = Object.fromEntries(MODELS.rows.map((r) => [r.id, r]));
  const mean = (id) => { const v = rowsById[id][task].test; return v.reduce((a, b) => a + b, 0) / v.length; };
  const NETS = [
    { key: 'grid', name: 'Weight grid', what: 'one 8×8 grid of weights per class', link: '#read' },
    { key: 'kernel', name: 'Kernel machine', what: 'prototype pictures and a way to compare', link: '#models' },
    { key: 'concept', name: 'Concept network', what: 'named yes/no questions, then a vote', link: '#models' },
  ];
  const WAYS = [{ key: 'learned', name: 'Learned from the examples', color: COL.gd }, { key: 'written', name: 'Written by the language model', color: COL.agent }];
  const TXT = {
    grid: { learned: ['Gradient descent', 'Nudges every weight to reduce the error on the examples, 300 times.', 'lin_gd'],
            written: ['The language model', 'Writes every weight as text, tests it, and rewrites it, 12 times.', 'lin_lm'] },
    kernel: { learned: ['SVM solver', 'Keeps the training images as prototypes and solves for how much each one counts.', 'svm'],
              written: ['The language model', 'Draws its own prototypes, and decides which pixels matter and how loosely to match.', 'proto2'] },
    concept: { learned: ['Gradient descent (a tiny CNN)', 'Trains 8 unnamed 5×5 detectors and how they vote.', 'cnn'],
               written: ['Planner, then builder', 'One call names 8 concepts; another writes a detector for each; the first reviews halfway.', 'cbm_v3'] },
  };
  const draw = () => {
    const T = MODELS.show[task]; const set = task === 'digits' ? S('scratch-3') : MS('letters-3'); const K = T.classes.length;
    const lin = { learned: task === 'digits' ? M('scratch-3', 'gd').net : MS('letters-3').methods.gd.net, written: task === 'digits' ? M('scratch-3', 'agent').net : MS('letters-3').methods.agent.net };
    const box = $('#ways-grid'); box.innerHTML = '';
    box.insertAdjacentHTML('beforeend', '<div class="wcorner" style="--c:1;--r:1"></div>');
    NETS.forEach((n, ci) => box.insertAdjacentHTML('beforeend', `<div class="whead" style="--c:${ci + 2};--r:1;order:${ci * 3}"><b>${n.name}</b><span>${n.what}</span></div>`));
    WAYS.forEach((w, ri) => {
      box.insertAdjacentHTML('beforeend', `<div class="wrow" style="color:${w.color};--c:1;--r:${ri + 2}">${w.name}</div>`);
      NETS.forEach((n, ci) => {
        const [title, sentence, rid] = TXT[n.key][w.key]; const v = mean(rid);
        const card = document.createElement('a'); card.className = `wcard ${w.key}`; card.href = n.link; card.style.order = ci * 3 + ri + 1; card.style.setProperty('--c', ci + 2); card.style.setProperty('--r', ri + 2); card.dataset.col = ci;
        card.innerHTML = `<div class="wt" style="color:${w.color}">${title}</div>`;
        const svg = document.createElementNS(SVGNS, 'svg'); svg.setAttribute('viewBox', '0 0 300 128'); svg.setAttribute('class', 'wsvg'); const el = svgOf(svg);
        const aid = `wa-${n.key}-${w.key}`; arrowDefs(el, aid, COL.ink3);
        // inputs: the training images (and, for the language model, what it already knows)
        const per = Math.ceil(set.train_X.length / 3); const tc = K > 3 ? 1.55 : 1.8; const tw = 8 * tc + 7 * 0.25;
        set.train_X.forEach((x, i) => { const r = i % per, c = Math.floor(i / per); svgGrid(el, 4 + c * (tw + 3), 12 + r * (tw + 3), x, { cell: tc, gap: 0.25, kind: 'ink' }); });
        el('text', { x: 4, y: 8, 'font-size': 8.5, fill: COL.ink3 }, `${set.train_X.length} examples`);
        if (w.key === 'written') { el('rect', { x: 2, y: 104, width: 66, height: 18, rx: 9, fill: '#e6f4ef' }); el('text', { x: 35, y: 116.5, 'text-anchor': 'middle', 'font-size': 8.5, fill: COL.agent, 'font-weight': 600 }, '+ what it knows'); }
        const ax = (x1, x2, yy) => el('path', { d: `M${x1},${yy} L${x2},${yy}`, stroke: COL.ink3, 'stroke-width': 1.3, 'marker-end': `url(#${aid})` });
        ax(70, 84, 56);
        // the process, with its loop
        if (n.key === 'concept' && w.key === 'written') {
          procBox(el, 86, 14, 92, 34, 'planner', 'names 8 concepts', w.color); procBox(el, 86, 66, 92, 34, 'builder', 'writes 8 stencils', w.color);
          el('path', { d: 'M132,48 L132,64', stroke: COL.ink3, 'stroke-width': 1.3, 'marker-end': `url(#${aid})` });
          el('path', { d: 'M86,92 C70,92 70,26 84,26', fill: 'none', stroke: w.color, 'stroke-width': 1.1, 'stroke-dasharray': '3 3', 'marker-end': `url(#${aid})` });
          el('text', { x: 132, y: 116, 'text-anchor': 'middle', 'font-size': 8.5, fill: COL.ink3 }, 'review halfway, 12 calls');
        } else {
          const proc = { grid: { learned: ['gradient descent', '300 small steps'], written: ['language model', '12 tries'] },
            kernel: { learned: ['SVM solver', 'one calculation'], written: ['language model', '12 tries'] },
            concept: { learned: ['gradient descent', '1,500 small steps'] } }[n.key][w.key];
          procBox(el, 86, 34, 92, 44, proc[0], proc[1], w.color);
          if (!(n.key === 'kernel' && w.key === 'learned')) {
            el('path', { d: 'M236,28 C236,12 132,12 132,32', fill: 'none', stroke: w.color, 'stroke-width': 1.1, 'stroke-dasharray': '3 3', 'marker-end': `url(#${aid})` });
            el('text', { x: 184, y: 9, 'text-anchor': 'middle', 'font-size': 8.5, fill: COL.ink3 }, w.key === 'written' ? 'test, read the accuracy, rewrite' : 'measure the error, adjust');
          }
        }
        ax(180, 194, 56);
        // the artifact, drawn from the real weights
        const ox = 198;
        if (n.key === 'grid') {
          const net = lin[w.key]; const vm = absMax(net.W2); const cell = K > 3 ? 2.2 : 2.9; const gw = 8 * cell + 7 * 0.4;
          net.W2.forEach((wg, k) => { svgGrid(el, ox + (k % 2) * (gw + 6), 30 + Math.floor(k / 2) * (gw + 12), wg, { cell, gap: 0.4, vmax: vm });
            el('text', { x: ox + (k % 2) * (gw + 6) + gw / 2, y: 30 + Math.floor(k / 2) * (gw + 12) + gw + 8, 'text-anchor': 'middle', 'font-size': 8, fill: COL.ink3 }, clsWord(T.classes[k])); });
        } else if (n.key === 'kernel' && w.key === 'learned') {
          const wts = T.svm_w; const wm = Math.max(...wts);
          T.svm_sv.slice(0, 12).forEach((idx, j) => { const cell = 2.1; const gw = 8 * cell + 7 * 0.3; svgGrid(el, ox + (j % 4) * (gw + 3), 34 + Math.floor(j / 4) * (gw + 6), set.train_X[idx], { cell, gap: 0.3, kind: 'ink', opacity: 0.35 + 0.65 * wts[j] / wm }); });
          el('text', { x: ox, y: 122, 'font-size': 8.5, fill: COL.ink3 }, 'training images, weighted');
        } else if (n.key === 'kernel') {
          const net = T.proto2; const order = T.classes.flatMap((_, k) => net.P.map((_, j) => j).filter((j) => argmax(net.A[j]) === k).slice(0, 2));
          order.slice(0, 8).forEach((j, q) => { const cell = 2.1; const gw = 8 * cell + 7 * 0.3; svgGrid(el, ox + (q % 4) * (gw + 3), 34 + Math.floor(q / 4) * (gw + 6), net.P[j].map((v) => v * 16), { cell, gap: 0.3, kind: 'ink' }); });
          el('text', { x: ox, y: 122, 'font-size': 8.5, fill: COL.agent, 'font-weight': 600 }, 'its drawings + a mask');
        } else {
          const net = w.key === 'written' ? T.cbm_v3 : T.cnn;
          net.S.forEach((st, m) => { const cell = 2.9, gw = 5 * cell + 4 * 0.4; const xx = ox + (m % 4) * (gw + 5), yy = 38 + Math.floor(m / 4) * (gw + 12);
            svgGrid(el, xx, yy, st, { rows: 5, cols: 5, cell, gap: 0.4 });
            if (w.key === 'written') el('rect', { x: xx, y: yy - 4, width: gw, height: 2.4, rx: 1, fill: CC[m] }); });
          el('text', { x: ox, y: 122, 'font-size': 8.5, fill: w.key === 'written' ? COL.agent : COL.ink3, 'font-weight': w.key === 'written' ? 600 : 400 }, w.key === 'written' ? `“${net.names[0].toLowerCase()}”, …` : '8 detectors, no names');
        }
        card.appendChild(svg);
        card.insertAdjacentHTML('beforeend', `<p class="ws">${sentence}</p><div class="wscore"><span class="wbar"><i style="width:${Math.max(0, (v - 0.5) / 0.5) * 100}%;background:${w.color}"></i></span><b class="num" style="color:${w.color}">${fmt(v)}</b><span>on test ${task === 'digits' ? 'digits' : 'letters'}</span></div>`);
        box.appendChild(card);
      });
    });
    $$('.wcard', box).forEach((c) => { c.addEventListener('mouseenter', () => $$(`.wcard[data-col="${c.dataset.col}"]`, box).forEach((o) => o.classList.add('pair'))); c.addEventListener('mouseleave', () => $$('.wcard', box).forEach((o) => o.classList.remove('pair'))); });
  };
  seg($('#ways-task'), [['digits', 'Digits 3, 5, 8'], ['letters', 'Letters a, b, c, d']], (v) => { task = v; draw(); }, task);
  draw();
}

/* --------------------------------------------------------------- the rules, as one loop */
function rulesFig2() {
  const svg = $('#rules-svg'); svg.innerHTML = ''; const el = svgOf(svg); const N = innerWidth < 700;
  arrowDefs(el, 'ra-ink', COL.ink); arrowDefs(el, 'ra-agent', COL.agent); arrowDefs(el, 'ra-neg', COL.pencil); arrowDefs(el, 'ra-test', '#2e7d4f');
  const card = (x, y, w, h, n, title, lines, color) => {
    el('rect', { x, y, width: w, height: h, rx: 12, fill: '#fff', stroke: '#d9e0e8' });
    el('rect', { x, y, width: 5, height: h, rx: 2, fill: color });
    el('circle', { cx: x + 24, cy: y + 24, r: 10, fill: COL.ink }); el('text', { x: x + 24, y: y + 28, 'text-anchor': 'middle', 'font-size': 11, 'font-weight': 600, fill: '#fff' }, n);
    el('text', { x: x + 42, y: y + 28.5, 'font-size': 14, 'font-weight': 600, fill: color }, title);
    lines.forEach((l, i) => el('text', { x: x + 18, y: y + 52 + i * 18, 'font-size': 12.5, fill: COL.ink2 }, l));
  };
  const lab = (x, y, t, c, anchor = 'middle') => el('text', { x, y, 'text-anchor': anchor, 'font-size': 12, 'font-weight': 600, fill: c }, t);
  if (N) {
    svg.setAttribute('viewBox', '0 0 360 470');
    card(6, 6, 348, 112, 1, 'The language model', ['reads the training images and every', 'weight as text; writes new weights', 'and a note to itself'], COL.agent);
    el('path', { d: 'M90,120 L90,186', stroke: COL.agent, 'stroke-width': 1.6, 'marker-end': 'url(#ra-agent)' }); lab(98, 158, 'new weights', COL.agent, 'start');
    el('path', { d: 'M250,186 L250,120', stroke: COL.ink, 'stroke-width': 1.6, 'marker-end': 'url(#ra-ink)' }); lab(242, 146, 'every training prediction', COL.ink, 'end'); lab(242, 164, 'validation: one number', COL.pencil, 'end');
    card(6, 190, 348, 94, 2, 'Forward call, one of 12', ['runs the network on every training', 'and every validation image'], COL.ink);
    el('path', { d: 'M180,286 L180,346', stroke: '#2e7d4f', 'stroke-width': 1.6, 'marker-end': 'url(#ra-test)' }); lab(190, 320, 'best weights, after 12 calls', '#2e7d4f', 'start');
    card(6, 350, 348, 76, 3, 'Test set', ['214 images, scored once, at the end'], '#2e7d4f');
    el('text', { x: 8, y: 456, class: 'pencil-t' }, 'it never sees a validation image');
    return;
  }
  svg.setAttribute('viewBox', '0 0 900 236');
  card(8, 20, 270, 150, 1, 'The language model', ['reads the training images and', 'every current weight as text,', 'writes new weights and a note', 'to itself'], COL.agent);
  card(470, 20, 230, 150, 2, 'Forward call', ['one of twelve: runs the', 'network on every training', 'and every validation image'], COL.ink);
  card(752, 20, 140, 150, 3, 'Test set', ['214 images,', 'scored once,', 'at the very end'], '#2e7d4f');
  el('path', { d: 'M282,58 L464,58', stroke: COL.agent, 'stroke-width': 1.7, 'marker-end': 'url(#ra-agent)' }); lab(373, 50, 'new weights', COL.agent);
  el('path', { d: 'M466,104 L286,104', stroke: COL.ink, 'stroke-width': 1.7, 'marker-end': 'url(#ra-ink)' }); lab(376, 96, 'every training prediction', COL.ink);
  el('path', { d: 'M466,150 L286,150', stroke: COL.pencil, 'stroke-width': 1.7, 'marker-end': 'url(#ra-neg)' }); lab(376, 142, 'validation: one number only', COL.pencil);
  el('path', { d: 'M704,95 L746,95', stroke: '#2e7d4f', 'stroke-width': 1.7, 'marker-end': 'url(#ra-test)' }); lab(725, 86, 'best', '#2e7d4f');
  el('path', { d: 'M150,174 C150,224 585,224 585,174', fill: 'none', stroke: COL.ink3, 'stroke-width': 1.2, 'stroke-dasharray': '4 4' });
  el('text', { x: 368, y: 226, 'text-anchor': 'middle', class: 'pencil-t' }, 'twelve times round; it never sees a validation image');
}

/* --------------------------------------------------------------- hover details for the dumbbell charts */
const TIP = (() => { let d; return {
  show(ev, html) { if (!d) { d = document.createElement('div'); d.className = 'ctip'; document.body.appendChild(d); }
    d.innerHTML = html; d.style.display = 'block'; const r = d.getBoundingClientRect(); let x = ev.clientX + 14, y = ev.clientY + 14;
    if (x + r.width > innerWidth - 8) x = ev.clientX - r.width - 14; if (y + r.height > innerHeight - 8) y = ev.clientY - r.height - 14;
    d.style.left = `${x}px`; d.style.top = `${y}px`; },
  hide() { if (d) d.style.display = 'none'; } }; })();
function hoverRows(svg, rows) {
  // rows: [{y, h, html}] in viewBox units; adds a band per row that highlights and shows the html
  const el = svgOf(svg); const vb = svg.viewBox.baseVal; const g = el('g', { class: 'hover-bands' }); svg.insertBefore(g, svg.firstChild); const eg = svgOf(g);
  rows.forEach((r) => { const band = eg('rect', { x: 0, y: r.y - r.h / 2, width: vb.width, height: r.h, fill: COL.ink, opacity: 0, rx: 4 });
    const hit = el('rect', { x: 0, y: r.y - r.h / 2, width: vb.width, height: r.h, fill: 'transparent', style: 'cursor:default' });
    hit.addEventListener('mousemove', (ev) => { band.setAttribute('opacity', 0.045); TIP.show(ev, r.html); });
    hit.addEventListener('mouseleave', () => { band.setAttribute('opacity', 0); TIP.hide(); }); });
}
