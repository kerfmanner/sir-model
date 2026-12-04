// Generic page for planar ODE models (M1–M3): sliders ⇄ equations ⇄ phase plane ⇄ time series ⇄
// eigenvalues / bifurcation, derived quantities and theory-vs-simulation, all from one model module.
import { el, rafThrottle } from '../ui/dom.js';
import { tex, render } from '../ui/katex.js';
import { buildLayout, card, EquationPanel, renderDerived, renderTheory } from '../ui/layout.js';
import { SliderPanel } from '../ui/sliders.js';
import { decodeState, writeHash } from '../ui/urlState.js';
import { PhasePlane } from '../viz/phasePlane.js';
import { Timeline } from '../viz/timeline.js';
import { Plot } from '../viz/plot.js';
import { C } from '../viz/colors.js';
import { defaults, numericDefaults, nondimParams, fmtNum, integrate } from '../models/common.js';

const MAX_PREV = 6;

export function mountODE(M, cfg) {
  const spec = M.spec;
  const st = {
    p: defaults(spec), num: numericDefaults(spec), mode: 'dim',
    v: { pt: true, nc: true, ov: cfg.overlayDefault ?? true, log: cfg.defaultLog ?? false, early: false, np: 2600 },
    aux: cfg.aux[0].key, speed: 1, playing: true, t: 0, prev: [], sim: null, bif: cfg.bifDefault || 'R0',
  };

  // ───────── URL hash → state ─────────
  const schema = { mode: 'string', method: 'string', aux: 'string', bif: 'string', speed: 'number', np: 'number', prev: 'list', pt: 'bool', nc: 'bool', ov: 'bool', log: 'bool', early: 'bool' };
  for (const q of spec.params) schema[q.key] = 'number';
  for (const q of spec.numerics || []) schema[q.key] = 'number';
  function readHash() {
    const h = decodeState(location.hash, schema);
    for (const q of spec.params) if (h[q.key] !== undefined) st.p[q.key] = h[q.key];
    for (const q of spec.numerics || []) if (h[q.key] !== undefined) st.num[q.key] = h[q.key];
    if (h.method === 'rk4' || h.method === 'rk45') st.num.method = h.method;
    if (h.mode === 'dim' || h.mode === 'nondim') st.mode = h.mode;
    if (h.aux && cfg.aux.some((a) => a.key === h.aux)) st.aux = h.aux;
    if (h.speed > 0) st.speed = h.speed;
    if (h.bif) st.bif = h.bif;
    if (h.np > 0) st.v.np = Math.round(h.np);
    for (const k of ['pt', 'nc', 'ov', 'log', 'early']) if (h[k] !== undefined) st.v[k] = h[k];
    if (h.prev) st.prev = h.prev.map((x) => x.split('_').map(Number)).filter((a) => a.length === 2 && a.every(Number.isFinite)).slice(0, MAX_PREV);
  }
  readHash();
  function stateObject() {
    const o = { mode: st.mode, ...st.p, method: st.num.method };
    for (const q of spec.numerics || []) o[q.key] = st.num[q.key];
    Object.assign(o, { pt: st.v.pt, nc: st.v.nc, ov: st.v.ov, log: st.v.log, early: st.v.early, np: st.v.np, aux: st.aux, speed: st.speed });
    if (cfg.aux.some((a) => a.key === 'bif')) o.bif = st.bif;
    if (st.prev.length) o.prev = st.prev.map(([s, i]) => `${s}_${i}`);
    return o;
  }
  let hashTimer = 0;
  const saveHash = () => { clearTimeout(hashTimer); hashTimer = setTimeout(() => writeHash(stateObject()), 150); };

  // ───────── layout ─────────
  const L = buildLayout({
    spec,
    onMode: (m) => { st.mode = m; buildSliders(); changed(); },
    onShare: async () => {
      writeHash(stateObject());
      try { await navigator.clipboard.writeText(location.href); L.share.textContent = '✓ Copied'; } catch { L.share.textContent = '✓ In address bar'; }
      setTimeout(() => (L.share.textContent = '⧉ Copy link'), 1600);
    },
  });

  // left column
  const cPar = card('Parameters');
  const held = el('div.held');
  cPar.card.append(held);
  const cIC = card('Initial condition', el('small', { text: 'or click/drag the phase plane' }));
  const cPre = card('Presets', el('small', { text: 'illustrative regimes' }));
  const cNum = card('Numerics');
  const cView = card('View');
  L.left.append(cPar.card, cIC.card, cPre.card, cNum.card, cView.card);

  const onInput = (key, value) => {
    const icKeys = spec.params.filter((q) => q.role === 'ic').map((q) => q.key);
    if (st.mode === 'dim' || icKeys.includes(key) || key in st.p) {
      st.p[key] = value;
    } else {
      const q = M.toNondim(st.p); q[key] = value; st.p = M.fromNondim(q, st.p);
    }
    if (M.constrain) M.constrain(st.p, key);
    changed();
  };
  const parSliders = new SliderPanel(cPar.body, { onInput });
  const icSliders = new SliderPanel(cIC.body, { onInput });
  function buildSliders() {
    L.setMode(st.mode);
    const nd = st.mode === 'nondim';
    const list = (nd ? nondimParams(spec) : spec.params).filter((q) => q.role !== 'ic');
    parSliders.build(list, sliderValues());
    icSliders.build(spec.params.filter((q) => q.role === 'ic'), st.p);
    if (nd) buildHeldText();
    else held.innerHTML = `dimensionless groups: ${nondimParams(spec).filter((q) => q.def).map((q) => tex(q.def)).join(', ')}`;
  }
  const sliderValues = () => (st.mode === 'nondim' ? { ...st.p, ...M.toNondim(st.p) } : st.p);

  // presets
  const pre = el('div.presets');
  for (const ps of spec.presets) {
    pre.append(el('button.preset', {
      onclick: () => { st.p = { ...defaults(spec), ...ps.values }; st.num = { ...numericDefaults(spec), ...(ps.num || {}) }; st.prev = []; st.t = 0; st.playing = true; buildSliders(); buildNum(); changed(); },
    }, el('b', { text: ps.name }), el('span', { text: ps.note })));
  }
  cPre.body.append(pre);

  // numerics
  const methodSeg = el('div.seg', {}, el('button', { 'data-m': 'rk4', text: 'RK4 · fixed Δt', title: 'classical Runge–Kutta, fixed step' }), el('button', { 'data-m': 'rk45', text: 'RK45 · adaptive', title: 'Dormand–Prince 5(4), adaptive step' }));
  methodSeg.addEventListener('click', (e) => { const m = e.target.dataset.m; if (m) { st.num.method = m; buildNum(); changed(); } });
  const numSliderHost = el('div'), numRead = el('div.kv', { style: { marginTop: '6px' } });
  cNum.body.append(methodSeg, numSliderHost, numRead);
  const numSliders = new SliderPanel(numSliderHost, { onInput: (k, v) => { st.num[k] = v; changed(); } });
  function buildNum() {
    for (const b of methodSeg.children) b.classList.toggle('on', b.dataset.m === st.num.method);
    numSliders.build((spec.numerics || []).filter((q) => (st.num.method === 'rk4' ? q.key === 'dt' : q.key === 'tol')), st.num);
  }

  // view
  const mk = (key, label) => {
    const cb = el('input', { type: 'checkbox' }); cb.checked = st.v[key];
    cb.addEventListener('change', () => { st.v[key] = cb.checked; if (key === 'pt') phase.setParticles(cb.checked); changed(); });
    return el('label', {}, cb, el('span', { html: label }));
  };
  const np = el('input', { type: 'range', min: 300, max: 8000, step: 100, value: st.v.np, title: 'number of particles' });
  np.addEventListener('change', () => { st.v.np = +np.value; phase.setParticles(st.v.pt, st.v.np); saveHash(); });
  cView.body.append(
    el('div.toggles', {}, mk('pt', 'flow particles'), mk('nc', 'nullclines'), cfg.overlayLabel ? mk('ov', cfg.overlayLabel) : null),
    el('div.srow', { style: { marginTop: '6px' } }, el('div.lab', { html: '<small style="font-size:11px;color:var(--muted)">#</small>' }), np, el('button.btn.small', { text: 'clear orbits', onclick: () => { st.prev = []; changed(); } })),
    el('div.hint', { html: 'Particles follow the vector field ' + tex('f(s,i)') + '; colour ∝ ' + tex('|f|') + '. Click the plane to start a new orbit; old orbits fade.' }));

  // right column
  const cEq = card('Equations');
  const eqp = new EquationPanel(cEq.body);
  const cDer = card('Derived quantities');
  cDer.body.classList.add('dq');
  const cThe = card('Theory vs. simulation', el('small', { text: 'closed form ↔ measured' }));
  const cMet = el('details.card', {}, el('summary', { text: 'Numerical method' }));
  const metBody = el('div.method');
  cMet.append(metBody);
  const pdfLink = el('div.note', { html: `Derivations: <a href="../pdf/${spec.pdf}" target="_blank" rel="noopener">${spec.pdf}</a> · parameter table generated from <code>params/${spec.id}.json</code>` });
  L.right.append(cEq.card, cDer.card, cThe.card, cMet, pdfLink);

  // stage
  const phase = new PhasePlane(L.stage, {
    nParticles: st.v.np, particles: st.v.pt,
    onPick: (s, i, ph) => {
      if (ph === 'down') {
        const cur = [st.p.s0, st.p.i0];
        if (!st.prev.length || st.prev[0][0] !== cur[0] || st.prev[0][1] !== cur[1]) st.prev.unshift(cur);
        st.prev = st.prev.slice(0, MAX_PREV);
      }
      st.p.s0 = +s.toPrecision(4); st.p.i0 = +i.toPrecision(4);
      st.t = 0; st.playing = ph === 'up';
      changed();
    },
    describe: (hv) => cfg.describe(hv, st.p, st.mode),
  });
  const legend = el('div.legend', {
    html: `<div><span class="ramp" style="background:linear-gradient(90deg,#26345c,#3a68b2,#78b2f6,#c4e2ff,#fafcff)"></span>|f| slow → fast</div>` +
      `<div><span class="sw" style="border-color:${C.traj}"></span>orbit · head · ${tex('f')} at head</div>` +
      `<div><span class="sw dash" style="border-color:${C.S}"></span>${tex('\\dot s = 0')} <span class="sw dash" style="border-color:${C.I};margin-left:8px"></span>${tex('\\dot i = 0')}</div>` +
      `<div><span class="dot filled"></span>stable <span class="dot" style="margin-left:6px"></span>unstable <span class="dot half" style="margin-left:6px"></span>non-isolated</div>` +
      (cfg.legendExtra || ''),
  });
  L.stage.append(legend);

  // bottom: timeline + aux plot
  const tsHost = el('div'), auxHost = el('div');
  L.bottom.append(tsHost, auxHost);
  const timeline = new Timeline(tsHost, {
    toggles: [{ key: 'log', label: 'log', title: 'logarithmic y-axis' }, ...(cfg.early ? [{ key: 'early', label: tex('i_0e^{rt}'), title: 'early-phase exponential (linearisation at the disease-free state)' }] : [])],
    onScrub: (t) => { st.t = t; st.playing = false; },
    onPlay: () => { if (!st.playing && st.t >= tView() - 1e-12) st.t = 0; st.playing = !st.playing; },
    onStep: () => { st.playing = false; const tr = st.sim.tr; const k = tr.indexAt(st.t + 1e-12); st.t = Math.min(tView(), tr.t[Math.min(tr.n - 1, k + 1)]); },
    onReset: () => { st.t = 0; st.playing = false; },
    onSpeed: (x) => { st.speed = x; saveHash(); },
    onToggle: (k, on) => { st.v[k] = on; changed(); },
  });
  timeline.setToggle('log', st.v.log); timeline.setToggle('early', st.v.early); timeline.setSpeed(st.speed);
  const tabs = el('div.tabs'), auxCv = el('canvas');
  const ctlHost = el('div', { style: { position: 'absolute', right: '10px', top: '6px', zIndex: 2, display: 'flex', gap: '6px' } });
  for (const a of cfg.aux) tabs.append(el('button', { 'data-k': a.key, html: a.label, onclick: () => { st.aux = a.key; auxDirty = 30; syncTabs(); saveHash(); } }));
  const syncTabs = () => {
    for (const b of tabs.children) b.classList.toggle('on', b.dataset.k === st.aux);
    const a = cfg.aux.find((x) => x.key === st.aux);
    ctlHost.replaceChildren(...(a.controls ? [a.controls(st, () => { auxDirty = 30; saveHash(); })] : []));
  };
  auxHost.append(el('div.bar', {}, tabs), el('div.plotbox', {}, auxCv, ctlHost));
  const auxPlot = new Plot(auxCv, { margin: { l: 46, r: 12, t: 8, b: 24 } });
  let auxDirty = 30;
  new ResizeObserver(() => { auxDirty = 30; }).observe(auxCv);
  syncTabs();

  // ───────── computation ─────────
  const tView = () => (st.sim ? st.sim.meas.tView : 1);
  let ds = null;   // downsampled trajectory for drawing

  function downsample(tr, maxN = 4000) {
    const n = tr.n, stride = Math.max(1, Math.ceil(n / maxN)), m = Math.ceil(n / stride) + 1;
    const t = new Float64Array(m), cols = Array.from({ length: tr.dim }, () => new Float64Array(m));
    let k = 0;
    for (let j = 0; j < n; j += stride, k++) { t[k] = tr.t[j]; for (let d = 0; d < tr.dim; d++) cols[d][k] = tr.get(j, d); }
    if (t[k - 1] !== tr.t[n - 1]) { t[k] = tr.t[n - 1]; for (let d = 0; d < tr.dim; d++) cols[d][k] = tr.get(n - 1, d); k++; }
    return { t: t.subarray(0, k), cols: cols.map((c) => c.subarray(0, k)) };
  }

  function recompute() {
    const p = st.p, mode = st.mode;
    const ts = mode === 'nondim' ? M.timeScale(p) : 1;
    st.sim = M.simulate(p, st.num);
    const sim = st.sim;
    ds = downsample(sim.tr);
    // view window
    const tv = sim.meas.tView, kv = Math.min(ds.t.length, upperIndex(ds.t, tv) + 2);
    const view = { t: ds.t.subarray(0, kv), cols: ds.cols.map((c) => c.subarray(0, kv)) };
    if (st.t > tv) st.t = tv;
    // phase plane
    phase.setField(M.field(p));
    const ovs = st.v.ov && M.overlays ? M.overlays(p, sim).map((o) => ({ curves: o.curves(), through: o.through ? o.through(p.s0, p.i0) : null, color: o.color })) : [];
    phase.setScene({
      nullclines: st.v.nc ? M.nullclines(p) : [],
      overlays: ovs,
      sets: M.equilibriumSets ? M.equilibriumSets(p) : [],
      equilibria: M.equilibria(p, sim),
    });
    const prevTr = st.prev.map(([s, i]) => {
      const q = { ...p, s0: s, i0: i };
      const r = M.simulate(q, st.num), d = downsample(r.tr, 2500);
      return { xs: d.cols[0], ys: d.cols[1] };
    });
    phase.setTrajectory({ xs: view.cols[0], ys: view.cols[1], t: view.t }, prevTr);
    // timeline
    const series = (cfg.series || [{ name: 's', col: 0, color: C.S }, { name: 'i', col: 1, color: C.I }, { name: 'r', col: 2, color: C.R }])
      .map((s) => ({ name: s.name, color: s.color, ys: s.fn ? Float64Array.from(view.t, (_, k) => s.fn(view.cols, k)) : view.cols[s.col] }));
    let yMin = 1;
    if (st.v.log) { const ref = series.find((s) => s.name === (cfg.logRef || 'i')) || series[0]; for (const v of ref.ys) if (v > 0 && v < yMin) yMin = v; yMin = Math.max(1e-9, 10 ** Math.floor(Math.log10(yMin))); }
    const overlays = [];
    if (cfg.early && st.v.early) overlays.push({ fn: cfg.early(p), color: '#ffb199', dash: [5, 4], label: 'i₀eʳᵗ (linearisation)' });
    if (cfg.tsOverlays) overlays.push(...cfg.tsOverlays(p, sim, st.v));
    timeline.setData({
      t: view.t, series, tMax: tv, ts, log: st.v.log, yMin, yMax: cfg.yMax ? cfg.yMax(p, sim) : 1, overlays,
      tLabel: mode === 'nondim' ? spec.nondim.time.label : 't [days]', tSym: mode === 'nondim' ? 'τ' : 't',
    });
    // panels
    parSliders.set(sliderValues()); icSliders.set(st.p); numSliders.set(st.num);
    if (st.mode === 'nondim') buildHeldText();
    eqp.update(M.equations(mode), M.substituted(p, mode));
    renderDerived(cDer.body, M.derived(p, mode, sim));
    renderTheory(cThe.body, M.theory(p, mode, sim));
    renderNumerics(ts);
    auxDirty = 30;
    saveHash();
  }
  function buildHeldText() {
    if (st.mode !== 'nondim') return;
    const heldTex = M.heldText ? M.heldText(st.p) : spec.nondim.held.map((k) => { const q = spec.params.find((x) => x.key === k); return `${q.symbol} = ${fmtNum(st.p[k], 4)}`; }).join(',\\; ');
    held.innerHTML = `time ${tex(spec.nondim.time.def)}; held fixed: ${tex(heldTex)}`;
  }

  function renderNumerics(ts) {
    const sim = st.sim, m = sim.meas, lam = M.stiffness ? M.stiffness(st.p, sim) : NaN;
    const rows = [['steps', `${m.steps}${st.num.method === 'rk45' ? ` (+${m.rejected} rejected)` : ''}`]];
    if (st.num.method === 'rk4') rows.push([tex('\\Delta t\\,\\max|\\lambda|'), `${fmtNum(st.num.dt * lam, 3)} <small>(< 2.785)</small>`]);
    for (const [k, v] of cfg.drift(sim)) rows.push([tex(k), fmtNum(v, 2)]);
    numRead.innerHTML = rows.map(([k, v]) => `<div>${k}</div><div class="v">${v}</div>`).join('');
    metBody.innerHTML = methodHTML(st, lam, ts, cfg);
  }

  const changed = rafThrottle(recompute);

  // ───────── animation loop ─────────
  let last = performance.now();
  function loop(now) {
    const dt = Math.max(0, Math.min(0.1, (now - last) / 1000)); last = now;
    if (st.sim) {
      const tv = tView();
      if (st.playing) {
        st.t += dt * st.speed * tv / 14;
        if (st.t >= tv) { st.t = tv; st.playing = false; }
      }
      const y = st.sim.tr.at(st.t);
      const k = upperIndex(phase.cur ? phase.cur.t : ds.t, st.t);
      phase.setHead(k, y[0], y[1]);
      timeline.setTime(st.t, st.playing);
      if (timeline.dirty) timeline.draw();
      if (auxDirty > 0 || cfg.aux.find((a) => a.key === st.aux).live) {
        auxDirty--;
        const a = cfg.aux.find((x) => x.key === st.aux);
        auxPlot.set({ xLog: false, yLog: false, xFmt: null, yFmt: null });
        a.draw(auxPlot, { p: st.p, sim: st.sim, mode: st.mode, ts: st.mode === 'nondim' ? M.timeScale(st.p) : 1, t: st.t, M, y, st });
      }
    }
    phase.frame();
    requestAnimationFrame(loop);
  }
  window.addEventListener('keydown', (e) => {
    if (e.target.closest && e.target.closest('input, select, textarea')) return;
    if (e.code === 'Space') { e.preventDefault(); timeline.cb.onPlay(); }
  });
  window.addEventListener('hashchange', () => { readHash(); buildSliders(); buildNum(); changed(); });

  buildSliders(); buildNum();
  recompute();
  requestAnimationFrame(loop);
  // handle for automated browser checks
  window.__app = { st, M, recompute, stateObject, phase, timeline };
}

function upperIndex(t, tq) {
  let lo = 0, hi = t.length - 1;
  if (tq >= t[hi]) return hi;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (t[m] <= tq) lo = m; else hi = m; }
  return lo;
}

function methodHTML(st, lam, ts, cfg) {
  const n = st.num, nd = st.mode === 'nondim';
  const h = nd ? '\\Delta\\tau' : '\\Delta t';
  let s = '';
  if (n.method === 'rk4') {
    s += `<p><b>Classical RK4</b>, fixed step ${tex(`${h} = ${fmtNum(n.dt * ts, 4)}`)}:</p>`;
    s += tex(`\\begin{aligned} k_1 &= f(y_n),\\; k_2 = f(y_n + \\tfrac{h}{2}k_1),\\; k_3 = f(y_n + \\tfrac{h}{2}k_2),\\; k_4 = f(y_n + h k_3) \\\\ y_{n+1} &= y_n + \\tfrac{h}{6}(k_1 + 2k_2 + 2k_3 + k_4), \\quad \\text{local error } O(h^5),\\ \\text{global } O(h^4) \\end{aligned}`, true);
    s += `<p>Linear stability on the negative real axis: ${tex('h|\\lambda| < 2.785')}. Here ${tex(`\\Delta t \\max_{\\text{orbit}} |\\lambda(J)| = ${fmtNum(n.dt * lam, 3)}`)} — ${n.dt * lam < 2.785 ? 'inside' : '<b style="color:var(--bad)">outside</b>'} the stability region.</p>`;
  } else {
    s += `<p><b>Dormand–Prince 5(4)</b> (FSAL, 7 stages), adaptive step: accept if ${tex('\\|e\\|_{\\mathrm{RMS}} \\le 1')} with ${tex(`e_j / (\\varepsilon_{\\mathrm{abs}} + \\varepsilon_{\\mathrm{rel}}|y_j|)`)}, ${tex(`\\varepsilon_{\\mathrm{rel}} = ${fmtNum(n.tol, 2)}`)}; new step ${tex('h \\leftarrow h \\cdot \\min(5, \\max(0.2,\\, 0.9\\|e\\|^{-1/5}))')}.</p>`;
    s += `<p>${st.sim.meas.steps} accepted, ${st.sim.meas.rejected} rejected steps.</p>`;
  }
  s += `<p>Runge–Kutta methods preserve <b>linear</b> invariants exactly (here ${tex('s+i+r')}, up to round-off ${tex('\\sim 10^{-16}')}); nonlinear invariants only to the order of the method.</p>`;
  if (cfg.methodExtra) s += cfg.methodExtra(st);
  if (cfg.stopText) s += `<p>${cfg.stopText}</p>`;
  return s;
}
