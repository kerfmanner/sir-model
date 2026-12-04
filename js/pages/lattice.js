// M7 page: the lattice SIR(S) cellular automaton against its non-spatial references. Each step the lattice and a
// well-mixed chain of the same size (the same probabilities, neighbours redrawn at random) advance together; the
// mean-field map, its ODE limit and the pair approximation are computed once for the whole run. Phase plane: the
// map's displacement field with the lattice's path; the mean-field step at the lattice's state and its actual step
// are drawn as arrows. Aux tabs: the S–I correlation C_SI (what mean field leaves out), the attack-rate scan over p
// (worker: mean-field threshold vs bond percolation) and the effective eigenvalues ln μ/Δt of the map vs the ODE.
import * as M from '../models/lattice.js';
import { el, fitCanvas } from '../ui/dom.js';
import { tex } from '../ui/katex.js';
import { buildLayout, card, EquationPanel, renderDerived, renderTheory } from '../ui/layout.js';
import { SliderPanel } from '../ui/sliders.js';
import { decodeState, writeHash } from '../ui/urlState.js';
import { PhasePlane } from '../viz/phasePlane.js';
import { Timeline } from '../viz/timeline.js';
import { Plot, legendBox } from '../viz/plot.js';
import { drawEigen } from '../viz/eigenPlot.js';
import { C, SPATIAL } from '../viz/colors.js';
import { defaults, numericDefaults, nondimParams, fmtNum } from '../models/common.js';

const spec = M.spec;
const ICS = [['random', 'random'], ['seed', 'one seed']];
const REF = { chain: '#e9eef8', map: '#cfe6ff', pair: '#c9a2ff', ode: '#9aa4b8' };
const DASH = { chain: null, map: [6, 4], pair: [1.5, 3], ode: [9, 3, 2, 3] };
const FRAME_BUDGET = 48e6;            // bytes of recorded lattice frames (2 bits per cell)
const SCAN = { n: 128, runs: 24 };
const RUN_SECONDS = 12;               // a whole run plays in about this many seconds at 1×

const st = {
  p: defaults(spec), num: numericDefaults(spec), ic: 'random', seed: 1, mode: 'dim',
  v: { pt: true, nc: true, chain: true, map: true, pair: true, ode: false, log: false },
  aux: 'corr', speed: 1, playing: true,
};

// ───────── URL hash ⇄ state ─────────
const VKEYS = ['pt', 'nc', 'chain', 'map', 'pair', 'ode', 'log'];
const schema = { mode: 'string', ic: 'string', seed: 'number', aux: 'string', speed: 'number' };
for (const k of VKEYS) schema[k] = 'bool';
for (const q of [...spec.params, ...spec.numerics]) schema[q.key] = 'number';
function constrainNum(num) {
  num.n = Math.min(512, Math.max(64, Math.round(num.n / 32) * 32));
  num.steps = Math.min(6000, Math.max(50, Math.round(num.steps)));
}
function readHash() {
  const h = decodeState(location.hash, schema);
  for (const q of spec.params) if (h[q.key] !== undefined) st.p[q.key] = h[q.key];
  for (const q of spec.numerics) if (h[q.key] !== undefined) st.num[q.key] = h[q.key];
  constrainNum(st.num);
  if (h.mode === 'dim' || h.mode === 'nondim') st.mode = h.mode;
  if (ICS.some(([k]) => k === h.ic)) st.ic = h.ic;
  if (Number.isInteger(h.seed) && h.seed > 0) st.seed = h.seed;
  if (['corr', 'scan', 'stab'].includes(h.aux)) st.aux = h.aux;
  if (h.speed > 0) st.speed = h.speed;
  for (const k of VKEYS) if (h[k] !== undefined) st.v[k] = h[k];
  M.constrain(st.p);
}
readHash();
function stateObject() {
  const o = { mode: st.mode, ...st.p, n: st.num.n, steps: st.num.steps, ic: st.ic, seed: st.seed };
  for (const k of VKEYS) o[k] = st.v[k];
  return Object.assign(o, { aux: st.aux, speed: st.speed });
}
let hashTimer = 0;
const saveHash = () => { clearTimeout(hashTimer); hashTimer = setTimeout(() => writeHash(stateObject()), 150); };

// ───────── worker (attack-rate scan) ─────────
const worker = new Worker(new URL('../workers/latticeWorker.js', import.meta.url), { type: 'module' });
let reqId = 0, scan = null;
worker.onmessage = (e) => {
  const m = e.data;
  if (m.id !== reqId || !scan) return;
  scan.points = m.points; scan.partial = m.partial; scan.ms = m.ms;
  auxDirty = 2;
};
worker.onerror = (e) => console.error('lattice worker:', e.message);
const scanKey = () => [st.p.q, st.p.z, st.p.r0, st.seed].join('|');
function ensureScan() {
  const key = scanKey();
  if (scan && scan.key === key) return;
  const p = { ...st.p, w: 0 }, ps = M.scanGrid(p), N = SCAN.n * SCAN.n;
  // the mean-field curve is the same for every request with this key: a fine grid, once
  const G = 90, lo = ps[0], hi = ps[ps.length - 1];
  const mx = Array.from({ length: G }, (_, k) => lo * (hi / lo) ** (k / (G - 1)));
  scan = { key, ps, points: null, partial: true, ms: 0, mf: { xs: mx, ys: mx.map((x) => M.mapAttack(p, x, N)) } };
  worker.postMessage({ cmd: 'scan', id: ++reqId, p, ps, n: SCAN.n, runs: SCAN.runs, seed: st.seed });
  auxDirty = 2;
}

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
const cPar = card('Parameters'), held = el('div.held');
cPar.card.append(held);
const cIC = card('Initial condition', el('small', { text: 'or click the phase plane' }));
const cPre = card('Presets', el('small', { text: 'illustrative regimes' }));
const cSim = card('Simulation');
const cView = card('View');
L.left.append(cPar.card, cIC.card, cPre.card, cSim.card, cView.card);

const onInput = (key, value) => {
  if (st.mode === 'dim' || key in st.p) st.p[key] = value;
  else { const q = M.toNondim(st.p); q[key] = value; st.p = M.fromNondim(q, st.p); }
  M.constrain(st.p);
  changed();
};
const parSliders = new SliderPanel(cPar.body, { onInput });
const icHost = el('div');
const icSeg = el('div.seg', { style: { marginTop: '6px' } }, ...ICS.map(([k, t]) => el('button', { 'data-ic': k, text: t })));
icSeg.title = 'random: every cell independently I with probability i₀, R with r₀. one seed: R with r₀, one infective at the centre';
icSeg.addEventListener('click', (e) => { const k = e.target.dataset.ic; if (k) { st.ic = k; syncIc(); changed(); } });
cIC.body.append(icHost, icSeg);
const icSliders = new SliderPanel(icHost, { onInput });
const syncIc = () => { for (const b of icSeg.children) b.classList.toggle('on', b.dataset.ic === st.ic); };
const sliderValues = () => (st.mode === 'nondim' ? { ...st.p, ...M.toNondim(st.p) } : st.p);
function buildSliders() {
  L.setMode(st.mode);
  const nd = st.mode === 'nondim';
  parSliders.build((nd ? nondimParams(spec) : spec.params).filter((q) => q.role !== 'ic'), sliderValues());
  icSliders.build(spec.params.filter((q) => q.role === 'ic'), st.p);
  held.innerHTML = nd
    ? `time ${tex('k = t/\\Delta t')} (steps); held fixed: ${tex(`\\Delta t = ${fmtNum(st.p.dt, 4)}\\,\\text{day}`)}, ${tex(`p = R_0 q/z = ${fmtNum(st.p.p, 4)}`)}`
    : `dimensionless group: ${tex('R_0 = zp/q')}; ${tex('\\Delta t')} only converts steps to days`;
  syncIc();
}

const pre = el('div.presets');
for (const ps of spec.presets) {
  pre.append(el('button.preset', {
    onclick: () => {
      st.p = { ...defaults(spec), ...ps.values }; st.num = { ...numericDefaults(spec), ...(ps.num || {}) }; st.ic = ps.ic || 'random';
      M.constrain(st.p); constrainNum(st.num); st.playing = true; buildSliders(); changed();
    },
  }, el('b', { text: ps.name }), el('span', { text: ps.note })));
}
cPre.body.append(pre);

const simSliderHost = el('div');
const seedIn = el('input.val', { type: 'text', value: String(st.seed), style: { width: '78px' }, 'aria-label': 'seed' });
seedIn.addEventListener('change', () => { const s = Math.round(Number(seedIn.value)); if (s > 0 && s < 2 ** 32) { st.seed = s; changed(); } else seedIn.value = String(st.seed); });
const dice = el('button.btn.small', { text: '⚄ new seed', title: 'draw a new seed (the URL keeps it, so any run can be reproduced)', onclick: () => { st.seed = 1 + Math.floor(Math.random() * 999999); seedIn.value = String(st.seed); changed(); } });
const readout = el('div.kv', { style: { marginTop: '6px' } });
cSim.body.append(simSliderHost, el('div.srow', { style: { gridTemplateColumns: 'auto auto 1fr' } }, el('div.lab', { html: '<small style="font-size:11px;color:var(--muted)">seed</small>' }), seedIn, dice), readout);
const simSliders = new SliderPanel(simSliderHost, { onInput: (k, v) => { st.num[k] = v; constrainNum(st.num); changed(); } });
simSliders.build(spec.numerics, st.num);

const mk = (key, label, after) => {
  const cb = el('input', { type: 'checkbox' }); cb.checked = st.v[key];
  cb.addEventListener('change', () => { st.v[key] = cb.checked; if (after) after(); else { refsDirty = true; saveHash(); } });
  cb.dataset.k = key;
  return el('label', {}, cb, el('span', { html: label }));
};
cView.body.append(
  el('div.toggles', {},
    mk('pt', 'flow particles', () => { phase.setParticles(st.v.pt); saveHash(); }),
    mk('nc', 'nullclines', () => { sceneDirty = true; saveHash(); }),
    mk('chain', `<span style="color:${REF.chain}">well-mixed chain</span>`), mk('map', `<span style="color:${REF.map}">mean-field map</span>`),
    mk('pair', `<span style="color:${REF.pair}">pair approx.</span>`), mk('ode', `<span style="color:${REF.ode}">ODE limit</span>`)),
  el('div.hint', { html: `Particles follow the map's displacement ${tex('(s_{k+1}-s_k,\\ i_{k+1}-i_k)/\\Delta t')}. Yellow: the lattice's path ${tex('(S/N, I/N)')}. At its head, white: the mean-field step at the lattice's state; orange: the step the lattice actually takes.` }));

// right column
const cEq = card('Equations'), eqp = new EquationPanel(cEq.body);
const cDer = card('Derived quantities'); cDer.body.classList.add('dq');
const cThe = card('Theory vs. simulation', el('small', { text: 'map ↔ chain; lattice ↔ approximations' }));
const cMet = el('details.card', {}, el('summary', { text: 'Numerical method' }));
const metBody = el('div.method'); cMet.append(metBody);
L.right.append(cEq.card, cDer.card, cThe.card, cMet, el('div.note', { html: `Derivations: <a href="../pdf/${spec.pdf}" target="_blank" rel="noopener">${spec.pdf}</a> · parameter table generated from <code>params/${spec.id}.json</code>` }));

// ───────── stage: lattice (left), phase plane of the map (right) ─────────
const latBox = el('div', { style: { position: 'absolute', left: '12px', top: '12px' } });
const latCv = el('canvas', { style: { position: 'absolute', inset: '0', width: '100%', height: '100%', imageRendering: 'pixelated', cursor: 'crosshair', borderRadius: '3px' } });
const latHud = el('div.hud', { style: { zIndex: 3, left: '6px', top: '6px', bottom: 'auto', background: 'rgba(5,7,11,0.62)', padding: '1px 6px', borderRadius: '4px', color: '#c3cad8' } });
const cellTip = el('div.hud', { style: { zIndex: 3, left: '6px', bottom: '6px', top: 'auto', background: 'rgba(5,7,11,0.72)', padding: '2px 6px', borderRadius: '4px', color: '#c3cad8', display: 'none', maxWidth: '96%' } });
const replayBadge = el('div', { style: { position: 'absolute', right: '8px', bottom: '6px', zIndex: 3, font: '11.5px var(--mono)', color: C.traj, textShadow: '0 0 4px #000', display: 'none' } });
latBox.append(latCv, latHud, cellTip, replayBadge);
L.stage.append(latBox);
const phaseBox = el('div', { style: { position: 'absolute', top: '0', right: '0' } });
const legend = el('div.legend', { style: { right: '10px', maxWidth: 'none' } });
L.stage.append(phaseBox, legend);
legend.innerHTML =
  `<div>${['S', 'I', 'R'].map((k) => `<i style="display:inline-block;width:10px;height:10px;border-radius:2px;vertical-align:-1px;margin:0 5px 0 ${k === 'S' ? 0 : 8}px;background:rgb(${SPATIAL[k]})"></i>${k}`).join('')} cells</div>` +
  `<div><span class="sw" style="border-color:${C.traj}"></span>lattice <span class="sw" style="border-color:${REF.chain};margin-left:8px"></span>chain</div>` +
  `<div><span class="sw dash" style="border-color:${REF.map}"></span>map <span class="sw dash" style="border-color:${REF.pair};margin-left:8px"></span>pairs <span class="sw dash" style="border-color:${REF.ode};margin-left:8px"></span>ODE</div>`;

let phase = null, phaseView = '';
function makePhase(simplex, yMax) {
  const key = simplex ? 'simplex' : `rect${yMax}`;
  if (phaseView === key) return;
  phaseView = key;
  phaseBox.replaceChildren();
  phase = new PhasePlane(phaseBox, {
    nParticles: 900, particles: st.v.pt, compact: true, aniso: !simplex, simplex, xMax: 1, yMax: simplex ? 1 : yMax, headArrow: true,
    fieldNames: ['\\Delta s/\\Delta t', '\\Delta i/\\Delta t'],
    onPick: (s, i, ph) => {
      if (ph !== 'down' && ph !== 'up') return;
      st.p.i0 = Math.max(1e-4, +i.toPrecision(3)); st.p.r0 = Math.max(0, +(1 - s - i).toFixed(3)); st.ic = 'random';
      M.constrain(st.p); st.playing = true; buildSliders(); changed();
    },
    describe: (hv) => {
      const p = st.p, o = [0, 0]; M.field(p, true)(hv.s, hv.i, o);
      const m = M.mapJacobian(p, hv.s, 0)[3];
      return `<div>${tex(`(s, i) = (${fmtNum(hv.s, 3)}, ${fmtNum(hv.i, 3)})`)}: one map step moves by ${tex(`(${fmtNum(o[0], 3)}, ${fmtNum(o[1], 3)})`)}</div>` +
        (hv.i < 0.02 ? `<div>near ${tex('i = 0')}: growth factor ${tex(`1 + zps - q = ${fmtNum(m, 4)}`)} per step</div>` : '') +
        `<div style="color:var(--muted)">click: random start with ${tex('i_0 = i')}, ${tex('r_0 = 1 - s - i')}</div>`;
    },
  });
  Object.assign(phase.hud.style, { left: 'auto', right: '8px', top: '2px', bottom: 'auto' });
  sceneDirty = true;
  layoutStage();
}

let F = 400;
function layoutStage() {
  const r = L.stage.getBoundingClientRect(), W = r.width, H = r.height;
  F = Math.max(180, Math.floor(Math.min(H - 24, W * 0.5)));
  Object.assign(latBox.style, { width: F + 'px', height: F + 'px' });
  const PW = Math.max(160, W - F - 30), PH = Math.max(150, Math.min(H * 0.74, PW * 0.9 + 40));
  Object.assign(phaseBox.style, { left: F + 24 + 'px', height: PH + 'px' });
  Object.assign(legend.style, { left: F + 30 + 'px', top: PH + 4 + 'px' });
}
new ResizeObserver(layoutStage).observe(L.stage);

// bottom: time series + aux tabs
const tsHost = el('div'), auxHost = el('div');
L.bottom.append(tsHost, auxHost);
const timeline = new Timeline(tsHost, {
  toggles: [{ key: 'log', label: 'log', title: 'logarithmic y-axis: a seeded lattice grows like k², the map like μᵏ' }],
  onScrub: (t) => { st.playing = false; sim.kd = Math.min(sim.k, Math.max(0, t)); viewDirty = true; },
  onPlay: () => { if (!st.playing && sim.done && sim.kd >= sim.K - 1e-9) sim.kd = 0; st.playing = !st.playing; },
  onStep: () => { st.playing = false; if (sim.kd < sim.k) sim.kd = Math.floor(sim.kd) + 1; else { advance(1); sim.kd = sim.k; } viewDirty = true; },
  onReset: () => { st.playing = false; sim.kd = 0; viewDirty = true; },
  onSpeed: (x) => { st.speed = x; saveHash(); },
  onToggle: (k, on) => { st.v[k] = on; tsDirty = true; saveHash(); },
});
timeline.setToggle('log', st.v.log); timeline.setSpeed(st.speed);
timeline.play.title = 'play / pause (space); after scrubbing, ▶ replays the recorded run, then continues it';

const AUX = [{ key: 'corr', label: 'C<sub>SI</sub>' }, { key: 'scan', label: 'attack rate vs p' }, { key: 'stab', label: 'stability' }];
const tabs = el('div.tabs'), auxCv = el('canvas');
const ctlHost = el('div', { style: { marginLeft: 'auto', display: 'flex', gap: '6px', alignItems: 'center', font: '11px var(--mono)', color: 'var(--muted)' } });
for (const a of AUX) tabs.append(el('button', { 'data-k': a.key, html: a.label, onclick: () => { st.aux = a.key; syncTabs(); saveHash(); } }));
function syncTabs() {
  for (const b of tabs.children) b.classList.toggle('on', b.dataset.k === st.aux);
  if (st.aux === 'scan') ensureScan();
  auxDirty = 2;
}
auxHost.append(el('div.bar', {}, tabs, ctlHost), el('div.plotbox', {}, auxCv));
const auxPlot = new Plot(auxCv, { margin: { l: 46, r: 12, t: 8, b: 24 } });
let auxDirty = 2;
new ResizeObserver(() => { auxDirty = 2; }).observe(auxCv);

// ───────── simulation ─────────
// sim.k: steps computed; sim.kd: the step on display (≤ sim.k). Every step is recorded (fractions); the lattice itself
// every fStride steps, packed 4 cells per byte; C_SI every cStride steps.
const sim = { k: 0, kd: 0, K: 1, N: 1, done: false, lat: null, chain: null, ref: null, rs: null, msStep: 0 };
let refsDirty = true, sceneDirty = true, viewDirty = true, tsDirty = true, panelsDirty = true;

function resetSim() {
  const p = st.p, n = st.num.n, K = st.num.steps, N = n * n;
  const lat = new M.Lattice(n, p.z, st.seed).init(p, st.ic);
  const chain = new M.Chain(N, (st.seed * 2654435761) >>> 0 || 1).set(lat.S, lat.I, lat.R);
  Object.assign(sim, {
    k: 0, kd: 0, K, N, n, done: false, lat, chain,
    ls: new Float64Array(K + 1), li: new Float64Array(K + 1), lr: new Float64Array(K + 1),
    cs: new Float64Array(K + 1), ci: new Float64Array(K + 1), cr: new Float64Array(K + 1),
    tk: Float64Array.from({ length: K + 1 }, (_, k) => k),
    fStride: Math.max(1, Math.ceil(((K + 1) * N) / 4 / FRAME_BUDGET)), frames: [],
    cStride: Math.max(1, Math.ceil(K / 300)), cK: [], cV: [],
  });
  record();
  const y0 = M.y0Of(p, lat);
  sim.ref = M.references(p, y0, K);
  sim.rs = resampleRefs(p, sim.ref, K);
  const imax = Math.max(...sim.ref.map.i, ...(sim.rs.pair ? sim.rs.pair.i : [0]), y0[1]);
  if (imax > 0.4) makePhase(true, 1);
  else makePhase(false, Math.min(1, Math.max(0.05, Math.ceil(imax * 1.3 * 20) / 20)));
  img = null; sceneDirty = true; refsDirty = true; viewDirty = true; tsDirty = true; panelsDirty = true;
}
/** Continuous-time references sampled at the steps k = 0 … K (t = kΔt), with C_SI of the pair approximation. */
function resampleRefs(p, ref, K) {
  const out = {};
  for (const key of ['pair', 'ode']) {
    const tr = ref[key];
    if (!tr) { out[key] = null; continue; }
    const s = new Float64Array(K + 1), i = new Float64Array(K + 1), r = new Float64Array(K + 1), c = key === 'pair' ? new Float64Array(K + 1) : null;
    for (let k = 0; k <= K; k++) {
      const y = tr.at(k * p.dt);
      s[k] = y[0]; i[k] = y[1]; r[k] = y[2];
      if (c) c[k] = M.corrSI(p.z, y[0], y[1], y[4]);
    }
    out[key] = { s, i, r, c };
  }
  return out;
}
function record() {
  const { lat, chain, k, N } = sim;
  sim.ls[k] = lat.S / N; sim.li[k] = lat.I / N; sim.lr[k] = lat.R / N;
  sim.cs[k] = chain.S / N; sim.ci[k] = chain.I / N; sim.cr[k] = chain.R / N;
  if (k % sim.fStride === 0) sim.frames.push(pack(lat.a));
  if (k % sim.cStride === 0 || k === sim.K) {
    const pr = lat.pairs();
    sim.cK.push(k); sim.cV.push(M.corrSI(lat.z, lat.S / N, lat.I / N, pr.si));
  }
}
const pack = (a) => { const b = new Uint8Array(a.length >> 2); for (let j = 0, c = 0; j < b.length; j++, c += 4) b[j] = a[c] | (a[c + 1] << 2) | (a[c + 2] << 4) | (a[c + 3] << 6); return b; };
function unpack(b, a) { for (let j = 0, c = 0; j < b.length; j++, c += 4) { const v = b[j]; a[c] = v & 3; a[c + 1] = (v >> 2) & 3; a[c + 2] = (v >> 4) & 3; a[c + 3] = v >> 6; } return a; }

/** Advance lattice and chain together by up to n steps (absorbing SIR states are skipped, not re-drawn). */
function advance(n) {
  const p = st.p, t0 = performance.now();
  let done = 0;
  for (; done < n && sim.k < sim.K; done++) {
    if (p.w > 0 || sim.lat.I > 0) sim.lat.step(p); else sim.lat.k++;
    if (p.w > 0 || sim.chain.I > 0) sim.chain.step(p); else sim.chain.k++;
    sim.k++;
    record();
  }
  if (done) sim.msStep = 0.8 * sim.msStep + 0.2 * ((performance.now() - t0) / done);
  if (sim.k >= sim.K && !sim.done) { sim.done = true; panelsDirty = true; }
  tsDirty = true; viewDirty = true; panelsDirty = true;
  return done;
}

// ───────── lattice image ─────────
let img = null, buf32 = null, shown = null;
const PAL = (() => {
  const u = new Uint32Array(4), v = new Uint8Array(u.buffer);
  [SPATIAL.S, SPATIAL.I, SPATIAL.R, [0, 0, 0]].forEach((c, k) => { v.set([c[0], c[1], c[2], 255], 4 * k); });
  return u;
})();
function drawLattice() {
  const n = sim.n, ctx = latCv.getContext('2d');
  if (!img || img.width !== n) {
    latCv.width = latCv.height = n; img = ctx.createImageData(n, n); buf32 = new Uint32Array(img.data.buffer); shown = new Uint8Array(n * n);
  }
  const kd = Math.floor(sim.kd);
  let a, kShown;
  const live = Math.ceil(sim.kd - 1e-9) >= sim.k;
  if (live) { a = sim.lat.a; kShown = sim.k; } else { const j = Math.floor(kd / sim.fStride); a = unpack(sim.frames[j], shown); kShown = j * sim.fStride; }
  if (a !== shown) shown.set(a);
  for (let c = 0; c < shown.length; c++) buf32[c] = PAL[shown[c]];
  ctx.putImageData(img, 0, 0);
  const u = M.units(st.p, st.mode), t = u.nd ? `k = ${kShown}` : `t = ${fmtNum(kShown * st.p.dt, 4)} d (k = ${kShown})`;
  latHud.textContent = `${t} · ${sim.n}² cells · z = ${st.p.z}`;
  replayBadge.style.display = live ? 'none' : '';
  replayBadge.textContent = `replay · computed to k = ${sim.k}`;
}
latCv.addEventListener('pointermove', (e) => {
  if (!shown) return;
  const r = latCv.getBoundingClientRect(), n = sim.n;
  const x = Math.floor(((e.clientX - r.left) / r.width) * n), y = Math.floor(((e.clientY - r.top) / r.height) * n);
  if (x < 0 || y < 0 || x >= n || y >= n) return;
  const at = (dx, dy) => shown[((y + dy + n) % n) * n + ((x + dx + n) % n)];
  const nb = st.p.z === 8 ? [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]] : [[1, 0], [-1, 0], [0, 1], [0, -1]];
  const k = nb.reduce((a, [dx, dy]) => a + (at(dx, dy) === 1 ? 1 : 0), 0), v = at(0, 0), p = st.p;
  const msg = v === 0 ? `S, ${k} of ${p.z} neighbours infected: Pr(S→I) = 1 − (1 − p)^${k} = ${fmtNum(1 - (1 - p.p) ** k, 3)}`
    : v === 1 ? `I: recovers with q = ${fmtNum(p.q, 3)}` : `R: ${p.w > 0 ? `loses immunity with w = ${fmtNum(p.w, 3)}` : 'immune for good (w = 0)'}`;
  cellTip.style.display = ''; cellTip.textContent = `cell (${x}, ${y}) · ${msg}`;
});
latCv.addEventListener('pointerleave', () => { cellTip.style.display = 'none'; });

// ───────── phase plane and time series ─────────
function refPaths() {
  const out = [], rs = sim.rs, ref = sim.ref;
  if (st.v.map) out.push({ key: 'map', s: ref.map.s, i: ref.map.i, r: ref.map.r });
  if (st.v.pair && rs.pair) out.push({ key: 'pair', ...rs.pair });
  if (st.v.ode && rs.ode) out.push({ key: 'ode', ...rs.ode });
  return out;
}
function updatePhase() {
  const p = st.p, k = sim.k, kd = Math.floor(sim.kd);
  if (sceneDirty) {
    sceneDirty = false;
    phase.setField(M.field(p, st.mode === 'nondim'));
    const fp = M.fixedPoints(p, M.y0Of(p, null));
    if (!(p.w > 0)) fp.equilibria = M.fixedPoints(p, [sim.ref.map.s[0], sim.ref.map.i[0], sim.ref.map.r[0]]).equilibria;
    phase.setScene({ nullclines: st.v.nc ? M.nullclines(p, phase.o.yMax) : [], overlays: [], sets: fp.sets, equilibria: fp.equilibria });
  }
  const paths = refPaths().map((r) => ({ xs: r.s, ys: r.i, color: REF[r.key], alpha: 0.75, width: 1.3, dash: DASH[r.key] }));
  if (st.v.chain) paths.unshift({ xs: sim.cs.subarray(0, k + 1), ys: sim.ci.subarray(0, k + 1), color: REF.chain, alpha: 0.45, width: 1 });
  phase.setPaths(paths);
  phase.setPathHead(kd);
  phase.setTrajectory({ xs: sim.ls.subarray(0, k + 1), ys: sim.li.subarray(0, k + 1) }, []);
  phase.setHead(kd, sim.ls[kd], sim.li[kd]);
  // the lattice's own step at the head (centred difference over ±h steps), per day like the field
  const h = Math.max(1, Math.round(sim.K / 150)), a = Math.max(0, kd - h), b = Math.min(k, kd + h), sc = st.mode === 'nondim' ? 1 : 1 / p.dt;
  phase.setArrows(b > a ? [{ s: sim.ls[kd], i: sim.li[kd], v: [((sim.ls[b] - sim.ls[a]) / (b - a)) * sc, ((sim.li[b] - sim.li[a]) / (b - a)) * sc], color: C.I }] : []);
}
function drawTimeseries() {
  tsDirty = false;
  const p = st.p, u = M.units(p, st.mode), k = sim.k, ts = u.nd ? 1 : p.dt;
  const overlays = [];
  if (st.v.chain) overlays.push({ xs: sim.tk.subarray(0, k + 1).map((x) => x * ts), ys: sim.ci.subarray(0, k + 1), color: REF.chain, width: 1, alpha: 0.6, label: 'chain' });
  for (const r of refPaths()) {
    const xs = Float64Array.from(sim.tk, (x) => x * ts);
    overlays.push({ xs, ys: r.i, color: '#ffc2b4', dash: DASH[r.key], width: 1.3, alpha: 0.9 });
    overlays.push({ xs, ys: r.r, color: '#a8eee0', dash: DASH[r.key], width: 1.1, alpha: 0.7, label: { map: 'map', pair: 'pairs', ode: 'ODE' }[r.key] });
  }
  let yMin = 1;
  if (st.v.log) yMin = Math.max(0.3 / sim.N, 1e-7);
  timeline.setData({
    t: sim.tk.subarray(0, k + 1), tMax: sim.K, ts, log: st.v.log, yMin, yMax: 1, overlays,
    series: [{ name: 's', ys: sim.ls.subarray(0, k + 1), color: C.S }, { name: 'i', ys: sim.li.subarray(0, k + 1), color: C.I }, { name: 'r', ys: sim.lr.subarray(0, k + 1), color: C.R }],
    tLabel: u.nd ? 'k = t/Δt [steps]' : 't [days]', tSym: u.nd ? 'k' : 't',
  });
}

// ───────── panels ─────────
function theorySim() {
  const k = sim.k + 1, sub = (a) => a.subarray(0, k);
  return { done: sim.done, N: sim.N, tail: 0.5, ref: sim.ref, lat: { s: sub(sim.ls), i: sub(sim.li), r: sub(sim.lr) }, chain: { s: sub(sim.cs), i: sub(sim.ci), r: sub(sim.cr) } };
}
function renderPanels() {
  panelsDirty = false;
  const p = st.p;
  renderDerived(cDer.body, M.derived(p, st.mode));
  renderTheory(cThe.body, M.theory(p, st.mode, theorySim()));
  readout.innerHTML = [
    ['step', `${sim.k} / ${sim.K}${sim.done ? '' : ' …'}`],
    ['cost / step', `${fmtNum(sim.msStep, 3)} ms (lattice + chain)`],
    ['frames', `every ${sim.fStride} step${sim.fStride > 1 ? 's' : ''}, ${sim.frames.length} kept`],
    ['S, I, R now', `${sim.lat.S}, ${sim.lat.I}, ${sim.lat.R}`],
  ].map(([a, b]) => `<div>${a}</div><div class="v">${b}</div>`).join('');
  metBody.innerHTML = methodHTML();
}

function methodHTML() {
  const p = st.p, rt = M.rates(p);
  let s = `<p><b>Lattice.</b> ${tex(`n \\times n = ${sim.n}^2`)} cells on a torus, states packed in a byte array; synchronous update: every cell reads the <i>old</i> configuration and writes a new one (double buffer), so the order of the sweep does not matter. For a susceptible cell with ${tex('k \\ge 1')} infected neighbours one uniform ${tex('U')} decides ${tex('U < 1-(1-p)^k')} (table of the 9 values); infected and recovered cells draw one ${tex('U')} each. Cost ${tex('O(n^2)')} per step.</p>`;
  s += `<p><b>Well-mixed chain</b> (same ${tex('N')}): ${tex('\\Delta_{\\text{inf}} \\sim \\operatorname{Bin}(S, 1-(1-pI/N)^z)')}, ${tex('\\Delta_{\\text{rec}} \\sim \\operatorname{Bin}(I, q)')}, ${tex('\\Delta_{\\text{wan}} \\sim \\operatorname{Bin}(R, w)')}: every susceptible meets ${tex('z')} cells drawn at random each step. Exact binomials (BTRS). Its ${tex('N \\to \\infty')} limit is the map.</p>`;
  s += `<p><b>Mean-field map</b>: iterated exactly. <b>ODE limit</b> (${tex(`\\beta = ${fmtNum(rt.beta, 4)},\\ \\gamma = ${fmtNum(rt.gamma, 4)}`)} per day): RK4, ${tex('h = \\min(\\Delta t/4,\\ 0.25/(\\beta+\\gamma+\\omega))')}.</p>`;
  s += `<p><b>Pair approximation</b>: nine equations for singles ${tex('x_A')} and ordered pairs ${tex('x_{AB}')} per cell in continuous time, infection hazard ${tex(`\\tau = -\\ln(1-p)/\\Delta t`)} per S–I pair; triples closed by ${tex('x_{ABC} \\approx \\tfrac{z-1}{z}\\tfrac{x_{AB}x_{BC}}{x_B}\\bigl((1-\\varphi) + \\varphi\\, C_{AC}\\bigr)')} with clustering ${tex(`\\varphi = ${p.z === 4 ? '0' : '3/7'}`)}. Uncorrelated start ${tex('x_{AB} = z x_A x_B')}. RK4.</p>`;
  s += `<p><b>Records.</b> Every step: ${tex('S/N, I/N, R/N')} of lattice and chain. The lattice itself every ${sim.fStride} step(s), 2 bits per cell (budget 48 MB), for the scrubber. ${tex('C_{SI} = [SI]/(z\\,[S][I]/N)')} every ${sim.cStride} step(s), counted over all ordered neighbour pairs.</p>`;
  s += `<p><b>Attack-rate scan</b> (Web Worker): ${SCAN.runs} single-seed SIR runs at each of 16 values of ${tex('p')} on a ${SCAN.n}² torus, until ${tex('I = 0')}; attack rate ${tex('(R_{\\text{end}} - R_0)/N')}. Runs are interleaved over ${tex('p')} so the curve fills in at once.</p>`;
  s += '<p><b>Random numbers.</b> xoshiro128** from the seed in the URL; the chain uses a derived seed. Same seed, same run.</p>';
  return s;
}

// ───────── aux plots ─────────
function drawCorr(P) {
  const p = st.p, u = M.units(p, st.mode), ts = u.nd ? 1 : p.dt;
  P.set({ xLog: false, yLog: false, xLabel: u.nd ? 'k [steps]' : 't [days]', yLabel: 'C_SI' }).setX(0, sim.K * ts).setY(0, 1.25).begin().clip();
  P.hline(1, { color: REF.map, dash: [6, 4], alpha: 0.8 });
  if (sim.rs.pair) P.line(Float64Array.from(sim.tk, (x) => x * ts), sim.rs.pair.c, { color: REF.pair, width: 1.5, dash: [1.5, 3] });
  P.line(sim.cK.map((x) => x * ts), sim.cV, { color: C.I, width: 1.8 });
  P.unclip();
  P.vline(sim.kd * ts, { color: C.traj, dash: null, alpha: 0.7 });
  legendBox(P, [[C.I, 'lattice: [SI] / (z[S][I]/N)'], [REF.pair, 'pair approximation'], [REF.map, 'mean field: C_SI ≡ 1']], { x: P.pr - 4, y: P.pt + 4, align: 'right' });
}
function drawScan(P) {
  const p = st.p, sc = scan;
  if (!sc) { P.setX(0, 1).setY(0, 1).begin(); return; }
  const lo = sc.ps[0], hi = sc.ps[sc.ps.length - 1], top = 1.45;     // the band above 1.08 holds the legend
  P.set({ xLog: true, yLog: false, xLabel: 'p   (attack rate vs p)', yLabel: '' }).setX(lo / 1.08, hi * 1.08).setY(0, top).begin().clip();
  P.line(sc.mf.xs, sc.mf.ys, { color: REF.map, dash: [6, 4], width: 1.4 });
  const s0 = 1 - p.r0, pMF = p.q / (p.z * Math.max(1e-9, s0)), pc = M.pcBond(p);
  P.vline(pMF, { color: REF.map, alpha: 0.6, dash: [2, 3] });
  P.vline(pc, { color: C.R, alpha: 0.85, dash: [5, 3] });
  const pPA = p.z === 4 ? M.pcPair(p) : NaN;
  if (pPA > lo) P.vline(pPA, { color: REF.pair, alpha: 0.8, dash: [1.5, 3] });
  if (p.p >= lo / 1.08 && p.p <= hi * 1.08) P.vline(p.p, { color: C.traj, dash: null, alpha: 0.8 });
  const c = P.ctx;
  for (const x of sc.points || []) {
    if (!x.M) continue;
    if (Number.isFinite(x.se)) { c.strokeStyle = C.I; c.lineWidth = 1.2; c.beginPath(); c.moveTo(P.X(x.p), P.Y(Math.max(0, x.mean - 2 * x.se))); c.lineTo(P.X(x.p), P.Y(Math.min(1, x.mean + 2 * x.se))); c.stroke(); }
    P.marker(x.p, x.mean, { color: C.I, r: 3.5 });
    P.marker(x.p, x.big, { color: C.traj, r: 3, style: 'hollow' });
  }
  P.unclip();
  c.font = '10px Inter, system-ui, sans-serif';
  const vlab = (x, txt, col) => { c.save(); c.translate(P.X(x) - 4, P.Y(0.12)); c.rotate(-Math.PI / 2); c.textAlign = 'left'; c.fillStyle = col; c.fillText(txt, 0, 0); c.restore(); };
  vlab(pMF, 'zps₀ = q', REF.map); vlab(pc, 'p_c bond', C.R); if (pPA > lo) vlab(pPA, 'pairs', REF.pair);
  const M0 = sc.points ? Math.min(...sc.points.map((x) => x.M)) : 0;
  const row = (y, parts) => { let x = P.pl + 6; c.textAlign = 'left'; for (const [col, t] of parts) { c.fillStyle = col; c.fillText(t, x, y); x += c.measureText(t).width + 8; } };
  row(P.pt + 6, [[C.I, `● ${SCAN.n}² lattice ± 2 SE`], [C.traj, '○ P(> 5 %)']]);
  row(P.pt + 19, [[REF.map, '‒ ‒ map, one seed'], [C.text, `${M0}/${SCAN.runs} runs${sc.partial ? ' …' : ''}`]]);
}
function drawStab(P) {
  const p = st.p, nd = st.mode === 'nondim', per = nd ? 1 : p.dt;
  const lnmu = (z) => ({ re: Math.log(Math.hypot(z.re, z.im)) / per, im: Math.atan2(z.im, z.re) / per });
  const fp = M.fixedPoints(p, [sim.ref.map.s[0], sim.ref.map.i[0], sim.ref.map.r[0]]);
  const pts = [], ode = [];
  const sets = !(p.w > 0) ? [{ key: 's0', s: sim.ref.map.s[0], i: 0, label: '(s₀, 0)', mult: M.multipliers(p, sim.ref.map.s[0], 0) }] : fp.equilibria;
  const col = { s0: C.S, dfe: C.S, end: C.I }, name = { s0: '(s₀, 0)', dfe: '(1, 0)', end: '(s*, i*)' };
  for (const e of sets) {
    const o = M.odeMultipliers(p, e.s, e.i), ls = e.mult.mu.map(lnmu);
    const lo = o ? [o.an.l1, o.an.l2].map((z) => ({ re: z.re * (nd ? p.dt : 1), im: z.im * (nd ? p.dt : 1) })) : [];
    const top = (a) => a.reduce((b, z) => (z.re > b.re ? z : b), a[0]);           // the leading one of each pair
    ls.forEach((l, j) => pts.push({ ...l, color: col[e.key], label: j === 0 ? `${name[e.key]}: map ${cz(top(ls))}${lo.length ? ` · ODE ${cz(top(lo))}` : ''}` : '' }));
    for (const l of lo) ode.push({ ...l, color: col[e.key], style: 'hollow', r: 7 });
  }
  drawEigen(P, { points: [...pts, ...ode] });
  const c = P.ctx; c.fillStyle = C.text; c.textAlign = 'right'; c.font = '10.5px Inter, system-ui, sans-serif';
  c.fillText(`● map ln μ/Δt  ○ ODE λ  (per ${nd ? 'step' : 'day'})`, P.pr - 6, P.pt + 10);
}
const cz = (z) => (Math.abs(z.im) > 1e-12 ? `${fmtNum(z.re, 2)}±${fmtNum(Math.abs(z.im), 2)}i` : fmtNum(z.re, 3));

// ───────── recompute on any change ─────────
let lastKey = '';
function recompute() {
  const p = st.p;
  const key = JSON.stringify([p, st.num, st.ic, st.seed]);
  if (key !== lastKey) { lastKey = key; resetSim(); }
  parSliders.set(sliderValues()); icSliders.set(st.p); simSliders.set(st.num); seedIn.value = String(st.seed);
  eqp.update(M.equations(st.mode), M.substituted(p, st.mode));
  sceneDirty = true; tsDirty = true; panelsDirty = true; auxDirty = 2;
  if (st.aux === 'scan') ensureScan();
  saveHash();
}
let queued = false;
const changed = () => { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; recompute(); }); } };

// ───────── animation ─────────
let last = performance.now(), lastTs = 0, lastPanels = 0;
function loop(now) {
  const wall = Math.max(0, Math.min(0.1, (now - last) / 1000)); last = now;   // the first rAF stamp can precede `last`
  if (st.playing) {
    sim.kd += wall * st.speed * (sim.K / RUN_SECONDS);
    const target = Math.min(sim.K, Math.ceil(sim.kd));
    const t0 = performance.now();
    while (sim.k < target && performance.now() - t0 < 12) advance(Math.min(8, target - sim.k));
    if (sim.kd > sim.k) sim.kd = sim.k;
    if (sim.kd >= sim.K) { sim.kd = sim.K; st.playing = false; }
    viewDirty = true;
  }
  if (refsDirty) { refsDirty = false; tsDirty = true; }
  if (viewDirty) { viewDirty = false; drawLattice(); auxDirty = Math.max(auxDirty, 1); }
  updatePhase();
  if (tsDirty && now - lastTs > 120) { lastTs = now; drawTimeseries(); }
  timeline.setTime(sim.kd, st.playing);
  if (timeline.dirty) timeline.draw();
  if (auxDirty > 0) {
    auxDirty--;
    auxPlot.set({ xLog: false, yLog: false, margin: { l: 46, r: 12, t: 8, b: 24 } });
    ({ corr: drawCorr, scan: drawScan, stab: drawStab })[st.aux](auxPlot);
    ctlHost.textContent = st.aux === 'scan' && scan ? `${fmtNum((scan.ms || 0) / 1000, 2)} s in the worker` : '';
  }
  if (panelsDirty && (!st.playing || now - lastPanels > 200)) { lastPanels = now; renderPanels(); }
  phase.frame();
  requestAnimationFrame(loop);
}

window.addEventListener('keydown', (e) => {
  if (e.target.closest && e.target.closest('input, select, textarea')) return;
  if (e.code === 'Space') { e.preventDefault(); timeline.cb.onPlay(); }
});
window.addEventListener('hashchange', () => { readHash(); buildSliders(); changed(); });

/** Test hook: compute to step k (or to the end) without animation, then show it. */
async function runTo(k = sim.K) {
  st.playing = false;
  while (sim.k < Math.min(k, sim.K)) { advance(Math.min(200, k - sim.k)); await new Promise((r) => setTimeout(r, 0)); }
  sim.kd = sim.k; viewDirty = true; panelsDirty = true; tsDirty = true;
}

buildSliders(); syncTabs(); layoutStage();
recompute();
requestAnimationFrame(loop);
window.__app = { st, sim, M, stateObject, changed, runTo, theorySim, get phase() { return phase; }, timeline, get scan() { return scan; } };
