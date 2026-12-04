// M4 page: stochastic SIR. Ensembles run in a Web Worker (js/workers/stochWorker.js) with the code the
// Node tests run. The page shows sample paths against the deterministic limit (phase plane and time
// series), the ensemble mean and 90 % band, the bimodal final-size distribution with its two closed forms
// (branching process for minor outbreaks, LLN + CLT for major ones), extinction vs (1/R₀)^I₀ and Kurtz scaling.
import * as M from '../models/stochastic.js';
import * as M1 from '../models/sir.js';
import { el, rafThrottle } from '../ui/dom.js';
import { tex } from '../ui/katex.js';
import { buildLayout, card, EquationPanel, renderDerived, renderTheory } from '../ui/layout.js';
import { SliderPanel } from '../ui/sliders.js';
import { decodeState, writeHash } from '../ui/urlState.js';
import { PhasePlane } from '../viz/phasePlane.js';
import { Timeline } from '../viz/timeline.js';
import { Plot, legendBox } from '../viz/plot.js';
import { C, rgba } from '../viz/colors.js';
import { defaults, numericDefaults, nondimParams, fmtNum } from '../models/common.js';

const spec = M.spec;
const METHODS = [['auto', 'auto'], ['ssa', 'SSA'], ['leap', 'τ-leap'], ['cle', 'CLE']];
const bottomLeft = (P, n) => ({ x: P.pl + 6, y: P.pb - n * 14 - 10 });
const st = {
  p: defaults(spec), num: { ...numericDefaults(spec), method: 'auto' }, seed: 1, mode: 'dim',
  v: { pt: true, nc: true, log: false, maj: false, paths: true, np: 2200 },
  aux: 'final', speed: 1, playing: true, t: 0,
  ens: null, ode: null, kz: null, ext: null,
};

// ───────── URL hash ⇄ state ─────────
const schema = { mode: 'string', method: 'string', aux: 'string', speed: 'number', seed: 'number', np: 'number', pt: 'bool', nc: 'bool', log: 'bool', maj: 'bool', paths: 'bool' };
for (const q of [...spec.params, ...spec.numerics]) schema[q.key] = 'number';
function readHash() {
  const h = decodeState(location.hash, schema);
  for (const q of spec.params) if (h[q.key] !== undefined) st.p[q.key] = h[q.key];
  for (const q of spec.numerics) if (h[q.key] !== undefined) st.num[q.key] = h[q.key];
  if (METHODS.some(([k]) => k === h.method)) st.num.method = h.method;
  if (h.mode === 'dim' || h.mode === 'nondim') st.mode = h.mode;
  if (['final', 'ext', 'kurtz'].includes(h.aux)) st.aux = h.aux;
  if (h.speed > 0) st.speed = h.speed;
  if (Number.isInteger(h.seed) && h.seed > 0) st.seed = h.seed;
  if (h.np > 0) st.v.np = Math.round(h.np);
  for (const k of ['pt', 'nc', 'log', 'maj', 'paths']) if (h[k] !== undefined) st.v[k] = h[k];
  M.constrain(st.p);
}
readHash();
function stateObject() {
  const o = { mode: st.mode, ...st.p, method: st.num.method, runs: st.num.runs, dt: st.num.dt, seed: st.seed };
  Object.assign(o, { pt: st.v.pt, nc: st.v.nc, log: st.v.log, maj: st.v.maj, paths: st.v.paths, np: st.v.np, aux: st.aux, speed: st.speed });
  return o;
}
let hashTimer = 0;
const saveHash = () => { clearTimeout(hashTimer); hashTimer = setTimeout(() => writeHash(stateObject()), 150); };

// ───────── workers ─────────
const mkWorker = () => new Worker(new URL('../workers/stochWorker.js', import.meta.url), { type: 'module' });
const wEns = mkWorker(), wAux = mkWorker();
let reqId = 0;
const want = { ensemble: 0, kurtz: 0, extinction: 0 };
function request(w, msg) { const id = ++reqId; want[msg.cmd] = id; w.postMessage({ ...msg, id }); }
const onMsg = (e) => {
  const m = e.data;
  if (m.id !== want[m.cmd]) return;            // superseded
  if (m.cmd === 'ensemble') { st.ens = m.summary; st.ensPartial = m.partial; ensembleArrived(); }
  if (m.cmd === 'kurtz') { st.kz = { points: m.points, fit: m.fit, partial: m.partial, key: st.kzKey }; auxDirty = 30; renderPanels(); }
  if (m.cmd === 'extinction') { st.ext = { points: m.points, partial: m.partial, key: st.extKey }; auxDirty = 30; }
};
wEns.onmessage = onMsg; wAux.onmessage = onMsg;
wEns.onerror = wAux.onerror = (e) => { console.error('stochastic worker:', e.message); };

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
const icSliders = new SliderPanel(cIC.body, { onInput });
const sliderValues = () => (st.mode === 'nondim' ? { ...st.p, ...M.toNondim(st.p) } : st.p);
function buildSliders() {
  L.setMode(st.mode);
  const nd = st.mode === 'nondim';
  parSliders.build((nd ? nondimParams(spec) : spec.params).filter((q) => q.role !== 'ic'), sliderValues());
  icSliders.build(spec.params.filter((q) => q.role === 'ic'), st.p);
  held.innerHTML = nd ? `time ${tex('\\tau = \\gamma t')}; held fixed: ${tex(`\\gamma = ${fmtNum(st.p.gamma, 4)}`)}` : `dimensionless group: ${tex('R_0 = \\beta/\\gamma')}`;
}

const pre = el('div.presets');
for (const ps of spec.presets) {
  pre.append(el('button.preset', {
    onclick: () => { st.p = { ...defaults(spec), ...ps.values }; st.num = { ...numericDefaults(spec), method: 'auto', ...(ps.num || {}) }; st.t = 0; st.playing = true; buildSliders(); buildSim(); changed(); },
  }, el('b', { text: ps.name }), el('span', { text: ps.note })));
}
cPre.body.append(pre);

// simulation card: method, ensemble size, step, seed, progress
const methodSeg = el('div.seg', { style: { marginBottom: '6px' } }, ...METHODS.map(([k, t]) => el('button', { 'data-m': k, text: t })));
methodSeg.title = 'SSA = exact Gillespie; τ-leap = binomial leaping; CLE = chemical Langevin equation. auto: SSA for N ≤ 10⁴, τ-leap above';
methodSeg.addEventListener('click', (e) => { const m = e.target.dataset.m; if (m) { st.num.method = m; buildSim(); changed(); } });
const simSliderHost = el('div');
const seedIn = el('input.val', { type: 'text', value: String(st.seed), style: { width: '78px' }, 'aria-label': 'seed' });
seedIn.addEventListener('change', () => { const s = Math.round(Number(seedIn.value)); if (s > 0 && s < 2 ** 32) { st.seed = s; changed(); } else seedIn.value = String(st.seed); });
const dice = el('button.btn.small', { text: '⚄ new seed', title: 'draw a new seed (the URL keeps it, so any run can be reproduced)', onclick: () => { st.seed = 1 + Math.floor(Math.random() * 999999); seedIn.value = String(st.seed); changed(); } });
const progress = el('div.kv', { style: { marginTop: '6px' } });
cSim.body.append(methodSeg, simSliderHost, el('div.srow', { style: { gridTemplateColumns: 'auto auto 1fr' } }, el('div.lab', { html: '<small style="font-size:11px;color:var(--muted)">seed</small>' }), seedIn, dice), progress);
const simSliders = new SliderPanel(simSliderHost, { onInput: (k, v) => { st.num[k] = k === 'runs' ? Math.round(v) : v; changed(); } });
function buildSim() {
  const m = M.resolveMethod(st.p, st.num);
  for (const b of methodSeg.children) b.classList.toggle('on', b.dataset.m === st.num.method);
  simSliders.build(spec.numerics.filter((q) => q.key === 'runs' || m !== 'ssa'), st.num);
  seedIn.value = String(st.seed);
}

const mk = (key, label, after) => {
  const cb = el('input', { type: 'checkbox' }); cb.checked = st.v[key];
  cb.addEventListener('change', () => { st.v[key] = cb.checked; if (after) after(); else changed(); });
  return el('label', {}, cb, el('span', { html: label }));
};
cView.body.append(
  el('div.toggles', {}, mk('pt', 'flow particles', () => { phase.setParticles(st.v.pt); saveHash(); }), mk('nc', 'nullclines'), mk('paths', 'sample paths', () => { ensembleArrived(); saveHash(); }), mk('maj', 'major only', () => { ensembleArrived(); saveHash(); })),
  el('div.hint', { html: `Particles follow the deterministic field ${tex('f(s,i)')} (the ${tex('N\\to\\infty')} limit). Thin lines: sample paths ${tex('(S/N, I/N)')}; red = major, grey = minor outbreak.` }));

// right column
const cEq = card('Equations'), eqp = new EquationPanel(cEq.body);
const cDer = card('Derived quantities'); cDer.body.classList.add('dq');
const cThe = card('Theory vs. simulation', el('small', { text: 'closed form ↔ ensemble' }));
const cMet = el('details.card', {}, el('summary', { text: 'Numerical method' }));
const metBody = el('div.method'); cMet.append(metBody);
L.right.append(cEq.card, cDer.card, cThe.card, cMet, el('div.note', { html: `Derivations: <a href="../pdf/${spec.pdf}" target="_blank" rel="noopener">${spec.pdf}</a> · parameter table generated from <code>params/${spec.id}.json</code>` }));

// stage
const phase = new PhasePlane(L.stage, {
  nParticles: st.v.np, particles: st.v.pt,
  onPick: (s, i, ph) => {
    if (ph !== 'down' && ph !== 'up') return;   // each click starts a new ensemble; no relaunch while dragging
    const N = st.p.N;
    st.p.I0 = Math.max(1, Math.round(i * N));
    st.p.r0 = Math.max(0, +(1 - s - st.p.I0 / N).toFixed(3));
    M.constrain(st.p); st.t = 0; st.playing = true;
    changed();
  },
  describe: (hv) => {
    const s = hv.s, ts = st.mode === 'nondim' ? st.p.gamma : 1, lam = (st.p.beta * s - st.p.gamma) / ts;
    return `<div>${tex(`(s, 0),\\ s = ${fmtNum(s, 4)}`)}: equilibrium of the ${tex('N\\to\\infty')} limit, absorbing for the chain (${tex('I = 0')})</div>` +
      `<div>${tex(`\\lambda_2 = ${st.mode === 'nondim' ? 'R_0 s - 1' : '\\beta s - \\gamma'} = ${fmtNum(lam, 4)}`)} — ${lam < 0 ? 'early branching process subcritical' : 'supercritical: invasion possible'}</div>`;
  },
});
L.stage.append(el('div.legend', {
  html: `<div><span class="ramp" style="background:linear-gradient(90deg,#26345c,#3a68b2,#78b2f6,#c4e2ff,#fafcff)"></span>|f| of the ODE limit</div>` +
    `<div><span class="sw" style="border-color:${C.traj}"></span>ODE orbit (N → ∞)</div>` +
    `<div><span class="sw" style="border-color:${C.I}"></span>major <span class="sw" style="border-color:#8b93a3;margin-left:8px"></span>minor outbreak</div>` +
    `<div><span class="sw dash" style="border-color:${C.S}"></span>${tex('\\dot s = 0')} <span class="sw dash" style="border-color:${C.I};margin-left:8px"></span>${tex('\\dot i = 0')}</div>`,
}));

// bottom: time series + aux tabs
const tsHost = el('div'), auxHost = el('div');
L.bottom.append(tsHost, auxHost);
const tView = () => (st.ens ? st.ens.T : st.ode ? st.ode.meas.tView : 1);
const timeline = new Timeline(tsHost, {
  toggles: [{ key: 'log', label: 'log', title: 'logarithmic y-axis' }, { key: 'maj', label: 'major only', title: 'condition mean and band on major outbreaks' }],
  onScrub: (t) => { st.t = t; st.playing = false; },
  onPlay: () => { if (!st.playing && st.t >= tView() - 1e-12) st.t = 0; st.playing = !st.playing; },
  onStep: () => { st.playing = false; st.t = Math.min(tView(), st.t + tView() / 299); },
  onReset: () => { st.t = 0; st.playing = false; },
  onSpeed: (x) => { st.speed = x; saveHash(); },
  onToggle: (k, on) => { st.v[k] = on; if (k === 'maj') syncViewChecks(); ensembleArrived(); saveHash(); },
});
timeline.setToggle('log', st.v.log); timeline.setToggle('maj', st.v.maj); timeline.setSpeed(st.speed);
function syncViewChecks() { for (const lab of cView.body.querySelectorAll('label')) { const t = lab.textContent; const cb = lab.querySelector('input'); if (t === 'major only') cb.checked = st.v.maj; } }

const AUX = [
  { key: 'final', label: 'final size' },
  { key: 'ext', label: 'extinction' },
  { key: 'kurtz', label: 'Kurtz N<sup>−½</sup>' },
];
const tabs = el('div.tabs'), auxCv = el('canvas');
const ctlHost = el('div', { style: { position: 'absolute', right: '10px', top: '6px', zIndex: 2, display: 'flex', gap: '6px' } });
for (const a of AUX) tabs.append(el('button', { 'data-k': a.key, html: a.label, onclick: () => { st.aux = a.key; syncTabs(); saveHash(); } }));
const valBtn = el('button.btn.small', { text: '▶ run validation set', title: 'M = 2000 runs at N = 10⁴ for R₀ ∈ {1.5, 2, 3}, I₀ ∈ {1, 3} (exact SSA)', onclick: () => runValidation() });
function syncTabs() {
  for (const b of tabs.children) b.classList.toggle('on', b.dataset.k === st.aux);
  ctlHost.replaceChildren(...(st.aux === 'ext' ? [valBtn] : []));
  if (st.aux === 'kurtz') ensureKurtz();
  auxDirty = 30;
}
auxHost.append(el('div.bar', {}, tabs), el('div.plotbox', {}, auxCv, ctlHost));
const auxPlot = new Plot(auxCv, { margin: { l: 46, r: 12, t: 8, b: 24 } });
let auxDirty = 30;
new ResizeObserver(() => { auxDirty = 30; }).observe(auxCv);

// ───────── computation ─────────
function recompute() {
  const p = st.p;
  st.ode = M.ode(p);
  phase.setField(M.field(p));
  phase.setScene({
    nullclines: st.v.nc ? M.nullclines(p) : [], overlays: [], sets: M.equilibriumSets(p),
    equilibria: M1.equilibria(M.odeInit(p), st.ode),
  });
  st.ens = null; st.ensPartial = true;
  request(wEns, { cmd: 'ensemble', p: { ...p }, num: { ...st.num }, seed: st.seed });
  if (st.aux === 'kurtz') ensureKurtz();
  parSliders.set(sliderValues()); icSliders.set(st.p); simSliders.set(st.num);
  buildSim();
  eqp.update(M.equations(st.mode), M.substituted(p, st.mode));
  ensembleArrived();
  saveHash();
}
const changed = rafThrottle(recompute);

function kurtzKey() { return `${M.R0(st.p).toPrecision(6)}|${st.seed}`; }
function ensureKurtz() {
  const key = kurtzKey();
  if (st.kzKey === key) return;
  st.kzKey = key; st.kz = null;
  request(wAux, { cmd: 'kurtz', p: { ...st.p }, seed: st.seed });
}
function runValidation() {
  st.extKey = String(st.seed); st.ext = { points: [], partial: true, key: st.extKey };
  request(wAux, { cmd: 'extinction', p: { ...st.p }, seed: st.seed });
  auxDirty = 30;
}

/** Ensemble (partial or final) → time series, phase-plane paths, panels. */
function ensembleArrived() {
  const p = st.p, ts = st.mode === 'nondim' ? p.gamma : 1, e = st.ens, ode = st.ode;
  const T = tView();
  // ODE on the same window
  const G = 300, tg = Float64Array.from({ length: G }, (_, g) => (g * T) / (G - 1));
  const os = new Float64Array(G), oi = new Float64Array(G);
  for (let g = 0; g < G; g++) { const y = ode.tr.at(tg[g]); os[g] = y[0]; oi[g] = y[1]; }
  phase.setTrajectory({ xs: os, ys: oi, t: tg }, []);
  const series = [], overlays = [];
  let yMin = 1;
  if (e) {
    const B = st.v.maj && e.nMajor ? e.major : e.all, xs = Float64Array.from(e.t, (v) => v * ts);
    overlays.push({ band: true, xs, lo: B.s.lo, hi: B.s.hi, color: C.S, alpha: 0.14 }, { band: true, xs, lo: B.i.lo, hi: B.i.hi, color: C.I, alpha: 0.2 });
    if (st.v.paths) for (const ph of e.paths.slice(0, 24)) if (!st.v.maj || ph.major) overlays.push({ xs, ys: ph.i, color: ph.major ? C.I : '#8b93a3', width: 0.8, alpha: 0.35 });
    overlays.push({ xs: Float64Array.from(tg, (v) => v * ts), ys: os, color: '#cfe6ff', dash: [5, 4], width: 1.2, alpha: 0.85, label: 'ODE' });
    overlays.push({ xs: Float64Array.from(tg, (v) => v * ts), ys: oi, color: '#ffd0c4', dash: [5, 4], width: 1.2, alpha: 0.85 });
    series.push({ name: 's̄', ys: B.s.mean, color: C.S }, { name: 'ī', ys: B.i.mean, color: C.I });
    if (st.v.log) { for (const v of B.i.mean) if (v > 0 && v < yMin) yMin = v; yMin = Math.max(1 / p.N / 3, 10 ** Math.floor(Math.log10(yMin))); }
    phase.setPaths(st.v.paths ? e.paths.filter((ph) => !st.v.maj || ph.major).map((ph) => ({ xs: ph.s, ys: ph.i, color: ph.major ? C.I : '#8b93a3', alpha: ph.major ? 0.32 : 0.45, width: 0.9 })) : []);
    timeline.setData({ t: e.t, series, tMax: T, ts, log: st.v.log, yMin, yMax: 1, overlays, tLabel: st.mode === 'nondim' ? 'τ = γt' : 't [days]', tSym: st.mode === 'nondim' ? 'τ' : 't' });
  } else {
    phase.setPaths([]);
    if (st.v.log) { for (const v of oi) if (v > 0 && v < yMin) yMin = v; yMin = Math.max(1e-9, 10 ** Math.floor(Math.log10(yMin))); }
    timeline.setData({ t: tg, series: [{ name: 's (ODE)', ys: os, color: C.S }, { name: 'i (ODE)', ys: oi, color: C.I }], tMax: T, ts, log: st.v.log, yMin, yMax: 1, overlays: [], tLabel: st.mode === 'nondim' ? 'τ = γt' : 't [days]', tSym: st.mode === 'nondim' ? 'τ' : 't' });
  }
  if (st.t > T) st.t = T;
  renderPanels();
  auxDirty = 30;
}

function renderPanels() {
  const p = st.p, e = st.ens;
  renderDerived(cDer.body, M.derived(p, st.mode, e && !st.ensPartial ? e : null, st.num));
  renderTheory(cThe.body, M.theory(p, st.mode, e, st.kz && st.kz.key === kurtzKey() ? st.kz : null));
  const m = M.resolveMethod(p, st.num);
  progress.innerHTML = [
    ['method', M.METHOD_NAME[m]],
    ['runs', e ? `${e.done} / ${e.runs}${st.ensPartial ? ' …' : ''}` : '…'],
    ['wall time', e ? `${fmtNum(e.ms / 1000, 3)} s` : '…'],
    [m === 'ssa' ? 'events / run' : 'steps / run', e ? fmtNum(e.eventsMean, 4) : '…'],
  ].map(([k, v]) => `<div>${k}</div><div class="v">${v}</div>`).join('');
  metBody.innerHTML = methodHTML(m);
}

function methodHTML(m) {
  const nd = st.mode === 'nondim', h = st.num.dt;
  let s = `<p><b>Exact (Gillespie direct method).</b> With ${tex('a_0 = a_1 + a_2')}: wait ${tex('\\Delta t = -\\ln U_1 / a_0')}, then fire infection if ${tex('U_2 a_0 < a_1')}, else recovery. Each step samples the embedded jump chain and the holding time exactly, so the run is a sample of the Markov chain itself; cost ${tex('\\propto')} number of events ${tex('\\approx 2 N z_\\infty')}.</p>`;
  s += `<p><b>Binomial τ-leap</b> (fixed ${tex(`\\Delta t = ${fmtNum(h, 3)}`)}${nd ? '' : ' days'}): ${tex('\\Delta_{\\text{inf}} \\sim \\operatorname{Bin}(S,\\,1 - e^{-\\beta I \\Delta t/N}),\\ \\Delta_{\\text{rec}} \\sim \\operatorname{Bin}(I,\\,1-e^{-\\gamma\\Delta t})')}: counts stay non-negative integers; weak error ${tex('O(\\Delta t)')}; cost independent of ${tex('N')}. Used automatically for ${tex('N > 10^4')}.</p>`;
  s += `<p><b>CLE, Euler–Maruyama</b>: ${tex('S_{n+1} = S_n - a_1\\Delta t - \\sqrt{a_1\\Delta t}\\,Z_1')}, ${tex('I_{n+1} = I_n + (a_1-a_2)\\Delta t + \\sqrt{a_1\\Delta t}\\,Z_1 - \\sqrt{a_2\\Delta t}\\,Z_2')}, ${tex('Z_k\\sim\\mathcal N(0,1)')}; absorbing at ${tex('I \\le 0')}; increments clipped so that ${tex('S\\ge0')}, ${tex('R\\ge0')}. Strong order ½. A diffusion approximation: good for large counts, poor for the extinction of a few infectives.</p>`;
  s += `<p><b>Random numbers.</b> xoshiro128** seeded per run from ${tex('(\\text{seed}, k)')}: run ${tex('k')} is identical however the ensemble is split, in the browser and in Node. Exact Poisson/binomial samplers (PTRS, BTRS).</p>`;
  s += `<p>Classification: <i>major</i> if ${tex('Z \\ge N z_\\infty / 2')} new infections (the gap between the two modes), <i>minor</i> otherwise. Bands: pointwise 5–95 % quantiles over runs on a grid of 300 times; paths are piecewise constant between events.</p>`;
  if (m !== M.resolveMethod(st.p, { method: 'auto' })) s += '<p><i>Method forced by the selector above.</i></p>';
  return s;
}

// ───────── aux plots ─────────
function drawFinal(P) {
  const e = st.ens, p = st.p;
  if (!e || !e.done) { P.setX(0, 1).setY(0, 1).begin(); return; }
  P.resize();
  const W = P.w, N = p.N, cut = e.cut, z = M.odeFinal(p), sd = M.cltSd(p);
  const hasMaj = e.nMajor > 0, hasMin = e.nMinor > 0;
  const split = hasMaj && hasMin ? Math.round(W * 0.42) : hasMin ? W - 12 : 34;
  // minor outbreaks: counts of new infections, with the ballot-theorem pmf of the branching approximation
  if (hasMin) {
    let nMax = 0; for (let k = 0; k < e.done; k++) if (!e.isMajor[k]) nMax = Math.max(nMax, e.final[k]);
    nMax = Math.max(4, Math.min(nMax, 40, Number.isFinite(cut) ? cut - 1 : Infinity));
    const counts = new Float64Array(nMax + 1);
    for (let k = 0; k < e.done; k++) if (!e.isMajor[k]) counts[Math.min(nMax, Math.round(e.final[k]))]++;
    const yMax = Math.max(...counts, e.done * M.minorPmf(p, 0)) * 1.5;
    P.set({ margin: { l: 40, r: W - split + 8, t: 8, b: 24 }, xLabel: 'Z (minor)', yLabel: 'runs' }).setX(-0.5, nMax + 0.5).setY(0, yMax).begin();
    P.bars(-0.5, 1, counts, { color: '#8b93a3', alpha: 0.75 });
    const xs = [], ys = [];
    for (let n = 0; n < nMax; n++) { xs.push(n); ys.push(e.done * M.minorPmf(p, n)); }
    P.line(xs, ys, { color: C.white, width: 1.2, alpha: 0.9 });
    for (let n = 0; n < nMax; n++) P.marker(n, ys[n], { color: C.white, r: 2.2 });
    legendBox(P, [['#8b93a3', `minor: ${e.nMinor}`], [C.white, 'M·P(Z = n)']], { x: P.pr - 4, y: P.pt + 4, align: 'right' });
  }
  if (hasMaj) {
    let lo = Infinity, hi = -Infinity;
    for (let k = 0; k < e.done; k++) if (e.isMajor[k]) { lo = Math.min(lo, e.final[k] / N); hi = Math.max(hi, e.final[k] / N); }
    if (Number.isFinite(sd)) { lo = Math.min(lo, z - 4 * sd); hi = Math.max(hi, z + 4 * sd); }
    const pad = 0.08 * (hi - lo || 0.01); lo -= pad; hi += pad;
    const bins = 36, w = (hi - lo) / bins, counts = new Float64Array(bins);
    for (let k = 0; k < e.done; k++) if (e.isMajor[k]) counts[Math.min(bins - 1, Math.max(0, Math.floor((e.final[k] / N - lo) / w)))]++;
    const gauss = (x) => e.nMajor * w * Math.exp(-0.5 * ((x - z) / sd) ** 2) / (sd * Math.sqrt(2 * Math.PI));
    const yMax = Math.max(...counts, Number.isFinite(sd) ? gauss(z) : 0) * 1.6;
    P.set({ margin: { l: split + 34, r: 12, t: 8, b: 24 }, xLabel: 'Z/N (major)', yLabel: '' }).setX(lo, hi).setY(0, yMax).begin(!hasMin);
    P.bars(lo, w, counts, { color: C.I, alpha: 0.7 });
    if (Number.isFinite(sd)) P.fn(gauss, { color: C.white, width: 1.3, n: 200 });
    P.vline(z, { color: C.traj, dash: [4, 3], alpha: 0.9 });
    legendBox(P, [[C.I, `major: ${e.nMajor}`], [C.traj, `ODE z∞ = ${fmtNum(z, 4)}`], [C.white, 'CLT normal']], { x: P.pr - 4, y: P.pt + 4, align: 'right' });
  }
}

function drawExt(P) {
  const p = st.p, e = st.ens, I0 = p.I0, xMax = 6;
  P.set({ xLog: true, xLabel: 'R₀s₀', yLabel: 'P(minor outbreak)' }).setX(0.5, xMax).setY(0, 1.18).begin().clip();
  const q = (R, a) => (R <= 1 ? 1 : (1 / R) ** a);
  const shown = [...new Set([1, 3, I0])].sort((a, b) => a - b);
  for (const a of shown) P.fn((R) => q(R, a), a === I0 ? { color: C.traj, width: 1.8, n: 300 } : { color: C.white, width: 1, alpha: 0.4, dash: [3, 3], n: 300 });
  P.unclip();
  const c = P.ctx;
  c.font = '10.5px Inter, system-ui, sans-serif'; c.textAlign = 'right';
  for (const a of shown) { c.fillStyle = a === I0 ? C.traj : C.text; c.fillText(`(1/R)^I₀, I₀ = ${a}`, P.pr - 2, P.Y(q(xMax, a)) - 7); }
  const bar = (x, lo, hi, color) => { c.strokeStyle = color; c.lineWidth = 1.4; c.beginPath(); c.moveTo(P.X(x), P.Y(lo)); c.lineTo(P.X(x), P.Y(hi)); c.moveTo(P.X(x) - 4, P.Y(lo)); c.lineTo(P.X(x) + 4, P.Y(lo)); c.moveTo(P.X(x) - 4, P.Y(hi)); c.lineTo(P.X(x) + 4, P.Y(hi)); c.stroke(); };
  const val = st.ext && st.ext.key === String(st.seed) ? st.ext : null;
  if (val) for (const pt of val.points) {
    const col = pt.I0 === 1 ? C.S : C.R, ok = pt.q >= pt.lo && pt.q <= pt.hi;
    bar(pt.R, pt.lo, pt.hi, col); P.marker(pt.R, pt.qHat, { color: col, r: 3.5, style: ok ? 'filled' : 'hollow' });
  }
  if (e && e.done) { const R = M.Reff(p); if (R >= 0.5 && R <= xMax) { bar(R, e.ci[0], e.ci[1], C.I); P.marker(R, e.qHat, { color: C.I, r: 4.5 }); } }
  // caption on the axis line: what the markers are
  const parts = [[C.I, val && val.points.length ? '● ensemble' : '● this ensemble ± 95 % CI']];
  if (val && val.points.length) {
    const nIn = val.points.filter((x) => x.q >= x.lo && x.q <= x.hi).length;
    parts.push([C.S, '● I₀=1'], [C.R, `● I₀=3 · ${nIn}/${val.points.length} ∋ q${val.partial ? ' …' : ''}`]);
  }
  caption(P, parts);
}

/** Coloured text segments on the x-axis label line, left-aligned. */
function caption(P, parts) {
  const c = P.ctx; c.font = '10.5px Inter, system-ui, sans-serif'; c.textAlign = 'left';
  let x = P.pl;
  for (const [col, t] of parts) { c.fillStyle = col; c.fillText(t, x, P.h - 7); x += c.measureText(t).width + 9; }
}

function drawKurtz(P) {
  const kz = st.kz && st.kz.key === kurtzKey() ? st.kz : null;
  P.set({ xLog: true, yLog: true, xLabel: 'N', yLabel: 'E sup|I/N − i|' }).setX(60, 1.6e5).setY(1e-3, 0.4).begin().clip();
  if (kz && kz.points.length) {
    const pts = kz.points, gm = pts.reduce((a, x) => a + Math.log10(x.err) + 0.5 * Math.log10(x.N), 0) / pts.length;
    P.fn((N) => 10 ** (gm - 0.5 * Math.log10(N)), { color: C.white, dash: [5, 4], width: 1.1, alpha: 0.7 });
    if (kz.fit) P.fn((N) => 10 ** (kz.fit.intercept + kz.fit.slope * Math.log10(N)), { color: C.traj, width: 1.4 });
    const c = P.ctx;
    for (const x of pts) {
      c.strokeStyle = C.I; c.lineWidth = 1.3; c.beginPath(); c.moveTo(P.X(x.N), P.Y(Math.max(1e-4, x.err - 2 * x.se))); c.lineTo(P.X(x.N), P.Y(x.err + 2 * x.se)); c.stroke();
      P.marker(x.N, x.err, { color: C.I, r: 3.5 });
    }
  }
  P.unclip();
  const items = [[C.I, '60 major runs ± 2 SE (SSA, i₀ = 0.05)'], [C.white, 'slope −½']];
  if (kz && kz.fit) items.push([C.traj, `fitted slope ${fmtNum(kz.fit.slope, 3)}${kz.partial ? ' …' : ''}`]);
  else items.push([C.text, 'running in the worker …']);
  legendBox(P, items, bottomLeft(P, items.length));
}

// ───────── animation ─────────
let last = performance.now();
function loop(now) {
  const dt = Math.max(0, Math.min(0.1, (now - last) / 1000)); last = now;
  if (st.ode) {
    const T = tView();
    if (st.playing) { st.t += dt * st.speed * T / 14; if (st.t >= T) { st.t = T; st.playing = false; } }
    const y = st.ode.tr.at(st.t), k = Math.min(299, Math.round((st.t / T) * 299));
    phase.setHead(k, y[0], y[1]);
    phase.setPathHead(st.ens ? Math.min(st.ens.t.length - 1, Math.round((st.t / st.ens.T) * (st.ens.t.length - 1))) : null);
    timeline.setTime(st.t, st.playing);
    if (timeline.dirty) timeline.draw();
    if (auxDirty > 0) {
      auxDirty--;
      auxPlot.set({ xLog: false, yLog: false, xFmt: null, yFmt: null, margin: { l: 46, r: 12, t: 8, b: 24 } });
      ({ final: drawFinal, ext: drawExt, kurtz: drawKurtz })[st.aux](auxPlot);
    }
  }
  phase.frame();
  requestAnimationFrame(loop);
}
window.addEventListener('keydown', (e) => {
  if (e.target.closest && e.target.closest('input, select, textarea')) return;
  if (e.code === 'Space') { e.preventDefault(); timeline.cb.onPlay(); }
});
window.addEventListener('hashchange', () => { readHash(); buildSliders(); buildSim(); changed(); });

buildSliders(); buildSim(); syncTabs();
recompute();
requestAnimationFrame(loop);
window.__app = { st, M, recompute, stateObject, phase, timeline };
