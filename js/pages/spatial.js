// M5 page: spatial SIR as a reaction–diffusion system. The field runs on the GPU (js/viz/rdEngine.js; the CPU
// reference stepper of the Node tests is the fallback). Every frame the page reads one row back (the slice) and,
// at fixed simulated-time intervals, the spatial sums and a thumbnail (replay buffer for the scrubber). The front on
// the slice is tracked and its fitted speed compared with c* = 2√(D_i(βs₀ − γ)), the profile with the travelling
// wave obtained by shooting, and the susceptibles left behind with the final-size relation.
import * as M from '../models/spatial.js';
import { el, rafThrottle, fitCanvas } from '../ui/dom.js';
import { tex } from '../ui/katex.js';
import { buildLayout, card, EquationPanel, renderDerived, renderTheory } from '../ui/layout.js';
import { SliderPanel } from '../ui/sliders.js';
import { decodeState, writeHash } from '../ui/urlState.js';
import { PhasePlane } from '../viz/phasePlane.js';
import { Timeline } from '../viz/timeline.js';
import { Plot, legendBox } from '../viz/plot.js';
import { C, rgba } from '../viz/colors.js';
import { createEngine, MODES, heatCss } from '../viz/rdEngine.js';
import { frontPosition, RD2 } from '../core/rd.js';
import { Rng } from '../core/prng.js';
import { defaults, numericDefaults, nondimParams, fmtNum } from '../models/common.js';

const spec = M.spec;
const TOOLS = [['infect', 'infect'], ['immunise', 'immunise'], ['erase', 'erase'], ['slice', 'slice']];
const TOOL_ID = { infect: 0, immunise: 1, erase: 2 };
const VIEWS = [['sir', 'S·I·R'], ['ilog', 'log₁₀ i'], ['s', 's'], ['r', 'r']];
const ICS = [['stripe', 'stripe'], ['disc', 'disc'], ['sparks', 'sparks'], ['none', 'none']];
const MAX_REC = 400, THUMB = 112, MAX_STROKES = 600;

const st = {
  p: defaults(spec), num: numericDefaults(spec), mode: 'dim', ic: 'stripe', seed: 1,
  tool: 'infect', br: 0.02, strokes: [],
  v: { view: 'sir', pt: true, nc: true, cloud: true, wave: true, log: false, sy: 0.5 },
  aux: 'slice', speed: 1, playing: true,
};

// ───────── URL hash ⇄ state ─────────
const schema = { mode: 'string', ic: 'string', seed: 'number', tool: 'string', br: 'number', view: 'string', pt: 'bool', nc: 'bool', cloud: 'bool', wave: 'bool', log: 'bool', sy: 'number', aux: 'string', speed: 'number', strokes: 'list', cpu: 'bool' };
for (const q of [...spec.params, ...spec.numerics]) schema[q.key] = 'number';
let forceCpu = false;
function readHash() {
  const h = decodeState(location.hash, schema);
  for (const q of spec.params) if (h[q.key] !== undefined) st.p[q.key] = h[q.key];
  for (const q of spec.numerics) if (h[q.key] !== undefined) st.num[q.key] = h[q.key];
  st.num.n = Math.min(512, Math.max(64, Math.round(st.num.n / 32) * 32));
  if (h.mode === 'dim' || h.mode === 'nondim') st.mode = h.mode;
  if (ICS.some(([k]) => k === h.ic)) st.ic = h.ic;
  if (Number.isInteger(h.seed) && h.seed > 0) st.seed = h.seed;
  if (TOOLS.some(([k]) => k === h.tool)) st.tool = h.tool;
  if (h.br > 0 && h.br < 0.5) st.br = h.br;
  if (VIEWS.some(([k]) => k === h.view)) st.v.view = h.view;
  for (const k of ['pt', 'nc', 'cloud', 'wave', 'log']) if (h[k] !== undefined) st.v[k] = h[k];
  if (h.sy >= 0 && h.sy <= 1) st.v.sy = h.sy;
  if (['slice', 'kymo', 'spec', 'speed'].includes(h.aux)) st.aux = h.aux;
  if (h.speed > 0) st.speed = h.speed;
  if (h.strokes) st.strokes = h.strokes.map((s) => s.split('_').map(Number)).filter((a) => a.length === 5 && a.every(Number.isFinite));
  forceCpu = !!h.cpu;
  M.constrain(st.p);
}
readHash();
function stateObject() {
  const o = { mode: st.mode, ...st.p, n: st.num.n, nu: st.num.nu, ic: st.ic, seed: st.seed, tool: st.tool, br: st.br };
  Object.assign(o, { view: st.v.view, pt: st.v.pt, nc: st.v.nc, cloud: st.v.cloud, wave: st.v.wave, log: st.v.log, sy: st.v.sy, aux: st.aux, speed: st.speed });
  if (st.strokes.length) o.strokes = st.strokes.map((a) => a.join('_'));
  if (forceCpu) o.cpu = true;
  return o;
}
let hashTimer = 0;
const saveHash = () => { clearTimeout(hashTimer); hashTimer = setTimeout(() => writeHash(stateObject()), 150); };

// ───────── layout ─────────
const L = buildLayout({
  spec,
  onMode: (m) => { st.mode = m; buildSliders(); refreshStatic(); },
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
const cBrush = card('Brush', el('small', { text: 'drag on the field' }));
const cSim = card('Simulation');
const cView = card('View');
L.left.append(cPar.card, cIC.card, cPre.card, cBrush.card, cSim.card, cView.card);

const onInput = (key, value) => {
  if (st.mode === 'dim' || key === 's0' || key === 'i0') st.p[key] = value;
  else { const q = M.toNondim(st.p); q[key] = value; st.p = M.fromNondim(q, st.p); }
  M.constrain(st.p);
  changed();
};
const parSliders = new SliderPanel(cPar.body, { onInput });
const icSliders = new SliderPanel(el('div'), { onInput });
const sliderValues = () => (st.mode === 'nondim' ? { ...st.p, ...M.toNondim(st.p) } : st.p);
function buildSliders() {
  L.setMode(st.mode);
  const nd = st.mode === 'nondim';
  parSliders.build((nd ? nondimParams(spec) : spec.params).filter((q) => q.role !== 'ic'), sliderValues());
  icSliders.build(spec.params.filter((q) => q.role === 'ic'), st.p);
  held.innerHTML = nd
    ? `${tex('\\tau = \\gamma t,\\ \\xi = x/\\ell_D')}; held fixed: ${tex(`\\gamma = ${fmtNum(st.p.gamma, 4)},\\ D_i = ${fmtNum(st.p.Di, 4)}`)} (so ${tex(`\\ell_D = ${fmtNum(M.lengthScale(st.p), 4)}\\,\\mathrm{km}`)})`
    : `dimensionless groups: ${tex('R_0 = \\beta/\\gamma,\\ \\delta = D_s/D_i,\\ \\ell = L/\\ell_D')}`;
}

// initial condition card: s₀, i₀, seed geometry, PRNG seed
const icSeg = el('div.seg', { style: { margin: '4px 0 6px' } }, ...ICS.map(([k, t]) => el('button', { 'data-k': k, text: t })));
icSeg.title = 'where the seeds (s₀ − i₀, i₀) are placed: stripe at x = 0 (planar front), disc at the centre (radial), 7 random discs (seeded PRNG), none (paint them)';
icSeg.addEventListener('click', (e) => { const k = e.target.dataset.k; if (k) { st.ic = k; syncSegs(); changed(); } });
const seedIn = el('input.val', { type: 'text', value: String(st.seed), style: { width: '70px' }, 'aria-label': 'seed' });
seedIn.addEventListener('change', () => { const s = Math.round(Number(seedIn.value)); if (s > 0 && s < 2 ** 32) { st.seed = s; changed(); } else seedIn.value = String(st.seed); });
const dice = el('button.btn.small', { text: '⚄ new seed', title: 'new positions for the random sparks (the seed is part of the link)', onclick: () => { st.seed = 1 + Math.floor(Math.random() * 999999); seedIn.value = String(st.seed); if (st.ic !== 'sparks') { st.ic = 'sparks'; syncSegs(); } changed(); } });
cIC.body.append(icSliders.host, icSeg, el('div.srow', { style: { gridTemplateColumns: 'auto auto 1fr' } }, el('div.lab', { html: '<small style="font-size:11px;color:var(--muted)">seed</small>' }), seedIn, dice));

const pre = el('div.presets');
for (const ps of spec.presets) {
  pre.append(el('button.preset', {
    onclick: () => { st.p = { ...defaults(spec), ...ps.values }; st.num = { ...numericDefaults(spec), ...(ps.num || {}) }; st.ic = ps.ic; st.strokes = []; st.playing = true; buildSliders(); syncSegs(); changed(); },
  }, el('b', { text: ps.name }), el('span', { text: ps.note })));
}
cPre.body.append(pre);

// brush card
const toolSeg = el('div.seg', { style: { marginBottom: '6px' } }, ...TOOLS.map(([k, t]) => el('button', { 'data-k': k, text: t })));
toolSeg.addEventListener('click', (e) => { const k = e.target.dataset.k; if (k) { st.tool = k; syncSegs(); saveHash(); } });
const brSlider = new SliderPanel(el('div'), { onInput: (k, v) => { st.br = v / 100; saveHash(); } });
const strokeInfo = el('span', { style: { fontSize: '11.5px', color: 'var(--muted)' } });
const clearBtn = el('button.btn.small', { text: '✕ clear strokes', onclick: () => { st.strokes = []; changed(); } });
cBrush.body.append(toolSeg, brSlider.host, el('div', { style: { display: 'flex', gap: '8px', alignItems: 'center', marginTop: '4px' } }, clearBtn, strokeInfo),
  el('div.hint', { html: `infect: ${tex('i \\to \\max(i, i_0)')} from ${tex('s')}; immunise: ${tex('s \\to r')}; erase: background. In this deterministic model an immune strip only <i>delays</i> the front: ${tex('i')} leaks across it, decaying over ${tex('\\ell_D = \\sqrt{D_i/\\gamma}')}, and any leak regrows. Strokes are stored in the link with their step number and replayed on reset.` }));
brSlider.build([{ key: 'br', symbol: '\\rho_b', name: 'brush radius', meaning: 'percent of L', units: '\\%\\,L', min: 0.5, max: 15, step: 0.1, default: 2, scale: 'log' }], { br: st.br * 100 });

// simulation card
const simSliders = new SliderPanel(el('div'), { onInput: (k, v) => { st.num[k] = k === 'n' ? Math.round(v) : v; changed(); } });
const simKv = el('div.kv', { style: { marginTop: '6px' } });
cSim.body.append(simSliders.host, simKv);

// view card
const viewSeg = el('div.seg', { style: { marginBottom: '6px' } }, ...VIEWS.map(([k, t]) => el('button', { 'data-k': k, text: t })));
viewSeg.addEventListener('click', (e) => { const k = e.target.dataset.k; if (k) { st.v.view = k; syncSegs(); fieldDirty = true; recolourThumbs(); saveHash(); } });
const mk = (key, label, after) => {
  const cb = el('input', { type: 'checkbox' }); cb.checked = st.v[key];
  cb.addEventListener('change', () => { st.v[key] = cb.checked; after(); saveHash(); });
  return el('label', {}, cb, el('span', { html: label }));
};
cView.body.append(viewSeg,
  el('div.toggles', {}, mk('pt', 'flow particles', () => phase.setParticles(st.v.pt)), mk('nc', 'nullclines', () => refreshScene()),
    mk('cloud', 'cell cloud', () => updatePhasePaths()), mk('wave', 'wave orbit', () => { updatePhasePaths(); auxDirty = 2; })),
  el('div.hint', { html: `Phase plane: the local kinetics ${tex('(\\dot s, \\dot i)')} of M1. Dots: cells of the grid; yellow: the slice ${tex('x \\mapsto (s, i)')}; dashed: the travelling-wave orbit at ${tex('c^*')}.` }));
function syncSegs() {
  for (const b of icSeg.children) b.classList.toggle('on', b.dataset.k === st.ic);
  for (const b of toolSeg.children) b.classList.toggle('on', b.dataset.k === st.tool);
  for (const b of viewSeg.children) b.classList.toggle('on', b.dataset.k === st.v.view);
  seedIn.value = String(st.seed);
  strokeInfo.textContent = st.strokes.length ? `${st.strokes.length} stamp${st.strokes.length > 1 ? 's' : ''}${st.strokes.length >= MAX_STROKES ? ' (link full)' : ''}` : 'no strokes';
  clearBtn.disabled = !st.strokes.length;
}

// right column
const cEq = card('Equations'), eqp = new EquationPanel(cEq.body);
const cDer = card('Derived quantities'); cDer.body.classList.add('dq');
const cThe = card('Theory vs. simulation', el('small', { text: 'closed form ↔ PDE' }));
const cMet = el('details.card', {}, el('summary', { text: 'Numerical method' }));
const metBody = el('div.method'); cMet.append(metBody);
L.right.append(cEq.card, cDer.card, cThe.card, cMet, el('div.note', { html: `Derivations: <a href="../pdf/${spec.pdf}" target="_blank" rel="noopener">${spec.pdf}</a> · parameter table generated from <code>params/${spec.id}.json</code>` }));

// ───────── stage: field (left), phase plane + legend (right) ─────────
const fieldBox = el('div', { style: { position: 'absolute', left: '12px', top: '12px' } });
const overlay = el('canvas', { style: { zIndex: 2, cursor: 'crosshair', touchAction: 'none' } });
const fieldHud = el('div.hud', { style: { zIndex: 3, left: '6px', top: '6px', background: 'rgba(5,7,11,0.62)', padding: '1px 6px', borderRadius: '4px', color: '#c3cad8' } });
const replayBadge = el('div', { style: { position: 'absolute', right: '8px', top: '6px', zIndex: 3, font: '11.5px var(--mono)', color: C.traj, textShadow: '0 0 4px #000', display: 'none' } });
L.stage.append(fieldBox);
const eng = createEngine(fieldBox, { forceCpu });
eng.cv.style.zIndex = 1;
fieldBox.append(overlay, fieldHud, replayBadge);
const phaseBox = el('div', { style: { position: 'absolute', top: '0', right: '0' } });
const legend = el('div.legend', { style: { right: '10px', maxWidth: 'none' } });
L.stage.append(phaseBox, legend);
const phase = new PhasePlane(phaseBox, {
  nParticles: 600, particles: st.v.pt, compact: true,
  onPick: (s, i, ph) => {
    if (ph !== 'down' && ph !== 'up') return;
    st.p.s0 = Math.min(1, Math.max(0.05, +(s + i).toFixed(3))); st.p.i0 = Math.max(1e-4, +i.toPrecision(3));
    M.constrain(st.p); st.playing = true; changed();
  },
  describe: (hv) => {
    const p = st.p, s = hv.s, u = M.units(p, st.mode), lam = (p.beta * s - p.gamma) / u.ts;
    const kc = lam > 0 ? Math.sqrt((p.beta * s - p.gamma) / p.Di) / u.ls : 0;
    return `<div>${tex(`(s, 0, 1-s),\\ s = ${fmtNum(s, 4)}`)}: uniform equilibrium of the PDE</div>` +
      `<div>${tex(u.nd ? '\\lambda_i(k) = R_0 s - 1 - |k|^2' : '\\lambda_i(k) = \\beta s - \\gamma - D_i|k|^2')}${tex(` = ${fmtNum(lam, 4)} - ${u.nd ? '' : fmtNum(p.Di / u.ts * u.ls ** -2, 3) + '\\,'}|k|^2`)}</div>` +
      `<div>${lam > 0 ? `unstable band ${tex(`|k| < ${fmtNum(kc, 3)}`)}: a front can invade` : 'stable to every Fourier mode'}</div>`;
  },
});
Object.assign(phase.hud.style, { left: 'auto', right: '8px', top: 'auto', bottom: '2px' });
let F = 400, PW = 200, PH = 200;
function layoutStage() {
  const r = L.stage.getBoundingClientRect(), W = r.width, H = r.height;
  F = Math.max(200, Math.floor(Math.min(H - 24, W * 0.64)));
  Object.assign(fieldBox.style, { width: F + 'px', height: F + 'px' });
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  eng.cv.width = eng.cv.height = Math.round(F * dpr);
  PW = Math.max(160, W - F - 30); PH = Math.max(160, Math.min(H * 0.6, PW + 30));
  Object.assign(phaseBox.style, { left: F + 24 + 'px', height: PH + 'px' });
  Object.assign(legend.style, { left: F + 30 + 'px', top: PH + 6 + 'px' });
  fitCanvas(overlay);
  fieldDirty = true;
}
new ResizeObserver(layoutStage).observe(L.stage);

// bottom: time series of the spatial means + aux tabs
const tsHost = el('div'), auxHost = el('div');
L.bottom.append(tsHost, auxHost);
const timeline = new Timeline(tsHost, {
  onScrub: (t) => scrubTo(t),
  onPlay: () => { if (sim.replay != null) goLive(); else if (!st.playing && sim.t >= sim.Tend - 1e-9) sim.Tend *= 1.5; st.playing = !st.playing; },
  onStep: () => { if (sim.replay != null) goLive(); st.playing = false; advance(sim.kRecStep); },
  onReset: () => { st.playing = false; resetSim(); },
  onSpeed: (x) => { st.speed = x; saveHash(); },
  onToggle: () => {},
});
timeline.setSpeed(st.speed);
timeline.play.title = 'play / pause (space): pause runs the PDE; ▶ after scrubbing returns to the live state';

const AUX = [{ key: 'slice', label: 'slice' }, { key: 'kymo', label: 'x–t' }, { key: 'spec', label: 'stability' }, { key: 'speed', label: 'c* vs R₀s₀' }];
const tabs = el('div.tabs'), auxCv = el('canvas');
const ctlHost = el('div', { style: { marginLeft: 'auto', display: 'flex', gap: '6px', alignItems: 'center' } });
for (const a of AUX) tabs.append(el('button', { 'data-k': a.key, html: a.label, onclick: () => { st.aux = a.key; syncTabs(); saveHash(); } }));
const logCb = el('input', { type: 'checkbox' });
logCb.addEventListener('change', () => { st.v.log = logCb.checked; auxDirty = 2; saveHash(); });
const logLab = el('label.tog', { title: 'logarithmic i: the leading edge is a straight line of slope −λ*' }, logCb, el('span', { text: 'log' }));
const valBtn = el('button.btn.small', { text: '▶ 1-D runs', title: 'planar fronts on the CPU reference stepper for R₀s₀ from 1.25 to 13 and the three test sets; fitted speed vs c*', onclick: () => runValidation() });
function syncTabs() {
  for (const b of tabs.children) b.classList.toggle('on', b.dataset.k === st.aux);
  logCb.checked = st.v.log;
  ctlHost.replaceChildren(...(st.aux === 'slice' ? [logLab] : st.aux === 'speed' ? [valBtn] : []));
  auxDirty = 2;
}
auxHost.append(el('div.bar', {}, tabs, ctlHost), el('div.plotbox', {}, auxCv));
const auxPlot = new Plot(auxCv, { margin: { l: 46, r: 12, t: 8, b: 24 } });
let auxDirty = 2;
new ResizeObserver(() => { auxDirty = 2; }).observe(auxCv);

// ───────── simulation state ─────────
const sim = { k: 0, t: 0, g: null, kin: null, tracker: null, hist: null, replay: null, Tref: 1, Tend: 1, recEvery: 1, kRecStep: 1, nextRec: 0, cap: eng.kind === 'gpu' ? 200 : 20, row: null, trackRow: null, fps: 0, sps: 0 };
let fieldDirty = true, info = null;

function newHist() { return { t: [], s: [], i: [], r: [], xf: [], rows: [], thumbs: [], kymo: null }; }

/** Static information for the current parameters (closed forms, wave profile, grid, time scales). */
function computeInfo() {
  const p = st.p, num = st.num, g = M.grid(p, num), c = M.cStar(p), r = M.growth(p);
  const origin = st.ic === 'disc' ? p.L / 2 : 0, dist = p.L - origin;
  const sInf = M.sBehind(p), decay = p.gamma - p.beta * sInf;
  let Tref, Tend;
  if (r > 0) { Tref = (st.ic === 'stripe' || st.ic === 'disc' ? dist : p.L / 2) / c; Tend = Math.min(4 * Tref, Tref + 7 / Math.max(decay, 1e-6)); }
  else { Tref = Math.min(60 / p.gamma, 6 / Math.max(-r, 1e-3)); Tend = Tref; }
  const wave = p.Ds === 0 ? M.waveProfile(p) : null;
  const peak = r > 0 ? (wave ? wave.imax : 10 * M.frontLevel(p)) : p.i0;   // frontLevel = 0.1 × well-mixed peak
  return { g, c, r, origin, Tref, Tend, wave, sInf, gain: 1 / Math.max(2e-4, 0.85 * peak), level: r > 0 ? M.frontLevel(p) : NaN };
}

function resetSim() {
  const p = st.p, num = st.num;
  info = computeInfo();
  const g = info.g;
  eng.init(g.n, g.dx);
  eng.setState(M.initialState(p, num, st.ic, st.seed));
  sim.k = 0; sim.t = 0; sim.g = g; sim.kin = M.kinetics(p); sim.replay = null;
  sim.Tref = info.Tref; sim.Tend = info.Tend;
  sim.recEvery = info.Tref / 240; sim.kRecStep = Math.max(1, Math.round(sim.recEvery / g.dt)); sim.nextRec = 0;
  sim.tracker = st.strokes.length ? null : M.tracker(p, num, st.ic);
  sim.trackY = g.n >> 1;
  sim.hist = newHist(); sim.sBehind = NaN; sim.imax = NaN; sim.blown = false;
  for (const r of sim.pending || []) for (const h of [r.sums, r.row, r.trow, r.thumb]) eng.drop(h);
  for (const h of [sim.rowReq, sim.massReq, cloudReq]) eng.drop(h);
  sim.pending = []; sim.rowReq = null; sim.massReq = null; cloudReq = null; sim.mass0 = NaN; sim.mass = NaN; sim.row = null; sim.rowDirty = true;
  sim.strokeIdx = 0;
  st.strokes.sort((a, b) => a[0] - b[0]);
  applyStrokesAt(0);
  sim.massReq = eng.sumsAsync();
  record();
  fieldDirty = true; auxDirty = 2;
  replayBadge.style.display = 'none';
}
const total = (a) => a[0] + a[1] + a[2];
function applyStrokesAt(k) {
  let any = false;
  while (sim.strokeIdx < st.strokes.length && st.strokes[sim.strokeIdx][0] <= k) { stamp(st.strokes[sim.strokeIdx]); sim.strokeIdx++; any = true; }
  if (any) { eng.drop(sim.massReq); sim.massReq = eng.sumsAsync(); }
}
function stamp([, fx, fy, fr, tool]) {
  const n = sim.g.n;
  eng.brush(fx * n, fy * n, Math.max(0.5, fr * n), tool, [st.p.s0, 0, 1 - st.p.s0], st.p.i0);
  fieldDirty = true;
}

/** Advance by `steps` forward-Euler steps, stopping at stroke times and at record times. */
function advance(steps) {
  let left = steps;
  while (left > 0) {
    const nextStroke = sim.strokeIdx < st.strokes.length ? st.strokes[sim.strokeIdx][0] : Infinity;
    const nextRec = sim.nextRec * sim.kRecStep + sim.kRecStep;
    const chunk = Math.max(1, Math.min(left, nextStroke - sim.k, nextRec - sim.k));
    eng.step(sim.kin, sim.g.dt, chunk);
    sim.k += chunk; left -= chunk; sim.t = sim.k * sim.g.dt; fieldDirty = true; sim.rowDirty = true;
    applyStrokesAt(sim.k);
    if (sim.k >= nextRec) { sim.nextRec++; record(); }
  }
}

/** Readbacks at a record time (sums, the tracking row, the slice, a thumbnail), requested now, used once they arrive. */
const sliceRow = () => Math.min(sim.g.n - 1, Math.floor(st.v.sy * sim.g.n));
function record() {
  const sy = sliceRow();
  sim.pending.push({
    t: sim.t, k: sim.k, sy, tracker: sim.tracker,
    sums: eng.sumsAsync(), row: eng.readRowAsync(sy), trow: sim.tracker && sy !== sim.trackY ? eng.readRowAsync(sim.trackY) : null,
    thumb: eng.thumbAsync(THUMB, MODES[st.v.view], info.gain),
  });
}
/** Finalise the records whose readbacks have arrived, in time order; also the live slice and the mass reference. */
function drain() {
  if (sim.massReq && eng.poll(sim.massReq)) { sim.mass0 = total(sim.massReq.out); sim.massReq = null; panelsDirty = true; }
  while (sim.pending.length) {
    const r = sim.pending[0];
    if (![r.sums, r.row, r.trow, r.thumb].map((h) => !h || eng.poll(h)).every(Boolean)) break;
    sim.pending.shift();
    finalize(r);
  }
  if (sim.rowReq && eng.poll(sim.rowReq)) { sim.row = sim.rowReq.out; sim.rowReq = null; afterAdvance(); }
  if (!sim.rowReq && sim.rowDirty) { sim.rowReq = eng.readRowAsync(sliceRow()); sim.rowDirty = false; }
  if (cloudReq && eng.poll(cloudReq)) { setCloud(cloudReq.out); cloudReq = null; }
}
function finalize(r) {
  const H = sim.hist, n = sim.g.n, p = st.p, N2 = n * n, sums = r.sums.out, row = r.row.out;
  if (!Number.isFinite(total(sums)) || Math.abs(total(sums)) > 1e3 * N2) sim.blown = true;
  let xf = NaN;
  if (r.tracker && r.tracker === sim.tracker) {
    const tRow = (r.trow || r.row).out;
    xf = sim.tracker.push(r.t, tRow);
    if (sim.tracker.ok[sim.tracker.ok.length - 1]) { let m = 0; for (let x = 0; x < n; x++) m = Math.max(m, tRow[4 * x + 1]); sim.imax = m; }
    const sb = M.sliceBehind(p, st.num, tRow, sim.tracker.origin);
    if (Number.isFinite(sb)) sim.sBehind = sb;
  } else if (info.r > 0 && (st.ic === 'stripe' || st.ic === 'disc')) xf = frontPosition(row, sim.g.dx, info.level, 4, 1);
  H.t.push(r.t); H.s.push(sums[0] / N2); H.i.push(sums[1] / N2); H.r.push(sums[2] / N2); H.xf.push(xf / p.L);
  const sl = new Float32Array(3 * n);
  for (let x = 0; x < n; x++) { sl[3 * x] = row[4 * x]; sl[3 * x + 1] = row[4 * x + 1]; sl[3 * x + 2] = row[4 * x + 2]; }
  H.rows.push(sl); H.thumbs.push(r.thumb.out);
  if (!sim.row) sim.row = row;
  sim.mass = total(sums);
  if (H.t.length > MAX_REC) decimate(H);
  H.kymoDirty = true; tsDirty = true; auxDirty = Math.max(auxDirty, 1); panelsDirty = true;
}
function decimate(H) {
  for (const k of ['t', 's', 'i', 'r', 'xf', 'rows', 'thumbs']) H[k] = H[k].filter((_, j) => j % 2 === 0 || j === H[k].length - 1);
  sim.kRecStep *= 2; sim.nextRec = Math.floor(sim.k / sim.kRecStep);
}
function recolourThumbs() { /* thumbnails keep the colour map they were recorded with; new records use the new one */ }

// ───────── replay (scrubber) ─────────
function scrubTo(t) {
  const H = sim.hist;
  if (!H || !H.t.length) return;
  st.playing = false;
  if (t >= sim.t - 1e-9) { goLive(); return; }
  let k = 0; while (k + 1 < H.t.length && H.t[k + 1] <= t) k++;
  sim.replay = k;
  replayBadge.textContent = `replay ${M.units(st.p, st.mode).nd ? 'τ' : 't'} = ${fmtNum(H.t[k] * M.units(st.p, st.mode).ts, 4)} · ▶ returns to live`;
  replayBadge.style.display = 'block';
  updatePhasePaths(); auxDirty = 2; tsDirty = true;
}
function goLive() { sim.replay = null; replayBadge.style.display = 'none'; updatePhasePaths(); auxDirty = 2; tsDirty = true; fieldDirty = true; }

// ───────── field overlay: slice, front marker, brush cursor, scale bar, replay picture ─────────
const thumbCv = el('canvas', { width: THUMB, height: THUMB });
let mouse = null, painting = false, lastStamp = null;
function drawOverlay() {
  const { w, h, dpr } = fitCanvas(overlay), c = overlay.getContext('2d');
  c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, w, h);
  const H = sim.hist, p = st.p, u = M.units(p, st.mode);
  if (sim.replay != null && H.thumbs[sim.replay]) {
    thumbCv.getContext('2d').putImageData(new ImageData(H.thumbs[sim.replay], THUMB, THUMB), 0, 0);
    c.imageSmoothingEnabled = true; c.drawImage(thumbCv, 0, 0, w, h);
  }
  // slice
  const ys = h - st.v.sy * h;
  c.strokeStyle = 'rgba(255,209,102,0.7)'; c.setLineDash([6, 5]); c.lineWidth = 1;
  c.beginPath(); c.moveTo(0, ys); c.lineTo(w, ys); c.stroke(); c.setLineDash([]);
  c.fillStyle = 'rgba(255,209,102,0.9)'; c.beginPath(); c.moveTo(0, ys - 6); c.lineTo(8, ys); c.lineTo(0, ys + 6); c.fill();
  // front: measured (yellow) and c* t (white) on the tracking row
  if (sim.tracker && sim.replay == null) {
    const tr = sim.tracker, xf = tr.x[tr.x.length - 1], yT = h - ((sim.trackY + 0.5) / sim.g.n) * h;
    const xTh = tr.origin + info.c * sim.t;
    if (xTh < p.L) { c.strokeStyle = 'rgba(233,238,248,0.85)'; c.lineWidth = 1.5; c.beginPath(); c.moveTo((xTh / p.L) * w, yT - 9); c.lineTo((xTh / p.L) * w, yT + 9); c.stroke(); }
    if (Number.isFinite(xf)) { c.fillStyle = C.traj; c.beginPath(); c.arc((xf / p.L) * w, yT, 3.5, 0, 2 * Math.PI); c.fill(); }
  }
  // scale bar
  const unit = u.nd ? 1 / u.ls : 1, span = p.L / unit, nice = niceLen(span / 5), bw = (nice * unit / p.L) * w;
  c.fillStyle = 'rgba(5,7,11,0.6)'; c.fillRect(8, h - 26, bw + 16, 20);
  c.fillStyle = '#e9eef8'; c.fillRect(16, h - 12, bw, 2.5);
  c.font = '10.5px Inter, system-ui, sans-serif'; c.textAlign = 'center'; c.fillText(`${fmtNum(nice, 3)} ${u.nd ? 'ℓ_D' : 'km'}`, 16 + bw / 2, h - 16);
  // brush cursor
  if (mouse && st.tool !== 'slice') {
    c.strokeStyle = st.tool === 'infect' ? C.I : st.tool === 'immunise' ? C.R : '#c8ccd4'; c.lineWidth = 1.2;
    c.beginPath(); c.arc(mouse[0], mouse[1], st.br * w, 0, 2 * Math.PI); c.stroke();
  }
}
function niceLen(x) { const m = 10 ** Math.floor(Math.log10(x)), r = x / m; return (r < 1.5 ? 1 : r < 3.5 ? 2 : r < 7.5 ? 5 : 10) * m; }

const posOf = (e) => { const r = overlay.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top, r.width, r.height]; };
function paintAt(mx, my, w, h, force) {
  if (st.tool === 'slice') { st.v.sy = Math.min(0.999, Math.max(0, 1 - my / h)); auxDirty = 2; updateSliceNow(); saveHash(); return; }
  const fx = +(mx / w).toFixed(4), fy = +(1 - my / h).toFixed(4);
  if (!force && lastStamp && Math.hypot(fx - lastStamp[0], fy - lastStamp[1]) < 0.4 * st.br) return;
  lastStamp = [fx, fy];
  const s = [sim.k, fx, fy, +st.br.toFixed(4), TOOL_ID[st.tool]];
  if (st.strokes.length < MAX_STROKES) { st.strokes.push(s); sim.strokeIdx = st.strokes.length; }
  stamp(s);
  eng.drop(sim.massReq); sim.massReq = eng.sumsAsync();
  if (sim.tracker) { sim.tracker = null; panelsDirty = true; }
  syncSegs(); updateSliceNow();
}
overlay.addEventListener('pointerdown', (e) => {
  if (e.button !== 0) return;
  if (sim.replay != null) goLive();
  painting = true; lastStamp = null; overlay.setPointerCapture(e.pointerId);
  const [mx, my, w, h] = posOf(e); paintAt(mx, my, w, h, true);
});
overlay.addEventListener('pointermove', (e) => {
  const [mx, my, w, h] = posOf(e); mouse = [mx, my];
  if (painting) paintAt(mx, my, w, h, false);
});
overlay.addEventListener('pointerup', () => { if (painting) { painting = false; saveHash(); } });
overlay.addEventListener('pointerleave', () => { mouse = null; });
function updateSliceNow() { sim.rowDirty = true; auxDirty = 2; }

// ───────── phase plane content ─────────
let cloudIdx = null, cloudReq = null, lastCloud = 0;
function refreshScene() {
  const p = st.p;
  phase.setField(M.field(p));
  const ov = M.overlays(p)[0];
  phase.setScene({
    nullclines: st.v.nc ? M.nullclines(p) : [], sets: M.equilibriumSets(p), equilibria: M.equilibria(p),
    overlays: [{ curves: [], through: info.r > 0 ? ov.through(p.s0, 1e-9) : null }],
  });
}
function currentRow() {
  const H = sim.hist;
  if (sim.replay != null) { const a = H.rows[sim.replay], n = a.length / 3, out = new Float32Array(4 * n); for (let x = 0; x < n; x++) { out[4 * x] = a[3 * x]; out[4 * x + 1] = a[3 * x + 1]; out[4 * x + 2] = a[3 * x + 2]; } return out; }
  return sim.row;
}
function updatePhasePaths() {
  const row = currentRow(), paths = [];
  if (row) {
    const n = row.length / 4, xs = new Float64Array(n), ys = new Float64Array(n);
    for (let x = 0; x < n; x++) { xs[x] = row[4 * x]; ys[x] = Math.max(0, row[4 * x + 1]); }
    paths.push({ xs, ys, color: C.traj, alpha: 0.95, width: 1.8 });
  }
  if (st.v.wave && info.wave) paths.unshift({ xs: info.wave.s, ys: info.wave.i, color: C.white, alpha: 0.75, width: 1.3, dash: [5, 4] });
  phase.setPaths(paths);
  if (!st.v.cloud || sim.replay != null) phase.setPoints(null);
}
function setCloud(cloudBuf) {
  const n = sim.g.n, N2 = n * n, m = Math.min(2600, N2);
  if (cloudBuf.length !== 4 * N2 || !st.v.cloud || sim.replay != null) return;
  if (!cloudIdx || cloudIdx.n !== n) { const rng = new Rng(99); cloudIdx = Int32Array.from({ length: m }, () => Math.floor(rng.uniform() * N2)); cloudIdx.n = n; }
  const xs = new Float64Array(m), ys = new Float64Array(m);
  for (let k = 0; k < m; k++) { const c = cloudIdx[k]; xs[k] = cloudBuf[4 * c]; ys[k] = Math.max(0, cloudBuf[4 * c + 1]); }
  phase.setPoints({ xs, ys, color: '#9fb4d8', alpha: 0.4, r: 1.6 });
}

// ───────── panels ─────────
let tsDirty = true, panelsDirty = true;
function theorySim() {
  if (!sim.tracker && !(sim.mass0 > 0)) return null;
  return { tracker: sim.tracker, fit: sim.tracker ? sim.tracker.fit() : null, sBehind: sim.sBehind, imax: sim.imax, mass: sim.mass, mass0: sim.mass0 };
}
function renderPanels() {
  panelsDirty = false;
  const p = st.p, u = M.units(p, st.mode);
  const rows = M.theory(p, st.mode, theorySim());
  if (!sim.tracker && info.r > 0) rows.forEach((r) => { if (r.tex.startsWith('c^*') && !Number.isFinite(r.meas)) r.note = st.strokes.length ? 'brush strokes present: the front fit is off' : 'needs a stripe or disc seed'; });
  renderTheory(cThe.body, rows);
  const g = sim.g;
  simKv.innerHTML = [
    ['engine', eng.kind === 'gpu' ? `WebGL2 · ${eng.linear ? 'float32' : 'float32 (nearest)'}` : 'CPU reference'],
    ['grid', `${g.n}² · Δx = ${fmtNum(g.dx * u.ls, 3)}${u.nd ? '' : ' km'}`],
    ['Δt', `${fmtNum(g.dt * u.ts, 3)}${u.nd ? '' : ' d'} · ν = ${fmtNum(g.nu, 3)}${g.nu > 0.25 ? ' ⚠' : ''}`],
    ['steps', `${sim.k} · ${fmtNum(sim.sps, 3)}/s`],
    ['frame rate', `${fmtNum(sim.fps, 3)} fps`],
  ].map(([k, v]) => `<div>${k}</div><div class="v">${v}</div>`).join('');
}
function refreshStatic() {
  const p = st.p;
  parSliders.set(sliderValues()); icSliders.set(st.p); simSliders.set(st.num);
  eqp.update(M.equations(st.mode), M.substituted(p, st.mode));
  renderDerived(cDer.body, M.derived(p, st.mode, null, st.num));
  metBody.innerHTML = methodHTML();
  legend.innerHTML = legendHTML();
  panelsDirty = true; tsDirty = true; auxDirty = 2;
}
function legendHTML() {
  const ramp = (cols) => `<span class="ramp" style="background:linear-gradient(90deg,${cols})"></span>`;
  const v = st.v.view;
  const key = v === 'sir' ? `<div><span class="sw" style="border-color:#3a68b2"></span>s <span class="sw" style="border-color:${C.I};margin-left:6px"></span>i (linear, to the wave peak) <span class="sw" style="border-color:${C.R};margin-left:6px"></span>r</div>`
    : v === 'ilog' ? `<div>${ramp([0, 0.25, 0.5, 0.75, 1].map(heatCss).join(','))} log₁₀ i ∈ [−6, 0]</div>`
      : `<div>${ramp(v === 's' ? '#04060c,#7aa4e6' : '#04060c,#7cc9bd')} ${v} ∈ [0, 1]</div>`;
  return key + `<div><span class="sw dash" style="border-color:${C.traj}"></span>slice · <span style="color:${C.traj}">●</span> front · <span style="color:#e9eef8">|</span> ${tex('x_0 + c^* t')}</div>` +
    `<div style="color:var(--muted)">phase plane: <span style="color:${C.traj}">—</span> slice orbit · <span style="color:#e9eef8">- -</span> wave at ${tex('c^*')} · <span style="color:rgba(255,209,102,0.6)">▬</span> well-mixed orbit</div>`;
}
function methodHTML() {
  const g = M.grid(st.p, st.num), u = M.units(st.p, st.mode);
  let s = `<p><b>Space.</b> Cell-centred grid ${tex(`x_k = (k+\\tfrac12)\\Delta x`)}, ${tex(`\\Delta x = L/n = ${fmtNum(g.dx * u.ls, 4)}`)}; 5-point Laplacian ${tex('\\Delta_h u_{jk} = (u_{j\\pm1,k} + u_{j,k\\pm1} - 4u_{jk})/\\Delta x^2')}. Zero flux: the ghost value beyond a wall equals the boundary cell (a clamped index in the shader), so ${tex('\\sum_{jk} \\Delta_h u_{jk} = 0')} and the scheme conserves ${tex('\\sum (s+i+r)')} exactly up to round-off. The cosine modes ${tex('\\cos(\\pi m (j+\\frac12)/n)')} are its eigenvectors.</p>`;
  s += `<p><b>Time.</b> Forward Euler, ${tex(`\\Delta t = ${fmtNum(g.dt * u.ts, 4)}`)}. Mode ${tex('k')} is multiplied by ${tex('1 + \\Delta t\\,\\lambda_h(k)')} per step, with ${tex('\\lambda_h \\ge -8D/\\Delta x^2')} (checkerboard), so stability needs ${tex('\\nu = D_{\\max}\\Delta t/\\Delta x^2 \\le 1/4')}; now ${tex(`\\nu = ${fmtNum(g.nu, 3)}`)}${g.nu > 0.25 ? ' — <b style="color:#ff6b6b">unstable</b>: watch the checkerboard grow' : ''}. The kinetics cap ${tex('(\\beta+\\gamma)\\Delta t \\le 0.05')} ${g.limitedBy === 'kinetics' ? '<b>is active</b>' : 'is not active'}. Errors: ${tex('O(\\Delta t + \\Delta x^2)')}; the discrete leading edge moves at ${tex('c^*_\\Delta = \\min_\\lambda \\ln(1 + \\Delta t\\,\\sigma_h(\\lambda))/(\\lambda\\Delta t)')}, ${tex('\\sigma_h = r + D_i(2\\cosh\\lambda\\Delta x - 2)/\\Delta x^2')}.</p>`;
  s += `<p><b>GPU.</b> ${eng.kind === 'gpu' ? `WebGL2 (${eng.renderer}): ` : 'Unavailable here, so the CPU stepper runs instead. On a GPU: '}state ${tex('(s,i,r)')} in two RGBA32F textures, one full-screen pass per step (ping-pong); painting is one more pass. Read back per frame: one row (the slice); per record (${tex(`\\approx T_L/240`)}): 16×16 block sums for the means, the tracking row and a ${THUMB}² thumbnail for the scrubber. The kernel is the same update as <code>RD2.step</code> in <code>js/core/rd.js</code>, which the Node tests check against ${tex('c^*')}, the wave profile, ${tex('s_\\infty')}, the eigenmodes and the ${tex('\\nu \\le 1/4')} bound.</p>`;
  s += `<p><b>Front tracking.</b> On the row through the seed: largest ${tex('x')} with ${tex('i(x) = 0.1\\, i_{\\max}^{M1}')} (linear interpolation), recorded every ${tex('T_L/240')}; least squares over the second half of the samples clear of the seed (${tex('> w + 4/\\lambda^*')}) and the far wall (${tex('> 5/\\lambda^*')}).</p>`;
  return s;
}

// ───────── aux plots ─────────
/** One row of coloured legend items in the top margin of a plot. */
function header(P, items) {
  const c = P.ctx; c.font = '10.5px Inter, system-ui, sans-serif'; c.textBaseline = 'middle'; c.textAlign = 'left';
  let x = P.pl;
  for (const [col, t] of items) { c.fillStyle = col; c.fillText(t, x, 9); x += c.measureText(t).width + 10; }
}
function drawSlice(P) {
  const row = currentRow(), p = st.p, u = M.units(p, st.mode), n = sim.g.n, dx = sim.g.dx, lg = st.v.log;
  P.set({ yLog: lg, xLabel: u.nd ? 'ξ (slice)' : 'x [km] (slice)', yLabel: '', margin: { l: 46, r: 12, t: 20, b: 24 } }).setX(0, p.L * u.ls).setY(lg ? 1e-6 : 0, lg ? 1.5 : 1.02).begin();
  if (!row) return;
  P.clip();
  const xs = Float64Array.from({ length: n }, (_, k) => (k + 0.5) * dx * u.ls);
  const comp = (j) => Float64Array.from({ length: n }, (_, k) => (lg ? Math.max(row[4 * k + j], 1e-12) : row[4 * k + j]));
  const xf = info.r > 0 ? frontPosition(row, dx, info.level, 4, 1) : NaN;
  const items = [[C.S, '— s'], [C.I, '— i'], [C.R, '— r']];
  if (info.r > 0 && p.Ds === 0) { P.hline(info.sInf, { color: C.R, dash: [3, 4], alpha: 0.8 }); items.push([C.R, `- - s∞ = ${fmtNum(info.sInf, 3)}`]); }
  P.line(xs, comp(0), { color: C.S, width: 1.8 }); P.line(xs, comp(2), { color: C.R, width: 1.6 }); P.line(xs, comp(1), { color: C.I, width: 2 });
  if (st.v.wave && info.wave && Number.isFinite(xf)) {
    const w = info.wave, shift = xf - w.xiFront, wx = [], wsv = [], wiv = [];
    for (let k = 0; k < w.xi.length; k++) { const x = w.xi[k] + shift; if (x < -5 || x > p.L + 5) continue; wx.push(x * u.ls); wsv.push(lg ? Math.max(w.s[k], 1e-12) : w.s[k]); wiv.push(lg ? Math.max(w.i[k], 1e-12) : w.i[k]); }
    P.line(wx, wsv, { color: '#e6f2ff', dash: [4, 4], width: 1.2, alpha: 0.95 });
    P.line(wx, wiv, { color: '#fff0e6', dash: [4, 4], width: 1.2, alpha: 0.95 });
    items.push(['#f1f4fa', '- - wave at c*']);
  }
  if (lg && Number.isFinite(xf) && info.r > 0) {
    const lam = M.lamStar(p);
    P.fn((x) => info.level * Math.exp(-lam * (x / u.ls - xf)), { color: C.traj, dash: [2, 3], width: 1.2, n: 120, a: xf * u.ls, b: p.L * u.ls });
    items.push([C.traj, `e^{−λ*(x−x_f)}, λ* = ${fmtNum(lam / u.ls, 3)}`]);
  }
  P.unclip();
  if (Number.isFinite(xf)) P.vline(xf * u.ls, { color: C.traj, dash: null, alpha: 0.6 });
  header(P, items);
}

const kymoCv = document.createElement('canvas');
function drawKymo(P) {
  const H = sim.hist, p = st.p, u = M.units(p, st.mode), n = sim.g.n, m = H.rows.length, T = Math.max(sim.Tend, sim.t);
  P.set({ xLabel: u.nd ? 'ξ (slice)' : 'x [km] (slice)', yLabel: u.nd ? 'τ' : 't [d]' }).setX(0, p.L * u.ls).setY(0, T * u.ts).begin();
  if (!m) return;
  if (H.kymoDirty || kymoCv.width !== n || kymoCv.height !== m) {
    kymoCv.width = n; kymoCv.height = m;
    const img = new ImageData(n, m), d = img.data, lut = Array.from({ length: 256 }, (_, k) => heatCss(k / 255).match(/\d+/g).map(Number));
    for (let j = 0; j < m; j++) {
      const a = H.rows[j];
      for (let x = 0; x < n; x++) {
        const t = (Math.log10(Math.max(a[3 * x + 1], 1e-12)) + 6) / 6, c = lut[Math.max(0, Math.min(255, Math.round(t * 255)))], o = 4 * ((m - 1 - j) * n + x);
        d[o] = c[0]; d[o + 1] = c[1]; d[o + 2] = c[2]; d[o + 3] = 255;
      }
    }
    kymoCv.getContext('2d').putImageData(img, 0, 0); H.kymoDirty = false;
  }
  const c = P.ctx, yTop = P.Y(H.t[m - 1] * u.ts), yBot = P.Y(H.t[0] * u.ts);
  c.imageSmoothingEnabled = false; c.drawImage(kymoCv, P.pl, yTop, P.pr - P.pl, Math.max(1, yBot - yTop));
  P.clip();
  const items = [];
  if (sim.tracker) {
    const tr = sim.tracker, xs = [], ts = [];
    for (let k = 0; k < tr.t.length; k++) if (Number.isFinite(tr.x[k])) { xs.push(tr.x[k] * u.ls); ts.push(tr.t[k] * u.ts); }
    P.line(xs, ts, { color: C.accent, width: 1.8 });
    items.push([C.accent, 'measured front x_f(t)']);
  }
  if (info.r > 0 && (st.ic === 'stripe' || st.ic === 'disc')) {
    const o = info.origin, cc = info.c, tNow = H.t[m - 1];
    const tR = Math.min(tNow, (p.L - o) / cc), tL = Math.min(tNow, o / cc);
    P.line([o * u.ls, (o + cc * tR) * u.ls], [0, tR * u.ts], { color: C.white, dash: [5, 4], width: 1.3 });
    if (st.ic === 'disc') P.line([o * u.ls, (o - cc * tL) * u.ls], [0, tL * u.ts], { color: C.white, dash: [5, 4], width: 1.3 });
    items.push([C.white, `x₀ ± c*t, c* = ${fmtNum(cc * u.ls / u.ts, 4)}`]);
  }
  if (sim.replay != null) P.hline(H.t[sim.replay] * u.ts, { color: C.traj, dash: [2, 3], alpha: 0.8 });
  P.unclip();
  legendBox(P, items, { x: P.pl + 6, y: P.pt + 4 });
}

function drawSpec(P) {
  const p = st.p, g = sim.g, dt = g.dt, dx = g.dx, r = info.r, kMax = (Math.SQRT2 * Math.PI) / dx;
  // y: Δt·λ for the i-mode along the diagonal k = (κ, κ)/√2; forward Euler multiplies the mode by 1 + Δtλ
  const lamC = (k) => r - p.Di * k * k, lamH = (k) => r - (8 * p.Di / (dx * dx)) * Math.sin((k * dx) / (2 * Math.SQRT2)) ** 2;
  const zMin = Math.min(-2.4, 1.1 * dt * lamH(kMax));
  P.set({ xLabel: '|k| Δx / π  (diagonal modes)', yLabel: 'Δt · λ(k)', margin: { l: 46, r: 12, t: 30, b: 24 } }).setX(0, Math.SQRT2).setY(zMin, 0.35).begin();
  const c = P.ctx;
  c.fillStyle = rgba(C.ok, 0.07); c.fillRect(P.pl, P.Y(0), P.pr - P.pl, P.Y(-2) - P.Y(0));
  c.fillStyle = rgba(C.bad, 0.08); c.fillRect(P.pl, P.Y(-2), P.pr - P.pl, P.pb - P.Y(-2));
  P.hline(-2, { color: C.bad, dash: [5, 4], alpha: 0.9 }); P.hline(0, { color: C.axis, dash: null, alpha: 0.6 });
  P.clip();
  P.fn((x) => dt * lamC((x * Math.PI) / dx), { color: C.white, width: 1.2, dash: [4, 4], n: 200 });
  P.fn((x) => dt * lamH((x * Math.PI) / dx), { color: C.I, width: 2, n: 300 });
  P.fn((x) => dt * (-(8 * p.Ds / (dx * dx)) * Math.sin(((x * Math.PI) / dx * dx) / (2 * Math.SQRT2)) ** 2), { color: C.S, width: 1.4, n: 200, alpha: 0.8 });
  P.unclip();
  const zEnd = dt * lamH(kMax), bad = zEnd < -2;
  P.marker(Math.SQRT2, zEnd, { color: bad ? C.bad : C.ok, r: 4 });
  header(P, [[C.I, '— i-mode, 5-point Δ_h'], [C.white, '- - continuum r − D_i|k|²'], [C.S, '— s, r modes']]);
  const c2 = P.ctx; c2.font = '10.5px Inter, system-ui, sans-serif'; c2.textAlign = 'left';
  c2.fillStyle = C.bad; c2.fillText('- - Δtλ = −2: forward Euler limit', P.pl, 22);
  c2.fillStyle = bad ? C.bad : C.ok; c2.textAlign = 'right'; c2.fillText(`checkerboard 1 + Δtλ = ${fmtNum(1 + zEnd, 3)} (ν = ${fmtNum(g.nu, 3)}) ${bad ? '→ unstable' : '→ stable'}`, P.pr, P.Y(zEnd) - 9);
}

let valid = null;
function runValidation() {
  // planar fronts on the CPU reference stepper: γ = 0.1, D_i = 1, s₀ = 1, λ*Δx = 0.3, L = 65/λ*, plus the three test sets on the page grid
  const out = [], base = { ...defaults(spec), Ds: 0 };
  const one = (pv, n, L) => {
    const p = { ...base, ...pv, L }, num = { ...numericDefaults(spec), n }, g = M.grid(p, num), init = M.initialState(p, num, 'stripe', 1);
    const rd = new RD2(n, 1, g.dx);
    for (let x = 0; x < n; x++) { rd.s[x] = init[4 * x]; rd.i[x] = init[4 * x + 1]; rd.r[x] = init[4 * x + 2]; }
    const tr = M.tracker(p, num, 'stripe'), every = Math.max(1, Math.round(M.lamStar(p) ** -1 / M.cStar(p) / 4 / g.dt)), row = new Float32Array(4 * n), kin = M.kinetics(p);
    for (let k = 1; rd.t < p.L / M.cStar(p); k++) { rd.step(kin, g.dt); if (k % every === 0) { for (let x = 0; x < n; x++) { row[4 * x] = rd.s[x]; row[4 * x + 1] = rd.i[x]; } tr.push(rd.t, row); } }
    const f = tr.fit(), sc = Math.sqrt(p.Di * p.gamma);
    return { x: M.R0(p) * p.s0, c: f.c / sc, pred: tr.predicted(M.cStar(p), f, p.Di) / sc, cs: M.cStar(p) / sc };
  };
  for (const R of [1.25, 1.5, 2, 3, 5, 8, 13]) { const lam = Math.sqrt((0.1 * R - 0.1) / 1); out.push({ ...one({ beta: 0.1 * R, gamma: 0.1, Di: 1, s0: 1 }, Math.round(65 / 0.3), 65 / lam), set: false }); }
  for (const pv of [{ beta: 0.5, gamma: 0.1, Di: 1, s0: 1 }, { beta: 0.3, gamma: 0.1, Di: 0.5, s0: 1 }, { beta: 1, gamma: 0.2, Di: 2, s0: 0.8 }]) out.push({ ...one(pv, 256, 100), set: true });
  valid = out; auxDirty = 2;
}
function drawSpeed(P) {
  const p = st.p, sc = Math.sqrt(p.Di * p.gamma), x0 = M.R0(p) * p.s0;
  P.set({ xLog: true, xLabel: 'R₀ s₀', yLabel: 'c / √(D_i γ)' }).setX(0.6, 20).setY(0, 8.5).begin().clip();
  P.fn((x) => (x > 1 ? 2 * Math.sqrt(x - 1) : 0), { color: C.traj, width: 2, n: 400 });
  P.vline(1, { color: C.axis, dash: [3, 3], alpha: 0.7 });
  if (x0 >= 0.6 && x0 <= 20) P.vline(x0, { color: C.white, dash: [2, 3], alpha: 0.6 });
  if (valid) for (const v of valid) { P.marker(v.x, v.pred, { color: v.set ? C.R : C.S, r: 4, style: 'hollow' }); P.marker(v.x, v.c, { color: v.set ? C.R : C.S, r: 3.2 }); }
  const f = sim.tracker && sim.tracker.fit();
  if (f) P.marker(x0, f.c / sc, { color: C.I, r: 4.5 });
  P.unclip();
  const items = [[C.traj, 'c̃* = 2√(R₀s₀ − 1): one curve for all β, γ, D_i'], [C.I, '● this run (fit on the slice)']];
  if (valid) {
    const worst = Math.max(...valid.map((v) => Math.abs(v.c / v.pred - 1))), worstC = Math.max(...valid.filter((v) => v.set).map((v) => Math.abs(v.c / v.cs - 1)));
    items.push([C.S, `● 1-D runs, ○ c* − log term (max dev ${fmtNum(worst * 100, 2)} %)`], [C.R, `● the 3 test sets: within ${fmtNum(worstC * 100, 2)} % of c*`]);
  } else items.push([C.text, '▶ 1-D runs: planar fronts on the CPU stepper']);
  legendBox(P, items, { x: P.pl + 6, y: P.pt + 4 });
}

// ───────── main loop ─────────
function changed() { syncSegs(); simSliders.build(spec.numerics, st.num); refreshStatic(); resetSim(); refreshScene(); updatePhasePaths(); phase.setPoints(null); saveHash(); }
let last = performance.now(), fpsN = 0, fpsT = last, stepsN = 0;
function loop(now) {
  const wall = Math.max(0, Math.min(0.05, (now - last) / 1000)); last = now;
  if (st.playing && sim.replay == null) {
    if (sim.t >= sim.Tend) st.playing = false;
    else {
      const rate = (st.speed * sim.Tref) / 16;                  // simulated time per wall second
      sim.carry = (sim.carry || 0) + (rate * wall) / sim.g.dt;
      let n = Math.floor(sim.carry); sim.carry -= n;
      if (n > sim.cap) { n = sim.cap; sim.carry = 0; }
      if (n > 0) {
        sim.capped = n === sim.cap;
        const t0 = performance.now();
        advance(n); stepsN += n;
        if (eng.kind === 'cpu') { const ms = performance.now() - t0; sim.cap = ms > 25 ? Math.max(1, Math.floor(sim.cap * 0.8)) : ms < 12 ? Math.min(400, Math.ceil(sim.cap * 1.2) + 1) : sim.cap; }
      }
    }
  }
  drain();
  if (fieldDirty && sim.replay == null) { eng.render(MODES[st.v.view], info.gain); fieldDirty = false; }
  drawOverlay();
  if (st.v.cloud && sim.replay == null && !cloudReq && now - lastCloud > 350) { lastCloud = now; cloudReq = eng.readAllAsync(); }
  phase.frame();
  const u = M.units(st.p, st.mode);
  if (tsDirty) { tsDirty = false; drawTimeseries(u); }
  timeline.setTime(sim.replay != null ? sim.hist.t[sim.replay] : sim.t, st.playing);
  if (timeline.dirty) timeline.draw();
  if (auxDirty > 0) {
    auxDirty--;
    auxPlot.set({ xLog: false, yLog: false, margin: { l: 46, r: 12, t: 8, b: 24 } });
    ({ slice: drawSlice, kymo: drawKymo, spec: drawSpec, speed: drawSpeed })[st.aux](auxPlot);
  }
  fpsN++;
  if (now - fpsT > 500) {
    sim.fps = (1000 * fpsN) / (now - fpsT); sim.sps = (1000 * stepsN) / (now - fpsT); fpsN = 0; stepsN = 0; fpsT = now;
    // GPU: the readback waits for the compositor too, so adapt the per-frame step cap to the frame rate instead
    if (eng.kind === 'gpu') { if (sim.fps < 24 && sim.capped) sim.cap = Math.max(4, Math.floor(sim.cap * 0.7)); else if (sim.fps > 45) sim.cap = Math.min(4000, Math.ceil(sim.cap * 1.5)); }
    fieldHud.textContent = `${u.nd ? 'τ' : 't'} = ${fmtNum(sim.t * u.ts, 4)}${u.nd ? '' : ' d'} · ${sim.g.n}² · ${fmtNum(sim.fps, 3)} fps${sim.blown ? ' · BLOW-UP (ν > 1/4?)' : ''}`;
    panelsDirty = true;
  }
  if (panelsDirty) renderPanels();
  requestAnimationFrame(loop);
}
function afterAdvance() { updatePhasePaths(); auxDirty = Math.max(auxDirty, 1); }
function drawTimeseries(u) {
  const H = sim.hist, p = st.p;
  const overlays = [];
  if (info.r > 0 && (st.ic === 'stripe' || st.ic === 'disc')) overlays.push({ fn: (t) => (info.origin + info.c * t) / p.L, color: C.white, dash: [5, 4], label: 'x₀ + c*t' });
  timeline.setData({
    t: H.t.slice(), tMax: Math.max(sim.Tend, sim.t), ts: u.ts, yMax: 1,
    series: [{ name: 's̄', ys: H.s.slice(), color: C.S }, { name: 'ī', ys: H.i.slice(), color: C.I }, { name: 'r̄', ys: H.r.slice(), color: C.R }, { name: 'x_f/L', ys: H.xf.slice(), color: C.traj }],
    overlays, tLabel: u.nd ? 'τ = γt' : 't [days]', tSym: u.nd ? 'τ' : 't',
  });
}

window.addEventListener('keydown', (e) => {
  if (e.target.closest && e.target.closest('input, select, textarea')) return;
  if (e.code === 'Space') { e.preventDefault(); timeline.cb.onPlay(); }
});
window.addEventListener('hashchange', () => { readHash(); buildSliders(); syncTabs(); changed(); });

buildSliders(); syncTabs(); layoutStage();
changed();
requestAnimationFrame(loop);

const nextFrame = () => new Promise((r) => requestAnimationFrame(r));
/** Browser check: run the GPU and the CPU reference from the same state for `steps` steps; max |difference|. */
async function parity(steps = 200) {
  const p = st.p, num = st.num, g = M.grid(p, num), init = M.initialState(p, num, st.ic, st.seed);
  const host = el('div'), gpu = createEngine(host), cpu = new RD2(g.n, g.n, g.dx);
  if (gpu.kind !== 'gpu') return { gpu: false };
  gpu.init(g.n, g.dx); gpu.setState(init); gpu.step(M.kinetics(p), g.dt, steps);
  const h = gpu.readAllAsync();
  for (let c = 0; c < g.n * g.n; c++) { cpu.s[c] = init[4 * c]; cpu.i[c] = init[4 * c + 1]; cpu.r[c] = init[4 * c + 2]; }
  cpu.step(M.kinetics(p), g.dt, steps);
  while (!gpu.poll(h)) await nextFrame();
  const a = h.out;
  let d = 0, iMax = 0;
  for (let c = 0; c < g.n * g.n; c++) { d = Math.max(d, Math.abs(a[4 * c] - cpu.s[c]), Math.abs(a[4 * c + 1] - cpu.i[c]), Math.abs(a[4 * c + 2] - cpu.r[c])); iMax = Math.max(iMax, cpu.i[c]); }
  gpu.gl.getExtension('WEBGL_lose_context')?.loseContext();
  return { gpu: true, steps, maxDiff: d, iMax, renderer: gpu.renderer };
}
/** Test hook: advance the live simulation to time t (in days), then wait for every readback. */
async function runTo(t) {
  st.playing = false;
  while (sim.t < t - 1e-12) { advance(Math.max(1, Math.min(400, Math.ceil((t - sim.t) / sim.g.dt)))); await nextFrame(); }
  while (sim.pending.length || sim.massReq || sim.rowReq || sim.rowDirty) await nextFrame();
  panelsDirty = true;
}
window.__app = { st, sim, M, eng, stateObject, parity, changed, phase, timeline, runTo, scrubTo, theorySim, get info() { return info; } };
