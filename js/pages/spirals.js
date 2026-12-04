// M6 page: spatial SIRS as an excitable medium. The field runs on the GPU (js/viz/rdEngine.js, CPU fallback). A probe
// cell is read back every frame (3 × 3 cells, for its Laplacian): its state moves in the M3 phase plane, where the
// page draws the kinetic velocity of M3, the diffusion velocity D∇² and their sum. Records (block sums, the probe row,
// a thumbnail) at fixed simulated-time intervals feed the time series and the scrubber. First fronts into fresh
// medium are tracked and compared with the travelling wave of the thresholded system (shooting), the probe's period
// with the refractory bound.
import * as M from '../models/spatialSirs.js';
import { el, fitCanvas } from '../ui/dom.js';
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
const TOOLS = [['infect', 'infect'], ['immunise', 'immunise'], ['erase', 'erase'], ['probe', 'probe']];
const TOOL_ID = { infect: 0, immunise: 1, erase: 2 };
const VIEWS = [['sir', 'S·I·R'], ['ilog', 'log₁₀ i'], ['s', 's'], ['r', 'r']];
const ICS = [['spiral', 'spiral'], ['pair', 'pair'], ['random', 'random'], ['stripe', 'stripe'], ['disc', 'disc']];
const MAX_REC = 400, THUMB = 112, MAX_STROKES = 600, MAX_PROBE = 6000;

const st = {
  p: defaults(spec), num: numericDefaults(spec), mode: 'dim', ic: 'spiral', seed: 1,
  tool: 'probe', br: 0.03, strokes: [], px: 0.72, py: 0.3,
  v: { view: 'sir', pt: true, nc: true, cloud: true, orbit: true, log: false },
  aux: 'probe', speed: 1, playing: true,
};

// ───────── URL hash ⇄ state ─────────
const schema = { mode: 'string', ic: 'string', seed: 'number', tool: 'string', br: 'number', px: 'number', py: 'number', view: 'string', pt: 'bool', nc: 'bool', cloud: 'bool', orbit: 'bool', log: 'bool', aux: 'string', speed: 'number', strokes: 'list', cpu: 'bool' };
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
  if (h.px >= 0 && h.px <= 1) st.px = h.px;
  if (h.py >= 0 && h.py <= 1) st.py = h.py;
  if (VIEWS.some(([k]) => k === h.view)) st.v.view = h.view;
  for (const k of ['pt', 'nc', 'cloud', 'orbit', 'log']) if (h[k] !== undefined) st.v[k] = h[k];
  if (['probe', 'slice', 'spec', 'speed'].includes(h.aux)) st.aux = h.aux;
  if (h.speed > 0) st.speed = h.speed;
  if (h.strokes) st.strokes = h.strokes.map((s) => s.split('_').map(Number)).filter((a) => a.length === 5 && a.every(Number.isFinite));
  forceCpu = !!h.cpu;
  M.constrain(st.p);
}
readHash();
function stateObject() {
  const o = { mode: st.mode, ...st.p, n: st.num.n, nu: st.num.nu, ic: st.ic, seed: st.seed, tool: st.tool, br: st.br, px: st.px, py: st.py };
  Object.assign(o, { view: st.v.view, pt: st.v.pt, nc: st.v.nc, cloud: st.v.cloud, orbit: st.v.orbit, log: st.v.log, aux: st.aux, speed: st.speed });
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
  if (st.mode === 'dim' || key === 's0' || key === 'i0' || key === 'icut') st.p[key] = value;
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
    : `dimensionless groups: ${tex('R_0 = \\beta/\\gamma,\\ \\hat\\omega = \\omega/\\gamma,\\ \\delta = D_s/D_i,\\ \\ell = L/\\ell_D')}`;
}

const icSeg = el('div.seg', { style: { margin: '4px 0 6px' } }, ...ICS.map(([k, t]) => el('button', { 'data-k': k, text: t, style: { padding: '3px 5px' } })));
icSeg.title = 'spiral: broken wavefront (infected stripe with an immune block behind it); pair: a short broken segment (two spirals); random: smooth random phase field (seeded PRNG); stripe / disc: a first front into fresh medium';
icSeg.addEventListener('click', (e) => { const k = e.target.dataset.k; if (k) { st.ic = k; syncSegs(); changed(); } });
const seedIn = el('input.val', { type: 'text', value: String(st.seed), style: { width: '70px' }, 'aria-label': 'seed' });
seedIn.addEventListener('change', () => { const s = Math.round(Number(seedIn.value)); if (s > 0 && s < 2 ** 32) { st.seed = s; changed(); } else seedIn.value = String(st.seed); });
const dice = el('button.btn.small', { text: '⚄ new seed', title: 'a new random phase field (the seed is part of the link)', onclick: () => { st.seed = 1 + Math.floor(Math.random() * 999999); seedIn.value = String(st.seed); if (st.ic !== 'random') { st.ic = 'random'; syncSegs(); } changed(); } });
cIC.body.append(icSliders.host, icSeg, el('div.srow', { style: { gridTemplateColumns: 'auto auto 1fr' } }, el('div.lab', { html: '<small style="font-size:11px;color:var(--muted)">seed</small>' }), seedIn, dice));

const pre = el('div.presets');
for (const ps of spec.presets) {
  pre.append(el('button.preset', {
    onclick: () => { st.p = { ...defaults(spec), ...ps.values }; st.num = { ...numericDefaults(spec), ...(ps.num || {}) }; st.ic = ps.ic; st.strokes = []; st.playing = true; buildSliders(); syncSegs(); changed(); },
  }, el('b', { text: ps.name }), el('span', { text: ps.note })));
}
cPre.body.append(pre);

const toolSeg = el('div.seg', { style: { marginBottom: '6px' } }, ...TOOLS.map(([k, t]) => el('button', { 'data-k': k, text: t })));
toolSeg.addEventListener('click', (e) => { const k = e.target.dataset.k; if (k) { st.tool = k; syncSegs(); saveHash(); } });
const brSlider = new SliderPanel(el('div'), { onInput: (k, v) => { st.br = v / 100; saveHash(); } });
const strokeInfo = el('span', { style: { fontSize: '11.5px', color: 'var(--muted)' } });
const clearBtn = el('button.btn.small', { text: '✕ clear strokes', onclick: () => { st.strokes = []; changed(); } });
cBrush.body.append(toolSeg, brSlider.host, el('div', { style: { display: 'flex', gap: '8px', alignItems: 'center', marginTop: '4px' } }, clearBtn, strokeInfo),
  el('div.hint', { html: `Erase part of a wavefront: each free end curls into a spiral. infect: ${tex('i \\to \\max(i, i_0)')} from ${tex('s')}; immunise: ${tex('s \\to r')}; erase: background; probe (or shift-click with any tool): the cell shown in the phase plane. Strokes are stored in the link and replayed on reset.` }));
brSlider.build([{ key: 'br', symbol: '\\rho_b', name: 'brush radius', meaning: 'percent of L', units: '\\%\\,L', min: 0.5, max: 15, step: 0.1, default: 3, scale: 'log' }], { br: st.br * 100 });

const simSliders = new SliderPanel(el('div'), { onInput: (k, v) => { st.num[k] = k === 'n' ? Math.round(v) : v; changed(); } });
const simKv = el('div.kv', { style: { marginTop: '6px' } });
cSim.body.append(simSliders.host, simKv);

const viewSeg = el('div.seg', { style: { marginBottom: '6px' } }, ...VIEWS.map(([k, t]) => el('button', { 'data-k': k, text: t })));
viewSeg.addEventListener('click', (e) => { const k = e.target.dataset.k; if (k) { st.v.view = k; syncSegs(); fieldDirty = true; saveHash(); } });
const mk = (key, label, after) => {
  const cb = el('input', { type: 'checkbox' }); cb.checked = st.v[key];
  cb.addEventListener('change', () => { st.v[key] = cb.checked; after(); saveHash(); });
  return el('label', {}, cb, el('span', { html: label }));
};
cView.body.append(viewSeg,
  el('div.toggles', {}, mk('pt', 'flow particles', () => phase.setParticles(st.v.pt)), mk('nc', 'nullclines', () => refreshScene()),
    mk('cloud', 'cell cloud', () => { if (!st.v.cloud) phase.setPoints(null); }), mk('orbit', 'M3 orbit from the probe', () => updateProbeView())),
  el('div.hint', { html: `Phase plane: the M3 kinetics of one cell, ${tex('(\\dot s, \\dot i)')} with ${tex('r = 1 - s - i')} and no infection below ${tex('i_c')}. Yellow: the probe cell; arrows at it: kinetics (cream), diffusion ${tex('D\\nabla^2')} (red), their sum (white). Dots: cells of the grid.` }));
function syncSegs() {
  for (const b of icSeg.children) b.classList.toggle('on', b.dataset.k === st.ic);
  for (const b of toolSeg.children) b.classList.toggle('on', b.dataset.k === st.tool);
  for (const b of viewSeg.children) b.classList.toggle('on', b.dataset.k === st.v.view);
  seedIn.value = String(st.seed);
  strokeInfo.textContent = st.strokes.length ? `${st.strokes.length} stamp${st.strokes.length > 1 ? 's' : ''}${st.strokes.length >= MAX_STROKES ? ' (link full)' : ''}` : 'no strokes';
  clearBtn.disabled = !st.strokes.length;
}

const cEq = card('Equations'), eqp = new EquationPanel(cEq.body);
const cDer = card('Derived quantities'); cDer.body.classList.add('dq');
const cThe = card('Theory vs. simulation', el('small', { text: 'closed form ↔ PDE' }));
const cMet = el('details.card', {}, el('summary', { text: 'Numerical method' }));
const metBody = el('div.method'); cMet.append(metBody);
L.right.append(cEq.card, cDer.card, cThe.card, cMet, el('div.note', { html: `Derivations: <a href="../pdf/${spec.pdf}" target="_blank" rel="noopener">${spec.pdf}</a> · parameter table generated from <code>params/${spec.id}.json</code>` }));

// ───────── stage: field (left), M3 phase plane of the probe + legend (right) ─────────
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
let yMaxPhase = 0.2;
const yMaxFor = (p) => { const w = M.thresholdWave(p), m = w ? w.imax : M.R0(p) > 1 ? 0.5 : 0.1; return Math.min(1, Math.max(0.05, Math.ceil(m * 1.3 * 20) / 20)); };
let phase = null;
function makePhase() {
  phaseBox.replaceChildren();
  yMaxPhase = yMaxFor(st.p);
  phase = new PhasePlane(phaseBox, {
    nParticles: 700, particles: st.v.pt, compact: true, aniso: true, simplex: false, xMax: 1, yMax: yMaxPhase, headArrow: false,
    onPick: (s, i, ph) => {
      if (ph !== 'down' && ph !== 'up') return;
      st.p.s0 = Math.min(1, Math.max(0.05, +(s + i).toFixed(3))); st.p.i0 = Math.max(1e-3, +i.toPrecision(3));
      M.constrain(st.p); st.playing = true; changed();
    },
    describe: (hv) => {
      const p = st.p, o = [0, 0]; M.field(p)(hv.s, hv.i, o);
      return `<div>${tex(`(s, i) = (${fmtNum(hv.s, 3)}, ${fmtNum(hv.i, 3)})`)}, ${tex('r = 1 - s - i')}</div>` +
        `<div>M3 kinetics ${tex(`(\\dot s, \\dot i) = (${fmtNum(o[0], 3)}, ${fmtNum(o[1], 3)})`)}${hv.i <= p.icut ? ` — below ${tex('i_c')}: no infection` : ''}</div>` +
        `<div style="color:var(--muted)">click: background ${tex('s_0 = s + i')}, seed ${tex('i_0 = i')}</div>`;
    },
  });
  Object.assign(phase.hud.style, { left: 'auto', right: '8px', top: '2px', bottom: 'auto' });
}
makePhase();
let F = 400, PW = 200, PH = 200;
function layoutStage() {
  const r = L.stage.getBoundingClientRect(), W = r.width, H = r.height;
  F = Math.max(200, Math.floor(Math.min(H - 24, W * 0.6)));
  Object.assign(fieldBox.style, { width: F + 'px', height: F + 'px' });
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  eng.cv.width = eng.cv.height = Math.round(F * dpr);
  PW = Math.max(160, W - F - 30); PH = Math.max(150, Math.min(H * 0.62, PW * 0.8 + 40));
  Object.assign(phaseBox.style, { left: F + 24 + 'px', height: PH + 'px' });
  Object.assign(legend.style, { left: F + 30 + 'px', top: PH + 6 + 'px' });
  fitCanvas(overlay);
  fieldDirty = true;
}
new ResizeObserver(layoutStage).observe(L.stage);

const tsHost = el('div'), auxHost = el('div');
L.bottom.append(tsHost, auxHost);
const timeline = new Timeline(tsHost, {
  onScrub: (t) => scrubTo(t),
  onPlay: () => { if (sim.replay != null) goLive(); else if (!st.playing && sim.t >= sim.Tend - 1e-9) sim.Tend = sim.t + sim.Tref; st.playing = !st.playing; },
  onStep: () => { if (sim.replay != null) goLive(); st.playing = false; advance(sim.kRecStep); },
  onReset: () => { st.playing = false; resetSim(); },
  onSpeed: (x) => { st.speed = x; saveHash(); },
  onToggle: () => {},
});
timeline.setSpeed(st.speed);
timeline.play.title = 'play / pause (space); ▶ after scrubbing returns to the live state';

const AUX = [{ key: 'probe', label: 'probe' }, { key: 'slice', label: 'slice' }, { key: 'spec', label: 'stability' }, { key: 'speed', label: 'c(i<sub>c</sub>)' }];
const tabs = el('div.tabs'), auxCv = el('canvas');
const ctlHost = el('div', { style: { marginLeft: 'auto', display: 'flex', gap: '6px', alignItems: 'center' } });
for (const a of AUX) tabs.append(el('button', { 'data-k': a.key, html: a.label, onclick: () => { st.aux = a.key; syncTabs(); saveHash(); } }));
const logCb = el('input', { type: 'checkbox' });
logCb.addEventListener('change', () => { st.v.log = logCb.checked; auxDirty = 2; saveHash(); });
const logLab = el('label.tog', { title: 'logarithmic i: the tail behind a wave and the threshold i_c' }, logCb, el('span', { text: 'log' }));
const valBtn = el('button.btn.small', { text: '▶ 1-D', title: 'planar fronts on the CPU reference stepper for several thresholds i_c; fitted speed vs the shooting value c_{i_c}', onclick: () => runValidation() });
function syncTabs() {
  for (const b of tabs.children) b.classList.toggle('on', b.dataset.k === st.aux);
  logCb.checked = st.v.log;
  ctlHost.replaceChildren(...(st.aux === 'probe' || st.aux === 'slice' ? [logLab] : st.aux === 'speed' ? [valBtn] : []));
  auxDirty = 2;
}
auxHost.append(el('div.bar', {}, tabs, ctlHost), el('div.plotbox', {}, auxCv));
const auxPlot = new Plot(auxCv, { margin: { l: 46, r: 12, t: 8, b: 24 } });
let auxDirty = 2;
new ResizeObserver(() => { auxDirty = 2; }).observe(auxCv);

// ───────── simulation state ─────────
const sim = { k: 0, t: 0, g: null, kin: null, tracker: null, hist: null, replay: null, Tref: 1, Tend: Infinity, recEvery: 1, kRecStep: 1, nextRec: 0, cap: eng.kind === 'gpu' ? 200 : 20, row: null, fps: 0, sps: 0 };
let fieldDirty = true, info = null;
const probe = { t: [], s: [], i: [], r: [], peaks: [], req: null, cur: null, cell: [0, 0] };

function newHist() { return { t: [], s: [], i: [], r: [], rows: [], thumbs: [] }; }

/** Static information for the current parameters: closed forms, threshold wave, time scales. */
function computeInfo() {
  const p = st.p, num = st.num, g = M.grid(p, num), wave = M.thresholdWave(p), Tr = M.refractory(p), tl = M.tail(p);
  const front = st.ic === 'stripe' || st.ic === 'disc';
  const origin = st.ic === 'disc' ? p.L / 2 : 0, cc = wave ? wave.c : M.cStar(p);
  // time scale of the animation: one rotation (≈ 4 T_ref) in a few seconds; fronts: the crossing time
  const Tcyc = Number.isFinite(Tr) ? 4 * Tr : 60 / p.gamma;
  const Tref = front && cc > 0 ? (p.L - origin) / cc : Tcyc;
  const Tend = front && cc > 0 ? 1.15 * Tref + 30 / p.gamma : Infinity;
  const peak = wave ? wave.imax : M.R0(p) > 1 ? 0.3 : p.i0;
  return { g, wave, Tr, tl, origin, c: cc, Tref, Tcyc, Tend, gain: 1 / Math.max(2e-4, 0.85 * peak), level: M.frontLevel(p) };
}

function resetSim() {
  const p = st.p, num = st.num;
  info = computeInfo();
  const g = info.g;
  eng.init(g.n, g.dx);
  eng.setState(M.initialState(p, num, st.ic, st.seed));
  sim.k = 0; sim.t = 0; sim.g = g; sim.kin = M.kinetics(p); sim.replay = null;
  sim.Tref = info.Tref; sim.Tend = info.Tend;
  sim.recEvery = (Number.isFinite(info.Tend) ? info.Tend : 2 * info.Tcyc) / 240; sim.kRecStep = Math.max(1, Math.round(sim.recEvery / g.dt)); sim.nextRec = 0;
  sim.tracker = st.strokes.length ? null : M.tracker(p, num, st.ic);
  sim.trackY = g.n >> 1;
  sim.hist = newHist(); sim.imax = NaN; sim.blown = false;
  for (const r of sim.pending || []) for (const h of [r.sums, r.row, r.trow, r.thumb]) eng.drop(h);
  for (const h of [sim.massReq, cloudReq, probe.req]) eng.drop(h);
  sim.pending = []; sim.massReq = null; cloudReq = null; sim.mass0 = NaN; sim.mass = NaN; sim.row = null;
  Object.assign(probe, { t: [], s: [], i: [], r: [], peaks: [], req: null, cur: null });
  sim.strokeIdx = 0;
  st.strokes.sort((a, b) => a[0] - b[0]);
  applyStrokesAt(0);
  sim.massReq = eng.sumsAsync();
  record();
  requestProbe();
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

function advance(steps) {
  let left = steps;
  while (left > 0) {
    const nextStroke = sim.strokeIdx < st.strokes.length ? st.strokes[sim.strokeIdx][0] : Infinity;
    const nextRec = sim.nextRec * sim.kRecStep + sim.kRecStep;
    const chunk = Math.max(1, Math.min(left, nextStroke - sim.k, nextRec - sim.k));
    eng.step(sim.kin, sim.g.dt, chunk);
    sim.k += chunk; left -= chunk; sim.t = sim.k * sim.g.dt; fieldDirty = true;
    applyStrokesAt(sim.k);
    if (sim.k >= nextRec) { sim.nextRec++; record(); }
  }
}

const probeRow = () => Math.min(sim.g.n - 1, Math.floor(st.py * sim.g.n));
const probeCol = () => Math.min(sim.g.n - 1, Math.floor(st.px * sim.g.n));
function record() {
  const sy = probeRow();
  sim.pending.push({
    t: sim.t, k: sim.k, sy, tracker: sim.tracker,
    sums: eng.sumsAsync(), row: eng.readRowAsync(sy), trow: sim.tracker && sy !== sim.trackY ? eng.readRowAsync(sim.trackY) : null,
    thumb: eng.thumbAsync(THUMB, MODES[st.v.view], info.gain),
  });
}
/** The probe cell and its four neighbours (clamped at the walls, i.e. the Neumann ghost cells). */
function requestProbe() {
  const n = sim.g.n, cx = probeCol(), cy = probeRow(), x0 = Math.max(0, cx - 1), y0 = Math.max(0, cy - 1), x1 = Math.min(n - 1, cx + 1), y1 = Math.min(n - 1, cy + 1);
  probe.req = eng.readRectAsync(x0, y0, x1 - x0 + 1, y1 - y0 + 1);
  Object.assign(probe.req, { t: sim.t, cx, cy, x0, y0, w: x1 - x0 + 1 });
}
function takeProbe(h) {
  const a = h.out, at = (x, y) => 4 * ((y - h.y0) * h.w + (x - h.x0)), n = sim.g.n;
  const c = at(h.cx, h.cy), nb = [at(Math.max(0, h.cx - 1), h.cy), at(Math.min(n - 1, h.cx + 1), h.cy), at(h.cx, Math.max(0, h.cy - 1)), at(h.cx, Math.min(n - 1, h.cy + 1))];
  const lap = [0, 1, 2].map((j) => (nb.reduce((acc, o) => acc + a[o + j], 0) - 4 * a[c + j]) / (sim.g.dx * sim.g.dx));
  const s = a[c], i = a[c + 1], r = a[c + 2], p = st.p;
  probe.cur = { t: h.t, s, i, r, lap, kin: M.cellVelocity(p, s, i, r), dif: [p.Ds * lap[0], p.Di * lap[1], p.Ds * lap[2]] };
  if (h.cx !== probeCol() || h.cy !== probeRow()) return;          // probe moved meanwhile
  const P = probe, m = P.t.length;
  if (m && h.t <= P.t[m - 1]) return;
  P.t.push(h.t); P.s.push(s); P.i.push(i); P.r.push(r);
  // peaks of i: local maxima well above the threshold (period of the waves at this cell)
  if (m >= 2) {
    const a1 = P.i[m - 1], a0 = P.i[m - 2];
    if (a1 > a0 && a1 >= i && a1 > Math.max(3 * p.icut, 0.2 * (info.wave ? info.wave.imax : 0.1))) {
      const tp = P.t[m - 1];
      if (!P.peaks.length || tp - P.peaks[P.peaks.length - 1] > 0.3 * (info.Tr || 1)) P.peaks.push(tp);
    }
  }
  if (P.t.length > MAX_PROBE) for (const k of ['t', 's', 'i', 'r']) P[k].splice(0, P[k].length - MAX_PROBE);
}
function probePeriod() {
  const pk = probe.peaks;
  if (pk.length < 3) return NaN;
  const use = pk.slice(-6), d = [];
  for (let k = 1; k < use.length; k++) d.push(use[k] - use[k - 1]);
  return d.reduce((a, b) => a + b, 0) / d.length;
}
function drain() {
  if (sim.massReq && eng.poll(sim.massReq)) { sim.mass0 = total(sim.massReq.out); sim.massReq = null; panelsDirty = true; }
  while (sim.pending.length) {
    const r = sim.pending[0];
    if (![r.sums, r.row, r.trow, r.thumb].map((h) => !h || eng.poll(h)).every(Boolean)) break;
    sim.pending.shift();
    finalize(r);
  }
  if (probe.req && eng.poll(probe.req)) { takeProbe(probe.req); probe.req = null; updateProbeView(); }
  if (!probe.req && probe.wantT !== sim.t) { probe.wantT = sim.t; requestProbe(); }
  if (cloudReq && eng.poll(cloudReq)) { setCloud(cloudReq.out); cloudReq = null; }
}
function finalize(r) {
  const H = sim.hist, n = sim.g.n, p = st.p, N2 = n * n, sums = r.sums.out, row = r.row.out;
  if (!Number.isFinite(total(sums)) || Math.abs(total(sums)) > 1e3 * N2) sim.blown = true;
  if (r.tracker && r.tracker === sim.tracker) {
    const tRow = (r.trow || r.row).out;
    sim.tracker.push(r.t, tRow);
    if (sim.tracker.ok[sim.tracker.ok.length - 1]) { let m = 0; for (let x = 0; x < n; x++) m = Math.max(m, tRow[4 * x + 1]); sim.imax = m; }
  }
  H.t.push(r.t); H.s.push(sums[0] / N2); H.i.push(sums[1] / N2); H.r.push(sums[2] / N2);
  const sl = new Float32Array(3 * n);
  let m1 = 0, m2 = 0;
  for (let x = 0; x < n; x++) { sl[3 * x] = row[4 * x]; sl[3 * x + 1] = row[4 * x + 1]; sl[3 * x + 2] = row[4 * x + 2]; m1 += row[4 * x + 1]; m2 += row[4 * x + 1] ** 2; }
  sim.rowMean = m1 / n; sim.rowSd = Math.sqrt(Math.max(0, m2 / n - (m1 / n) ** 2));
  H.rows.push(sl); H.thumbs.push(r.thumb.out);
  sim.row = row;
  sim.mass = total(sums);
  if (H.t.length > MAX_REC) decimate(H);
  tsDirty = true; auxDirty = Math.max(auxDirty, 1); panelsDirty = true;
}
function decimate(H) {
  for (const k of ['t', 's', 'i', 'r', 'rows', 'thumbs']) H[k] = H[k].filter((_, j) => j % 2 === 0 || j === H[k].length - 1);
  sim.kRecStep *= 2; sim.nextRec = Math.floor(sim.k / sim.kRecStep);
}

// ───────── replay (scrubber) ─────────
function scrubTo(t) {
  const H = sim.hist;
  if (!H || !H.t.length) return;
  st.playing = false;
  if (t >= sim.t - 1e-9) { goLive(); return; }
  let k = 0; while (k + 1 < H.t.length && H.t[k + 1] <= t) k++;
  sim.replay = k;
  const u = M.units(st.p, st.mode);
  replayBadge.textContent = `replay ${u.nd ? 'τ' : 't'} = ${fmtNum(H.t[k] * u.ts, 4)} · ▶ returns to live`;
  replayBadge.style.display = 'block';
  phase.setPoints(null); updateProbeView(); auxDirty = 2; tsDirty = true;
}
function goLive() { sim.replay = null; replayBadge.style.display = 'none'; updateProbeView(); auxDirty = 2; tsDirty = true; fieldDirty = true; }

// ───────── field overlay: probe, slice, fronts, brush cursor, scale bar, replay picture ─────────
const thumbCv = el('canvas', { width: THUMB, height: THUMB });
let mouse = null, painting = false, lastStamp = null, shiftPick = false;
function drawOverlay() {
  const { w, h, dpr } = fitCanvas(overlay), c = overlay.getContext('2d');
  c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, w, h);
  const H = sim.hist, p = st.p, u = M.units(p, st.mode);
  if (sim.replay != null && H.thumbs[sim.replay]) {
    thumbCv.getContext('2d').putImageData(new ImageData(H.thumbs[sim.replay], THUMB, THUMB), 0, 0);
    c.imageSmoothingEnabled = true; c.drawImage(thumbCv, 0, 0, w, h);
  }
  // slice through the probe
  const n = sim.g.n, ys = h - ((probeRow() + 0.5) / n) * h, xs = ((probeCol() + 0.5) / n) * w;
  c.strokeStyle = 'rgba(255,209,102,0.45)'; c.setLineDash([6, 5]); c.lineWidth = 1;
  c.beginPath(); c.moveTo(0, ys); c.lineTo(w, ys); c.stroke(); c.setLineDash([]);
  // probe cell
  c.strokeStyle = '#05070b'; c.lineWidth = 3.5; c.beginPath(); c.arc(xs, ys, 7, 0, 2 * Math.PI); c.stroke();
  c.strokeStyle = C.traj; c.lineWidth = 1.8; c.beginPath(); c.arc(xs, ys, 7, 0, 2 * Math.PI); c.stroke();
  c.beginPath(); c.moveTo(xs - 12, ys); c.lineTo(xs - 8, ys); c.moveTo(xs + 8, ys); c.lineTo(xs + 12, ys); c.moveTo(xs, ys - 12); c.lineTo(xs, ys - 8); c.moveTo(xs, ys + 8); c.lineTo(xs, ys + 12); c.stroke();
  // first front: measured (yellow) and c_{i_c} t (white)
  if (sim.tracker && sim.replay == null) {
    const tr = sim.tracker, xf = tr.x[tr.x.length - 1], yT = h - ((sim.trackY + 0.5) / n) * h, xTh = tr.origin + info.c * sim.t;
    if (xTh < p.L) { c.strokeStyle = 'rgba(233,238,248,0.85)'; c.lineWidth = 1.5; c.beginPath(); c.moveTo((xTh / p.L) * w, yT - 9); c.lineTo((xTh / p.L) * w, yT + 9); c.stroke(); }
    if (Number.isFinite(xf)) { c.fillStyle = C.traj; c.beginPath(); c.arc((xf / p.L) * w, yT, 3.5, 0, 2 * Math.PI); c.fill(); }
  }
  const unit = u.nd ? 1 / u.ls : 1, span = p.L / unit, nice = niceLen(span / 5), bw = ((nice * unit) / p.L) * w;
  c.fillStyle = 'rgba(5,7,11,0.6)'; c.fillRect(8, h - 26, bw + 16, 20);
  c.fillStyle = '#e9eef8'; c.fillRect(16, h - 12, bw, 2.5);
  c.font = '10.5px Inter, system-ui, sans-serif'; c.textAlign = 'center'; c.fillText(`${fmtNum(nice, 3)} ${u.nd ? 'ℓ_D' : 'km'}`, 16 + bw / 2, h - 16);
  if (mouse && st.tool !== 'probe') {
    c.strokeStyle = st.tool === 'infect' ? C.I : st.tool === 'immunise' ? C.R : '#c8ccd4'; c.lineWidth = 1.2;
    c.beginPath(); c.arc(mouse[0], mouse[1], st.br * w, 0, 2 * Math.PI); c.stroke();
  }
}
function niceLen(x) { const m = 10 ** Math.floor(Math.log10(x)), r = x / m; return (r < 1.5 ? 1 : r < 3.5 ? 2 : r < 7.5 ? 5 : 10) * m; }

const posOf = (e) => { const r = overlay.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top, r.width, r.height]; };
function paintAt(mx, my, w, h, force, pick = st.tool === 'probe') {
  if (pick) {
    st.px = Math.min(0.999, Math.max(0, mx / w)); st.py = Math.min(0.999, Math.max(0, 1 - my / h));
    Object.assign(probe, { t: [], s: [], i: [], r: [], peaks: [], cur: null }); eng.drop(probe.req); probe.req = null; probe.wantT = -1;
    auxDirty = 2; panelsDirty = true; saveHash(); return;
  }
  const fx = +(mx / w).toFixed(4), fy = +(1 - my / h).toFixed(4);
  if (!force && lastStamp && Math.hypot(fx - lastStamp[0], fy - lastStamp[1]) < 0.4 * st.br) return;
  lastStamp = [fx, fy];
  const s = [sim.k, fx, fy, +st.br.toFixed(4), TOOL_ID[st.tool]];
  if (st.strokes.length < MAX_STROKES) { st.strokes.push(s); sim.strokeIdx = st.strokes.length; }
  stamp(s);
  eng.drop(sim.massReq); sim.massReq = eng.sumsAsync();
  if (sim.tracker) { sim.tracker = null; panelsDirty = true; }
  syncSegs();
}
overlay.addEventListener('pointerdown', (e) => {
  if (e.button !== 0) return;
  if (sim.replay != null) goLive();
  painting = true; lastStamp = null; overlay.setPointerCapture(e.pointerId);
  shiftPick = e.shiftKey;
  const [mx, my, w, h] = posOf(e); paintAt(mx, my, w, h, true, shiftPick || st.tool === 'probe');
});
overlay.addEventListener('pointermove', (e) => {
  const [mx, my, w, h] = posOf(e); mouse = [mx, my];
  if (painting) paintAt(mx, my, w, h, false, shiftPick || st.tool === 'probe');
});
overlay.addEventListener('pointerup', () => { if (painting) { painting = false; saveHash(); } });
overlay.addEventListener('pointerleave', () => { mouse = null; });

// ───────── phase plane content ─────────
let cloudIdx = null, cloudReq = null, lastCloud = 0;
function refreshScene() {
  const p = st.p, Y = yMaxPhase;
  phase.setField(M.field(p));
  const ncs = [];
  if (st.v.nc) {
    for (const nc of M.nullclines(p)) ncs.push({ ...nc, polylines: nc.polylines.map((pl) => clipPoly(pl, Y)).filter((pl) => pl.length > 1) });
    ncs.push({ key: 'ic', color: '#8a93a6', label: 'i = i_c', polylines: [[[0, p.icut], [1, p.icut]]] });
  }
  phase.setScene({ nullclines: ncs, sets: [], equilibria: M.equilibria(p).filter((e) => e.i <= Y), overlays: [] });
}
/** Clip a polyline to i ≤ Y (the phase plane shows 0 ≤ i ≤ Y). */
function clipPoly(pl, Y) {
  const out = [];
  for (let k = 0; k < pl.length; k++) {
    const [s, i] = pl[k];
    if (i <= Y) out.push([s, i]);
    else if (k > 0 && pl[k - 1][1] <= Y) { const [s0, i0] = pl[k - 1]; out.push([s0 + ((Y - i0) / (i - i0)) * (s - s0), Y]); break; }
  }
  return out;
}
/** Probe sample shown: live, or the one nearest the replayed time. */
function probeAt() {
  const P = probe;
  if (sim.replay == null || !P.t.length) return P.cur;
  const t = sim.hist.t[sim.replay];
  let k = 0; while (k + 1 < P.t.length && P.t[k + 1] <= t) k++;
  return { t: P.t[k], s: P.s[k], i: P.i[k], r: P.r[k], k };
}
function updateProbeView() {
  const P = probe, cur = probeAt(), paths = [];
  if (!cur) { phase.setPaths([]); phase.head = null; phase.setArrows(null); return; }
  const tNow = cur.t, span = 1.6 * (probePeriod() || info.Tcyc);
  let k0 = P.t.length - 1; while (k0 > 0 && P.t[k0 - 1] >= tNow - span) k0--;
  let k1 = P.t.length - 1; while (k1 > 0 && P.t[k1] > tNow) k1--;
  if (k1 > k0) paths.push({ xs: P.s.slice(k0, k1 + 1), ys: P.i.slice(k0, k1 + 1), color: C.traj, alpha: 0.95, width: 1.8 });
  if (st.v.orbit) {
    // M3 alone from the probe's state (r = 1 − s − i): what the cell would do without diffusion
    const p = st.p, f = M.field(p), o = [0, 0], xs = [cur.s], ys = [cur.i], dt = Math.min(0.5, 0.05 / (p.beta + p.gamma)) * 4;
    let s = cur.s, i = cur.i;
    for (let k = 0; k < 4000 && k * dt < 2.2 * info.Tcyc; k++) {
      f(s, i, o); const a0 = o[0], a1 = o[1]; f(s + 0.5 * dt * a0, i + 0.5 * dt * a1, o);
      s += dt * o[0]; i += dt * o[1];
      if (k % 2 === 0) { xs.push(s); ys.push(i); }
    }
    paths.unshift({ xs, ys, color: C.white, alpha: 0.7, width: 1.3, dash: [5, 4] });
  }
  phase.setPaths(paths);
  phase.setHead(0, cur.s, Math.max(0, cur.i));
  if (cur.kin && sim.replay == null) {
    const tot = [cur.kin[0] + cur.dif[0], cur.kin[1] + cur.dif[1]];
    const px = (v) => Math.hypot(v[0] * phase.Lx, v[1] * phase.Ly) * 26 * phase.hStep;
    const mx = Math.max(px(cur.kin), px(cur.dif), px(tot)), sc = mx > 70 ? 70 / mx : 1;
    phase.setArrows([{ s: cur.s, i: cur.i, v: cur.kin, color: '#fff3c4', scale: sc }, { s: cur.s, i: cur.i, v: [cur.dif[0], cur.dif[1]], color: C.I, scale: sc }, { s: cur.s, i: cur.i, v: tot, color: '#ffffff', scale: sc }]);
  } else phase.setArrows(null);
  auxDirty = Math.max(auxDirty, st.aux === 'probe' ? 1 : 0);
}
function setCloud(cloudBuf) {
  const n = sim.g.n, N2 = n * n, m = Math.min(2600, N2);
  if (cloudBuf.length !== 4 * N2 || !st.v.cloud || sim.replay != null) return;
  if (!cloudIdx || cloudIdx.n !== n) { const rng = new Rng(99); cloudIdx = Int32Array.from({ length: m }, () => Math.floor(rng.uniform() * N2)); cloudIdx.n = n; }
  const xs = new Float64Array(m), ys = new Float64Array(m);
  for (let k = 0; k < m; k++) { const c = cloudIdx[k]; xs[k] = cloudBuf[4 * c]; ys[k] = Math.min(yMaxPhase, Math.max(0, cloudBuf[4 * c + 1])); }
  phase.setPoints({ xs, ys, color: '#9fb4d8', alpha: 0.4, r: 1.6 });
}

// ───────── panels ─────────
let tsDirty = true, panelsDirty = true;
function theorySim() {
  const per = probePeriod();
  return { tracker: sim.tracker, fit: sim.tracker ? sim.tracker.fit() : null, imax: sim.imax, period: per, mean: sim.hist && sim.hist.i.length ? sim.hist.i[sim.hist.i.length - 1] : NaN, sd: sim.rowSd, mass: sim.mass, mass0: sim.mass0 };
}
function renderPanels() {
  panelsDirty = false;
  const p = st.p, u = M.units(p, st.mode);
  renderTheory(cThe.body, M.theory(p, st.mode, theorySim()));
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
  const key = v === 'sir' ? `<div><span class="sw" style="border-color:#3a68b2"></span>s <span class="sw" style="border-color:${C.I};margin-left:6px"></span>i (linear) <span class="sw" style="border-color:${C.R};margin-left:6px"></span>r (immune)</div>`
    : v === 'ilog' ? `<div>${ramp([0, 0.25, 0.5, 0.75, 1].map(heatCss).join(','))} log₁₀ i ∈ [−6, 0]</div>`
      : `<div>${ramp(v === 's' ? '#04060c,#7aa4e6' : '#04060c,#7cc9bd')} ${v} ∈ [0, 1]</div>`;
  return key + `<div><span style="color:${C.traj}">◎</span> probe cell · <span class="sw dash" style="border-color:${C.traj}"></span>its row (slice)</div>` +
    `<div style="color:var(--muted)">phase plane: <span style="color:${C.traj}">—</span> probe orbit · <span style="color:#e9eef8">- -</span> M3 alone from the probe · arrows: <span style="color:#fff3c4">kinetics</span>, <span style="color:${C.I}">${tex('D\\nabla^2')}</span>, <span style="color:#fff">sum</span></div>`;
}
function methodHTML() {
  const g = M.grid(st.p, st.num), u = M.units(st.p, st.mode);
  let s = `<p><b>Scheme.</b> The M5 scheme: cell-centred grid, ${tex(`\\Delta x = L/n = ${fmtNum(g.dx * u.ls, 4)}`)}, 5-point Laplacian with zero-flux ghost cells (clamped indices), forward Euler with ${tex(`\\Delta t = ${fmtNum(g.dt * u.ts, 4)}`)}: ${tex(`\\nu = ${fmtNum(g.nu, 3)}`)} ${g.nu <= 0.25 ? '≤ 1/4 (stable)' : '> 1/4: <b style="color:#ff6b6b">unstable</b>'}, kinetics cap ${tex('(\\beta+\\gamma)\\Delta t \\le 0.05')} ${g.limitedBy === 'kinetics' ? '<b>active</b>' : 'inactive'}. ${tex('\\sum(s+i+r)')} is conserved up to float32 round-off.</p>`;
  s += `<p><b>Threshold.</b> In the update the infection term is ${tex('\\beta s_c i_c')} if ${tex('i_c > i_{\\text{thr}}')} and 0 otherwise, compared in float32 on both engines (so the GPU and the CPU reference branch identically). The front of the thresholded system has a unique speed ${tex('c_{i_c}')}: the code shoots backward from the point where ${tex('i = i_c')} (ahead of it ${tex('i = i_c e^{-\\kappa\\xi}')}, ${tex('D_i\\kappa^2 - c\\kappa - \\gamma = 0')}) with RK4, locating the switch of ${tex('\\mathbf 1_{\\{i>i_c\\}}')} inside each step, and bisects on whether ${tex('i')} ends negative or growing (48 halvings).</p>`;
  s += `<p><b>GPU.</b> ${eng.kind === 'gpu' ? `WebGL2 (${eng.renderer}): ` : 'Unavailable here, so the CPU stepper runs instead. On a GPU: '}two RGBA32F textures, one pass per step. Read back asynchronously: per frame the probe's 3 × 3 cells (state and ${tex('\\Delta_h')}); per record the 16 × 16 block sums, the probe row and a ${THUMB}² thumbnail.</p>`;
  s += `<p><b>Probe.</b> Velocity of the probe cell split as ${tex('\\partial_t(s,i) = f_{M3}(s,i,r) + (D_s\\Delta_h s, D_i\\Delta_h i)')}; its period is the mean spacing of the last peaks of ${tex('i')}.</p>`;
  return s;
}

// ───────── aux plots ─────────
function header(P, items) {
  const c = P.ctx; c.font = '10.5px Inter, system-ui, sans-serif'; c.textBaseline = 'middle'; c.textAlign = 'left';
  let x = P.pl;
  for (const [col, t] of items) { c.fillStyle = col; c.fillText(t, x, 9); x += c.measureText(t).width + 10; }
}
function drawProbe(P) {
  const Pr = probe, u = M.units(st.p, st.mode), lg = st.v.log, n = Pr.t.length;
  const t1 = n ? Pr.t[n - 1] : 0, t0 = Math.max(0, t1 - Math.max(3 * (probePeriod() || info.Tcyc), 1));
  P.set({ yLog: lg, xLabel: u.nd ? 'τ (probe cell)' : 't [d] (probe cell)', yLabel: '', margin: { l: 46, r: 12, t: 20, b: 24 } }).setX(t0 * u.ts, Math.max(t1, t0 + 1) * u.ts).setY(lg ? 1e-8 : 0, lg ? 1.5 : 1.02).begin();
  if (!n) return;
  P.clip();
  let k0 = 0; while (k0 < n - 1 && Pr.t[k0] < t0) k0++;
  const ts = Pr.t.slice(k0).map((t) => t * u.ts), cl = (a) => a.slice(k0).map((v) => (lg ? Math.max(v, 1e-12) : v));
  P.hline(st.p.icut, { color: '#8a93a6', dash: [3, 4], alpha: 0.9 });
  if (!lg) P.hline(1 / M.R0(st.p), { color: C.S, dash: [2, 5], alpha: 0.5 });
  P.line(ts, cl(Pr.s), { color: C.S, width: 1.6 }); P.line(ts, cl(Pr.r), { color: C.R, width: 1.5 }); P.line(ts, cl(Pr.i), { color: C.I, width: 2 });
  for (const tp of Pr.peaks) if (tp >= t0) P.vline(tp * u.ts, { color: C.traj, dash: [2, 3], alpha: 0.5 });
  if (sim.replay != null) { const cur = probeAt(); if (cur) P.vline(cur.t * u.ts, { color: C.traj, dash: null, alpha: 0.8 }); }
  P.unclip();
  const per = probePeriod();
  header(P, [[C.S, '— s'], [C.I, '— i'], [C.R, '— r'], ['#8a93a6', `- - i_c = ${fmtNum(st.p.icut, 2)}`], ...(lg ? [] : [[C.S, '··· s = 1/R₀']]), [C.traj, Number.isFinite(per) ? `| peaks: period ${fmtNum(per * u.ts, 4)} ${u.nd ? '' : 'd'} (T_ref = ${fmtNum(info.Tr * u.ts, 3)})` : '| peaks of i']]);
}
function currentRow() {
  const H = sim.hist;
  if (sim.replay != null) { const a = H.rows[sim.replay], n = a.length / 3, out = new Float32Array(4 * n); for (let x = 0; x < n; x++) { out[4 * x] = a[3 * x]; out[4 * x + 1] = a[3 * x + 1]; out[4 * x + 2] = a[3 * x + 2]; } return out; }
  return sim.row;
}
function drawSlice(P) {
  const row = currentRow(), p = st.p, u = M.units(p, st.mode), n = sim.g.n, dx = sim.g.dx, lg = st.v.log;
  P.set({ yLog: lg, xLabel: u.nd ? 'ξ (row through the probe)' : 'x [km] (row through the probe)', yLabel: '', margin: { l: 46, r: 12, t: 20, b: 24 } }).setX(0, p.L * u.ls).setY(lg ? 1e-8 : 0, lg ? 1.5 : 1.02).begin();
  if (!row) return;
  P.clip();
  const xs = Float64Array.from({ length: n }, (_, k) => (k + 0.5) * dx * u.ls);
  const comp = (j) => Float64Array.from({ length: n }, (_, k) => (lg ? Math.max(row[4 * k + j], 1e-12) : row[4 * k + j]));
  P.hline(p.icut, { color: '#8a93a6', dash: [3, 4], alpha: 0.9 });
  P.line(xs, comp(0), { color: C.S, width: 1.8 }); P.line(xs, comp(2), { color: C.R, width: 1.6 }); P.line(xs, comp(1), { color: C.I, width: 2 });
  const items = [[C.S, '— s'], [C.I, '— i'], [C.R, '— r'], ['#8a93a6', '- - i_c']];
  const sameRow = sim.tracker && probeRow() === sim.trackY;
  if (sameRow && info.wave && sim.replay == null) {
    const xf = frontPosition(row, dx, info.level, 4, 1);
    if (Number.isFinite(xf)) {
      const w = info.wave, shift = xf - w.xiFront, wx = [], wiv = [], wsv = [];
      for (let k = 0; k < w.xi.length; k++) { const x = w.xi[k] + shift; if (x < -5 || x > p.L + 5) continue; wx.push(x * u.ls); wiv.push(lg ? Math.max(w.i[k], 1e-12) : w.i[k]); wsv.push(lg ? Math.max(w.s[k], 1e-12) : w.s[k]); }
      P.line(wx, wsv, { color: '#e6f2ff', dash: [4, 4], width: 1.2, alpha: 0.95 });
      P.line(wx, wiv, { color: '#fff0e6', dash: [4, 4], width: 1.2, alpha: 0.95 });
      items.push(['#f1f4fa', '- - threshold wave (shooting)']);
    }
  }
  P.vline(((probeCol() + 0.5) * dx) * u.ls, { color: C.traj, dash: null, alpha: 0.6 });
  P.unclip();
  header(P, items);
}
function drawSpec(P) {
  const p = st.p, lD = M.lengthScale(p), kMax = 3 / lD, e = M.endemic(p);
  P.set({ xLabel: u0().nd ? '|k| ℓ_D' : '|k| [km⁻¹]', yLabel: 'Re λ(k) / γ', margin: { l: 46, r: 12, t: 22, b: 24 } }).setX(0, kMax * (u0().nd ? lD : 1)).setY(-0.6, 0.15).begin();
  P.hline(0, { color: C.axis, dash: null, alpha: 0.7 });
  if (!(M.R0(p) > 1)) { header(P, [[C.text, 'R₀ ≤ 1: no endemic state']]); return; }
  P.clip();
  const N = 240, ks = [], br = [[], [], []];
  for (let j = 0; j <= N; j++) { const k = (j / N) * kMax, ev = M.symbolEig(p, k); ks.push(k * (u0().nd ? lD : 1)); for (let b = 0; b < 3; b++) br[b].push(ev[b].re / p.gamma); }
  const cols = [C.I, C.S, C.R];
  for (let b = 0; b < 3; b++) P.line(ks, br[b], { color: cols[b], width: b === 0 ? 2 : 1.5 });
  P.unclip();
  const mx = Math.max(...br[0].slice(1));
  header(P, [[C.I, '— Re λ₁'], [C.S, '— Re λ₂'], [C.R, '— Re λ₃'], [mx < 0 ? C.ok : C.bad, mx < 0 ? 'k > 0: all decay' : 'k > 0: UNSTABLE']]);
  const c = P.ctx; c.font = '10.5px Inter, system-ui, sans-serif'; c.fillStyle = C.text; c.textAlign = 'left';
  c.fillText('at (s*, i*, r*): no Turing instability', P.pl + 6, P.pb - 22);
  c.fillText('k = 0: zero mode (s+i+r) + M3 focus', P.pl + 6, P.pb - 8);
}
const u0 = () => M.units(st.p, st.mode);
let valid = null;
function runValidation() {
  // planar first fronts on the CPU reference stepper (1-D, Δx = 0.15/λ*): fitted speed vs c_{i_c} for several i_c
  const base = { ...st.p, Ds: 0 }, out = [];
  for (const ic of [1e-6, 1e-4, 1e-3, 3e-3, 0.01, 0.02, 0.03]) {
    const p = { ...base, icut: ic }, wv = M.thresholdWave(p);
    if (!wv) continue;
    const lam = M.lamStar(p), dx = 0.15 / lam, Lr = 120 / lam, n = Math.round(Lr / dx), num = { n, nu: 0.2 }, g = M.grid({ ...p, L: Lr }, num);
    const rd = new RD2(n, 1, g.dx), init = M.initialState({ ...p, L: Lr }, { n, nu: 0.2 }, 'stripe', 1);
    // 1-D row of the 2-D initial field: take row 0
    for (let x = 0; x < n; x++) { rd.s[x] = init[4 * x]; rd.i[x] = init[4 * x + 1]; rd.r[x] = init[4 * x + 2]; }
    const tr = M.tracker({ ...p, L: Lr }, num, 'stripe'), row = new Float32Array(4 * n), kin = M.kinetics(p), every = Math.max(1, Math.round(1 / (lam * wv.c) / 4 / g.dt));
    for (let k = 1; rd.t < (0.9 * Lr) / wv.c; k++) { rd.step(kin, g.dt); if (k % every === 0) { for (let x = 0; x < n; x++) { row[4 * x] = rd.s[x]; row[4 * x + 1] = rd.i[x]; } tr.push(rd.t, row); } }
    const f = tr.fit();
    if (f) out.push({ ic, c: f.c, pred: wv.c });
  }
  valid = out; auxDirty = 2;
}
function drawSpeed(P) {
  const p = st.p, sc = Math.sqrt(p.Di * p.gamma), cs = M.cStar(p) / sc;
  P.set({ xLog: true, xLabel: 'threshold i_c', yLabel: 'c / √(D_i γ)', margin: { l: 46, r: 12, t: 8, b: 24 } }).setX(1e-8, 0.05).setY(0, Math.max(0.5, 1.15 * cs)).begin();
  if (!(cs > 0)) { header(P, [[C.text, 'R₀s₀ ≤ 1: no front']]); return; }
  P.clip();
  const xs = [], ys = [], bd = [];
  for (let j = 0; j <= 60; j++) { const ic = 10 ** (-8 + (j / 60) * (8 + Math.log10(0.05))), w = M.thresholdWave({ ...p, icut: ic }); xs.push(ic); ys.push(w ? w.c / sc : NaN); bd.push(M.cBD({ ...p, icut: ic }) / sc); }
  P.hline(cs, { color: C.white, dash: [5, 4], alpha: 0.8 });
  P.line(xs, bd, { color: C.S, dash: [3, 3], width: 1.3, alpha: 0.85 });
  P.line(xs.filter((_, k) => Number.isFinite(ys[k])), ys.filter(Number.isFinite), { color: C.traj, width: 2 });
  P.vline(p.icut, { color: C.white, dash: [2, 3], alpha: 0.6 });
  if (valid) for (const v of valid) { P.marker(v.ic, v.pred / sc, { color: C.R, r: 4, style: 'hollow' }); P.marker(v.ic, v.c / sc, { color: C.R, r: 3.2 }); }
  const f = sim.tracker && sim.tracker.fit();
  if (f) P.marker(p.icut, (sim.tracker.d === 2 ? f.c + p.Di * f.invRho : f.c) / sc, { color: C.I, r: 4.5 });
  P.unclip();
  const items = [[C.traj, '— c_{i_c} (shooting)'], [C.white, '- - c* (i_c = 0)'], [C.S, '- - Brunet–Derrida']];
  if (f) items.push([C.I, `● this run${sim.tracker.d === 2 ? ' + D_i⟨1/ρ⟩' : ''}`]);
  if (valid) items.push([C.R, `● 1-D runs, ○ shooting (max ${fmtNum(Math.max(...valid.map((v) => Math.abs(v.c / v.pred - 1))) * 100, 2)} %)`]);
  else items.push([C.text, '▶ 1-D: planar runs (CPU)']);
  legendBox(P, items, { x: P.pl + 6, y: P.pb - 16 * items.length - 6 });
}

// ───────── main loop ─────────
function changed() {
  syncSegs(); simSliders.build(spec.numerics, st.num);
  if (Math.abs(yMaxFor(st.p) - yMaxPhase) > 1e-9) makePhase();
  refreshStatic(); resetSim(); refreshScene(); updateProbeView(); phase.setPoints(null); valid = null; saveHash();
}
let last = performance.now(), fpsN = 0, fpsT = last, stepsN = 0;
function loop(now) {
  const wall = Math.max(0, Math.min(0.05, (now - last) / 1000)); last = now;
  if (st.playing && sim.replay == null) {
    if (sim.t >= sim.Tend) st.playing = false;
    else {
      const rate = (st.speed * sim.Tref) / (Number.isFinite(sim.Tend) ? 16 : 3);   // simulated time per wall second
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
    ({ probe: drawProbe, slice: drawSlice, spec: drawSpec, speed: drawSpeed })[st.aux](auxPlot);
  }
  fpsN++;
  if (now - fpsT > 500) {
    sim.fps = (1000 * fpsN) / (now - fpsT); sim.sps = (1000 * stepsN) / (now - fpsT); fpsN = 0; stepsN = 0; fpsT = now;
    if (eng.kind === 'gpu') { if (sim.fps < 24 && sim.capped) sim.cap = Math.max(4, Math.floor(sim.cap * 0.7)); else if (sim.fps > 45) sim.cap = Math.min(4000, Math.ceil(sim.cap * 1.5)); }
    fieldHud.textContent = `${u.nd ? 'τ' : 't'} = ${fmtNum(sim.t * u.ts, 4)}${u.nd ? '' : ' d'} · ${sim.g.n}² · ${fmtNum(sim.fps, 3)} fps${sim.blown ? ' · BLOW-UP (ν > 1/4?)' : ''}`;
    panelsDirty = true;
  }
  if (panelsDirty) renderPanels();
  requestAnimationFrame(loop);
}
function drawTimeseries(u) {
  const H = sim.hist;
  timeline.setData({
    t: H.t.slice(), tMax: Math.max(Number.isFinite(sim.Tend) ? sim.Tend : 2 * info.Tcyc, sim.t), ts: u.ts, yMax: 1,
    series: [{ name: 's̄', ys: H.s.slice(), color: C.S }, { name: 'ī', ys: H.i.slice(), color: C.I }, { name: 'r̄', ys: H.r.slice(), color: C.R }],
    overlays: [], tLabel: u.nd ? 'τ = γt' : 't [days]', tSym: u.nd ? 'τ' : 't',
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
  while (sim.pending.length || sim.massReq || probe.req) await nextFrame();
  panelsDirty = true;
}
window.__app = { st, sim, M, eng, stateObject, parity, changed, get phase() { return phase; }, timeline, runTo, scrubTo, theorySim, probe, get info() { return info; } };
