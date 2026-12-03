// M1 — Classic SIR in a closed population.
//   ṡ = −βsi,  i̇ = βsi − γi,  ṙ = γi,  s + i + r = 1.
import spec from '../../params/sir.json' with { type: 'json' };
import { sym, term, texNum, integrate, analyze, refineMax, relErr } from './common.js';
import { bisect, newton } from '../core/roots.js';

export { spec };
export const kind = 'ode';
export const vars = ['s', 'i', 'r'];

export const R0 = (p) => p.beta / p.gamma;
export const timeScale = (p) => p.gamma;            // τ = γ t

export function toNondim(p) { return { R0: p.beta / p.gamma, s0: p.s0, i0: p.i0 }; }
export function fromNondim(q, p) { return { ...p, beta: q.R0 * p.gamma, s0: q.s0, i0: q.i0 }; }

/** Keep (s0, i0) inside the simplex s0 + i0 ≤ 1 after `changed` moved. */
export function constrain(p, changed) {
  if (p.s0 + p.i0 > 1) {
    if (changed === 'i0') p.s0 = 1 - p.i0; else p.i0 = Math.max(1e-9, 1 - p.s0);
  }
  return p;
}

export function rhs(p) {
  const { beta, gamma } = p;
  return (t, y, o) => { const inf = beta * y[0] * y[1]; o[0] = -inf; o[1] = inf - gamma * y[1]; o[2] = gamma * y[1]; };
}
/** Planar field on the simplex (r = 1 − s − i eliminated). */
export function field(p) {
  const { beta, gamma } = p;
  return (s, i, o) => { const inf = beta * s * i; o[0] = -inf; o[1] = inf - gamma * i; };
}
export function jacobian(p, s, i) { return [-p.beta * i, -p.beta * s, p.beta * i, p.beta * s - p.gamma]; }
export const y0 = (p) => [p.s0, p.i0, Math.max(0, 1 - p.s0 - p.i0)];

/** First integral H(s, i) = s + i − ln(s)/R₀ (dH/dt = 0 along solutions). */
export function H(p, s, i) { return s + i - Math.log(s) / R0(p); }

/**
 * Final size: s∞ ∈ (0, min(s0, 1/R0)) solving  ln(s0/s∞) = R0 (s0 + i0 − s∞)
 * (reduces to R0(1 − s∞) when r0 = 0). Bisection in u = ln s, then Newton polish.
 */
export function finalSize(R, s0, i0) {
  if (i0 <= 0) {
    if (R * s0 <= 1) return s0;
  }
  const g = (u) => Math.log(s0) - u - R * (s0 + i0 - Math.exp(u));
  const hi = Math.log(Math.min(s0, 1 / R)) - (i0 <= 0 ? 1e-12 : 0);
  let lo = Math.min(hi - 1, -R * (s0 + i0) + Math.log(s0) - 1);
  while (g(lo) <= 0) lo -= 10;
  let u = bisect(g, lo, hi, { tol: 1e-15 });
  u = newton(g, (v) => -1 + R * Math.exp(v), u);
  return Math.exp(u);
}

/** Peak prevalence: at s = 1/R0 if R0 s0 > 1, else at t = 0. */
export function peak(R, s0, i0) {
  if (R * s0 <= 1) return { imax: i0, s: s0, atStart: true };
  return { imax: s0 + i0 - 1 / R - Math.log(R * s0) / R, s: 1 / R, atStart: false };
}

export const growthRate = (p) => p.beta * p.s0 - p.gamma;     // r = βs0 − γ

export function simulate(p, num) {
  const f = rhs(p), beta = p.beta, gamma = p.gamma;
  let imax = p.i0;
  const tMax = num.T > 0 ? num.T : 2e4;
  const stop = (t, y) => {
    if (y[1] > imax) imax = y[1];
    return beta * y[0] < gamma && y[1] < 1e-6 * imax;   // i decreasing and negligible
  };
  const tr = integrate(f, y0(p), num, { tMax, stop });
  return { tr, meas: measure(p, tr) };
}

export function measure(p, tr) {
  const n = tr.n, t = tr.t.subarray(0, n);
  const s = new Float64Array(n), i = new Float64Array(n);
  let kmax = 0, cons = 0, hd = 0;
  const H0 = H(p, tr.get(0, 0), tr.get(0, 1));
  for (let k = 0; k < n; k++) {
    s[k] = tr.get(k, 0); i[k] = tr.get(k, 1);
    if (i[k] > i[kmax]) kmax = k;
    cons = Math.max(cons, Math.abs(s[k] + i[k] + tr.get(k, 2) - 1));
    hd = Math.max(hd, Math.abs(H(p, s[k], i[k]) - H0));
  }
  const pk = refineMax(t, i, kmax);
  const sPeak = tr.at(pk.t)[0];
  // doubling (or halving) time of i, measured directly
  const r = growthRate(p);
  const target = r > 0 ? 2 * p.i0 : p.i0 / 2;
  let tD = NaN;
  for (let k = 1; k < n; k++) {
    if ((r > 0 && i[k] >= target) || (r <= 0 && i[k] <= target)) {
      const w = (target - i[k - 1]) / (i[k] - i[k - 1]);
      tD = t[k - 1] + w * (t[k] - t[k - 1]);
      break;
    }
    if (r > 0 && k > kmax) break;
  }
  // view window: until i < 1e-3 · i_max after the peak
  let tView = t[n - 1];
  for (let k = kmax; k < n; k++) if (i[k] < 1e-3 * pk.y) { tView = t[k]; break; }
  return {
    imax: pk.y, tPeak: pk.t, sPeak, sInf: s[n - 1], tEnd: t[n - 1], tView: Math.max(tView, 1e-6),
    tDouble: tD, consDrift: cons, consRate: cons / Math.max(t[n - 1], 1e-12), Hdrift: hd,
    steps: tr.steps, rejected: tr.rejected,
  };
}

// ───────────────────────── phase-plane objects ─────────────────────────

export function nullclines(p) {
  const R = R0(p), sc = 1 / R;
  const out = [{ key: 'sdot', label: '\\dot s = 0:\\; s = 0 \\text{ or } i = 0', color: 'S', polylines: [[[0, 0], [0, 1]]] }];
  if (sc <= 1) out.push({ key: 'idot', label: '\\dot i = 0:\\; s = 1/R_0', color: 'I', polylines: [[[sc, 0], [sc, 1 - sc]]], labelAt: [sc, Math.min(0.9 * (1 - sc), 0.75)] });
  return out;
}

/** The line of equilibria {i = 0}: transversal eigenvalue βs − γ changes sign at s = 1/R0. */
export function equilibriumSets(p) {
  return [{ from: [0, 0], to: [1, 0], split: Math.min(1, 1 / R0(p)), stableBelow: true, label: '\\{i = 0\\}' }];
}

export function equilibria(p, sim) {
  const out = [];
  if (sim) {
    const sInf = sim.meas.sInf;
    out.push({ key: 'sinf', s: sInf, i: 0, label: '(s_\\infty, 0)', ...eqInfo(p, sInf) });
  }
  return out;
}

function eqInfo(p, s) {
  const a = analyze(jacobian(p, s, 0));
  return { an: a, stability: 'neutral' };
}

/** Level curves of H, explicitly: i = c − s + ln(s)/R0. */
export function overlays(p) {
  const R = R0(p);
  return [{
    key: 'H', label: 'level sets of H(s,i) = s + i - \\tfrac{1}{R_0}\\ln s',
    curves() {
      const cMin = R >= 1 ? 1 / R + Math.log(R) / R : 1;
      const levels = [];
      const K1 = 7, K2 = 11;
      if (R > 1) for (let k = 1; k <= K1; k++) levels.push(cMin + (1 - cMin) * (k / K1) ** 1.6);
      for (let k = 0; k < K2; k++) levels.push(1 - Math.log((k + 0.5) / K2) / R);
      return levels.map((c) => levelCurve(R, c));
    },
    through(s, i) { return levelCurve(R, s + i - Math.log(s) / R); },
  }];
}

let sGrid = null;
function levelCurve(R, c) {
  if (!sGrid) {
    const a = [];
    for (let k = 0; k <= 80; k++) a.push(10 ** (-8 + 5 * k / 80));
    for (let k = 1; k <= 500; k++) a.push(1e-3 + (1 - 1e-3) * k / 500);
    sGrid = a;
  }
  const segs = []; let cur = [];
  for (const s of sGrid) {
    const i = c - s + Math.log(s) / R;
    if (i >= 0 && s + i <= 1 + 1e-12) cur.push([s, i]);
    else if (cur.length) { segs.push(cur); cur = []; }
  }
  if (cur.length) segs.push(cur);
  return segs;
}

// ───────────────────────── equations (KaTeX) ─────────────────────────

const B = sym('beta', '\\beta'), G = sym('gamma', '\\gamma'), R0s = sym('R0', 'R_0');
const S0 = sym('s0', 's_0'), I0 = sym('i0', 'i_0');

export function equations(mode) {
  if (mode === 'nondim') {
    const inf = term('inf', ['R0'], `${R0s}\\, s\\, i`), rec = term('rec', [], 'i');
    return [
      `\\begin{aligned} s' &= -${inf} \\\\ i' &= ${inf} - ${rec} \\\\ r' &= ${rec} \\end{aligned}` +
      `\\qquad \\begin{aligned} &{}' = \\tfrac{d}{d\\tau},\\; \\tau = ${G}\\, t \\\\ &${R0s} = ${B}/${G} \\\\ &s+i+r = 1 \\end{aligned}`,
      `s(0) = ${S0},\\quad i(0) = ${I0},\\quad r(0) = 1 - ${S0} - ${I0}`,
    ];
  }
  const inf = term('inf', ['beta'], `${B}\\, s\\, i`), rec = term('rec', ['gamma'], `${G}\\, i`);
  return [
    `\\begin{aligned} \\dot s &= -${inf} \\\\ \\dot i &= ${inf} - ${rec} \\\\ \\dot r &= ${rec} \\end{aligned}` +
    `\\qquad s+i+r = 1`,
    `s(0) = ${S0},\\quad i(0) = ${I0},\\quad r(0) = 1 - ${S0} - ${I0}`,
  ];
}

export function substituted(p, mode) {
  const n = (k, v) => sym(k, texNum(v));
  const r0 = 1 - p.s0 - p.i0;
  const ic = `s(0) = ${n('s0', p.s0)},\\quad i(0) = ${n('i0', p.i0)},\\quad r(0) = ${texNum(Math.abs(r0) < 1e-12 ? 0 : r0)}`;
  if (mode === 'nondim') {
    const inf = term('inf', ['R0'], `${n('R0', R0(p))}\\, s\\, i`), rec = term('rec', [], 'i');
    return [`\\begin{aligned} s' &= -${inf} \\\\ i' &= ${inf} - ${rec} \\\\ r' &= ${rec} \\end{aligned}`, ic];
  }
  const inf = term('inf', ['beta'], `${n('beta', p.beta)}\\, s\\, i`), rec = term('rec', ['gamma'], `${n('gamma', p.gamma)}\\, i`);
  return [`\\begin{aligned} \\dot s &= -${inf} \\\\ \\dot i &= ${inf} - ${rec} \\\\ \\dot r &= ${rec} \\end{aligned}`, ic];
}

// ───────────────────────── derived quantities ─────────────────────────

/** Rows for the "Derived quantities" box. Rates are shown per unit of the active time variable. */
export function derived(p, mode, sim) {
  const R = R0(p), nd = mode === 'nondim', ts = nd ? p.gamma : 1;
  const tu = nd ? '\\tau' : 't';
  const r = growthRate(p) / ts;
  const pk = peak(R, p.s0, p.i0), sInf = finalSize(R, p.s0, p.i0);
  const rows = [
    { tex: `R_0 = ${nd ? '' : '\\beta/\\gamma = '}`, value: R },
    { tex: 'R_0 s_0', value: R * p.s0, note: R * p.s0 > 1 ? 'epidemic grows (R₀s₀ > 1)' : 'no growth (R₀s₀ ≤ 1)' },
    { tex: '1 - 1/R_0', value: 1 - 1 / R, note: 'herd-immunity threshold' },
    { tex: nd ? 'r = R_0 s_0 - 1' : 'r = \\beta s_0 - \\gamma', value: r, unit: nd ? '' : 'day⁻¹', note: 'early growth rate' },
    r > 0 ? { tex: 'T_2 = \\ln 2 / r', value: Math.log(2) / r, unit: nd ? '' : 'days', note: 'doubling time' }
      : { tex: 'T_{1/2} = \\ln 2 / |r|', value: Math.log(2) / Math.abs(r), unit: nd ? '' : 'days', note: 'halving time' },
    { tex: pk.atStart ? 'i_{\\max} = i_0' : 'i_{\\max} = s_0 + i_0 - \\tfrac{1}{R_0} - \\tfrac{1}{R_0}\\ln(R_0 s_0)', value: pk.imax },
    { tex: '\\ln\\tfrac{s_0}{s_\\infty} = R_0(s_0 + i_0 - s_\\infty) \\Rightarrow s_\\infty', value: sInf },
    { tex: '1 - s_\\infty', value: 1 - sInf, note: 'attack rate' },
    { tex: 'H_0 = s_0 + i_0 - \\tfrac{1}{R_0}\\ln s_0', value: H(p, p.s0, p.i0), note: 'conserved value' },
    { type: 'heading', text: 'Equilibria: the line {i = 0}' },
    { tex: `J(s,0) = \\begin{bmatrix} 0 & -${nd ? 'R_0' : '\\beta'} s \\\\ 0 & ${nd ? 'R_0 s - 1' : '\\beta s - \\gamma'} \\end{bmatrix},\\; \\lambda \\in \\{0,\\, ${nd ? 'R_0 s - 1' : '\\beta s - \\gamma'}\\}`, type: 'formula' },
    { tex: 's < 1/R_0', type: 'formula', note: 'transversally attracting (λ₂ < 0)' },
  ];
  for (const [lab, s, why] of [['s_0', p.s0, 'governs early growth'], ['s_\\infty', sInf, 'limit point of the orbit']]) {
    const J = jacobian(p, s, 0).map((v) => v / ts);
    rows.push({ type: 'jac', tex: `J(${lab}, 0)`, J, an: analyze(J), note: why });
  }
  return rows;
}

/** Rows for "Theory vs. simulation". */
export function theory(p, mode, sim) {
  const R = R0(p), m = sim.meas, ts = mode === 'nondim' ? p.gamma : 1;
  const pk = peak(R, p.s0, p.i0), sInf = finalSize(R, p.s0, p.i0), r = growthRate(p);
  const rows = [
    { tex: 'i_{\\max}', pred: pk.imax, meas: m.imax },
    { tex: 's(t_{\\text{peak}}) = 1/R_0', pred: pk.s, meas: m.sPeak, skip: pk.atStart },
    { tex: 's_\\infty', pred: sInf, meas: m.sInf },
    { tex: '1 - s_\\infty', pred: 1 - sInf, meas: 1 - m.sInf },
    { tex: r > 0 ? 'T_2 \\approx \\ln 2/r' : 'T_{1/2} \\approx \\ln 2/|r|', pred: Math.log(2) / Math.abs(r) * ts, meas: m.tDouble * ts, note: 'linearisation' },
    { tex: '\\max_t |H - H_0|', pred: 0, meas: m.Hdrift, abs: true, note: 'first-integral drift' },
    { tex: '\\max_t |s+i+r-1|', pred: 0, meas: m.consDrift, abs: true, note: 'linear invariant' },
  ];
  return rows.filter((x) => !x.skip).map((x) => ({ ...x, err: x.abs ? Math.abs(x.meas - x.pred) : relErr(x.meas, x.pred) }));
}

/** Largest |λ| of J along the orbit (for the RK4 stability readout). */
export function stiffness(p, sim) {
  const tr = sim.tr; let lm = 0;
  const stride = Math.max(1, Math.floor(tr.n / 200));
  for (let k = 0; k < tr.n; k += stride) {
    const a = analyze(jacobian(p, tr.get(k, 0), tr.get(k, 1)));
    lm = Math.max(lm, Math.hypot(a.l1.re, a.l1.im), Math.hypot(a.l2.re, a.l2.im));
  }
  return lm;
}
