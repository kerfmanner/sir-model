// M2 — SIR with vital dynamics (birth rate = death rate = μ):
//   ṡ = μ − βsi − μs,  i̇ = βsi − (γ+μ)i,  ṙ = γi − μr.
import spec from '../../params/sir-vital.json' with { type: 'json' };
import * as E from './endemic.js';
import { sym, term, texNum, relErr, analyze } from './common.js';
import { contour } from '../viz/contour.js';

export { spec };
export const kind = 'ode';
export const { rhs, field, jacobian, y0, simulate, stiffness, nullclines, equilibriaAll, endemic, jacEndemic, linearOsc, lyapunov } = E;
export const R0 = E.R0;
export const timeScale = (p) => p.gamma + p.mu;
export const heldText = (p) => `\\gamma + \\mu = ${texNum(p.gamma + p.mu, 4)}`;

export function toNondim(p) { const T = p.gamma + p.mu; return { R0: p.beta / T, eps: p.mu / T, s0: p.s0, i0: p.i0 }; }
export function fromNondim(q, p) { const T = p.gamma + p.mu; return { ...p, beta: q.R0 * T, mu: q.eps * T, gamma: (1 - q.eps) * T, s0: q.s0, i0: q.i0 }; }
export function constrain(p, changed) {
  if (p.s0 + p.i0 > 1) { if (changed === 'i0') p.s0 = 1 - p.i0; else p.i0 = Math.max(1e-9, 1 - p.s0); }
  return p;
}
/** Bifurcation parameter setter: R0 is varied through β at fixed γ, μ. */
export function setParam(p, key, x) { return key === 'R0' ? { ...p, beta: x * (p.gamma + p.mu) } : { ...p, [key]: x }; }

export function equilibria(p) { return E.equilibria(p); }
export const equilibriumSets = () => [];

/** Level sets of the Lyapunov function V = s − s* ln s + i − i* ln i (R0 > 1). */
export function overlays(p) {
  const e = endemic(p);
  if (!(R0(p) > 1)) return [];
  const V = (s, i) => (s <= 0 || i <= 0 || s + i > 1.0005 ? NaN : lyapunov(p, s, i));
  const Vs = lyapunov(p, e.s, e.i);
  return [{
    key: 'V', color: '#d8c9ff',
    curves() {
      const lv = Array.from({ length: 12 }, (_, k) => Vs + 0.0008 * 2.1 ** k);
      return contour(V, { x0: 1e-3, x1: 1, y0: 1e-4, y1: 1, nx: 140, ny: 140 }, lv).map((segs) => segs);
    },
  }];
}

// ───────── equations ─────────
const B = sym('beta', '\\beta'), G = sym('gamma', '\\gamma'), Mu = sym('mu', '\\mu'), R0s = sym('R0', 'R_0'), Ep = sym('eps', '\\varepsilon');
const S0 = sym('s0', 's_0'), I0 = sym('i0', 'i_0');
const ic = (a = S0, b = I0) => `s(0) = ${a},\\quad i(0) = ${b},\\quad r(0) = 1 - s(0) - i(0)`;

export function equations(mode) {
  if (mode === 'nondim') {
    const inf = term('inf', ['R0'], `${R0s}\\, s i`);
    return [
      `\\begin{aligned} s' &= ${term('demo', ['eps'], `${Ep}(1 - s)`)} - ${inf} \\\\ i' &= ${inf} - ${term('rec', [], 'i')} \\\\ r' &= ${term('rec', ['eps'], `(1-${Ep})\\, i`)} - ${term('demo', ['eps'], `${Ep}\\, r`)} \\end{aligned}`,
      `{}' = \\tfrac{d}{d\\tau},\\ \\tau = (${G}+${Mu})\\,t,\\quad ${R0s} = \\tfrac{${B}}{${G}+${Mu}},\\quad ${Ep} = \\tfrac{${Mu}}{${G}+${Mu}}`,
      ic(),
    ];
  }
  const inf = term('inf', ['beta'], `${B}\\, s i`);
  return [
    `\\begin{aligned} \\dot s &= ${term('demo', ['mu'], Mu)} - ${inf} - ${term('demo', ['mu'], `${Mu}\\, s`)} \\\\ \\dot i &= ${inf} - ${term('rec', ['gamma'], `${G}\\, i`)} - ${term('demo', ['mu'], `${Mu}\\, i`)} \\\\ \\dot r &= ${term('rec', ['gamma'], `${G}\\, i`)} - ${term('demo', ['mu'], `${Mu}\\, r`)} \\end{aligned}` +
    `\\qquad s+i+r = 1`,
    ic(),
  ];
}
export function substituted(p, mode) {
  const n = (k, v) => sym(k, texNum(v));
  const icn = `s(0) = ${n('s0', p.s0)},\\quad i(0) = ${n('i0', p.i0)}`;
  if (mode === 'nondim') {
    const q = toNondim(p), inf = term('inf', ['R0'], `${n('R0', q.R0)}\\, s i`);
    return [`\\begin{aligned} s' &= ${term('demo', ['eps'], `${n('eps', q.eps)}(1 - s)`)} - ${inf} \\\\ i' &= ${inf} - ${term('rec', [], 'i')} \\\\ r' &= ${term('rec', ['eps'], `${texNum(1 - q.eps)}\\, i`)} - ${term('demo', ['eps'], `${n('eps', q.eps)}\\, r`)} \\end{aligned}`, icn];
  }
  const inf = term('inf', ['beta'], `${n('beta', p.beta)}\\, s i`);
  return [`\\begin{aligned} \\dot s &= ${term('demo', ['mu'], n('mu', p.mu))} - ${inf} - ${term('demo', ['mu'], `${n('mu', p.mu)}\\, s`)} \\\\ \\dot i &= ${inf} - ${term('rec', ['gamma'], `${n('gamma', p.gamma)}\\, i`)} - ${term('demo', ['mu'], `${n('mu', p.mu)}\\, i`)} \\\\ \\dot r &= ${term('rec', ['gamma'], `${n('gamma', p.gamma)}\\, i`)} - ${term('demo', ['mu'], `${n('mu', p.mu)}\\, r`)} \\end{aligned}`, icn];
}

// ───────── derived quantities ─────────
export function derived(p, mode, sim) {
  const nd = mode === 'nondim', ts = nd ? p.gamma + p.mu : 1, R = R0(p), e = endemic(p), eps = p.mu / (p.gamma + p.mu);
  const u = nd ? '' : 'day⁻¹', tu = nd ? '' : 'days';
  const eqs = equilibriaAll(p);
  const rows = [
    { tex: nd ? 'R_0' : 'R_0 = \\beta/(\\gamma+\\mu)', value: R, note: R > 1 ? 'R₀ > 1: endemic equilibrium exists and attracts' : 'R₀ ≤ 1: disease-free state attracts' },
    { tex: '\\varepsilon = \\mu/(\\gamma+\\mu)', value: eps, note: 'time-scale ratio (infectious period / lifetime)' },
    { tex: '1 - 1/R_0', value: 1 - 1 / R, note: 'herd-immunity threshold' },
    { type: 'heading', text: 'Disease-free equilibrium (1, 0)' },
    { type: 'formula', tex: nd ? 'J_0 = \\begin{bmatrix} -\\varepsilon & -R_0 \\\\ 0 & R_0 - 1 \\end{bmatrix},\\ \\lambda \\in \\{-\\varepsilon,\\ R_0 - 1\\}' : 'J_0 = \\begin{bmatrix} -\\mu & -\\beta \\\\ 0 & \\beta-\\gamma-\\mu \\end{bmatrix},\\ \\lambda \\in \\{-\\mu,\\ (\\gamma+\\mu)(R_0-1)\\}' },
    { type: 'jac', tex: 'J_0', J: eqs[0].J.map((v) => v / ts), an: analyze(eqs[0].J.map((v) => v / ts)) },
    { type: 'heading', text: 'Endemic equilibrium (s*, i*)' },
    { tex: 's^* = 1/R_0', value: e.s },
    { tex: nd ? 'i^* = \\varepsilon(1 - 1/R_0)' : 'i^* = \\mu(R_0 - 1)/\\beta', value: e.i, note: e.exists ? 'in the simplex' : 'negative: not biologically meaningful (R₀ < 1)' },
    { type: 'formula', tex: nd ? 'J^* = \\begin{bmatrix} -\\varepsilon R_0 & -1 \\\\ \\varepsilon(R_0-1) & 0 \\end{bmatrix}' : 'J^* = \\begin{bmatrix} -\\mu R_0 & -(\\gamma+\\mu) \\\\ \\mu(R_0-1) & 0 \\end{bmatrix}' },
  ];
  if (eqs[1]) {
    const J = eqs[1].J.map((v) => v / ts), an = analyze(J);
    rows.push({ type: 'jac', tex: 'J^*', J, an });
    rows.push({ type: 'formula', tex: nd ? '\\tr = -\\varepsilon R_0,\\ \\det = \\varepsilon(R_0-1)' : '\\tr = -\\mu R_0,\\ \\det = \\mu(\\gamma+\\mu)(R_0 - 1)' });
    rows.push({ type: 'formula', tex: nd ? '\\text{spiral} \\iff \\varepsilon R_0^2 < 4(R_0 - 1)' : '\\text{spiral} \\iff \\Delta < 0 \\iff \\mu R_0^2 < 4(\\gamma+\\mu)(R_0-1)', note: an.disc < 0 ? '✓ spiral (Δ < 0)' : 'node (Δ ≥ 0)' });
    if (e.exists && an.l1.im !== 0) {
      rows.push({ tex: 'T = 2\\pi/\\operatorname{Im}\\lambda', value: 2 * Math.PI / Math.abs(an.l1.im), unit: tu, note: 'damped-oscillation period' });
      rows.push({ tex: 'T \\approx 2\\pi/\\sqrt{\\det J^*}', value: 2 * Math.PI / Math.sqrt(an.det), unit: tu });
      rows.push({ tex: '-\\operatorname{Re}\\lambda = -\\tr/2', value: -an.l1.re, unit: u, note: 'decay rate of the oscillation' });
    }
    if (e.exists) {
      const fast = (p.gamma + p.mu) * (R - 1) / ts, slow = Math.min(Math.abs(an.l1.re), Math.abs(an.l2.re));
      rows.push({ tex: '|\\lambda_{\\text{fast}}|/|\\operatorname{Re}\\lambda^*_{\\text{slow}}|', value: fast / slow, note: 'time-scale separation: epidemic growth (γ+μ)(R₀−1) vs. endemic damping' });
      rows.push({ type: 'heading', text: 'Global stability' });
      rows.push({ type: 'formula', tex: 'V = s - s^*\\ln s + i - i^*\\ln i,\\quad \\dot V = -\\mu R_0\\,\\tfrac{(s - s^*)^2}{s} \\le 0', note: 'Lyapunov + LaSalle' });
      rows.push({ type: 'formula', tex: '\\nabla\\cdot\\bigl(\\tfrac{f}{si}\\bigr) = -\\tfrac{\\mu}{s^2 i} < 0', note: 'Dulac (B = 1/(si)): no periodic orbits' });
    }
  }
  return rows;
}

export function theory(p, mode, sim) {
  const m = sim.meas, ts = mode === 'nondim' ? p.gamma + p.mu : 1, R = R0(p);
  const rows = [];
  if (R > 1) {
    const e = endemic(p), lo = linearOsc(p);
    rows.push({ tex: 's(T) \\to s^*', pred: e.s, meas: m.sT });
    rows.push({ tex: 'i(T) \\to i^*', pred: e.i, meas: m.iT });
    if (Number.isFinite(lo.period)) rows.push({ tex: 'T_{\\text{osc}} = 2\\pi/\\operatorname{Im}\\lambda', pred: lo.period * ts, meas: m.period * ts, note: 'zero crossings of i − i*' });
    if (lo.an.disc < 0) rows.push({ tex: '-\\operatorname{Re}\\lambda', pred: lo.decay / ts, meas: m.decay / ts, note: 'amplitude decay' });
    if (Number.isFinite(m.dVmax)) rows.push({ tex: '\\max_t \\Delta V \\le 0', pred: 0, meas: Math.max(0, m.dVmax), abs: true, note: 'Lyapunov' });
  } else {
    rows.push({ tex: 's(T) \\to 1', pred: 1, meas: m.sT });
    rows.push({ tex: 'i(T) \\to 0', pred: 0, meas: m.iT, abs: true });
  }
  rows.push({ tex: '\\max_t |s+i+r-1|', pred: 0, meas: m.consDrift, abs: true, note: 'linear invariant' });
  return rows.map((x) => ({ ...x, err: x.abs ? Math.abs(x.meas - x.pred) : relErr(x.meas, x.pred) }));
}
