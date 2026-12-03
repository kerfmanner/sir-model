// M3 — SIRS: waning immunity (rate ω), optionally with vital dynamics (μ):
//   ṡ = μ − βsi − μs + ωr,  i̇ = βsi − (γ+μ)i,  ṙ = γi − (ω+μ)r.
import spec from '../../params/sirs.json' with { type: 'json' };
import * as E from './endemic.js';
import * as M1 from './sir.js';
import { sym, term, texNum, relErr, analyze, sumTex, coef } from './common.js';

export { spec };
export const kind = 'ode';
export const { rhs, field, jacobian, y0, simulate, stiffness, nullclines, equilibriaAll, endemic, jacEndemic, linearOsc } = E;
export const R0 = E.R0;
export const timeScale = (p) => p.gamma + p.mu;
export const heldText = (p) => `\\gamma + \\mu = ${texNum(p.gamma + p.mu, 4)}`;

export function toNondim(p) { const T = p.gamma + p.mu; return { R0: p.beta / T, w: p.omega / T, eps: p.mu / T, s0: p.s0, i0: p.i0 }; }
export function fromNondim(q, p) { const T = p.gamma + p.mu; return { ...p, beta: q.R0 * T, omega: q.w * T, mu: q.eps * T, gamma: (1 - q.eps) * T, s0: q.s0, i0: q.i0 }; }
export function constrain(p, changed) {
  if (p.s0 + p.i0 > 1) { if (changed === 'i0') p.s0 = 1 - p.i0; else p.i0 = Math.max(1e-9, 1 - p.s0); }
  return p;
}
export function setParam(p, key, x) { return key === 'R0' ? { ...p, beta: x * (p.gamma + p.mu) } : { ...p, [key]: x }; }
export function equilibria(p) { return E.equilibria(p); }
export const equilibriumSets = () => [];

/** Reference overlay: orbits of M1 (ω = μ = 0), level sets of H = s + i − ln(s)/(β/γ). */
export function overlays(p) {
  const ov = M1.overlays({ beta: p.beta, gamma: p.gamma })[0];
  return [{ key: 'H', color: '#9fb4d8', curves: () => ov.curves() }];
}

// ───────── equations ─────────
const B = sym('beta', '\\beta'), G = sym('gamma', '\\gamma'), W = sym('omega', '\\omega'), Mu = sym('mu', '\\mu');
const R0s = sym('R0', 'R_0'), Wh = sym('w', '\\hat\\omega'), Ep = sym('eps', '\\varepsilon');
const S0 = sym('s0', 's_0'), I0 = sym('i0', 'i_0');

export function equations(mode) {
  const ic = `s(0) = ${S0},\\quad i(0) = ${I0},\\quad r(0) = 1 - s(0) - i(0)`;
  if (mode === 'nondim') {
    const inf = term('inf', ['R0'], `${R0s}\\, s i`);
    return [
      `\\begin{aligned} s' &= ${term('demo', ['eps'], `${Ep}(1 - s)`)} - ${inf} + ${term('wan', ['w'], `${Wh}\\, r`)} \\\\ i' &= ${inf} - ${term('rec', [], 'i')} \\\\ r' &= ${term('rec', ['eps'], `(1-${Ep})\\, i`)} - ${term('wan', ['w'], `${Wh}\\, r`)} - ${term('demo', ['eps'], `${Ep}\\, r`)} \\end{aligned}`,
      `{}' = \\tfrac{d}{d\\tau},\\ \\tau = (${G}+${Mu})\\,t,\\quad ${R0s} = \\tfrac{${B}}{${G}+${Mu}},\\quad ${Wh} = \\tfrac{${W}}{${G}+${Mu}},\\quad ${Ep} = \\tfrac{${Mu}}{${G}+${Mu}}`,
      ic,
    ];
  }
  const inf = term('inf', ['beta'], `${B}\\, s i`), rec = term('rec', ['gamma'], `${G}\\, i`), wan = term('wan', ['omega'], `${W}\\, r`);
  return [
    `\\begin{aligned} \\dot s &= ${term('demo', ['mu'], `${Mu}(1 - s)`)} - ${inf} + ${wan} \\\\ \\dot i &= ${inf} - ${rec} - ${term('demo', ['mu'], `${Mu}\\, i`)} \\\\ \\dot r &= ${rec} - ${wan} - ${term('demo', ['mu'], `${Mu}\\, r`)} \\end{aligned}\\qquad s+i+r = 1`,
    ic,
  ];
}
export function substituted(p, mode) {
  const n = (k, v) => sym(k, texNum(v));
  const icn = `s(0) = ${n('s0', p.s0)},\\quad i(0) = ${n('i0', p.i0)}`;
  const sys = (d, S, I, Rr) => `\\begin{aligned} ${d('s')} &= ${sumTex(S)} \\\\ ${d('i')} &= ${sumTex(I)} \\\\ ${d('r')} &= ${sumTex(Rr)} \\end{aligned}`;
  if (mode === 'nondim') {
    const q = toNondim(p), inf = term('inf', ['R0'], `${n('R0', q.R0)}\\, s i`), wan = term('wan', ['w'], `${n('w', q.w)}\\, r`);
    return [sys((v) => `${v}'`, [['+', q.eps, term('demo', ['eps'], `${n('eps', q.eps)}(1 - s)`)], ['-', q.R0, inf], ['+', q.w, wan]],
      [['+', q.R0, inf], ['-', 1, term('rec', [], 'i')]],
      [['+', 1 - q.eps, term('rec', ['eps'], coef(1 - q.eps, 'i'))], ['-', q.w, wan], ['-', q.eps, term('demo', ['eps'], `${n('eps', q.eps)}\\, r`)]]), icn];
  }
  const inf = term('inf', ['beta'], `${n('beta', p.beta)}\\, s i`), rec = term('rec', ['gamma'], `${n('gamma', p.gamma)}\\, i`), wan = term('wan', ['omega'], `${n('omega', p.omega)}\\, r`);
  const dm = (x) => term('demo', ['mu'], `${n('mu', p.mu)}${x}`);
  return [sys((v) => `\\dot ${v}`, [['+', p.mu, dm('(1 - s)')], ['-', p.beta, inf], ['+', p.omega, wan]],
    [['+', p.beta, inf], ['-', p.gamma, rec], ['-', p.mu, dm('\\, i')]],
    [['+', p.gamma, rec], ['-', p.omega, wan], ['-', p.mu, dm('\\, r')]]), icn];
}

// ───────── derived quantities ─────────
export function derived(p, mode, sim) {
  const nd = mode === 'nondim', ts = nd ? p.gamma + p.mu : 1, R = R0(p), e = endemic(p);
  const tu = nd ? '' : 'days', u = nd ? '' : 'day⁻¹';
  const eqs = equilibriaAll(p);
  // formulas in the active parameterisation: dimensional (β, γ, ω, μ) or dimensionless (R₀, ω̂, ε)
  const F = nd ? {
    dfe: '\\lambda \\in \\{-(\\varepsilon+\\hat\\omega),\\ R_0 - 1\\}',
    istar: p.mu ? 'i^* = \\tfrac{(\\hat\\omega+\\varepsilon)(1 - 1/R_0)}{1 + \\hat\\omega}' : 'i^* = \\tfrac{\\hat\\omega(1 - 1/R_0)}{1 + \\hat\\omega}',
    rstar: 'r^* = (1-\\varepsilon)\\, i^*/(\\hat\\omega+\\varepsilon)',
    J: 'J^* = \\begin{bmatrix} -(\\varepsilon+\\hat\\omega+R_0 i^*) & -(1+\\hat\\omega) \\\\ R_0 i^* & 0 \\end{bmatrix}',
    trdet: p.mu ? '\\tr = -(\\varepsilon+\\hat\\omega+R_0 i^*),\\ \\det = R_0 i^*(1+\\hat\\omega)' : '\\tr = -\\tfrac{\\hat\\omega(\\hat\\omega+R_0)}{1+\\hat\\omega},\\ \\det = \\hat\\omega(R_0-1)',
    lim: '\\hat\\omega,\\varepsilon \\to 0:\\ (s^*,i^*) \\to (1/R_0, 0),\\ J^* \\to \\begin{bmatrix} 0 & -1 \\\\ 0 & 0\\end{bmatrix}',
    zeta: '\\zeta \\sim \\tfrac{R_0}{2}\\sqrt{\\tfrac{\\hat\\omega}{R_0-1}} \\to 0 \\ (\\hat\\omega\\to0,\\ \\varepsilon = 0)', zetaNote: 'weaker damping, longer period 2π/√(ω̂(R₀−1))',
    dulac: '\\nabla\\cdot\\bigl(\\tfrac{f}{i}\\bigr) = -R_0 - \\tfrac{\\varepsilon+\\hat\\omega}{i} < 0',
  } : {
    dfe: '\\lambda \\in \\{-(\\mu+\\omega),\\ (\\gamma+\\mu)(R_0 - 1)\\}',
    istar: p.mu ? 'i^* = \\tfrac{(\\omega+\\mu)(1 - 1/R_0)}{\\omega + \\mu + \\gamma}' : 'i^* = \\tfrac{\\omega(1 - 1/R_0)}{\\omega + \\gamma}',
    rstar: 'r^* = \\gamma i^*/(\\omega+\\mu)',
    J: 'J^* = \\begin{bmatrix} -(\\mu+\\omega+\\beta i^*) & -(\\gamma+\\mu+\\omega) \\\\ \\beta i^* & 0 \\end{bmatrix}',
    trdet: p.mu ? '\\tr = -(\\mu+\\omega+\\beta i^*),\\ \\det = \\beta i^*(\\gamma+\\mu+\\omega)' : '\\tr = -\\tfrac{\\omega(\\omega+\\beta)}{\\omega+\\gamma},\\ \\det = \\omega(\\beta-\\gamma)',
    lim: '\\omega,\\mu \\to 0:\\ (s^*,i^*) \\to (1/R_0, 0),\\ J^* \\to \\begin{bmatrix} 0 & -\\gamma \\\\ 0 & 0\\end{bmatrix}',
    zeta: '\\zeta \\sim \\tfrac{\\beta}{2\\gamma}\\sqrt{\\tfrac{\\omega}{\\beta-\\gamma}} \\to 0 \\ (\\omega\\to0,\\ \\mu = 0)', zetaNote: 'weaker damping, longer period 2π/√(ω(β−γ))',
    dulac: '\\nabla\\cdot\\bigl(\\tfrac{f}{i}\\bigr) = -\\beta - \\tfrac{\\mu+\\omega}{i} < 0',
  };
  const rows = [
    { tex: nd ? 'R_0' : 'R_0 = \\beta/(\\gamma+\\mu)', value: R, note: R > 1 ? 'endemic equilibrium exists and attracts' : 'disease-free state attracts' },
    { tex: nd ? '\\hat\\omega' : '1/\\omega', value: nd ? p.omega / ts : 1 / p.omega, unit: nd ? '' : 'days', note: nd ? 'waning rate in units of γ+μ' : 'mean duration of immunity' },
    { type: 'heading', text: 'Disease-free equilibrium (1, 0)' },
    { type: 'formula', tex: F.dfe },
    { type: 'jac', tex: 'J_0', J: eqs[0].J.map((v) => v / ts), an: analyze(eqs[0].J.map((v) => v / ts)) },
    { type: 'heading', text: 'Endemic equilibrium (s*, i*)' },
    { tex: 's^* = 1/R_0', value: e.s },
    { tex: F.istar, value: e.i, note: e.exists ? '' : 'negative: not biologically meaningful (R₀ < 1)' },
    { tex: F.rstar, value: e.r },
    { type: 'formula', tex: F.J },
  ];
  if (eqs[1]) {
    const J = eqs[1].J.map((v) => v / ts), an = analyze(J), lo = linearOsc(p);
    rows.push({ type: 'jac', tex: 'J^*', J, an });
    rows.push({ type: 'formula', tex: F.trdet });
    if (e.exists) rows.push({ tex: '\\zeta = -\\tr/(2\\sqrt{\\det})', value: lo.zeta, note: lo.zeta < 1 ? 'damping ratio < 1: spiral' : 'damping ratio ≥ 1: node' });
    if (e.exists && an.l1.im !== 0) {
      rows.push({ tex: 'T = 2\\pi/\\operatorname{Im}\\lambda', value: 2 * Math.PI / Math.abs(an.l1.im), unit: tu });
      rows.push({ tex: '-\\operatorname{Re}\\lambda', value: -an.l1.re, unit: u, note: 'amplitude decay rate' });
    }
    if (!e.exists) return rows;
    rows.push({ type: 'heading', text: 'Limits and global behaviour' });
    rows.push({ type: 'formula', tex: F.lim, note: 'nilpotent: the degenerate point of M1’s equilibrium line' });
    rows.push({ type: 'formula', tex: F.zeta, note: F.zetaNote });
    rows.push({ type: 'formula', tex: F.dulac, note: 'Dulac (B = 1/i): no periodic orbits in the interior' });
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
  } else {
    rows.push({ tex: 's(T) \\to 1', pred: 1, meas: m.sT });
    rows.push({ tex: 'i(T) \\to 0', pred: 0, meas: m.iT, abs: true });
  }
  rows.push({ tex: '\\max_t |s+i+r-1|', pred: 0, meas: m.consDrift, abs: true, note: 'linear invariant' });
  return rows.map((x) => ({ ...x, err: x.abs ? Math.abs(x.meas - x.pred) : relErr(x.meas, x.pred) }));
}
