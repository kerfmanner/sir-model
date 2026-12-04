// M5 — spatial SIR (Kendall / Källén–Murray): the classic SIR kinetics with random movement,
//   s_t = −βsi + D_s∇²s,   i_t = βsi − γi + D_i∇²i,   r_t = γi + D_s∇²r   on Ω = [0, L]², zero flux on ∂Ω.
// Closed forms: linear spreading speed c* = 2√(D_i(βs₀ − γ)), leading-edge decay λ* = √((βs₀ − γ)/D_i),
// susceptibles behind the front (final-size relation of M1 when D_s = 0), dispersion relation of the
// uniform states, and the travelling-wave profile (shooting along the 1-D unstable manifold).
import spec from '../../params/spatial-sir.json' with { type: 'json' };
import * as M1 from './sir.js';
import { sym, term, texNum, relErr, sumTex, coef, analyze } from './common.js';
import { integrateDP45 } from '../core/ode.js';
import { discreteSpeed, seedState, FrontTracker } from '../core/rd.js';
import { Rng } from '../core/prng.js';

export { spec };
export const kind = 'spatial';
export const IC_KINDS = ['stripe', 'disc', 'sparks', 'none'];

export const R0 = (p) => p.beta / p.gamma;
export const timeScale = (p) => p.gamma;                    // τ = γt
export const lengthScale = (p) => Math.sqrt(p.Di / p.gamma); // ℓ_D: ξ = x/ℓ_D
export function toNondim(p) { return { R0: p.beta / p.gamma, delta: p.Ds / p.Di, ell: p.L / lengthScale(p), s0: p.s0, i0: p.i0 }; }
export function fromNondim(q, p) {
  const lD = lengthScale(p);
  return { ...p, beta: q.R0 * p.gamma, Ds: q.delta * p.Di, L: q.ell * lD, s0: q.s0, i0: q.i0 };
}
/** Seeded cells hold (s₀ − i₀, i₀, 1 − s₀): the seed takes its infectives from the local susceptibles. */
export function constrain(p) { p.i0 = Math.min(p.i0, p.s0); return p; }

/** Kinetic parameters for the steppers (CPU reference js/core/rd.js and the WebGL kernel). */
export const kinetics = (p) => ({ beta: p.beta, gamma: p.gamma, omega: 0, mu: 0, Ds: p.Ds, Di: p.Di });

/**
 * Space–time grid: Δx = L/n and the forward-Euler step Δt = ν Δx²/D_max (diffusion number ν; stable iff ν ≤ 1/4),
 * capped by the kinetics at (β + γ)Δt ≤ 0.05.
 */
export function grid(p, num) {
  const n = num.n, dx = p.L / n, Dm = Math.max(p.Di, p.Ds);
  const dtD = (num.nu * dx * dx) / Dm, dtK = 0.05 / (p.beta + p.gamma), dt = Math.min(dtD, dtK);
  return { n, dx, dt, nu: (Dm * dt) / (dx * dx), dtMax: (dx * dx) / (4 * Dm), limitedBy: dtD <= dtK ? 'diffusion' : 'kinetics' };
}

// ───────── closed forms ─────────
export const growth = (p) => p.beta * p.s0 - p.gamma;                               // r = βs₀ − γ
export const cStar = (p) => (growth(p) > 0 ? 2 * Math.sqrt(p.Di * growth(p)) : 0);   // c* = 2√(D_i r)
export const lamStar = (p) => (growth(p) > 0 ? Math.sqrt(growth(p) / p.Di) : NaN);  // λ* = √(r/D_i)
/** Susceptibles left behind the front for D_s = 0: s₀ − s∞ = ln(s₀/s∞)/R₀ (the M1 final-size relation). */
export const sBehind = (p) => (R0(p) * p.s0 > 1 ? M1.finalSize(R0(p), p.s0, 0) : p.s0);
/** Speed of the discretised leading edge (5-point Laplacian, forward Euler). */
export function cDiscrete(p, num) { const g = grid(p, num); return growth(p) > 0 ? discreteSpeed(growth(p), p.Di, g.dx, g.dt) : 0; }
/** Width of the seeds: 2 % of the domain, at least two cells. */
export const seedWidth = (p, num) => Math.max(p.L / 50, (2 * p.L) / num.n);
/** Level that marks the front: a tenth of the peak prevalence of the well-mixed epidemic from (s₀, 0⁺). */
export const frontLevel = (p) => 0.1 * M1.peak(R0(p), p.s0, 0).imax;

/**
 * Travelling wave (D_s = 0) in ξ = x − ct:  s' = βsi/c,  D_i i'' + c i' + (βs − γ) i = 0,
 * from (s∞, 0, 0) at ξ = −∞ to (s₀, 0, 0) at ξ = +∞. The rest state behind the front has a one-dimensional unstable
 * manifold i ∝ e^{μξ}, D_iμ² + cμ + βs∞ − γ = 0, μ > 0; integrating along it lands on (s₀, 0, 0) because
 * K = s + i − ln(s)/R₀ + (D_i/c) i' is conserved along the wave (dK/dξ = 0) and K(s∞,0,0) = K(s₀,0,0) by the
 * final-size relation. Returns {xi, s, i, q, imax, sInf, xiFront} with ξ = 0 at the peak.
 */
export function waveProfile(p, c = cStar(p)) {
  if (!(growth(p) > 0) || p.Ds > 0) return null;
  const b = p.beta, g = p.gamma, D = p.Di, sInf = sBehind(p);
  const mu = (-c + Math.sqrt(c * c - 4 * D * (b * sInf - g))) / (2 * D), eps = 1e-10;
  const f = (x, y, o) => { o[0] = (b * y[0] * y[1]) / c; o[1] = y[2]; o[2] = (-c * y[2] - (b * y[0] - g) * y[1]) / D; };
  let peaked = false, imax = 0;
  const tr = integrateDP45(f, [sInf + (b * sInf * eps) / (c * mu), eps, mu * eps], {
    tMax: 1e5, rtol: 1e-11, atol: 1e-16, h0: 0.01, hMax: 0.25 / Math.max(mu, lamStar(p)),
    stop: (x, y) => { if (y[1] > imax) imax = y[1]; if (y[2] < 0) peaked = true; return peaked && (y[1] < 1e-7 * imax || y[1] <= 0); },
  });
  const n = tr.n, xi = new Float64Array(n), s = new Float64Array(n), i = new Float64Array(n), q = new Float64Array(n);
  let kMax = 0;
  for (let k = 0; k < n; k++) { xi[k] = tr.t[k]; s[k] = tr.get(k, 0); i[k] = tr.get(k, 1); q[k] = tr.get(k, 2); if (i[k] > i[kMax]) kMax = k; }
  const x0 = xi[kMax];
  for (let k = 0; k < n; k++) xi[k] -= x0;
  const lev = frontLevel(p);
  let xiFront = NaN;
  for (let k = kMax; k < n - 1; k++) if (i[k] >= lev && i[k + 1] < lev) { xiFront = xi[k] + ((i[k] - lev) / (i[k] - i[k + 1])) * (xi[k + 1] - xi[k]); break; }
  return { xi, s, i, q, imax: i[kMax], sInf, c, xiFront, sEnd: s[n - 1] };
}

// ───────── initial data and measurement ─────────

/** RGBA initial field for an initial-condition kind; 'sparks' positions come from the seeded PRNG. */
export function initialState(p, num, ic, seed = 1) {
  return seedState(num.n, p.L, [p.s0, 0, 1 - p.s0], [p.s0 - p.i0, p.i0, 1 - p.s0], ic, { w: seedWidth(p, num), rng: new Rng(seed) });
}
/** Front tracker for the slice through the seed (stripe: planar, d = 1; disc: radial from the centre, d = 2). */
export function tracker(p, num, ic) {
  if (!(growth(p) > 0) || (ic !== 'stripe' && ic !== 'disc')) return null;
  const g = grid(p, num);
  return new FrontTracker({ L: p.L, dx: g.dx, level: frontLevel(p), origin: ic === 'disc' ? p.L / 2 : 0, d: ic === 'disc' ? 2 : 1, lam: lamStar(p), w: seedWidth(p, num) });
}
/**
 * Susceptibles left behind, measured once the epidemic has passed: median of s over the middle third of the slice
 * between the seed and the far wall, once the front has passed it and i < 10⁻³ i_peak there (NaN before). Away from the seed and the wall the
 * front has converged to the travelling wave, whose final state is s∞.
 */
export function sliceBehind(p, num, row, origin, stride = 4) {
  const g = grid(p, num), lev = 1e-3 * M1.peak(R0(p), p.s0, 0).imax, a = origin + (p.L - origin) / 3, b = origin + (2 * (p.L - origin)) / 3;
  const v = [], sMid = (p.s0 + sBehind(p)) / 2;
  for (let k = 0; k < g.n; k++) {
    const x = (k + 0.5) * g.dx;
    if (x < a || x > b) continue;
    if (row[k * stride + 1] >= lev || row[k * stride] > sMid) return NaN;   // epidemic still running there, or not yet arrived
    v.push(row[k * stride]);
  }
  if (v.length < 3) return NaN;
  v.sort((x, y) => x - y);
  return v[v.length >> 1];
}

// ───────── phase plane (local kinetics = M1) ─────────
const local = (p) => ({ beta: p.beta, gamma: p.gamma, s0: p.s0, i0: 0 });
export const field = (p) => M1.field(p);
export const nullclines = (p) => M1.nullclines(p);
export const equilibriumSets = (p) => M1.equilibriumSets(p);
export const overlays = (p) => M1.overlays(local(p));
export function equilibria(p) {
  if (!(growth(p) > 0)) return [];
  const s = sBehind(p);
  return [{ key: 'sinf', s, i: 0, label: '(s_\\infty, 0)', an: analyze(M1.jacobian(p, s, 0)), stability: 'neutral' }];
}

// ───────── equations (KaTeX) ─────────
const B = sym('beta', '\\beta'), G = sym('gamma', '\\gamma'), DI = sym('Di', 'D_i'), DS = sym('Ds', 'D_s'), LL = sym('L', 'L');
const R0s = sym('R0', 'R_0'), DEL = sym('delta', '\\delta'), ELL = sym('ell', '\\ell'), S0 = sym('s0', 's_0'), I0 = sym('i0', 'i_0');
const lap = '\\nabla^2';
const icLine = (s0, i0, r0 = `1 - ${s0}`) => `(s,i,r)\\big|_{t=0} = (${s0},\\, 0,\\, ${r0}) + ${i0}\\,(-1,\\, 1,\\, 0)\\,\\mathbf 1_{\\text{seed}}(x)`;

export function equations(mode) {
  if (mode === 'nondim') {
    const inf = term('inf', ['R0'], `${R0s}\\, s\\, i`), rec = term('rec', [], 'i');
    const ds = (u) => term('diff', ['delta'], `${DEL}\\, ${lap} ${u}`), di = term('diff', [], `${lap} i`);
    return [
      `\\begin{aligned} \\partial_\\tau s &= -${inf} + ${ds('s')} \\\\ \\partial_\\tau i &= ${inf} - ${rec} + ${di} \\\\ \\partial_\\tau r &= ${rec} + ${ds('r')} \\end{aligned}`,
      `\\xi \\in [0, ${ELL}]^2,\\ \\partial_{\\mathbf n}(s,i,r) = 0;\\quad \\tau = ${G}\\, t,\\ \\xi = x/\\ell_D,\\ \\ell_D = \\sqrt{${DI}/${G}}`,
      `${R0s} = ${B}/${G},\\quad ${DEL} = ${DS}/${DI},\\quad ${ELL} = ${LL}/\\ell_D`,
      icLine(S0, I0),
      `\\tilde c^* = 2\\sqrt{${R0s}\\, ${S0} - 1},\\quad \\tilde\\lambda^* = \\tilde c^*/2`,
    ];
  }
  const inf = term('inf', ['beta'], `${B}\\, s\\, i`), rec = term('rec', ['gamma'], `${G}\\, i`);
  const ds = (u) => term('diff', ['Ds'], `${DS}\\, ${lap} ${u}`), di = term('diff', ['Di'], `${DI}\\, ${lap} i`);
  return [
    `\\begin{aligned} \\partial_t s &= -${inf} + ${ds('s')} \\\\ \\partial_t i &= ${inf} - ${rec} + ${di} \\\\ \\partial_t r &= ${rec} + ${ds('r')} \\end{aligned}`,
    `x \\in \\Omega = [0, ${LL}]^2,\\quad \\partial_{\\mathbf n} s = \\partial_{\\mathbf n} i = \\partial_{\\mathbf n} r = 0 \\text{ on } \\partial\\Omega`,
    icLine(S0, I0),
    `c^* = 2\\sqrt{${DI}\\,(${B}\\, ${S0} - ${G})},\\quad \\lambda^* = c^*/2${DI}`,
  ];
}

export function substituted(p, mode) {
  const n = (k, v) => sym(k, texNum(v));
  const ic = icLine(n('s0', p.s0), n('i0', p.i0), texNum(Math.abs(1 - p.s0) < 1e-12 ? 0 : 1 - p.s0));
  if (mode === 'nondim') {
    const q = toNondim(p);
    const inf = term('inf', ['R0'], `${n('R0', q.R0)}\\, s\\, i`), rec = term('rec', [], 'i');
    const ds = (u) => term('diff', ['delta'], coef(q.delta, `${lap} ${u}`, n('delta', q.delta))), di = term('diff', [], `${lap} i`);
    return [`\\begin{aligned} \\partial_\\tau s &= ${sumTex([['-', 1, inf], ['+', q.delta, ds('s')]])} \\\\ \\partial_\\tau i &= ${inf} - ${rec} + ${di} \\\\ \\partial_\\tau r &= ${sumTex([['+', 1, rec], ['+', q.delta, ds('r')]])} \\end{aligned}`,
      `\\xi \\in [0, ${n('ell', q.ell)}]^2,\\quad ` + ic];
  }
  const inf = term('inf', ['beta'], `${n('beta', p.beta)}\\, s\\, i`), rec = term('rec', ['gamma'], `${n('gamma', p.gamma)}\\, i`);
  const ds = (u) => term('diff', ['Ds'], `${n('Ds', p.Ds)}\\, ${lap} ${u}`), di = term('diff', ['Di'], `${n('Di', p.Di)}\\, ${lap} i`);
  return [`\\begin{aligned} \\partial_t s &= ${sumTex([['-', 1, inf], ['+', p.Ds, ds('s')]])} \\\\ \\partial_t i &= ${inf} - ${rec} + ${di} \\\\ \\partial_t r &= ${sumTex([['+', 1, rec], ['+', p.Ds, ds('r')]])} \\end{aligned}`,
    `x \\in [0, ${n('L', p.L)}]^2\\ \\mathrm{km},\\quad ` + ic];
}

// ───────── derived quantities ─────────
/** Display units: times × ts, lengths × ls (dimensionless mode: τ = γt, ξ = x/ℓ_D). */
export function units(p, mode) {
  const nd = mode === 'nondim';
  return { nd, ts: nd ? p.gamma : 1, ls: nd ? 1 / lengthScale(p) : 1, T: nd ? '' : 'days', X: nd ? '' : 'km', V: nd ? '' : 'km/day', iX: nd ? '' : 'km⁻¹', iT: nd ? '' : 'day⁻¹' };
}

export function derived(p, mode, sim, num) {
  const u = units(p, mode), R = R0(p), r = growth(p), c = cStar(p), lam = lamStar(p), g = grid(p, num), nd = u.nd;
  const v = c * u.ls / u.ts;
  const rows = [
    { type: 'heading', text: 'Threshold and front' },
    { tex: nd ? 'R_0' : 'R_0 = \\beta/\\gamma', value: R },
    { tex: 'R_0 s_0', value: R * p.s0, note: R * p.s0 > 1 ? 'a front invades (R₀s₀ > 1)' : 'no invasion: seeds die out locally' },
    { tex: nd ? 'r = R_0 s_0 - 1' : 'r = \\beta s_0 - \\gamma', value: r / u.ts, unit: u.iT, note: 'growth rate at the leading edge' },
  ];
  if (r > 0) {
    const sInf = sBehind(p), wave = p.Ds === 0 ? waveProfile(p) : null;
    rows.push(
      { tex: nd ? '\\tilde c^* = 2\\sqrt{R_0 s_0 - 1}' : 'c^* = 2\\sqrt{D_i r}', value: v, unit: u.V, note: 'minimal wave speed = linear spreading speed (pulled front)' },
      { tex: nd ? '\\tilde\\lambda^* = \\tilde c^*/2' : '\\lambda^* = \\sqrt{r/D_i}', value: lam / u.ls, unit: u.iX, note: 'leading edge i ∝ e^{−λ*(x − c*t)}' },
      { tex: nd ? '\\ell_D = 1' : '\\ell_D = \\sqrt{D_i/\\gamma}', value: lengthScale(p) * u.ls, unit: u.X, note: 'decay length of i across an immune region (s = 0)' },
      { tex: 's_0 - s_\\infty = \\tfrac{1}{R_0}\\ln\\tfrac{s_0}{s_\\infty} \\Rightarrow s_\\infty', value: sInf, note: p.Ds === 0 ? 'left behind the front (D_s = 0: same as well-mixed M1)' : 'D_s > 0: not exact (the front redistributes s)' },
      { tex: 'i_{\\max}^{\\text{wave}}', value: wave ? wave.imax : NaN, note: wave ? `peak of the travelling wave at c* (well-mixed: ${M1.peak(R, p.s0, 0).imax.toFixed(4)})` : 'needs D_s = 0' },
      { tex: 'T_L = L/c^*', value: (p.L / c) * u.ts, unit: u.T, note: 'time for a planar front to cross Ω' },
    );
  }
  rows.push(
    { type: 'heading', text: 'Uniform states (s, 0, 1 − s): Fourier modes' },
    { type: 'formula', tex: nd ? 'e^{ik\\cdot\\xi}:\\ \\lambda_i(k) = R_0 s - 1 - |k|^2,\\ \\lambda_{s,r}(k) = -\\delta |k|^2' : 'e^{ik\\cdot x}:\\ \\lambda_i(k) = \\beta s - \\gamma - D_i |k|^2,\\ \\lambda_{s,r}(k) = -D_s |k|^2' },
    { tex: nd ? 'k_c = \\sqrt{R_0 s_0 - 1}' : 'k_c = \\sqrt{r/D_i}', value: r > 0 ? Math.sqrt(r / p.Di) / u.ls : 0, unit: u.iX, note: r > 0 ? 'unstable band |k| < k_c around (s₀, 0): diffusion never destabilises, it only damps' : 'all modes decay at (s₀, 0)' },
  );
  for (const [lab, s, why] of [['s_0', p.s0, 'kinetic Jacobian (k = 0) ahead of the front'], ['s_\\infty', sBehind(p), 'behind the front: stable to all k']]) {
    if (lab === 's_\\infty' && !(r > 0)) continue;
    const J = M1.jacobian(p, s, 0).map((x) => x / u.ts);
    rows.push({ type: 'jac', tex: `J(${lab}, 0)`, J, an: analyze(J), note: why });
  }
  rows.push(
    { type: 'heading', text: 'Discretisation' },
    { tex: '\\Delta x = L/n', value: g.dx * u.ls, unit: u.X },
    { tex: '\\Delta t', value: g.dt * u.ts, unit: u.T, note: g.limitedBy === 'kinetics' ? 'limited by the kinetics, (β+γ)Δt ≤ 0.05' : 'ν Δx²/D_max' },
    { tex: '\\nu = D_{\\max}\\Delta t/\\Delta x^2', value: g.nu, note: g.nu <= 0.25 ? 'stable: ν ≤ 1/4' : 'UNSTABLE: ν > 1/4 — the checkerboard mode grows' },
  );
  if (r > 0) rows.push({ tex: 'c^*_{\\Delta}', value: cDiscrete(p, num) * u.ls / u.ts, unit: u.V, note: `speed of the discrete leading edge (${((cDiscrete(p, num) / c - 1) * 100).toFixed(2)} % vs c*)` });
  return rows;
}

/**
 * Theory vs simulation. sim = {fit, tracker, sBehind, imax, mass, mass0} from the running simulation (or null).
 */
export function theory(p, mode, sim) {
  const u = units(p, mode), c = cStar(p), rows = [];
  const V = (x) => x * u.ls / u.ts;
  if (growth(p) > 0) {
    const f = sim && sim.fit, tr = sim && sim.tracker;
    rows.push({ tex: 'c^* = 2\\sqrt{D_i(\\beta s_0 - \\gamma)}', pred: V(c), meas: f ? V(f.c) : NaN, note: tr ? `fit of the front on the slice, ${tr.d === 2 ? 'radial' : 'planar'}; a pulled front approaches c* from below` : 'needs a stripe or disc seed' });
    if (f && tr) rows.push({ tex: tr.d === 2 ? 'c^* - \\tfrac{3}{2\\lambda^*}\\tfrac{\\ln(t_b/t_a)}{t_b - t_a} - D_i\\langle 1/\\rho\\rangle' : 'c^* - \\tfrac{3}{2\\lambda^*}\\tfrac{\\ln(t_b/t_a)}{t_b - t_a}', pred: V(tr.predicted(c, f, p.Di)), meas: V(f.c), note: `${tr.d === 2 ? 'log + curvature D_i/ρ' : 'log correction (Bramson)'} over t ∈ [${(f.ta * u.ts).toFixed(1)}, ${(f.tb * u.ts).toFixed(1)}]` });
    if (p.Ds === 0) rows.push({ tex: 's_\\infty', pred: sBehind(p), meas: sim ? sim.sBehind : NaN, note: 'median over the middle third of the slice, once i < 10⁻³ i_peak there' });
    const w = p.Ds === 0 ? waveProfile(p) : null;
    if (w) rows.push({ tex: 'i_{\\max}^{\\text{wave}}', pred: w.imax, meas: sim ? sim.imax : NaN, note: 'peak on the slice vs the c* wave' });
  }
  if (sim && sim.mass0) rows.push({ tex: '\\left|\\textstyle\\sum (s+i+r) / \\sum_0 - 1\\right|', pred: 0, meas: Math.abs(sim.mass / sim.mass0 - 1), abs: true, grade: Math.abs(sim.mass / sim.mass0 - 1) < 1e-5 ? 'good' : 'mid', note: 'zero-flux boundary conserves the total (float32 round-off)' });
  return rows.map((x) => ({ ...x, err: x.abs ? Math.abs(x.meas - x.pred) : relErr(x.meas, x.pred) }));
}
