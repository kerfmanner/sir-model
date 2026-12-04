// M7 — lattice SIR(S): a probabilistic cellular automaton on an n × n torus with synchronous updates,
//   S → I with probability 1 − (1 − p)^k   (k = infected neighbours among z: von Neumann z = 4, Moore z = 8),
//   I → R with probability q,   R → S with probability w   (w = 0: SIR).
// Three non-spatial references, in decreasing faithfulness to the update rule:
//   · the well-mixed chain: the same probabilities, but each step every cell draws its z neighbours at random
//     (S_{k+1} = S_k − Bin(S_k, 1 − (1 − p I_k/N)^z) + Bin(R_k, w), …): no space, finite N;
//   · the mean-field map, its N → ∞ limit:  s' = s(1 − p i)^z + w r,  i' = s(1 − (1 − p i)^z) + (1 − q)i,  r' = qi + (1 − w)r;
//   · the ODE limit for small p, q, w with β = zp/Δt, γ = −ln(1 − q)/Δt, ω = −ln(1 − w)/Δt (the M3 equations).
// And one that keeps the leading spatial correlation: the pair approximation (continuous time, per-pair hazard
// τ = −ln(1 − p)/Δt, closure [ABC] ≈ (z−1)/z · [AB][BC]/[B] with a clustering correction for Moore, normalised).
// The lattice is slower and smaller than mean field because infection depletes its own neighbourhood: C_SI < 1.
import spec from '../../params/lattice.json' with { type: 'json' };
import * as M1 from './sir.js';
import * as E from './endemic.js';
import { Rng } from '../core/prng.js';
import { integrateRK4 } from '../core/ode.js';
import { sym, term, texNum, relErr, analyze, fmtNum } from './common.js';

export { spec };
export const kind = 'lattice';
export const IC_KINDS = ['random', 'seed'];
/** Bond-percolation thresholds: square lattice 1/2 (Kesten 1980); square lattice with NN + NNN bonds 0.2504 (numerical). */
export const BOND_PC = { 4: 0.5, 8: 0.2504 };
/** Site-percolation thresholds: square lattice 0.5927; Moore (matching lattice) 1 − 0.5927. */
export const SITE_PC = { 4: 0.592746, 8: 0.407254 };
/** Clustering φ of the neighbourhood: fraction of neighbour pairs that are themselves neighbours. */
export const PHI = { 4: 0, 8: 3 / 7 };

export const R0 = (p) => (p.z * p.p) / p.q;                 // mean-field map: zp infections per step, 1/q steps
export const timeScale = (p) => 1 / p.dt;                    // dimensionless time: k = t/Δt (steps)
export function toNondim(p) { return { R0: R0(p), q: p.q, w: p.w, z: p.z, i0: p.i0, r0: p.r0 }; }
export function fromNondim(x, p) { return { ...p, p: Math.min(1, (x.R0 * x.q) / x.z), q: x.q, w: x.w, z: x.z, i0: x.i0, r0: x.r0 }; }
export function constrain(p) {
  p.z = p.z >= 6 ? 8 : 4;
  p.r0 = Math.max(0, Math.min(p.r0, 0.99 - p.i0));
  return p;
}
const s0Of = (p) => Math.max(0, 1 - p.i0 - p.r0);

/** Continuous-time rates of the small-step limit (per day). Infinite when a probability is 1. */
export function rates(p) {
  const L = (x) => (x >= 1 ? Infinity : -Math.log(1 - x) / p.dt);
  return { beta: (p.z * p.p) / p.dt, gamma: L(p.q), omega: L(p.w), tau: L(p.p) };
}
/** Transmissibility over one edge: P(an infective infects a given susceptible neighbour before it recovers). */
export const transmissibility = (p) => p.p / (p.p + p.q - p.p * p.q);
/** Bond-percolation estimate of the lattice threshold: T(p_c, q) = T_c  ⇒  p_c = T_c q / (1 − T_c(1 − q)). */
export function pcBond(p) { const T = BOND_PC[p.z]; return (T * p.q) / (1 - T * (1 - p.q)); }
/**
 * Invasion threshold of the pair approximation without clustering (φ = 0, tree-like neighbourhoods, the Bethe lattice):
 * an infective has z − 1 susceptible neighbours besides its infector, each infected with probability τ/(τ + γ), so
 * (z − 1)τ/(τ + γ) = 1  ⇔  (z − 2)τ = γ  ⇔  p = 1 − (1 − q)^{1/(z−2)}.
 */
export const pcPair = (p) => 1 - (1 - p.q) ** (1 / (p.z - 2));

// ───────── the lattice (probabilistic cellular automaton) ─────────
const S = 0, I = 1, R = 2;
export class Lattice {
  constructor(n, z, seed = 1) {
    this.n = n; this.z = z; this.N = n * n;
    this.a = new Uint8Array(this.N); this.b = new Uint8Array(this.N);
    this.rng = new Rng(seed);
    this.k = 0; this.S = 0; this.I = 0; this.R = 0;
  }
  /** random: each cell I with probability i0, R with r0, else S. seed: R with probability r0, one infective at the centre. */
  init(p, ic = 'random') {
    const { a, rng, N, n } = this;
    for (let c = 0; c < N; c++) {
      const u = rng.uniform();
      a[c] = ic === 'seed' ? (u < p.r0 ? R : S) : u < p.i0 ? I : u < p.i0 + p.r0 ? R : S;
    }
    if (ic === 'seed') a[(n >> 1) * n + (n >> 1)] = I;
    this.k = 0; this.count();
    return this;
  }
  count() {
    let s = 0, i = 0;
    const a = this.a;
    for (let c = 0; c < this.N; c++) { const v = a[c]; if (v === S) s++; else if (v === I) i++; }
    this.S = s; this.I = i; this.R = this.N - s - i;
  }
  /** One synchronous update. Probabilities read from the old state only. */
  step(p) {
    const { n, a, b, rng } = this, moore = this.z === 8;
    const P = new Float64Array(9);
    for (let k = 1; k <= 8; k++) P[k] = 1 - (1 - p.p) ** k;
    const q = p.q, w = p.w;
    let s = 0, i = 0;
    for (let y = 0; y < n; y++) {
      const row = y * n, up = ((y + 1) % n) * n, dn = ((y - 1 + n) % n) * n;
      for (let x = 0; x < n; x++) {
        const c = row + x, v = a[c];
        let nv = v;
        if (v === S) {
          const xl = x === 0 ? n - 1 : x - 1, xr = x === n - 1 ? 0 : x + 1;
          // I = 1, R = 2: (v & 1) is the infected indicator
          let k = (a[row + xl] & 1) + (a[row + xr] & 1) + (a[up + x] & 1) + (a[dn + x] & 1);
          if (moore) k += (a[up + xl] & 1) + (a[up + xr] & 1) + (a[dn + xl] & 1) + (a[dn + xr] & 1);
          if (k > 0 && rng.uniform() < P[k]) nv = I;
        } else if (v === I) { if (rng.uniform() < q) nv = R; }
        else if (w > 0 && rng.uniform() < w) nv = S;
        b[c] = nv;
        if (nv === S) s++; else if (nv === I) i++;
      }
    }
    this.a = b; this.b = a; this.k++;
    this.S = s; this.I = i; this.R = this.N - s - i;
  }
  /** Ordered neighbour pairs per cell: x_SI = [SI]/N, x_SS, x_II (Σ_B x_AB = z x_A). */
  pairs() {
    const { n, a } = this, moore = this.z === 8;
    let si = 0, ss = 0, ii = 0;
    const tally = (v, u) => { if (v === S) { if (u === I) si++; else if (u === S) ss++; } else if (v === I && u === I) ii++; };
    for (let y = 0; y < n; y++) {
      const row = y * n, up = ((y + 1) % n) * n, dn = ((y - 1 + n) % n) * n;
      for (let x = 0; x < n; x++) {
        const v = a[row + x];
        if (v === R) continue;
        const xl = x === 0 ? n - 1 : x - 1, xr = x === n - 1 ? 0 : x + 1;
        tally(v, a[row + xl]); tally(v, a[row + xr]); tally(v, a[up + x]); tally(v, a[dn + x]);
        if (moore) { tally(v, a[up + xl]); tally(v, a[up + xr]); tally(v, a[dn + xl]); tally(v, a[dn + xr]); }
      }
    }
    const N = this.N;
    return { si: si / N, ss: ss / N, ii: ii / N };
  }
}

/** The well-mixed chain: same N and per-step probabilities, neighbours redrawn at random every step (exact binomials). */
export class Chain {
  constructor(N, seed = 1) { this.N = N; this.rng = new Rng(seed); this.k = 0; this.S = N; this.I = 0; this.R = 0; }
  set(S0, I0, R0c) { this.S = S0; this.I = I0; this.R = R0c; this.k = 0; return this; }
  step(p) {
    const { rng, N } = this, pi = 1 - (1 - (p.p * this.I) / N) ** p.z;
    const inf = rng.binomial(this.S, pi), rec = rng.binomial(this.I, p.q), wan = p.w > 0 ? rng.binomial(this.R, p.w) : 0;
    this.S += wan - inf; this.I += inf - rec; this.R += rec - wan; this.k++;
  }
}

// ───────── mean field: the map and its ODE limit ─────────
/** One step of the mean-field map (in place on y = [s, i, r]). */
export function mapStep(p, y) {
  const [s, i, r] = y, e = (1 - p.p * i) ** p.z;
  y[0] = s * e + p.w * r; y[1] = s * (1 - e) + (1 - p.q) * i; y[2] = p.q * i + (1 - p.w) * r;
  return y;
}
/** K steps of the map from y0 → {s, i, r} (Float64Array, K + 1 entries). */
export function mapRun(p, y0, K) {
  const s = new Float64Array(K + 1), i = new Float64Array(K + 1), r = new Float64Array(K + 1), y = [...y0];
  for (let k = 0; k <= K; k++) { s[k] = y[0]; i[k] = y[1]; r[k] = y[2]; if (k < K) mapStep(p, y); }
  return { s, i, r };
}
/** Final state of the SIR map (w = 0): iterate until i < 1e-15. */
export function mapFinal(p, y0) {
  const y = [...y0], q = { ...p, w: 0 };
  let imax = y[1], kmax = 0;
  for (let k = 1; k < 2e6 && y[1] > 1e-15; k++) { mapStep(q, y); if (y[1] > imax) { imax = y[1]; kmax = k; } }
  return { sInf: y[0], rInf: y[2], imax, kmax };
}
/** Endemic fixed point of the map (w > 0): s(1 − (1 − p i)^z) = q i with s = 1 − i(1 + q/w). */
export function mapEndemic(p) {
  if (!(p.w > 0) || !(R0(p) > 1)) return { exists: false, s: NaN, i: NaN, r: NaN };
  const g = (i) => (1 - i * (1 + p.q / p.w)) * (1 - (1 - p.p * i) ** p.z) - p.q * i;
  let lo = 1e-14, hi = p.w / (p.w + p.q) * (1 - 1e-12);
  if (!(g(lo) > 0) || !(g(hi) < 0)) return { exists: false, s: NaN, i: NaN, r: NaN };
  for (let k = 0; k < 200; k++) { const m = 0.5 * (lo + hi); if (g(m) > 0) lo = m; else hi = m; }
  const i = 0.5 * (lo + hi), r = (p.q * i) / p.w;
  return { exists: true, s: 1 - i - r, i, r };
}
/** Jacobian of the map in (s, i) with r = 1 − s − i: [a, b, c, d]. */
export function mapJacobian(p, s, i) {
  const e1 = (1 - p.p * i) ** (p.z - 1), e = e1 * (1 - p.p * i), d = s * p.z * p.p * e1;
  return [e - p.w, -d - p.w, 1 - e, d + 1 - p.q];
}
/** Multipliers of the map at a point: eigenvalues of the Jacobian, with |μ|. */
export function multipliers(p, s, i) {
  const an = analyze(mapJacobian(p, s, i)), m = (z) => Math.hypot(z.re, z.im);
  return { an, mu: [an.l1, an.l2], rho: Math.max(m(an.l1), m(an.l2)) };
}
/** ODE limit (days): the M3 equations with β = zp/Δt, γ = −ln(1 − q)/Δt, ω = −ln(1 − w)/Δt. */
export function odeParams(p) { const r = rates(p); return { beta: r.beta, gamma: r.gamma, omega: r.omega, mu: 0 }; }
export function odeRun(p, y0, T) {
  const q = odeParams(p);
  if (!Number.isFinite(q.gamma) || !Number.isFinite(q.omega)) return null;
  return integrateRK4(E.rhs(q), y0, { dt: Math.min(p.dt / 4, 0.25 / (q.beta + q.gamma + q.omega)), tMax: T });
}

// ───────── phase plane of the map ─────────
/** Displacement of the map per day (per step when perStep): the field the phase-plane particles follow. */
export function field(p, perStep = false) {
  const y = [0, 0, 0], h = perStep ? 1 : 1 / p.dt;
  return (s, i, o) => { y[0] = s; y[1] = i; y[2] = 1 - s - i; mapStep(p, y); o[0] = (y[0] - s) * h; o[1] = (y[1] - i) * h; };
}
/** Nullclines of the map (Δs = 0, Δi = 0 besides i = 0), as polylines inside s + i ≤ 1, i ≤ iMax. */
export function nullclines(p, iMax = 1) {
  const e = (i) => (1 - p.p * i) ** p.z, G = 600, out = [];
  if (p.w > 0) {
    const c = [];
    for (let k = 0; k <= G; k++) { const i = (k / G) * iMax, s = (p.w * (1 - i)) / (1 - e(i) + p.w); c.push([s, i]); }
    out.push({ key: 'sdot', label: '\\Delta s = 0', color: 'S', polylines: [c], labelAt: c[Math.round(G * 0.55)] });
  } else out.push({ key: 'sdot', label: '\\Delta s = 0:\\ s = 0 \\text{ or } i = 0', color: 'S', polylines: [[[0, 0], [0, iMax]]] });
  const c = [];
  for (let k = 1; k <= G; k++) {
    const i = (k / G) * iMax, s = (p.q * i) / (1 - e(i));
    if (!(s + i <= 1) || !(s <= 1)) break;
    c.push([s, i]);
  }
  if (c.length > 1) {
    c.unshift([p.q / (p.z * p.p), 0]);
    out.push({ key: 'idot', label: '\\Delta i = 0', color: 'I', polylines: [c], labelAt: c[Math.floor(c.length * 0.6)] });
  }
  return out;
}
/**
 * Fixed points of the map with their multipliers. SIR (w = 0): the line {i = 0}, stable for s < q/(zp) (multiplier
 * 1 + zps − q < 1), and the final state s∞ of the map from y0. SIRS: (1, 0) and the endemic point.
 */
export function fixedPoints(p, y0) {
  if (!(p.w > 0)) {
    const f = mapFinal(p, y0);
    return {
      sets: [{ from: [0, 0], to: [1, 0], split: Math.min(1, p.q / (p.z * p.p)), splitLabel: 's = q/(zp)' }],
      equilibria: [{ key: 'sinf', s: f.sInf, i: 0, stability: 'neutral', label: 's_\\infty^{\\text{map}}', mult: multipliers(p, f.sInf, 0) }],
    };
  }
  const d = multipliers(p, 1, 0), out = [{ key: 'dfe', s: 1, i: 0, stability: d.rho < 1 ? 'stable' : 'unstable', label: '(1, 0)', mult: d }];
  const e = mapEndemic(p);
  if (e.exists) { const m = multipliers(p, e.s, e.i); out.push({ key: 'end', s: e.s, i: e.i, stability: m.rho < 1 ? 'stable' : 'unstable', label: '(s^*, i^*)', mult: m }); }
  return { sets: [], equilibria: out };
}
/** Eigenvalues of the ODE limit at the same points, as multipliers over one step: e^{λΔt}. */
export function odeMultipliers(p, s, i) {
  const q = odeParams(p);
  if (!Number.isFinite(q.gamma) || !Number.isFinite(q.omega)) return null;
  const an = analyze(E.jacobian(q, s, i)), ex = (z) => { const m = Math.exp(z.re * p.dt), a = z.im * p.dt; return { re: m * Math.cos(a), im: m * Math.sin(a) }; };
  return { an, mu: [ex(an.l1), ex(an.l2)] };
}

// ───────── attack-rate scan ─────────
/** p values of the scan: log-spaced from below the mean-field threshold to beyond the bond-percolation estimate. */
export function scanGrid(p, m = 16) {
  const lo = Math.max(1e-3, (0.4 * p.q) / p.z), hi = Math.min(1, Math.max(3 * lo, 2.5 * pcBond(p)));
  return Array.from({ length: m }, (_, k) => lo * (hi / lo) ** (k / (m - 1)));
}
/** Mean-field single-seed final size along the scan: the map from one infective in N cells. */
export function mapAttack(p, pp, N) {
  const q = { ...p, p: pp, w: 0 }, y0 = [Math.max(0, 1 - p.r0 - 1 / N), 1 / N, p.r0];
  return mapFinal(q, y0).rInf - p.r0;
}
/** Summary of M attack rates at one p: mean, standard error, fraction of runs above 5 % (a large outbreak). */
export function attackStats(a) {
  const M = a.length; let m = 0, m2 = 0, big = 0;
  for (const x of a) { m += x; m2 += x * x; if (x > 0.05) big++; }
  m /= M;
  return { mean: m, se: M > 1 ? Math.sqrt(Math.max(0, m2 / M - m * m) / (M - 1)) : NaN, big: big / M, M };
}

// ───────── pair approximation (continuous time) ─────────
// y = [x_S, x_I, x_R, x_SS, x_SI, x_SR, x_II, x_IR, x_RR]: singles and ordered pairs per cell (Σ_B x_AB = z x_A)
export const PAIR_KEYS = ['S', 'I', 'R', 'SS', 'SI', 'SR', 'II', 'IR', 'RR'];
export function pairRhs(p) {
  const { tau, gamma: g, omega: w } = rates(p), z = p.z, phi = PHI[z];
  // every triple needed has an S in the middle and an I at one end: [A S I], A ∈ {S, I, R}. Clustered closure
  // [ASI] ∝ [AS][SI]/[S] · ((1 − φ) + φ C_AI), C_AI = x_AI / (z x_A x_I), normalised so that Σ_A [ASI] = (z − 1)[SI]
  // holds exactly (each S–I pair: the S has z − 1 other neighbours). φ = 0 gives (z−1)/z · [AS][SI]/[S].
  const C = (xac, xa, xc) => (xa > 1e-300 && xc > 1e-300 ? xac / (z * xa * xc) : 1);
  return (t, y, o) => {
    const [xS, xI, xR, SS, SI, SR, II, IR, RR] = y;
    const wS = SS * (1 - phi + phi * C(SI, xS, xI)), wI = SI * (1 - phi + phi * C(II, xI, xI)), wR = SR * (1 - phi + phi * C(IR, xR, xI));
    const D = wS + wI + wR, k = D > 1e-300 ? ((z - 1) * SI) / D : 0;
    const SSI = k * wS, ISI = k * wI, ISR = k * wR;
    o[0] = -tau * SI + w * xR;
    o[1] = tau * SI - g * xI;
    o[2] = g * xI - w * xR;
    o[3] = -2 * tau * SSI + 2 * w * SR;
    o[4] = tau * (SSI - ISI - SI) - g * SI + w * IR;
    o[5] = -tau * ISR + g * SI - w * SR + w * RR;
    o[6] = 2 * tau * (ISI + SI) - 2 * g * II;
    o[7] = tau * ISR + g * II - g * IR - w * IR;
    o[8] = 2 * g * IR - 2 * w * RR;
  };
}
/** Uncorrelated start (random initial condition): x_AB = z x_A x_B. */
export function pairInit(p, y0) {
  const [s, i, r] = y0, z = p.z;
  return [s, i, r, z * s * s, z * s * i, z * s * r, z * i * i, z * i * r, z * r * r];
}
export function pairRun(p, y0, T) {
  const rt = rates(p);
  if (![rt.tau, rt.gamma, rt.omega].every(Number.isFinite)) return null;
  return integrateRK4(pairRhs(p), pairInit(p, y0), { dt: Math.min(p.dt / 4, 0.2 / (p.z * rt.tau + rt.gamma + rt.omega)), tMax: T });
}
/** Correlation C_SI = x_SI / (z x_S x_I): 1 without space; < 1 when infectives have depleted their neighbourhood. */
export const corrSI = (z, xS, xI, xSI) => (xS > 0 && xI > 0 ? xSI / (z * xS * xI) : NaN);

/** Initial state of the references: the lattice's actual counts (so that all curves start at the same point). */
export const y0Of = (p, lat) => (lat ? [lat.S / lat.N, lat.I / lat.N, lat.R / lat.N] : [s0Of(p), p.i0, p.r0]);

/** All deterministic references on [0, K steps] from y0 (days on the time axis). */
export function references(p, y0, K) {
  const T = K * p.dt, map = mapRun(p, y0, K), ode = odeRun(p, y0, T), pair = pairRun(p, y0, T);
  return { K, T, map, ode, pair };
}

// ───────── equations (KaTeX) ─────────
const Pp = sym('p', 'p'), Q = sym('q', 'q'), W = sym('w', 'w'), Z = sym('z', 'z'), DT = sym('dt', '\\Delta t'), I0 = sym('i0', 'i_0'), Rr0 = sym('r0', 'r_0');
const R0s = sym('R0', 'R_0');
const icLine = (i0, r0) => `\\Pr\\{\\text{cell } I\\} = ${i0},\\ \\Pr\\{\\text{cell } R\\} = ${r0}\\ \\text{(independent)};\\ \\text{or one } I \\text{ at the centre}`;

export function equations(mode) {
  const nd = mode === 'nondim';
  const pt = nd ? `\\tfrac{${R0s}\\,${Q}}{${Z}}` : Pp;
  const inf = term('inf', nd ? ['R0', 'q', 'z'] : ['p', 'z'], `1-(1-${pt})^{k}`), rec = term('rec', ['q'], Q), wan = term('wan', ['w'], W);
  const rule = `\\begin{aligned} \\Pr(S\\to I) &= ${inf} \\\\ k &= \\#\\{\\text{infected neighbours}\\} \\le ${Z} \\\\ \\Pr(I\\to R) &= ${rec},\\qquad \\Pr(R\\to S) = ${wan} \\end{aligned}`;
  const mapInf = term('inf', nd ? ['R0', 'q', 'z'] : ['p', 'z'], `(1-${pt}\\, i_k)^{${Z}}`);
  const map = `\\begin{aligned} s_{k+1} &= s_k\\,${mapInf} + ${W}\\, r_k \\\\ i_{k+1} &= s_k\\bigl(1-${mapInf}\\bigr) + (1-${Q})\\, i_k \\\\ r_{k+1} &= ${Q}\\, i_k + (1-${W})\\, r_k \\end{aligned}\\quad\\text{(mean field)}`;
  const lim = nd
    ? `\\begin{aligned} p, q, w \\to 0:\\ \\ \\tfrac{ds}{dk} &= -${R0s}\\,${Q}\\, s i + ${W}\\, r \\\\ \\tfrac{di}{dk} &= ${R0s}\\,${Q}\\, s i - ${Q}\\, i \\end{aligned}`
    : `\\begin{aligned} &p, q, w \\to 0:\\ \\ \\dot s = -\\beta s i + \\omega r,\\ \\ \\dot i = \\beta s i - \\gamma i \\\\ &\\beta = ${Z}${Pp}/${DT},\\ \\ \\gamma = -\\ln(1-${Q})/${DT},\\\\ &\\omega = -\\ln(1-${W})/${DT} \\end{aligned}`;
  return [rule, map, lim, icLine(I0, Rr0)];
}

export function substituted(p, mode) {
  const nd = mode === 'nondim', n = (k, v) => sym(k, texNum(v, 4));
  const pt = nd ? n('R0', R0(p)) + `\\cdot${n('q', p.q)}/${n('z', p.z)}` : n('p', p.p);
  const e = `(1-${pt}\\, i_k)^{${n('z', p.z)}}`;
  const map = `\\begin{aligned} s_{k+1} &= s_k\\,${term('inf', ['p', 'z'], e)} + ${n('w', p.w)}\\, r_k \\\\ i_{k+1} &= s_k\\bigl(1-${term('inf', ['p', 'z'], e)}\\bigr) + ${texNum(1 - p.q, 4)}\\, i_k \\\\ r_{k+1} &= ${n('q', p.q)}\\, i_k + ${texNum(1 - p.w, 4)}\\, r_k \\end{aligned}`;
  const rt = rates(p);
  const lim = nd ? `R_0 = zp/q = ${texNum(R0(p), 4)}` : `\\beta = ${texNum(rt.beta, 4)},\\ \\gamma = ${texNum(rt.gamma, 4)},\\ \\omega = ${texNum(rt.omega, 4)}\\ \\text{per day}`;
  return [map, `${I0} = ${n('i0', p.i0)},\\ ${Rr0} = ${n('r0', p.r0)};\\quad ${lim}`];
}

export function units(p, mode) {
  const nd = mode === 'nondim';
  return { nd, ts: nd ? 1 / p.dt : 1, T: nd ? 'steps' : 'days', iT: nd ? 'step⁻¹' : 'day⁻¹' };
}

// ───────── derived quantities and theory vs simulation ─────────
export function derived(p, mode) {
  const u = units(p, mode), R = R0(p), rt = rates(p), y0 = [s0Of(p), p.i0, p.r0], s0 = y0[0];
  const rows = [{ type: 'heading', text: 'Mean-field map (no space, N → ∞)' },
    { tex: 'R_0 = zp/q', value: R, note: 'zp infections per step for 1/q steps' },
    { tex: '\\mu_{\\text{DFE}} = 1 + zp\\,s_0 - q', value: 1 + p.z * p.p * s0 - p.q, note: R * s0 > 1 ? 'growth factor per step at the start: > 1, epidemic' : '≤ 1: no epidemic' }];
  if (p.w > 0) {
    const e = mapEndemic(p);
    if (e.exists) {
      const m = multipliers(p, e.s, e.i);
      rows.push({ tex: 'i^*_{\\text{map}}', value: e.i, note: 'fixed point: s(1−(1−pi)^z) = qi, r = qi/w' },
        { tex: '\\max|\\mu(s^*, i^*)|', value: m.rho, note: m.rho < 1 ? (m.an.l1.im !== 0 ? 'complex multipliers inside the unit circle: damped oscillation' : 'inside the unit circle: stable') : 'outside the unit circle: unstable' });
    } else rows.push({ tex: 'i^*_{\\text{map}}', value: NaN, note: 'no endemic fixed point (R₀ ≤ 1)' });
  } else {
    const f = mapFinal(p, y0);
    rows.push({ tex: 'r_\\infty^{\\text{map}}', value: f.rInf, note: 'final size of the map (iterated)' }, { tex: 'i_{\\max}^{\\text{map}}', value: f.imax, note: `at step ${f.kmax}` });
  }
  rows.push({ type: 'heading', text: 'ODE limit (small p, q, w)' });
  if (Number.isFinite(rt.gamma)) {
    rows.push({ tex: '\\beta = zp/\\Delta t', value: rt.beta * (u.nd ? p.dt : 1), unit: u.iT }, { tex: '\\gamma = -\\ln(1-q)/\\Delta t', value: rt.gamma * (u.nd ? p.dt : 1), unit: u.iT },
      { tex: 'R_0^{\\text{ODE}} = \\beta/\\gamma', value: rt.beta / rt.gamma, note: `vs the map's zp/q = ${fmt(R)}: equal as q → 0` });
    if (!(p.w > 0)) rows.push({ tex: '1 - s_\\infty^{\\text{ODE}} - r_0', value: 1 - M1.finalSize(rt.beta / rt.gamma, s0, p.i0) - p.r0, note: 'M1 final size with these rates' });
  } else rows.push({ tex: 'q = 1', type: 'text', text: 'infectious for exactly one step: no ODE limit' });
  rows.push({ type: 'heading', text: 'The lattice: percolation' },
    { tex: 'T = \\frac{p}{p+q-pq}', value: transmissibility(p), note: 'chance to infect a given neighbour before recovering' },
    { tex: `T_c^{\\text{bond}}\\ (z = ${p.z})`, value: BOND_PC[p.z], note: transmissibility(p) > BOND_PC[p.z] ? 'T > T_c: a seed can start a large outbreak (estimate)' : 'T < T_c: outbreaks stay finite (estimate)' },
    { tex: 'p_c \\approx \\frac{T_c\\, q}{1 - T_c(1-q)}', value: pcBond(p), note: `vs mean field p = q/z = ${fmt(p.q / p.z)}` });
  if (p.z === 4) rows.push({ tex: 'p_c^{\\text{pairs}} = 1-(1-q)^{1/(z-2)}', value: pcPair(p), note: 'pair approximation: tree-like neighbourhoods, (z−1)T = 1' });
  if (p.r0 > 0) rows.push({ tex: `1 - r_0\\ \\text{vs}\\ p_c^{\\text{site}}`, value: 1 - p.r0, note: 1 - p.r0 < SITE_PC[p.z] ? `< ${fmt(SITE_PC[p.z])}: susceptible cells do not percolate; no large outbreak whatever p` : `> ${fmt(SITE_PC[p.z])}: susceptible cells percolate` },
    { tex: 'r_0^{\\text{herd}} = 1 - 1/R_0', value: Math.max(0, 1 - 1 / R), note: `mean field needs this much immunity; the lattice: r₀ > ${fmt(1 - SITE_PC[p.z])} blocks large outbreaks for every p` });
  rows.push({ type: 'heading', text: 'Pair approximation' },
    { tex: '\\tau = -\\ln(1-p)/\\Delta t', value: rt.tau * (u.nd ? p.dt : 1), unit: u.iT, note: 'hazard per S–I pair' },
    { tex: '\\varphi', value: PHI[p.z], note: p.z === 4 ? 'von Neumann: no triangles' : 'Moore: 12 of 28 neighbour pairs adjacent' });
  return rows;
}
const fmt = (x) => (Math.abs(x) >= 100 ? x.toFixed(0) : Math.abs(x) >= 1 ? x.toPrecision(3) : x.toPrecision(3));

/**
 * Theory vs simulation. sim = {done, N, lat: {s, i, r}, chain: {s, i, r} (fractions per step), ref (references),
 * tail (fraction of the run used for time averages)}. SIR: final sizes and peaks; SIRS: time averages vs fixed points.
 * Rows marked cmp compare the lattice with an approximation that leaves out space: their deviation is the result,
 * not an error, so they show a signed deviation without a grade.
 */
export function theory(p, mode, sim) {
  const rows = [];
  if (!sim || !sim.ref) return rows;
  const { lat, chain, ref } = sim, last = (a) => a[a.length - 1], N = sim.N;
  const pairFinal = ref.pair ? ref.pair.get(ref.pair.n - 1, 2) : NaN, pairI = (k) => (ref.pair ? ref.pair.get(k, 1) : NaN);
  const run = sim.done ? '' : ' (running …)';
  if (!(p.w > 0)) {
    const mf = mapFinal(p, [ref.map.s[0], ref.map.i[0], ref.map.r[0]]), r0 = ref.map.r[0];
    const latOpen = sim.done && last(lat.i) * N >= 0.5 ? ' — still I > 0 at step K: not final, raise K' : '';
    const chainMinor = sim.done && last(chain.r) - chain.r[0] < 0.5 * (mf.rInf - r0) ? ' — the chain died out early (a minor outbreak: chance with few initial infectives)' : '';
    rows.push({ tex: 'r_\\infty - r_0:\\ \\text{well-mixed chain vs map}', pred: mf.rInf - r0, meas: last(chain.r) - chain.r[0], note: `same rule without space, N = ${N}: the map is its law of large numbers${run}${chainMinor}` });
    rows.push({ tex: 'i_{\\max}:\\ \\text{chain vs map}', pred: mf.imax, meas: Math.max(...chain.i) });
    rows.push({ tex: 'r_\\infty - r_0:\\ \\text{lattice vs pairs}', pred: pairFinal - r0, meas: last(lat.r) - lat.r[0], cmp: true, note: `pair approximation: keeps the S–I correlation C_SI${run}${latOpen}` });
    rows.push({ tex: 'r_\\infty - r_0:\\ \\text{lattice vs map}', pred: mf.rInf - r0, meas: last(lat.r) - lat.r[0], cmp: true, note: 'not expected to agree: infection depletes its own neighbourhood' });
    let kp = 0; for (let k = 1; k < lat.i.length; k++) if (lat.i[k] > lat.i[kp]) kp = k;
    let kq = 0; if (ref.pair) for (let k = 1; k < ref.pair.n; k++) if (pairI(k) > pairI(kq)) kq = k;
    rows.push({ tex: 'i_{\\max}:\\ \\text{lattice vs pairs}', pred: ref.pair ? pairI(kq) : NaN, meas: lat.i[kp], cmp: true, note: 'pairs: tree-like neighbourhoods, the lattice has loops' });
    if (ref.ode) rows.push({ tex: 'r_\\infty:\\ \\text{ODE limit vs map}', pred: mf.rInf, meas: ref.ode.get(ref.ode.n - 1, 2), cmp: true, note: 'β = zp/Δt, γ = −ln(1−q)/Δt: apart by O(p, q)' });
  } else {
    const e = mapEndemic(p), K = lat.i.length, tail = sim.tail || 0.5, k0 = Math.floor(K * (1 - tail));
    const avg = (a) => { let m = 0; for (let k = k0; k < a.length; k++) m += a[k]; return m / Math.max(1, a.length - k0); };
    let pe = NaN; if (ref.pair) { let m = 0, c = 0; for (let k = Math.floor(ref.pair.n * (1 - tail)); k < ref.pair.n; k++) { m += ref.pair.get(k, 1); c++; } pe = m / c; }
    rows.push({ tex: '\\bar i:\\ \\text{well-mixed chain vs } i^*_{\\text{map}}', pred: e.i, meas: avg(chain.i), note: `time average over the last ${Math.round(tail * 100)} % of the run${run}` });
    rows.push({ tex: '\\bar i:\\ \\text{lattice vs pairs}', pred: pe, meas: avg(lat.i), cmp: true, note: 'pair approximation, same window' });
    rows.push({ tex: '\\bar i:\\ \\text{lattice vs } i^*_{\\text{map}}', pred: e.i, meas: avg(lat.i), cmp: true, note: 'space lowers the endemic level' });
  }
  return rows.map((x) => {
    const err = relErr(x.meas, x.pred);
    if (!x.cmp) return { ...x, err };
    const d = Number.isFinite(x.meas) && Number.isFinite(x.pred) && x.pred !== 0 ? x.meas / x.pred - 1 : NaN;
    return { ...x, err, grade: 'cmp', errText: Number.isFinite(d) ? `${d >= 0 ? '+' : '−'}${fmtNum(Math.abs(d) * 100, 3)} %` : '—' };
  });
}

/** Attack-rate scan for the percolation picture: single seed, SIR, n × n, M runs per p (used by the worker and tests). */
export function attackRun(p, n, seed) {
  const L = new Lattice(n, p.z, seed).init({ ...p, w: 0 }, 'seed'), R0c = L.R;
  const q = { ...p, w: 0 };
  while (L.I > 0 && L.k < 200000) L.step(q);
  return (L.R - R0c) / L.N;
}
