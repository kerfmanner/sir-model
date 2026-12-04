// M6 — spatial SIRS: the M3 kinetics (waning immunity ω) with random movement and a transmission threshold i_c,
//   s_t = −βsi·1{i>i_c} + ωr + D_s∇²s,   i_t = βsi·1{i>i_c} − γi + D_i∇²i,   r_t = γi − ωr + D_s∇²r   on [0, L]²,
// zero flux on the boundary. Without the threshold the uniform endemic state of M3 (a stable focus) attracts
// everything and waves fade (the "atto-fox" tail of i re-ignites the medium everywhere at once). With it, the
// disease-free state is stable to perturbations below i_c and the medium is excitable: a broken wavefront curls into
// a spiral that rotates indefinitely. Closed forms: the M3 endemic state and its Jacobian, the pulled speed
// c* = 2√(D_i(βs₀ − γ)), the refractory time T_ref, the tail estimate for excitability, the 3×3 Fourier symbol;
// by shooting: the travelling wave of the thresholded system and its speed c_{i_c} < c* (Brunet–Derrida mechanism).
import spec from '../../params/spatial-sirs.json' with { type: 'json' };
import * as M1 from './sir.js';
import * as E from './endemic.js';
import { sym, term, texNum, relErr, sumTex, coef, analyze } from './common.js';
import { FrontTracker } from '../core/rd.js';
import { Rng } from '../core/prng.js';

export { spec };
export const kind = 'spatial';
export const IC_KINDS = ['spiral', 'pair', 'random', 'stripe', 'disc'];

export const R0 = (p) => p.beta / p.gamma;
export const timeScale = (p) => p.gamma;                    // τ = γt
export const lengthScale = (p) => Math.sqrt(p.Di / p.gamma); // ℓ_D: ξ = x/ℓ_D
export function toNondim(p) { return { R0: p.beta / p.gamma, w: p.omega / p.gamma, delta: p.Ds / p.Di, icut: p.icut, ell: p.L / lengthScale(p), s0: p.s0, i0: p.i0 }; }
export function fromNondim(q, p) {
  const lD = lengthScale(p);
  return { ...p, beta: q.R0 * p.gamma, omega: q.w * p.gamma, Ds: q.delta * p.Di, icut: q.icut, L: q.ell * lD, s0: q.s0, i0: q.i0 };
}
export function constrain(p) { p.i0 = Math.min(p.i0, p.s0); return p; }
/** Kinetic parameters for the steppers (CPU reference js/core/rd.js and the WebGL kernel). */
export const kinetics = (p) => ({ beta: p.beta, gamma: p.gamma, omega: p.omega, mu: 0, Ds: p.Ds, Di: p.Di, icut: p.icut });

/** Space–time grid as in M5: Δt = min(ν Δx²/D_max, 0.05/(β + γ)). */
export function grid(p, num) {
  const n = num.n, dx = p.L / n, Dm = Math.max(p.Di, p.Ds);
  const dtD = (num.nu * dx * dx) / Dm, dtK = 0.05 / (p.beta + p.gamma), dt = Math.min(dtD, dtK);
  return { n, dx, dt, nu: (Dm * dt) / (dx * dx), dtMax: (dx * dx) / (4 * Dm), limitedBy: dtD <= dtK ? 'diffusion' : 'kinetics' };
}

// ───────── closed forms ─────────
const m3 = (p) => ({ beta: p.beta, gamma: p.gamma, omega: p.omega, mu: 0, s0: p.s0, i0: p.i0 });
export const growth = (p) => p.beta * p.s0 - p.gamma;
export const cStar = (p) => (growth(p) > 0 ? 2 * Math.sqrt(p.Di * growth(p)) : 0);
export const lamStar = (p) => (growth(p) > 0 ? Math.sqrt(growth(p) / p.Di) : NaN);
/** M3 endemic equilibrium (s*, i*, r*) = (1/R₀, ω(1 − 1/R₀)/(γ + ω), γi* ÷ ω); with the threshold it needs i* > i_c. */
export function endemic(p) { const e = E.endemic(m3(p)); return { ...e, exists: e.exists && e.i > p.icut }; }
export const jacEndemic = (p) => E.jacEndemic(m3(p));
export const linearOsc = (p) => E.linearOsc(m3(p));
/** Susceptibles left behind the first front into fresh medium (final size of M1; ω ≪ γ neglects waning during the front). */
export const sBehind = (p) => (R0(p) * p.s0 > 1 ? M1.finalSize(R0(p), p.s0, 0) : p.s0);
/**
 * Refractory time: behind the front r ≈ (1 − s∞)e^{−ωt} (i ≈ 0, s + r ≈ 1), so s = 1 − r exceeds the invasion level
 * 1/R₀ after T_ref = ln((1 − s∞)/(1 − 1/R₀))/ω. A new wave can pass only after T_ref.
 */
export function refractory(p) {
  const R = R0(p), sInf = sBehind(p);
  if (!(R > 1) || !(p.omega > 0)) return NaN;
  return Math.log((1 - sInf) / (1 - 1 / R)) / p.omega;
}
/**
 * Excitability estimate: along the recovery s(t) = 1 − (1 − s∞)e^{−ωt} the tail of i decays by
 * exp(−∫₀^{T_ref}(γ − βs)dt) = exp(−[γ(1 − R₀s∞) − (β − γ)ln((1 − s∞)/(1 − 1/R₀))]/ω) before s reaches 1/R₀.
 * If the tail i_tail = i_max·that factor is below i_c the cell cannot re-ignite by itself: the medium is excitable.
 */
export function tail(p) {
  const R = R0(p), sInf = sBehind(p), T = refractory(p);
  if (!Number.isFinite(T)) return { T, I: NaN, itail: NaN, ratio: NaN, excitable: false, regime: 'none' };
  const I = (p.gamma * (1 - R * sInf) - (p.beta - p.gamma) * Math.log((1 - sInf) / (1 - 1 / R))) / p.omega;
  const imax = M1.peak(R, p.s0, 0).imax, itail = imax * Math.exp(-I);
  const ratio = itail / p.icut;
  return { T, I, imax, itail, ratio, excitable: ratio < 1, regime: ratio < 0.5 ? 'excitable' : ratio > 2 ? 'oscillatory' : 'borderline' };
}

/**
 * Travelling wave of the thresholded system into fresh medium (D_s = 0), ξ = x − ct:
 *   s' = (βsi·1 − ωr)/c,  r' = (ωr − γi)/c,  D_i i'' + c i' + (βs·1 − γ) i = 0,   1 = 1{i > i_c}.
 * Ahead of the point where i = i_c there is no growth: i = i_c e^{−κξ}, D_iκ² − cκ − γ = 0, r = γi/(cκ + ω),
 * s = s₀ + ωr/(cκ). Integrating backward from there, i ends either negative or growing again unless c is the wave
 * speed: the fast (stable) pulse is the first sign change below c*. Returns {c, imax, xi, s, i, r, xiFront} or null.
 */
const waveCache = new Map();
export function thresholdWave(p) {
  if (!(growth(p) > 0) || p.Ds > 0) return null;
  const key = [p.beta, p.gamma, p.omega, p.Di, p.icut, p.s0].join('|');
  if (waveCache.has(key)) return waveCache.get(key);
  const b = p.beta, g = p.gamma, w = p.omega, D = p.Di, ic = p.icut, s0 = p.s0, cs = cStar(p);
  const h = 0.02 / lamStar(p), maxN = Math.ceil(400 / (lamStar(p) * h));
  const shoot = (c, keep) => {
    const kap = (c + Math.sqrt(c * c + 4 * D * g)) / (2 * D), A = (g * ic) / (c * kap + w);
    const y = [s0 + (w * A) / (c * kap), ic, -kap * ic, A], y1 = [0, 0, 0, 0], tmp = [0, 0, 0, 0];
    const out = keep ? { xi: [0], s: [y[0]], i: [y[1]], r: [y[3]] } : null;
    let imax = ic, peaked = false, th = 1, xi = 0;
    // y = (s, i, q = di/dξ, r), integrated toward ξ → −∞; th = 1{i > i_c} is frozen within a step, and a step that
    // crosses i = i_c is split there (linear interpolation of the crossing), which keeps the scheme high order
    const f = (Y, o) => { o[0] = -(b * Y[0] * Y[1] * th - w * Y[3]) / c; o[1] = -Y[2]; o[2] = (c * Y[2] + (b * Y[0] * th - g) * Y[1]) / D; o[3] = -(w * Y[3] - g * Y[1]) / c; };
    const K = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
    const rk4 = (Y, dh, Z) => {
      f(Y, K[0]);
      for (let j = 0; j < 4; j++) tmp[j] = Y[j] + 0.5 * dh * K[0][j]; f(tmp, K[1]);
      for (let j = 0; j < 4; j++) tmp[j] = Y[j] + 0.5 * dh * K[1][j]; f(tmp, K[2]);
      for (let j = 0; j < 4; j++) tmp[j] = Y[j] + dh * K[2][j]; f(tmp, K[3]);
      for (let j = 0; j < 4; j++) Z[j] = Y[j] + (dh / 6) * (K[0][j] + 2 * K[1][j] + 2 * K[2][j] + K[3][j]);
    };
    for (let k = 1; k <= maxN; k++) {
      rk4(y, h, y1);
      const crossed = th === 1 ? y1[1] <= ic : y1[1] > ic;
      if (crossed) {
        const fr = Math.min(1, Math.max(0, (y[1] - ic) / (y[1] - y1[1])));
        rk4(y, fr * h, y1); for (let j = 0; j < 4; j++) y[j] = y1[j];
        th = 1 - th;
        rk4(y, (1 - fr) * h, y1);
      }
      for (let j = 0; j < 4; j++) y[j] = y1[j];
      xi -= h;
      const i = y[1], q = y[2];
      if (keep) { out.xi.push(xi); out.s.push(y[0]); out.i.push(Math.max(i, 0)); out.r.push(y[3]); }
      if (i > imax) imax = i;
      if (!peaked && q > 0) peaked = true;                       // q = di/dξ > 0 behind the peak (ξ decreasing)
      if (i < 0) return { side: -1, imax, out };
      if ((peaked && q < 0) || i > 2) return { side: 1, imax, out };
      if (peaked && i < 1e-9 * ic) return { side: 0, imax, out };
    }
    return { side: 1, imax, out };
  };
  let hi = cs, lo = NaN;
  for (let k = 1; k < 200; k++) { const c = cs * (1 - k / 200); if (shoot(c).side < 0) { lo = c; break; } hi = c; }
  let res = null;
  if (Number.isFinite(lo)) {
    for (let it = 0; it < 48; it++) { const m = 0.5 * (lo + hi); if (shoot(m).side < 0) lo = m; else hi = m; }
    const c = 0.5 * (lo + hi), sh = shoot(lo, true), o = sh.out;
    // keep the part up to the decay of i behind the peak; ξ = 0 at the peak
    let kMax = 0; for (let k = 0; k < o.i.length; k++) if (o.i[k] > o.i[kMax]) kMax = k;
    let kEnd = o.i.length - 1; for (let k = kMax; k < o.i.length; k++) if (o.i[k] < 1e-3 * o.i[kMax] || (k > kMax + 2 && o.i[k] > o.i[k - 1])) { kEnd = k; break; }
    const x0 = o.xi[kMax], rev = (a) => Float64Array.from(a.slice(0, kEnd + 1).reverse());
    const xi = rev(o.xi).map((x) => x - x0), lev = frontLevel(p, o.i[kMax]);
    const S = rev(o.s), I = rev(o.i), Rr = rev(o.r);
    let xiFront = NaN;
    for (let k = I.length - 1; k > 0; k--) if (I[k] < lev && I[k - 1] >= lev) { xiFront = xi[k - 1] + ((I[k - 1] - lev) / (I[k - 1] - I[k])) * (xi[k] - xi[k - 1]); break; }
    res = { c, imax: o.i[kMax], xi, s: S, i: I, r: Rr, xiFront, sBack: S[0] };
  }
  waveCache.set(key, res);
  if (waveCache.size > 64) waveCache.delete(waveCache.keys().next().value);
  return res;
}
/** Brunet–Derrida asymptotics for a cutoff ε on a pulled front: c ≈ c* − π²D_iλ* ÷ ln²ε (ε = i_c; only O(1/ln³ε) accurate). */
export const cBD = (p) => (growth(p) > 0 ? cStar(p) - (Math.PI ** 2 * p.Di * lamStar(p)) / Math.log(p.icut) ** 2 : 0);
/** Front marker level on the slice: a quarter of the wave peak (above i_c), or of the M1 peak if there is no wave. */
export function frontLevel(p, imax) {
  const m = imax ?? (thresholdWave(p)?.imax ?? M1.peak(R0(p), p.s0, 0).imax);
  return Math.max(0.25 * m, 1.5 * p.icut);
}

/** Fourier symbol of the linearisation at the endemic state (3 × 3, D = diag(D_s, D_i, D_s)); eigenvalues by companion roots. */
export function symbolEig(p, k) {
  const e = E.endemic(m3(p)), b = p.beta, g = p.gamma, w = p.omega, k2 = k * k;
  const A = [[-b * e.i - p.Ds * k2, -b * e.s, w], [b * e.i, b * e.s - g - p.Di * k2, 0], [0, g, -w - p.Ds * k2]];
  return eig3(A);
}
/** Eigenvalues of a real 3 × 3 matrix (Durand–Kerner on the characteristic polynomial); [{re, im}] sorted by re. */
export function eig3(A) {
  const tr = A[0][0] + A[1][1] + A[2][2];
  const m2 = A[0][0] * A[1][1] - A[0][1] * A[1][0] + A[0][0] * A[2][2] - A[0][2] * A[2][0] + A[1][1] * A[2][2] - A[1][2] * A[2][1];
  const det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
  // λ³ − tr λ² + m2 λ − det = 0
  const P = (re, im) => {        // evaluate polynomial at complex z
    const z2r = re * re - im * im, z2i = 2 * re * im, z3r = z2r * re - z2i * im, z3i = z2r * im + z2i * re;
    return [z3r - tr * z2r + m2 * re - det, z3i - tr * z2i + m2 * im];
  };
  const sc = 1 + Math.abs(tr) + Math.sqrt(Math.abs(m2)) + Math.cbrt(Math.abs(det));
  let z = [[0.4 * sc, 0.9 * sc], [-0.65 * sc, 0.4 * sc], [-0.3 * sc, -0.75 * sc]];
  for (let it = 0; it < 500; it++) {
    let moved = 0;
    for (let j = 0; j < 3; j++) {
      const [pr, pi] = P(z[j][0], z[j][1]);
      let dr = 1, di = 0;
      for (let k = 0; k < 3; k++) if (k !== j) { const ar = z[j][0] - z[k][0], ai = z[j][1] - z[k][1]; [dr, di] = [dr * ar - di * ai, dr * ai + di * ar]; }
      const den = dr * dr + di * di || 1e-300, qr = (pr * dr + pi * di) / den, qi = (pi * dr - pr * di) / den;
      z[j] = [z[j][0] - qr, z[j][1] - qi]; moved = Math.max(moved, Math.hypot(qr, qi));
    }
    if (moved < 1e-15 * sc) break;
  }
  return z.map(([re, im]) => ({ re, im: Math.abs(im) < 1e-12 * sc ? 0 : im })).sort((a, b) => b.re - a.re);
}

// ───────── initial data ─────────
/** Width of the seeds: 1.6 % of the domain, at least three cells. */
export const seedWidth = (p, num) => Math.max(p.L / 64, (3 * p.L) / num.n);
/**
 * RGBA initial field (row y = 0 first). Background (s₀, 0, 1 − s₀); seeds (s₀ − i₀, i₀, 1 − s₀); immune cells (0, 0, 1).
 *   spiral — upper half: an infected stripe ending at the centre with an immune block behind it (the free end curls)
 *   pair   — a short infected segment in the middle with an immune block behind it (two counter-rotating spirals)
 *   random — smooth random phase field φ(x) on a 6 × 6 lattice (seeded): excited where φ < 0.04, else recovering
 *   stripe — infected stripe at x = 0 (planar front);  disc — infected disc at the centre (ring)
 */
export function initialState(p, num, ic, seed = 1) {
  const n = num.n, dx = p.L / n, a = new Float32Array(4 * n * n), w = seedWidth(p, num);
  const bg = [p.s0, 0, 1 - p.s0], sd = [p.s0 - p.i0, p.i0, 1 - p.s0], imm = [0, 0, 1];
  const rng = new Rng(seed), G = 6, ph = Float64Array.from({ length: (G + 1) * (G + 1) }, () => rng.uniform());
  const T = refractory(p), sInf = sBehind(p), cyc = Number.isFinite(T) ? 4 * T * p.omega : 2;   // ω × cycle length
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const X = (x + 0.5) * dx, Y = (y + 0.5) * dx, h = p.L / 2;
    let v = bg;
    if (ic === 'spiral') { if (Y >= h) v = X >= h - w && X < h ? sd : X < h - w ? imm : bg; }
    else if (ic === 'pair') { if (Math.abs(Y - h) < p.L / 6) v = X >= h - w && X < h ? sd : X >= h - w - p.L / 5 && X < h - w ? imm : bg; }
    else if (ic === 'stripe') { if (X < w) v = sd; }
    else if (ic === 'disc') { if ((X - h) ** 2 + (Y - h) ** 2 < w * w) v = sd; }
    else if (ic === 'random') {
      const gx = (x / n) * G, gy = (y / n) * G, X0 = Math.floor(gx), Y0 = Math.floor(gy), fx = gx - X0, fy = gy - Y0;
      let cx = 0, cy = 0;
      for (const [ox, oy, wt] of [[0, 0, (1 - fx) * (1 - fy)], [1, 0, fx * (1 - fy)], [0, 1, (1 - fx) * fy], [1, 1, fx * fy]]) {
        const ang = 2 * Math.PI * ph[(Y0 + oy) * (G + 1) + X0 + ox]; cx += wt * Math.cos(ang); cy += wt * Math.sin(ang);
      }
      const phi = (Math.atan2(cy, cx) / (2 * Math.PI) + 1) % 1;
      if (phi < 0.04) v = sd;
      else { const r = (1 - sInf) * Math.exp(-cyc * (phi - 0.04) / 0.96); v = [Math.max(0, p.s0 - r), 0, 1 - p.s0 + r]; }
    }
    const o = 4 * (y * n + x);
    a[o] = v[0]; a[o + 1] = v[1]; a[o + 2] = v[2]; a[o + 3] = 1;
  }
  return a;
}
/** Front tracker for the first front into fresh medium (stripe: planar; disc: radial from the centre). */
export function tracker(p, num, ic) {
  if (!(growth(p) > 0) || (ic !== 'stripe' && ic !== 'disc')) return null;
  const g = grid(p, num), wv = thresholdWave(p);
  return new FrontTracker({ L: p.L, dx: g.dx, level: frontLevel(p, wv ? wv.imax : undefined), origin: ic === 'disc' ? p.L / 2 : 0, d: ic === 'disc' ? 2 : 1, lam: lamStar(p), w: seedWidth(p, num) });
}
/** Speed predicted for the tracked front: c_{i_c} (planar) or c_{i_c} − D_i⟨1/ρ⟩ (ring, eikonal curvature term). */
export function predictedSpeed(p, tr, f) {
  const wv = thresholdWave(p);
  if (!wv || !f) return NaN;
  return tr.d === 2 ? wv.c - p.Di * f.invRho : wv.c;
}

// ───────── phase plane: the M3 kinetics of one cell ─────────
/** M3 field on the simplex (r = 1 − s − i) with the threshold: no infection for i ≤ i_c. */
export function field(p) {
  const b = p.beta, g = p.gamma, w = p.omega, ic = p.icut;
  return (s, i, o) => { const inf = i > ic ? b * s * i : 0; o[0] = -inf + w * (1 - s - i); o[1] = inf - g * i; };
}
/** Kinetic velocity of a cell with its own r (s + i + r ≠ 1 when D_s ≠ D_i). */
export function cellVelocity(p, s, i, r) { const inf = i > p.icut ? p.beta * s * i : 0; return [-inf + p.omega * r, inf - p.gamma * i, p.gamma * i - p.omega * r]; }
export const nullclines = (p) => E.nullclines(m3(p));
export const equilibriumSets = () => [];
export function equilibria(p) {
  const out = [{ key: 'dfe', s: 1, i: 0, label: '(1, 0)', an: analyze([-p.omega, -p.omega, 0, -p.gamma]), stability: 'stable' }];
  const e = endemic(p);
  if (e.exists) { const J = jacEndemic(p), an = analyze(J); out.push({ key: 'ee', s: e.s, i: e.i, label: '(s^*, i^*)', J, an, stability: an.cls.stable ? 'stable' : 'unstable' }); }
  return out;
}

// ───────── equations (KaTeX) ─────────
const B = sym('beta', '\\beta'), G = sym('gamma', '\\gamma'), W = sym('omega', '\\omega'), DI = sym('Di', 'D_i'), DS = sym('Ds', 'D_s'), LL = sym('L', 'L'), IC = sym('icut', 'i_c');
const R0s = sym('R0', 'R_0'), Wh = sym('w', '\\hat\\omega'), DEL = sym('delta', '\\delta'), ELL = sym('ell', '\\ell'), S0 = sym('s0', 's_0'), I0 = sym('i0', 'i_0');
const lap = '\\nabla^2';
const ind = (ic) => `\\mathbf 1_{\\{i > ${ic}\\}}`;
const icLine = (s0, i0, r0 = `1 - ${s0}`) => `(s,i,r)\\big|_{t=0} \\in \\{(${s0}, 0, ${r0}),\\ (${s0}-${i0}, ${i0}, ${r0}),\\ (0, 0, 1)\\}`;

export function equations(mode) {
  if (mode === 'nondim') {
    const inf = term('inf', ['R0', 'icut'], `${R0s}\\, s\\, i\\, ${ind(IC)}`), rec = term('rec', [], 'i'), wan = term('wan', ['w'], `${Wh}\\, r`);
    const ds = (u) => term('diff', ['delta'], `${DEL}\\, ${lap} ${u}`), di = term('diff', [], `${lap} i`);
    return [
      `\\begin{aligned} \\partial_\\tau s &= -${inf} + ${wan} + ${ds('s')} \\\\ \\partial_\\tau i &= ${inf} - ${rec} + ${di} \\\\ \\partial_\\tau r &= ${rec} - ${wan} + ${ds('r')} \\end{aligned}`,
      `\\xi \\in [0, ${ELL}]^2,\\ \\partial_{\\mathbf n}(s,i,r) = 0;\\quad \\tau = ${G}\\, t,\\ \\xi = x/\\ell_D,\\ \\ell_D = \\sqrt{${DI}/${G}}`,
      `${R0s} = ${B}/${G},\\quad ${Wh} = ${W}/${G},\\quad ${DEL} = ${DS}/${DI},\\quad ${ELL} = ${LL}/\\ell_D`,
      icLine(S0, I0),
      `\\tilde c^* = 2\\sqrt{${R0s}\\, ${S0} - 1},\\quad \\tilde c_{i_c} < \\tilde c^*`,
    ];
  }
  const inf = term('inf', ['beta', 'icut'], `${B}\\, s\\, i\\, ${ind(IC)}`), rec = term('rec', ['gamma'], `${G}\\, i`), wan = term('wan', ['omega'], `${W}\\, r`);
  const ds = (u) => term('diff', ['Ds'], `${DS}\\, ${lap} ${u}`), di = term('diff', ['Di'], `${DI}\\, ${lap} i`);
  return [
    `\\begin{aligned} \\partial_t s &= -${inf} + ${wan} + ${ds('s')} \\\\ \\partial_t i &= ${inf} - ${rec} + ${di} \\\\ \\partial_t r &= ${rec} - ${wan} + ${ds('r')} \\end{aligned}`,
    `x \\in \\Omega = [0, ${LL}]^2,\\quad \\partial_{\\mathbf n} s = \\partial_{\\mathbf n} i = \\partial_{\\mathbf n} r = 0 \\text{ on } \\partial\\Omega`,
    icLine(S0, I0),
    `c^* = 2\\sqrt{${DI}\\,(${B}\\, ${S0} - ${G})},\\quad c_{i_c} < c^*`,
  ];
}

export function substituted(p, mode) {
  const n = (k, v) => sym(k, texNum(v));
  if (mode === 'nondim') {
    const q = toNondim(p);
    const inf = term('inf', ['R0', 'icut'], `${n('R0', q.R0)}\\, s\\, i\\, ${ind(n('icut', q.icut))}`), rec = term('rec', [], 'i'), wan = term('wan', ['w'], `${n('w', q.w)}\\, r`);
    const ds = (u) => term('diff', ['delta'], coef(q.delta, `${lap} ${u}`, n('delta', q.delta))), di = term('diff', [], `${lap} i`);
    return [`\\begin{aligned} \\partial_\\tau s &= ${sumTex([['-', 1, inf], ['+', 1, wan], ['+', q.delta, ds('s')]])} \\\\ \\partial_\\tau i &= ${inf} - ${rec} + ${di} \\\\ \\partial_\\tau r &= ${sumTex([['+', 1, rec], ['-', 1, wan], ['+', q.delta, ds('r')]])} \\end{aligned}`,
      `\\xi \\in [0, ${n('ell', q.ell)}]^2,\\quad (s_0, i_0) = (${n('s0', p.s0)}, ${n('i0', p.i0)})`];
  }
  const inf = term('inf', ['beta', 'icut'], `${n('beta', p.beta)}\\, s\\, i\\, ${ind(n('icut', p.icut))}`), rec = term('rec', ['gamma'], `${n('gamma', p.gamma)}\\, i`), wan = term('wan', ['omega'], `${n('omega', p.omega)}\\, r`);
  const ds = (u) => term('diff', ['Ds'], `${n('Ds', p.Ds)}\\, ${lap} ${u}`), di = term('diff', ['Di'], `${n('Di', p.Di)}\\, ${lap} i`);
  return [`\\begin{aligned} \\partial_t s &= ${sumTex([['-', 1, inf], ['+', 1, wan], ['+', p.Ds, ds('s')]])} \\\\ \\partial_t i &= ${inf} - ${rec} + ${di} \\\\ \\partial_t r &= ${sumTex([['+', 1, rec], ['-', 1, wan], ['+', p.Ds, ds('r')]])} \\end{aligned}`,
    `x \\in [0, ${n('L', p.L)}]^2\\ \\mathrm{km},\\quad (s_0, i_0) = (${n('s0', p.s0)}, ${n('i0', p.i0)})`];
}

// ───────── derived quantities ─────────
export function units(p, mode) {
  const nd = mode === 'nondim';
  return { nd, ts: nd ? p.gamma : 1, ls: nd ? 1 / lengthScale(p) : 1, T: nd ? '' : 'days', X: nd ? '' : 'km', V: nd ? '' : 'km/day', iX: nd ? '' : 'km⁻¹', iT: nd ? '' : 'day⁻¹' };
}

export function derived(p, mode, sim, num) {
  const u = units(p, mode), nd = u.nd, R = R0(p), e = endemic(p), g = grid(p, num), c = cStar(p), wv = thresholdWave(p), tl = tail(p);
  const V = (x) => (x * u.ls) / u.ts;
  const rows = [{ type: 'heading', text: 'One cell: the M3 kinetics' }, { tex: nd ? 'R_0' : 'R_0 = \\beta/\\gamma', value: R }];
  if (e.exists || (R > 1 && p.omega > 0)) {
    const osc = linearOsc(p), J = jacEndemic(p).map((x) => x / u.ts);
    rows.push(
      { tex: 's^* = 1/R_0', value: 1 / R },
      { tex: nd ? 'i^* = \\tfrac{\\hat\\omega(1 - 1/R_0)}{1 + \\hat\\omega}' : 'i^* = \\tfrac{\\omega(1 - 1/R_0)}{\\gamma + \\omega}', value: E.endemic(m3(p)).i, note: e.exists ? `endemic state of M3 (above i_c = ${texNumPlain(p.icut)})` : 'below i_c: not an equilibrium with the threshold' },
      { type: 'jac', tex: 'J(s^*, i^*)', J, an: analyze(J), note: 'M3: a stable focus; alone, every cell spirals into it' },
      { tex: '2\\pi/\\operatorname{Im}\\lambda', value: osc.period * u.ts, unit: u.T, note: `damped oscillation of a single cell (decay rate ${fmt(osc.decay / u.ts)} ${u.iT})` },
    );
  }
  rows.push({ type: 'heading', text: 'Fronts into fresh medium (s₀, 0, 1 − s₀)' });
  if (growth(p) > 0) {
    rows.push(
      { tex: nd ? '\\tilde c^* = 2\\sqrt{R_0 s_0 - 1}' : 'c^* = 2\\sqrt{D_i(\\beta s_0 - \\gamma)}', value: V(c), unit: u.V, note: 'pulled speed without threshold (M5)' },
      { tex: 'c_{i_c}', value: wv ? V(wv.c) : NaN, unit: u.V, note: wv ? `travelling wave with the threshold (shooting): ${((wv.c / c - 1) * 100).toFixed(1)} % vs c*` : 'no travelling wave: the threshold stops the front' },
      { tex: 'c^* - \\pi^2 D_i\\lambda^*/\\ln^2 i_c', value: V(cBD(p)), unit: u.V, note: 'Brunet–Derrida asymptotics (good only for very small i_c)' },
      { tex: 'i_{\\max}^{\\text{wave}}', value: wv ? wv.imax : NaN, note: `peak of the threshold wave (M1 well-mixed: ${M1.peak(R, p.s0, 0).imax.toFixed(4)})` },
      { tex: 's_\\infty', value: sBehind(p), note: 'left behind the first front (M1 final size; waning neglected during the front)' },
    );
  } else rows.push({ tex: 'R_0 s_0', value: R * p.s0, note: 'R₀s₀ ≤ 1: no front, seeds die out' });
  rows.push({ type: 'heading', text: 'Excitability: refractory cycle of a cell' });
  if (Number.isFinite(tl.T)) {
    rows.push(
      { tex: 'T_{\\text{ref}} = \\tfrac{1}{\\omega}\\ln\\tfrac{1 - s_\\infty}{1 - 1/R_0}', value: tl.T * u.ts, unit: u.T, note: 'after a wave, s needs this long to exceed 1/R₀ again: no wave can pass sooner' },
      { tex: 'i_{\\text{tail}} \\approx i_{\\max}\\, e^{-\\int_0^{T_{\\text{ref}}}(\\gamma - \\beta s)\\,dt}', value: tl.itail, note: `estimate; i_tail/i_c = ${fmt(tl.ratio)}: ${tl.regime === 'excitable' ? 'the tail dies out below the threshold before the cell recovers, so the medium is excitable (spirals can persist)' : tl.regime === 'oscillatory' ? 'the tail re-ignites the cell on its own; waves fade into the endemic focus' : 'borderline: spiral waves run into partly recovered cells with lower tails, so here the simulation decides'}` },
    );
  }
  rows.push(
    { type: 'heading', text: 'Uniform endemic state: Fourier modes' },
    { type: 'formula', tex: '\\hat J(k) = J_3(s^*, i^*, r^*) - |k|^2\\operatorname{diag}(D_s, D_i, D_s)', note: 'stability tab: Re λ(k) < 0 for all k > 0 (no Turing instability); spirals are a second attractor' },
    { type: 'heading', text: 'Discretisation' },
    { tex: '\\Delta x = L/n', value: g.dx * u.ls, unit: u.X, note: growth(p) > 0 ? `${fmt(1 / (lamStar(p) * g.dx))} cells per front length 1/λ*` : '' },
    { tex: '\\Delta t', value: g.dt * u.ts, unit: u.T, note: g.limitedBy === 'kinetics' ? 'limited by the kinetics, (β+γ)Δt ≤ 0.05' : 'ν Δx²/D_max' },
    { tex: '\\nu = D_{\\max}\\Delta t/\\Delta x^2', value: g.nu, note: g.nu <= 0.25 ? 'stable: ν ≤ 1/4' : 'UNSTABLE: ν > 1/4 — the checkerboard mode grows' },
  );
  return rows;
}
const fmt = (x) => (Math.abs(x) >= 100 ? x.toFixed(0) : Math.abs(x) >= 1 ? x.toPrecision(3) : x.toPrecision(2));
const texNumPlain = (x) => (x >= 1e-3 ? String(+x.toPrecision(3)) : x.toExponential(0));

/**
 * Theory vs simulation. sim = {tracker, fit, imax, period, mass, mass0, mean, sd} from the running simulation (or null).
 */
export function theory(p, mode, sim) {
  const u = units(p, mode), rows = [], wv = thresholdWave(p), V = (x) => (x * u.ls) / u.ts;
  const f = sim && sim.fit, tr = sim && sim.tracker;
  if (growth(p) > 0) {
    rows.push({ tex: tr && tr.d === 2 ? 'c_{i_c} - D_i\\langle 1/\\rho \\rangle' : 'c_{i_c}\\ (\\text{shooting})', pred: tr && f ? V(predictedSpeed(p, tr, f)) : wv ? V(wv.c) : NaN, meas: f ? V(f.c) : NaN, note: !wv ? (p.Ds > 0 ? 'the wave is shot for immobile s, r (D_s = 0)' : 'no travelling wave') : tr ? (f ? `first front, ${tr.d === 2 ? 'ring' : 'planar'}, fit over t ∈ [${(f.ta * u.ts).toFixed(0)}, ${(f.tb * u.ts).toFixed(0)}]` : 'fitting the first front …') : 'needs a stripe or disc seed (fresh medium)' });
    rows.push({ tex: 'c^* = 2\\sqrt{D_i(\\beta s_0 - \\gamma)}', pred: V(cStar(p)), meas: f ? V(f.c) : NaN, note: 'pure SIRS speed: the threshold makes fronts slower' });
    if (wv) rows.push({ tex: 'i_{\\max}^{\\text{wave}}', pred: wv.imax, meas: sim && Number.isFinite(sim.imax) ? sim.imax : NaN, note: 'peak on the tracking row vs the shot wave' });
  }
  const T = refractory(p);
  if (Number.isFinite(T)) {
    const per = sim && sim.period;
    rows.push({ tex: 'T_{\\text{spiral}} \\ge T_{\\text{ref}}', pred: T * u.ts, meas: per ? per * u.ts : NaN, errText: per ? `×${(per / T).toFixed(2)}` : '—', grade: per ? (per >= T ? 'good' : 'bad') : '', note: per ? 'period at the probe cell (peak to peak of i): a bound, not an equality' : 'period at the probe cell: needs repeated waves' });
  }
  const e = endemic(p);
  if (e.exists && sim && Number.isFinite(sim.mean)) {
    const uni = sim.sd < 1e-3 * Math.max(e.i, 1e-9) + 1e-7, extinct = sim.mean < p.icut;
    rows.push({ tex: '\\bar i \\to i^*\\ (\\text{uniform state})', pred: e.i, meas: sim.mean, errText: uni && !extinct ? undefined : 'n/a', note: extinct ? 'i < i_c everywhere: the disease died out (the disease-free state is stable under the threshold)' : uni ? 'field uniform (spatial sd ≈ 0): the M3 endemic focus' : `not uniform (sd of i on the probe row ${sim.sd.toExponential(1)}): waves, so ī ≠ i* in general` });
  }
  if (sim && sim.mass0) rows.push({ tex: '\\left|\\textstyle\\sum (s+i+r) / \\sum_0 - 1\\right|', pred: 0, meas: Math.abs(sim.mass / sim.mass0 - 1), abs: true, grade: Math.abs(sim.mass / sim.mass0 - 1) < 1e-5 ? 'good' : 'mid', note: 'zero flux, μ = 0: the total is conserved (float32 round-off)' });
  return rows.map((x) => ({ ...x, err: x.errText ? NaN : x.abs ? Math.abs(x.meas - x.pred) : relErr(x.meas, x.pred) }));
}
