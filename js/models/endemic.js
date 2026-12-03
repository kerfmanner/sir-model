// Shared mathematics of the endemic SIR family (M2: ω = 0; M3: ω > 0, μ ≥ 0):
//   ṡ = μ − βsi − μs + ωr,   i̇ = βsi − (γ+μ)i,   ṙ = γi − (ω+μ)r,   s + i + r = 1.
import { integrate, analyze, relErr } from './common.js';

const mu = (p) => p.mu ?? 0, om = (p) => p.omega ?? 0;
export const R0 = (p) => p.beta / (p.gamma + mu(p));

export function rhs(p) {
  const b = p.beta, g = p.gamma, m = mu(p), w = om(p);
  return (t, y, o) => {
    const inf = b * y[0] * y[1];
    o[0] = m - inf - m * y[0] + w * y[2];
    o[1] = inf - (g + m) * y[1];
    o[2] = g * y[1] - (w + m) * y[2];
  };
}
/** Planar field on the simplex, r = 1 − s − i. */
export function field(p) {
  const b = p.beta, g = p.gamma, m = mu(p), w = om(p);
  return (s, i, o) => { const inf = b * s * i; o[0] = m * (1 - s) - inf + w * (1 - s - i); o[1] = inf - (g + m) * i; };
}
export function jacobian(p, s, i) {
  const b = p.beta, g = p.gamma, m = mu(p), w = om(p);
  return [-m - b * i - w, -b * s - w, b * i, b * s - g - m];
}
export const y0 = (p) => [p.s0, p.i0, Math.max(0, 1 - p.s0 - p.i0)];

/** Endemic equilibrium s* = 1/R0, i* = (ω+μ)(1 − 1/R0)/(ω+μ+γ), r* = γ i* ÷ (ω+μ). */
export function endemic(p) {
  const R = R0(p), m = mu(p), w = om(p);
  const s = 1 / R, i = (w + m) * (1 - s) / (w + m + p.gamma);
  return { s, i, r: w + m > 0 ? p.gamma * i / (w + m) : 1 - s, exists: R > 1 && w + m > 0 };
}

/** Closed-form J* at the endemic equilibrium: [[−(μ+ω+βi*), −(γ+μ+ω)], [βi*, 0]]. */
export function jacEndemic(p) {
  const e = endemic(p), bi = p.beta * e.i, m = mu(p), w = om(p);
  return [-(m + w + bi), -(p.gamma + m + w), bi, 0];
}

/** All equilibria (also unphysical ones, for bifurcation diagrams), with eigen-analysis. */
export function equilibriaAll(p) {
  const out = [];
  const Jd = jacobian(p, 1, 0), ad = analyze(Jd);
  out.push({ key: 'dfe', label: '\\text{DFE }(1,0)', s: 1, i: 0, J: Jd, an: ad, physical: true, stable: ad.cls.stable === true });
  const e = endemic(p);
  if (mu(p) + om(p) > 0) {
    const Je = jacEndemic(p), ae = analyze(Je);
    out.push({ key: 'ee', label: '(s^*, i^*)', s: e.s, i: e.i, J: Je, an: ae, physical: e.exists, stable: ae.cls.stable === true });
  }
  return out;
}
export function equilibria(p) {
  return equilibriaAll(p).filter((e) => e.physical && e.s <= 1 && e.i >= 0).map((e) => ({ ...e, stability: e.an.cls.stable === true ? 'stable' : e.an.cls.stable === false ? 'unstable' : 'neutral' }));
}

export function nullclines(p) {
  const b = p.beta, m = mu(p), w = om(p), sc = 1 / R0(p);
  const pts = [];
  for (let k = 1; k <= 400; k++) {
    const s = k / 400, i = (m + w) * (1 - s) / (b * s + w);
    if (i >= 0 && s + i <= 1 + 1e-9) pts.push([s, i]);
    else if (pts.length && i > 1) continue;
  }
  // ṡ = 0 meets the hypotenuse s + i = 1 where μ(1−s) = βs(1−s) ⇒ s = μ/β, or (ω>0) at s → 0
  const lab = w === 0 ? '\\tfrac{\\mu(1-s)}{\\beta s}' : m === 0 ? '\\tfrac{\\omega(1-s)}{\\beta s + \\omega}' : '\\tfrac{(\\mu+\\omega)(1-s)}{\\beta s + \\omega}';
  const out = [{ key: 'sdot', color: 'S', label: `\\dot s = 0:\\; i = ${lab}`, polylines: [pts], labelAt: labelPoint(pts) }];
  if (sc <= 1) out.push({ key: 'idot', color: 'I', label: '\\dot i = 0:\\; s = 1/R_0', polylines: [[[sc, 0], [sc, 1 - sc]], [[0, 0], [1, 0]]], labelAt: [sc, Math.min(0.85 * (1 - sc), 0.72)] });
  else out.push({ key: 'idot', color: 'I', label: '\\dot i = 0:\\; i = 0', polylines: [[[0, 0], [1, 0]]] });
  return out;
}
function labelPoint(pts) {
  // the point of the curve closest to height i = 0.33 (away from the equilibria near the s-axis)
  let best = pts[0] || [0.5, 0.2];
  for (const q of pts) if (Math.abs(q[1] - 0.33) < Math.abs(best[1] - 0.33)) best = q;
  return [best[0] + 0.015, best[1]];
}

/** Slowest decay rate at the attracting equilibrium (sets the simulation horizon). */
export function slowRate(p) {
  const eqs = equilibriaAll(p).filter((e) => e.physical);
  const st = eqs.find((e) => e.key === 'ee' && e.stable) || eqs.find((e) => e.stable) || eqs[0];
  return Math.max(1e-7, Math.min(Math.abs(st.an.l1.re), Math.abs(st.an.l2.re)));
}

export function horizon(p, num) {
  if (num.T > 0) return num.T;
  const g = p.gamma + mu(p);
  return Math.min(2e5, Math.max(60 / g, 14 / slowRate(p)));
}

export function simulate(p, num) {
  const tMax = horizon(p, num);
  const n = num.method === 'rk4' ? { ...num, dt: Math.max(num.dt, tMax / 4e5) } : num;
  const tr = integrate(rhs(p), y0(p), n, { tMax });
  return { tr, meas: measure(p, tr), tMax, dtUsed: n.dt };
}

/** Lyapunov function of M2 (ω = 0): V = s − s* ln s + i − i* ln i. */
export function lyapunov(p, s, i) {
  const e = endemic(p);
  return s - e.s * Math.log(s) + i - e.i * Math.log(i);
}

export function measure(p, tr) {
  const n = tr.n, e = endemic(p), R = R0(p);
  const target = R > 1 && e.exists ? e : { s: 1, i: 0 };
  let cons = 0;
  for (let k = 0; k < n; k++) cons = Math.max(cons, Math.abs(tr.get(k, 0) + tr.get(k, 1) + tr.get(k, 2) - 1));
  const sT = tr.get(n - 1, 0), iT = tr.get(n - 1, 1);
  // oscillation: upward crossings of i − i* and peaks of |i − i*| in the linear regime
  let period = NaN, decay = NaN;
  if (target.i > 0) {
    const ups = [], peaks = [];
    let prev = tr.get(0, 1) - target.i;
    for (let k = 1; k < n; k++) {
      const d = tr.get(k, 1) - target.i;
      if (prev < 0 && d >= 0) ups.push(tr.t[k - 1] + (tr.t[k] - tr.t[k - 1]) * (-prev) / (d - prev));
      if (k < n - 1) {
        const dn = tr.get(k + 1, 1) - target.i;
        if (d > 0 && d >= prev && d > dn) peaks.push([tr.t[k], d]);
      }
      prev = d;
    }
    // linear regime: the late crossings (amplitude has decayed)
    const lin = peaks.filter(([, a]) => a < 0.25 * target.i && a > 1e-9 * target.i);
    const upsLin = lin.length ? ups.filter((t) => t >= lin[0][0] - 1e-9) : [];
    const use = upsLin.length >= 3 ? upsLin : ups.length >= 4 ? ups.slice(-4) : [];
    if (use.length >= 2) period = (use[use.length - 1] - use[0]) / (use.length - 1);
    if (lin.length >= 2) {
      const a = lin[0], b = lin[lin.length - 1];
      if (b[0] > a[0]) decay = Math.log(a[1] / b[1]) / (b[0] - a[0]);
    }
  }
  // Lyapunov monotonicity (ω = 0 only)
  let dVmax = NaN;
  if (om(p) === 0 && e.exists) {
    let V = lyapunov(p, tr.get(0, 0), tr.get(0, 1));
    dVmax = -Infinity;
    for (let k = 1; k < n; k++) { const V2 = lyapunov(p, tr.get(k, 0), tr.get(k, 1)); dVmax = Math.max(dVmax, V2 - V); V = V2; }
  }
  return {
    sT, iT, target, distS: relErr(sT, target.s), distI: target.i > 0 ? relErr(iT, target.i) : Math.abs(iT),
    period, decay, dVmax, consDrift: cons, steps: tr.steps, rejected: tr.rejected, tView: tr.tEnd, tEnd: tr.tEnd,
  };
}

/** Largest |λ(J)| along the orbit (RK4 stability readout). */
export function stiffness(p, sim) {
  const tr = sim.tr; let lm = 0;
  const stride = Math.max(1, Math.floor(tr.n / 200));
  for (let k = 0; k < tr.n; k += stride) {
    const a = analyze(jacobian(p, tr.get(k, 0), tr.get(k, 1)));
    lm = Math.max(lm, Math.hypot(a.l1.re, a.l1.im), Math.hypot(a.l2.re, a.l2.im));
  }
  return lm;
}

/** Linear prediction at the endemic equilibrium: period 2π/Im λ and decay rate −Re λ. */
export function linearOsc(p) {
  const a = analyze(jacEndemic(p));
  return { period: a.l1.im !== 0 ? 2 * Math.PI / Math.abs(a.l1.im) : NaN, decay: -a.l1.re, an: a, zeta: -a.tr / (2 * Math.sqrt(Math.max(a.det, 1e-300))) };
}
