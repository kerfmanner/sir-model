// M4 — stochastic SIR. Continuous-time Markov chain on (S, I) with N = S + I + R fixed:
//   (S, I) → (S−1, I+1) at rate a₁ = βSI/N,     (S, I) → (S, I−1) at rate a₂ = γI.
// Simulated exactly (Gillespie's direct method), by binomial τ-leaping, or through the diffusion
// approximation (chemical Langevin equation, Euler–Maruyama, absorbing at I = 0). Pure functions:
// they run in the page's Web Worker and in the Node tests.
import spec from '../../params/stochastic-sir.json' with { type: 'json' };
import { Rng, lgamma } from '../core/prng.js';
import { wilson, quantileSorted, linfit } from '../core/stats.js';
import * as M1 from './sir.js';
import { sym, term, texNum, relErr } from './common.js';

export { spec };
export const kind = 'stochastic';

export const R0 = (p) => p.beta / p.gamma;
export const timeScale = (p) => p.gamma;
export function toNondim(p) { return { R0: p.beta / p.gamma, N: p.N, I0: p.I0, r0: p.r0 }; }
export function fromNondim(q, p) { return { ...p, beta: q.R0 * p.gamma, N: q.N, I0: q.I0, r0: q.r0 }; }

/** Integer population and initial counts; at least one infective. */
export function constrain(p) {
  p.N = Math.max(2, Math.round(p.N));
  p.I0 = Math.min(p.N, Math.max(1, Math.round(p.I0)));
  p.r0 = Math.max(0, Math.min(p.r0, (p.N - p.I0) / p.N));
}
/** Initial counts: R(0) = round(r₀N), S(0) = N − I₀ − R(0). */
export function counts(p) {
  const R = Math.min(p.N - p.I0, Math.round(p.r0 * p.N));
  return { S: p.N - p.I0 - R, I: p.I0, R };
}
/** Effective reproduction number at the start, R = R₀ s₀. */
export const Reff = (p) => R0(p) * counts(p).S / p.N;

/** Exact Gillespie for N ≤ 10⁴, binomial τ-leaping above (cost independent of N). */
export function resolveMethod(p, num) {
  const m = num.method;
  return m === 'ssa' || m === 'leap' || m === 'cle' ? m : p.N <= 1e4 ? 'ssa' : 'leap';
}
export const METHOD_NAME = { ssa: 'Gillespie (exact)', leap: 'binomial τ-leap', cle: 'CLE · Euler–Maruyama' };

// ───────── closed forms (branching process, ODE limit, CLT) ─────────

/** Probability of a minor outbreak (extinction of the approximating branching process): min(1, 1/R)^I₀. */
export function extinctionProb(p) { const R = Reff(p); return R <= 1 ? 1 : Math.pow(1 / R, p.I0); }

/** Mean number of new infections in a minor outbreak: I₀/(R−1) (R > 1, dual process) or I₀R/(1−R) (R < 1). */
export function minorMean(p) { const R = Reff(p); return R > 1 ? p.I0 / (R - 1) : R < 1 ? p.I0 * R / (1 - R) : Infinity; }

/**
 * Size distribution of minor outbreaks in the branching approximation (linear birth–death process with
 * birth rate β, death rate γ, I₀ ancestors): n births before extinction means n + I₀ deaths, and by the
 * ballot theorem  P(Z = n) = I₀/(2n+I₀) · C(2n+I₀, n) · pⁿ (1−p)^{n+I₀},  p = R/(1+R).
 * Summed over n it gives min(1, 1/R)^{I₀}.
 */
export function minorPmf(p, n) {
  const R = Reff(p), a = p.I0, lp = Math.log(R / (1 + R)), lq = -Math.log(1 + R);
  return Math.exp(Math.log(a / (2 * n + a)) + lgamma(2 * n + a + 1) - lgamma(n + 1) - lgamma(n + a + 1) + n * lp + (n + a) * lq);
}

/** Deterministic (ODE) limit from the same initial fractions. */
export function odeInit(p) { const c = counts(p); return { beta: p.beta, gamma: p.gamma, s0: c.S / p.N, i0: c.I / p.N }; }
export function ode(p) { return M1.simulate(odeInit(p), { method: 'rk45', tol: 1e-10, dt: 0.1 }); }

/** Final size of the ODE as new infections per capita, z∞ = s₀ − s∞. */
export function odeFinal(p) { const q = odeInit(p); return q.s0 - M1.finalSize(R0(p), q.s0, q.i0); }

/**
 * CLT for major outbreaks (Markovian infectious period, I₀ = o(N)): the epidemic runs among the
 * N' = s₀N initial susceptibles with R = R₀s₀; with 1 − ζ = e^{−Rζ},
 *   √N'(Z/N' − ζ) → N(0, σ²),  σ² = ζ(1−ζ)(1 + R²(1−ζ)) / (1 − R(1−ζ))².
 * Returned as the standard deviation of Z/N.
 */
export function cltSd(p) {
  const R = Reff(p), s0 = counts(p).S / p.N;
  if (!(R > 1)) return NaN;
  const zeta = 1 - M1.finalSize(R, 1, 0), u = 1 - zeta;
  const sig2 = zeta * u * (1 + R * R * u) / (1 - R * u) ** 2;
  return Math.sqrt(sig2 * s0 / p.N);
}

// ───────── single sample paths ─────────
// Each simulator records (S, I) on a uniform grid of G points on [0, T] when `rec` is given, and stops
// when I = 0 (or, for the extinction estimator, once `stopCum` new infections make the run "major").

function ssa(c, p, rng, rec, stopCum) {
  let S = c.S, I = c.I, t = 0, g = 0, cum = 0, peak = I, tPeak = 0, events = 0;
  const b = p.beta / p.N, gam = p.gamma;
  const G = rec ? rec.G : 0, dtg = rec ? rec.T / (G - 1) : 0;
  while (I > 0) {
    const a1 = b * S * I, a0 = a1 + gam * I;
    t -= Math.log(rng.uniform()) / a0;
    while (g < G && g * dtg < t) { rec.S[g] = S; rec.I[g] = I; g++; }   // state on [t_prev, t)
    if (rng.uniform() * a0 < a1) { S--; I++; cum++; if (I > peak) { peak = I; tPeak = t; } } else I--;
    events++;
    if (cum >= stopCum) break;
  }
  for (; g < G; g++) { rec.S[g] = S; rec.I[g] = I; }
  return { S, I, t, cum, peak, tPeak, events };
}

function leap(c, p, rng, rec, stopCum, h, tCap) {
  let S = c.S, I = c.I, t = 0, g = 0, cum = 0, peak = I, tPeak = 0, events = 0;
  const bN = p.beta / p.N, pRec = -Math.expm1(-p.gamma * h);
  const G = rec ? rec.G : 0, dtg = rec ? rec.T / (G - 1) : 0;
  while (I > 0 && t < tCap) {
    while (g < G && g * dtg < t + h) { rec.S[g] = S; rec.I[g] = I; g++; }
    // each susceptible escapes infection over [t, t+h) with probability e^{−βIh/N}; each infective recovers w.p. 1 − e^{−γh}
    const nInf = rng.binomial(S, -Math.expm1(-bN * I * h)), nRec = rng.binomial(I, pRec);
    S -= nInf; I += nInf - nRec; cum += nInf; t += h; events++;
    if (I > peak) { peak = I; tPeak = t; }
    if (cum >= stopCum) break;
  }
  for (; g < G; g++) { rec.S[g] = S; rec.I[g] = I; }
  return { S, I, t, cum, peak, tPeak, events };
}

function cle(c, p, rng, rec, stopCum, h, tCap) {
  let S = c.S, I = c.I, t = 0, g = 0, cum = 0, peak = I, tPeak = 0, events = 0;
  const bN = p.beta / p.N, gam = p.gamma, sh = Math.sqrt(h);
  const G = rec ? rec.G : 0, dtg = rec ? rec.T / (G - 1) : 0;
  while (I > 0 && t < tCap) {
    while (g < G && g * dtg < t + h) { rec.S[g] = S; rec.I[g] = I; g++; }
    const a1 = bN * S * I, a2 = gam * I, R = p.N - S - I;
    // Euler–Maruyama increments, kept feasible: at most S infections, and R = N − S − I ≥ 0
    const inf = Math.min(S, a1 * h + Math.sqrt(a1) * sh * rng.normal());
    const out = Math.max(-R, a2 * h + Math.sqrt(a2) * sh * rng.normal());
    S -= inf; I += inf - out;
    cum += inf; t += h; events++;
    if (I > peak) { peak = I; tPeak = t; }
    if (I <= 0) { I = 0; break; }                 // absorbing boundary
    if (cum >= stopCum) break;
  }
  for (; g < G; g++) { rec.S[g] = S; rec.I[g] = I; }
  return { S, I, t, cum, peak, tPeak, events };
}

/** Independent, reproducible stream for run k of a given seed. */
export const runSeed = (seed, k) => (Math.imul(seed >>> 0, 0x9E3779B1) ^ Math.imul(k + 1, 0x85EBCA77)) >>> 0;

/** One sample path. method ∈ {ssa, leap, cle}. */
export function samplePath(p, method, rng, { rec = null, stopCum = Infinity, h = 0.05, tCap = Infinity } = {}) {
  const c = counts(p);
  if (method === 'ssa') return ssa(c, p, rng, rec, stopCum);
  if (method === 'leap') return leap(c, p, rng, rec, stopCum, h, tCap);
  return cle(c, p, rng, rec, stopCum, h, tCap);
}

/** Minor/major cut in new infections: half the deterministic final size (∞ when R ≤ 1: no major outbreaks). */
export function majorCut(p) { return Reff(p) > 1 ? Math.max(1, 0.5 * odeFinal(p) * p.N) : Infinity; }

// ───────── ensemble ─────────

export class Ensemble {
  constructor(p, num, { seed = 1, G = 300, keep = 40 } = {}) {
    this.p = { ...p }; this.num = { ...num }; this.seed = seed >>> 0;
    this.runs = Math.round(num.runs); this.G = G; this.keep = Math.min(keep, this.runs);
    this.method = resolveMethod(p, num);
    this.ode = ode(p);
    this.T = 1.25 * this.ode.meas.tView + 4 / p.gamma;
    this.cut = majorCut(p);
    this.S = new Float32Array(this.runs * G); this.I = new Float32Array(this.runs * G);
    this.final = new Float64Array(this.runs); this.peak = new Float64Array(this.runs); this.tPeak = new Float64Array(this.runs);
    this.tEnd = new Float64Array(this.runs); this.events = new Float64Array(this.runs);
    this.done = 0; this.ms = 0;
    this._rec = { G, T: this.T, S: new Float64Array(G), I: new Float64Array(G) };
  }
  /** Simulate runs until done or `budgetMs` of wall time has passed. Returns the number done. */
  step(budgetMs = Infinity) {
    const t0 = now(), r = this._rec, G = this.G, N = this.p.N;
    while (this.done < this.runs && now() - t0 < budgetMs) {
      const k = this.done++;
      const o = samplePath(this.p, this.method, new Rng(runSeed(this.seed, k)), { rec: r, h: this.num.dt, tCap: 50 * this.T });
      for (let g = 0; g < G; g++) { this.S[k * G + g] = r.S[g] / N; this.I[k * G + g] = r.I[g] / N; }
      this.final[k] = counts(this.p).S - o.S; this.peak[k] = o.peak / N; this.tPeak[k] = o.tPeak; this.tEnd[k] = o.t; this.events[k] = o.events;
    }
    this.ms += now() - t0;
    return this.done;
  }
  /** Means and 5–95 % bands on the grid (all runs and major outbreaks only), sample paths, final-size statistics. */
  summary() {
    const n = this.done, G = this.G, N = this.p.N;
    const t = Float64Array.from({ length: G }, (_, g) => (g * this.T) / (G - 1));
    const major = new Uint8Array(n);
    let nMinor = 0;
    for (let k = 0; k < n; k++) { major[k] = this.final[k] >= this.cut ? 1 : 0; nMinor += 1 - major[k]; }
    const bands = (X, which) => {
      const mean = new Float64Array(G), lo = new Float64Array(G), hi = new Float64Array(G), col = new Float64Array(n);
      for (let g = 0; g < G; g++) {
        let m = 0, c = 0;
        for (let k = 0; k < n; k++) if (!which || major[k]) { col[c++] = X[k * G + g]; m += X[k * G + g]; }
        if (!c) { mean[g] = lo[g] = hi[g] = NaN; continue; }
        const v = col.subarray(0, c).sort();
        mean[g] = m / c; lo[g] = quantileSorted(v, 0.05); hi[g] = quantileSorted(v, 0.95);
      }
      return { mean, lo, hi };
    };
    const paths = [];
    for (let k = 0; k < Math.min(this.keep, n); k++) paths.push({ s: this.S.slice(k * G, (k + 1) * G), i: this.I.slice(k * G, (k + 1) * G), major: !!major[k] });
    const st = (pred) => { let m = 0, c = 0; for (let k = 0; k < n; k++) if (pred(k)) { m += this.final[k]; c++; } m = c ? m / c : NaN; let v = 0; for (let k = 0; k < n; k++) if (pred(k)) v += (this.final[k] - m) ** 2; return { mean: m, sd: c > 1 ? Math.sqrt(v / (c - 1)) : NaN, n: c }; };
    const maj = st((k) => major[k]), min = st((k) => !major[k]);
    let pk = 0, ev = 0; for (let k = 0; k < n; k++) { if (major[k]) pk += this.peak[k]; ev += this.events[k]; }
    return {
      done: n, runs: this.runs, method: this.method, T: this.T, t, cut: this.cut, ms: this.ms,
      all: { s: bands(this.S, false), i: bands(this.I, false) },
      major: { s: bands(this.S, true), i: bands(this.I, true) },
      paths, final: this.final.slice(0, n), isMajor: major,
      nMinor, qHat: n ? nMinor / n : NaN, ci: n ? wilson(nMinor, n) : [NaN, NaN],
      majorMean: maj.mean / N, majorSd: maj.sd / N, nMajor: maj.n, minorMean: min.mean, minorSd: min.sd,
      peakMajor: maj.n ? pk / maj.n : NaN, eventsMean: n ? ev / n : NaN,
    };
  }
}
const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());

/** Extinction estimator: runs stop as soon as they become major (≥ cut new infections). */
export function extinctionTrial(p, method, runs, seed, h = 0.05) {
  const cut = majorCut(p);
  let minor = 0;
  for (let k = 0; k < runs; k++) {
    const o = samplePath(p, method, new Rng(runSeed(seed, k)), { stopCum: cut, h, tCap: 1e7 });
    if (o.cum < cut) minor++;
  }
  const [lo, hi] = wilson(minor, runs);
  return { minor, runs, qHat: minor / runs, lo, hi, q: extinctionProb(p) };
}

/**
 * Kurtz: for a fixed initial fraction i₀, sup_t |I_N(t)/N − i(t)| = O_P(N^{−1/2}).
 * Mean sup-norm deviation over major outbreaks (exact SSA) for one N.
 */
export function kurtzPoint(p, N, runs, seed, { i0 = 0.05, G = 200 } = {}) {
  const q = { ...p, N, I0: Math.max(1, Math.round(i0 * N)), r0: 0 };
  const ref = ode(q), T = ref.meas.tView, rec = { G, T, S: new Float64Array(G), I: new Float64Array(G) };
  const iRef = Float64Array.from({ length: G }, (_, g) => ref.tr.at((g * T) / (G - 1))[1]);
  const cut = majorCut(q), errs = [];
  for (let k = 0; k < runs; k++) {
    const o = samplePath(q, 'ssa', new Rng(runSeed(seed + 7919 * N, k)), { rec });
    if (counts(q).S - o.S < cut) continue;
    let e = 0; for (let g = 0; g < G; g++) e = Math.max(e, Math.abs(rec.I[g] / N - iRef[g]));
    errs.push(e);
  }
  const m = errs.reduce((a, b) => a + b, 0) / errs.length;
  const sd = Math.sqrt(errs.reduce((a, b) => a + (b - m) ** 2, 0) / Math.max(1, errs.length - 1));
  return { N, err: m, se: sd / Math.sqrt(errs.length), n: errs.length };
}
export function kurtzFit(points) {
  const f = linfit(points.map((x) => Math.log10(x.N)), points.map((x) => Math.log10(x.err)));
  return { slope: f.b, intercept: f.a };
}
export const KURTZ_NS = [100, 316, 1000, 3162, 10000, 31623, 100000];

// ───────── phase plane (the deterministic limit) ─────────
export const field = (p) => M1.field({ beta: p.beta, gamma: p.gamma });
export const nullclines = (p) => M1.nullclines({ beta: p.beta, gamma: p.gamma });
export const equilibriumSets = (p) => M1.equilibriumSets({ beta: p.beta, gamma: p.gamma });

// ───────── equations ─────────
const B = sym('beta', '\\beta'), G_ = sym('gamma', '\\gamma'), Ns = sym('N', 'N'), I0s = sym('I0', 'I_0'), r0s = sym('r0', 'r_0'), R0s = sym('R0', 'R_0');

export function equations(mode) {
  const nd = mode === 'nondim';
  const a1 = term('inf', nd ? ['R0', 'N'] : ['beta', 'N'], nd ? `\\tfrac{${R0s}}{${Ns}}\\,S I` : `\\tfrac{${B}}{${Ns}}\\,S I`);
  const a2 = term('rec', nd ? [] : ['gamma'], nd ? 'I' : `${G_}\\, I`);
  const d = nd ? 'd\\tau' : 'dt', dot = nd ? "{}'" : '\\dot';
  return [
    `\\begin{aligned} (S, I) &\\xrightarrow{\\;a_1\\;} (S-1,\\, I+1), & a_1 &= ${a1} \\\\ (S, I) &\\xrightarrow{\\;a_2\\;} (S,\\, I-1), & a_2 &= ${a2} \\end{aligned}`,
    `\\tfrac{d}{${d}} P_{S,I} = a_1 P_{S+1,I-1} + a_2 P_{S,I+1} - (a_1 + a_2) P_{S,I}\\ \\text{(rates at the source state)}`,
    `\\text{CLE: } dS = -a_1\\,${d} - \\sqrt{a_1}\\,dW_1,\\quad dI = (a_1 - a_2)\\,${d} + \\sqrt{a_1}\\,dW_1 - \\sqrt{a_2}\\,dW_2`,
    nd
      ? `${Ns}\\to\\infty:\\ s' = -${R0s} s i,\\ i' = (${R0s} s - 1) i;\\quad \\tau = ${G_} t,\\ ${R0s} = ${B}/${G_}`
      : `${Ns}\\to\\infty:\\ \\tfrac{S}{N} \\to s,\\ ${dot} s = -${B} s i,\\ ${dot} i = ${B} s i - ${G_} i`,
    `I(0) = ${I0s},\\quad R(0) = \\operatorname{round}(${r0s} ${Ns}),\\quad S(0) = ${Ns} - ${I0s} - R(0);\\qquad q = \\bigl(1/(${R0s} s_0)\\bigr)^{${I0s}}`,
  ];
}
export function substituted(p, mode) {
  const n = (k, v) => sym(k, texNum(v, 4)), c = counts(p), nd = mode === 'nondim';
  const a1 = nd
    ? term('inf', ['R0', 'N'], `\\tfrac{${n('R0', R0(p))}}{${n('N', p.N)}}\\,S I`)
    : term('inf', ['beta', 'N'], `\\tfrac{${n('beta', p.beta)}}{${n('N', p.N)}}\\,S I = ${texNum(p.beta / p.N, 3)}\\,S I`);
  const a2 = nd ? term('rec', [], 'I') : term('rec', ['gamma'], `${n('gamma', p.gamma)}\\, I`);
  const q = extinctionProb(p);
  return [
    `a_1 = ${a1},\\qquad a_2 = ${a2}`,
    `S(0) = ${c.S},\\ I(0) = ${sym('I0', String(c.I))},\\ R(0) = ${c.R};\\quad q = ${Reff(p) > 1 ? `(1/${texNum(Reff(p), 3)})^{${p.I0}} = ${texNum(q, 3)}` : '1'}`,
  ];
}

// ───────── derived quantities / theory vs simulation ─────────
export function derived(p, mode, ens, num) {
  const R = R0(p), Re = Reff(p), c = counts(p), q = extinctionProb(p), z = odeFinal(p), sd = cltSd(p);
  const pk = M1.peak(R, c.S / p.N, c.I / p.N), method = resolveMethod(p, num);
  const rows = [
    { tex: mode === 'nondim' ? 'R_0' : 'R_0 = \\beta/\\gamma', value: R },
  ];
  if (c.R > 0) rows.push({ tex: 'R = R_0 s_0', value: Re, note: 'effective reproduction number at t = 0' });
  rows.push(
    { type: 'heading', text: 'Early phase: branching process' },
    { tex: 'q = \\min(1, 1/R)^{I_0}', value: q, note: q < 1e-9 ? 'minor outbreaks are practically impossible' : 'probability of a minor outbreak (extinction)' },
    ...(q < 1e-9 ? [] : [
      { tex: '1 - q', value: 1 - q, note: 'probability of a major outbreak' },
      { tex: Re > 1 ? '\\mathbb E[Z \\mid \\text{minor}] = I_0/(R-1)' : '\\mathbb E[Z] = I_0 R/(1-R)', value: minorMean(p), note: 'new infections; dual (subcritical) process' },
    ]),
    { type: 'heading', text: 'Major outbreak: law of large numbers + CLT' },
    { tex: 'z_\\infty = s_0 - s_\\infty', value: z, note: 'ODE final size (new infections per capita)' },
    { tex: 'N z_\\infty', value: z * p.N, note: 'expected cases in a major outbreak' },
  );
  if (Re > 1) rows.push({ tex: '\\operatorname{sd}(Z/N) = \\sigma\\sqrt{s_0/N}', value: sd, note: 'σ² = ζ(1−ζ)(1+R²(1−ζ))/(1−R(1−ζ))², 1−ζ = e^{−Rζ}' });
  rows.push(
    { tex: 'i_{\\max}', value: pk.imax, note: 'ODE peak' },
    { tex: '1/\\sqrt N', value: 1 / Math.sqrt(p.N), note: 'scale of the fluctuations around the ODE (Kurtz)' },
    { type: 'heading', text: 'Simulation' },
    { type: 'text', tex: '\\text{method}', text: METHOD_NAME[method] },
  );
  if (method === 'ssa') rows.push({ tex: '\\mathbb E[\\#\\text{events}]', value: c.I + 2 * p.N * z * (1 - q), note: '≈ I₀ + 2Nz∞(1 − q): one exponential clock per event' });
  else rows.push({ tex: '\\Delta t\\,(\\beta + \\gamma)', value: num.dt * (p.beta + p.gamma), note: 'relative change of the rates per step; the bias of the final size is O(Δt)' });
  if (ens) rows.push({ tex: '\\text{wall time}', value: ens.ms / 1000, unit: 's', note: `${ens.done} runs, ${Math.round(ens.eventsMean)} ${method === 'ssa' ? 'events' : 'steps'} per run on average` });
  return rows;
}

export function theory(p, mode, ens, kz) {
  if (!ens || !ens.done) return [];
  const q = extinctionProb(p), rows = [];
  // Monte Carlo estimates are graded by their distance in standard errors (|z| ≤ 2 good, ≤ 3 borderline),
  // so a bias of the method is flagged even when the relative error is tiny, and noise is not.
  const zrow = (r, se) => {
    const z = se > 0 ? (r.meas - r.pred) / se : NaN;
    return { ...r, note: `${r.note}${Number.isFinite(z) ? ` · ${z.toFixed(1)} SE` : ''}`, grade: !Number.isFinite(z) ? undefined : Math.abs(z) <= 2 ? 'good' : Math.abs(z) <= 3 ? 'mid' : 'bad' };
  };
  const inCI = q >= ens.ci[0] - 1e-12 && q <= ens.ci[1] + 1e-12;
  rows.push({ tex: 'P(\\text{minor})', pred: q, meas: ens.qHat, note: `95 % CI [${ens.ci[0].toFixed(3)}, ${ens.ci[1].toFixed(3)}] ${inCI ? '∋ q ✓' : '∌ q'}`, abs: q === 1 || q < 1e-9, grade: inCI ? 'good' : 'bad' });
  if (Reff(p) > 1 && ens.nMajor > 1) {
    const z = odeFinal(p), sd = cltSd(p);
    rows.push(zrow({ tex: '\\mathbb E[Z/N \\mid \\text{major}]', pred: z, meas: ens.majorMean, note: `LLN, ${ens.nMajor} runs` }, ens.majorSd / Math.sqrt(ens.nMajor)));
    rows.push(zrow({ tex: '\\operatorname{sd}(Z/N \\mid \\text{major})', pred: sd, meas: ens.majorSd, note: 'CLT' }, ens.majorSd / Math.sqrt(2 * ens.nMajor)));
  }
  if (ens.nMinor > 1 && q >= 1e-9 && Number.isFinite(minorMean(p))) rows.push(zrow({ tex: '\\mathbb E[Z \\mid \\text{minor}]', pred: minorMean(p), meas: ens.minorMean, note: 'branching' }, ens.minorSd / Math.sqrt(ens.nMinor)));
  if (ens.nMajor > 1) rows.push({ tex: '\\mathbb E[\\max_t i \\mid \\text{major}]', pred: M1.peak(R0(p), counts(p).S / p.N, counts(p).I / p.N).imax, meas: ens.peakMajor, note: 'ODE peak; Jensen: E max ≥ max E, bias O(N^−½)', grade: 'mid' });
  if (kz && kz.points.length >= 3) { const d = Math.abs(kz.fit.slope + 0.5); rows.push({ tex: '\\text{Kurtz slope}', pred: -0.5, meas: kz.fit.slope, note: 'log–log, sup-norm', grade: d < 0.05 ? 'good' : d < 0.1 ? 'mid' : 'bad' }); }
  return rows.map((x) => ({ ...x, err: x.abs ? Math.abs(x.meas - x.pred) : relErr(x.meas, x.pred) }));
}
