// Seeded pseudo-random numbers. Every stochastic result on the site goes through Rng(seed),
// so a (parameters, seed) pair reproduces a run exactly, in the browser and in Node.

/** splitmix32: expands one 32-bit seed into a stream of well-mixed words (used to seed xoshiro). */
function splitmix32(a) {
  return function () {
    a |= 0; a = (a + 0x9e3779b9) | 0;
    let t = a ^ (a >>> 16); t = Math.imul(t, 0x21f0aaad);
    t ^= t >>> 15; t = Math.imul(t, 0x735a2d97);
    return ((t ^= t >>> 15) >>> 0);
  };
}

/** mulberry32: tiny 32-bit generator, returns floats in [0, 1). */
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** xoshiro128**: 128-bit state, period 2^128 − 1. Returns raw uint32. */
export function xoshiro128ss(seed) {
  const sm = splitmix32(seed >>> 0);
  let a = sm(), b = sm(), c = sm(), d = sm();
  if ((a | b | c | d) === 0) a = 1;
  return function () {
    const r = Math.imul(rotl(Math.imul(b, 5), 7), 9) >>> 0;
    const t = b << 9;
    c ^= a; d ^= b; b ^= c; a ^= d; c ^= t; d = rotl(d, 11);
    return r;
  };
}
function rotl(x, k) { return (x << k) | (x >>> (32 - k)); }

const INV32 = 1 / 4294967296;

// Lanczos approximation (g = 7, n = 9), |rel. err| < 1e-14 for x > 0.
const LG = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
  -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
  1.5056327351493116e-7];
export function lgamma(x) {
  if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
  x -= 1;
  let a = LG[0];
  const t = x + 7.5;
  for (let i = 1; i < 9; i++) a += LG[i] / (x + i);
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}

export class Rng {
  constructor(seed = 1) {
    this.seed = seed >>> 0;
    this.next32 = xoshiro128ss(this.seed);
    this._spare = null;
  }
  /** Uniform on the open interval (0, 1): never returns 0, so −ln U is finite. */
  uniform() { return (this.next32() + 0.5) * INV32; }
  /** Integer in {0, …, n − 1}. */
  int(n) { return Math.floor(this.uniform() * n); }
  /** Exponential with the given rate. */
  exp(rate) { return -Math.log(this.uniform()) / rate; }
  /** Standard normal (Marsaglia polar method). */
  normal() {
    if (this._spare !== null) { const z = this._spare; this._spare = null; return z; }
    let u, v, s;
    do { u = 2 * this.uniform() - 1; v = 2 * this.uniform() - 1; s = u * u + v * v; } while (s >= 1 || s === 0);
    const m = Math.sqrt(-2 * Math.log(s) / s);
    this._spare = v * m;
    return u * m;
  }
  /** Poisson(λ): inversion for λ < 10, PTRS transformed rejection (Hörmann 1993) otherwise. Exact. */
  poisson(lam) {
    if (!(lam > 0)) return 0;
    if (lam < 10) {
      let k = 0, p = Math.exp(-lam), F = p;
      const u = this.uniform();
      while (u > F && k < 1000) { k++; p *= lam / k; F += p; }
      return k;
    }
    const slam = Math.sqrt(lam), loglam = Math.log(lam);
    const b = 0.931 + 2.53 * slam, a = -0.059 + 0.02483 * b;
    const invalpha = 1.1239 + 1.1328 / (b - 3.4), vr = 0.9277 - 3.6224 / (b - 2);
    for (;;) {
      const U = this.uniform() - 0.5, V = this.uniform(), us = 0.5 - Math.abs(U);
      const k = Math.floor((2 * a / us + b) * U + lam + 0.43);
      if (us >= 0.07 && V <= vr) return k;
      if (k < 0 || (us < 0.013 && V > us)) continue;
      if (Math.log(V) + Math.log(invalpha) - Math.log(a / (us * us) + b) <= -lam + k * loglam - lgamma(k + 1)) return k;
    }
  }
  /** Binomial(n, p): inversion for np < 10, BTRS transformed rejection (Hörmann 1993) otherwise. Exact. */
  binomial(n, p) {
    if (n <= 0 || p <= 0) return 0;
    if (p >= 1) return n;
    if (p > 0.5) return n - this.binomial(n, 1 - p);
    if (n * p < 10) {
      const q = 1 - p, s = p / q, a = (n + 1) * s;
      let r = Math.pow(q, n), u = this.uniform(), x = 0;
      while (u > r) { u -= r; x++; if (x > n) return n; r *= a / x - s; }
      return x;
    }
    const spq = Math.sqrt(n * p * (1 - p));
    const b = 1.15 + 2.53 * spq, a = -0.0873 + 0.0248 * b + 0.01 * p, c = n * p + 0.5;
    const vr = 0.92 - 4.2 / b, alpha = (2.83 + 5.1 / b) * spq, lpq = Math.log(p / (1 - p));
    const m = Math.floor((n + 1) * p), h = lgamma(m + 1) + lgamma(n - m + 1);
    for (;;) {
      const u = this.uniform() - 0.5, v0 = this.uniform(), us = 0.5 - Math.abs(u);
      const k = Math.floor((2 * a / us + b) * u + c);
      if (k < 0 || k > n) continue;
      if (us >= 0.07 && v0 <= vr) return k;
      const v = Math.log(v0 * alpha / (a / (us * us) + b));
      if (v <= h - lgamma(k + 1) - lgamma(n - k + 1) + (k - m) * lpq) return k;
    }
  }
}
