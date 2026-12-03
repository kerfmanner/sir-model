import test from 'node:test';
import assert from 'node:assert/strict';
import { Rng, mulberry32 } from '../js/core/prng.js';
import { integrateRK4, integrateDP45 } from '../js/core/ode.js';
import { eig2, classify2, fdJacobian2 } from '../js/core/linalg.js';
import { bisect } from '../js/core/roots.js';
import { wilson, linfit, welch, mean, variance } from '../js/core/stats.js';

test('PRNG is reproducible and seed-dependent', () => {
  const a = new Rng(42), b = new Rng(42), c = new Rng(43);
  const xa = Array.from({ length: 5 }, () => a.uniform());
  const xb = Array.from({ length: 5 }, () => b.uniform());
  const xc = Array.from({ length: 5 }, () => c.uniform());
  assert.deepEqual(xa, xb);
  assert.notDeepEqual(xa, xc);
  const m = mulberry32(7); const u = m(); assert.ok(u >= 0 && u < 1);
});

test('uniform, normal, Poisson, binomial moments', () => {
  const r = new Rng(1), n = 200000;
  const u = new Float64Array(n), z = new Float64Array(n);
  for (let k = 0; k < n; k++) { u[k] = r.uniform(); z[k] = r.normal(); }
  assert.ok(Math.abs(mean(u) - 0.5) < 0.005);
  assert.ok(Math.abs(mean(z)) < 0.01 && Math.abs(variance(z) - 1) < 0.01);
  for (const lam of [0.7, 4, 25, 400]) {
    const x = new Float64Array(50000); for (let k = 0; k < x.length; k++) x[k] = r.poisson(lam);
    assert.ok(Math.abs(mean(x) - lam) < 4 * Math.sqrt(lam / x.length) + 1e-9, `Poisson mean λ=${lam}`);
    assert.ok(Math.abs(variance(x) / lam - 1) < 0.05, `Poisson var λ=${lam}`);
  }
  for (const [N, p] of [[20, 0.1], [1000, 0.003], [5000, 0.3], [100000, 0.8]]) {
    const x = new Float64Array(40000); for (let k = 0; k < x.length; k++) x[k] = r.binomial(N, p);
    const mu = N * p, v = N * p * (1 - p);
    assert.ok(Math.abs(mean(x) - mu) < 5 * Math.sqrt(v / x.length), `Binomial mean ${N},${p}`);
    assert.ok(Math.abs(variance(x) / v - 1) < 0.05, `Binomial var ${N},${p}`);
  }
});

test('RK4 is fourth order and DP45 meets its tolerance on y\' = −y', () => {
  const f = (t, y, o) => { o[0] = -y[0]; };
  const err = (dt) => Math.abs(integrateRK4(f, [1], { dt, tMax: 2 }).get(Math.round(2 / dt), 0) - Math.exp(-2));
  const order = Math.log2(err(0.1) / err(0.05));
  assert.ok(Math.abs(order - 4) < 0.15, `order ${order}`);
  const tr = integrateDP45(f, [1], { tMax: 5, rtol: 1e-10, atol: 1e-12 });
  assert.ok(Math.abs(tr.get(tr.n - 1, 0) - Math.exp(-5)) < 1e-9);
});

test('eig2 / classify2', () => {
  const e = eig2(-1, -2, 2, -1); // λ = −1 ± 2i
  assert.ok(Math.abs(e.l1.re + 1) < 1e-15 && Math.abs(e.l1.im - 2) < 1e-15);
  assert.equal(classify2(e).key, 'spiral-s');
  assert.equal(classify2(eig2(1, 0, 0, -2)).key, 'saddle');
  assert.equal(classify2(eig2(-1, 0, 0, -3)).key, 'node-s');
  assert.equal(classify2(eig2(0, -1, 0, -0.5)).key, 'nonisolated');
  // real eigenvalues themselves (not just the classification), incl. mixed signs and a zero root
  for (const [J4, ev] of [[[-1, 0, 0, -3], [-1, -3]], [[-0.005, -0.5, 0, 0.395], [0.395, -0.005]], [[2, 1, 1, 2], [3, 1]], [[0, -1, 0, 0.2], [0.2, 0]], [[1e-8, 0, 0, -5], [1e-8, -5]]]) {
    const e = eig2(...J4), got = [e.l1.re, e.l2.re];
    ev.forEach((v, k) => assert.ok(Math.abs(got[k] - v) <= 1e-12 * Math.max(1, Math.abs(v)), `eig2(${J4}) = ${got}, expected ${ev}`));
    assert.ok(e.l1.im === 0 && e.l2.im === 0);
    // λ1 + λ2 = τ, λ1 λ2 = δ
    assert.ok(Math.abs(got[0] + got[1] - e.tr) < 1e-12 && Math.abs(got[0] * got[1] - e.det) < 1e-12);
  }
  const J = fdJacobian2((x, y, o) => { o[0] = x * y; o[1] = x * x - y; }, 2, 3);
  [3, 2, 4, -1].forEach((v, k) => assert.ok(Math.abs(J[k] - v) < 1e-8));
});

test('bisection, Wilson interval, linear fit, Welch peak', () => {
  assert.ok(Math.abs(bisect((x) => x * x - 2, 0, 2) - Math.SQRT2) < 1e-13);
  const [lo, hi] = wilson(50, 100); assert.ok(lo < 0.5 && hi > 0.5 && hi - lo < 0.2);
  const fit = linfit([1, 2, 3, 4], [3, 5, 7, 9]); assert.ok(Math.abs(fit.b - 2) < 1e-12 && Math.abs(fit.a - 1) < 1e-12);
  const dt = 0.1, x = Float64Array.from({ length: 8192 }, (_, k) => Math.sin(2 * Math.PI * 0.7 * k * dt));
  const { f, P } = welch(x, dt, 1024);
  let kmax = 0; for (let k = 1; k < P.length; k++) if (P[k] > P[kmax]) kmax = k;
  assert.ok(Math.abs(f[kmax] - 0.7) < 0.02);
});
