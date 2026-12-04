// M6 — spatial SIRS with a transmission threshold: the shot travelling wave against the PDE, the threshold in the
// stepper, the Fourier symbol of the endemic state, and the two regimes (spirals persist with the threshold, fade
// into the M3 endemic focus without it).
import test from 'node:test';
import assert from 'node:assert/strict';
import * as M from '../js/models/spatialSirs.js';
import { RD2 } from '../js/core/rd.js';
import { defaults, numericDefaults, analyze } from '../js/models/common.js';

const P = defaults(M.spec);

/** Planar first front on a 1-D CPU run (Δx = 0.15/λ*): fitted speed, and the peak at the last tracked sample. */
function front1D(pv) {
  const p = { ...P, ...pv, Ds: 0 }, lam = M.lamStar(p), wv = M.thresholdWave(p);
  const Lr = 120 / lam, n = Math.round(Lr / (0.15 / lam)), num = { n, nu: 0.2 }, q = { ...p, L: Lr }, g = M.grid(q, num);
  const rd = new RD2(n, 1, g.dx), init = M.initialState(q, num, 'stripe', 1), row = new Float32Array(4 * n);
  for (let x = 0; x < n; x++) { rd.s[x] = init[4 * x]; rd.i[x] = init[4 * x + 1]; rd.r[x] = init[4 * x + 2]; }
  const tr = M.tracker(q, num, 'stripe'), every = Math.max(1, Math.round(1 / (lam * wv.c) / 4 / g.dt));
  let imax = 0;
  for (let k = 1; rd.t < (0.9 * Lr) / wv.c; k++) {
    rd.step(M.kinetics(p), g.dt);
    if (k % every === 0) { for (let x = 0; x < n; x++) { row[4 * x] = rd.s[x]; row[4 * x + 1] = rd.i[x]; } tr.push(rd.t, row); if (tr.ok[tr.ok.length - 1]) { imax = 0; for (let x = 0; x < n; x++) imax = Math.max(imax, rd.i[x]); } }
  }
  return { c: tr.fit().c, imax, wv };
}

test('threshold wave: shooting speed and peak match the PDE (planar 1-D runs, three thresholds)', () => {
  for (const ic of [1e-4, 1e-3, 1e-2]) {
    const { c, imax, wv } = front1D({ icut: ic });
    assert.ok(Math.abs(c / wv.c - 1) < 0.01, `i_c = ${ic}: measured ${c} vs shooting ${wv.c}`);
    assert.ok(Math.abs(imax / wv.imax - 1) < 0.01, `i_c = ${ic}: peak ${imax} vs ${wv.imax}`);
  }
  const b = front1D({ beta: 0.5, icut: 0.01 });             // R₀ = 5
  assert.ok(Math.abs(b.c / b.wv.c - 1) < 0.01, `R0 = 5: ${b.c} vs ${b.wv.c}`);
});

test('threshold wave: c_{i_c} < c*, decreasing in i_c, → c* with the Brunet–Derrida rate; no wave for a large threshold', () => {
  let prev = M.cStar(P);
  for (const ic of [1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 3e-2]) {
    const w = M.thresholdWave({ ...P, icut: ic });
    assert.ok(w && w.c < prev, `i_c = ${ic}: ${w && w.c} not below ${prev}`);
    prev = w.c;
  }
  const tiny = { ...P, icut: 1e-8 };
  assert.ok(Math.abs(M.thresholdWave(tiny).c / M.cBD(tiny) - 1) < 0.006, 'Brunet–Derrida asymptotics at i_c = 1e-8');
  assert.equal(M.thresholdWave({ ...P, icut: 0.05 }), null);
  // converged in the shooting step: the switch of 1{i > i_c} is located inside the step
  const w = M.thresholdWave(P);
  assert.ok(Math.abs(w.c - 0.4414886) < 2e-7, `c_{i_c} = ${w.c}`);
});

test('stepper: no infection at or below i_c (pure recovery), mass action above it', () => {
  const p = { ...P, omega: 0 }, n = 4, rd = new RD2(n, n, 1), dt = 0.1;
  rd.fill(0.9, 0.5 * p.icut, 0.1 - 0.5 * p.icut);
  rd.step(M.kinetics(p), dt, 50);
  const expect = 0.5 * p.icut * (1 - p.gamma * dt) ** 50;
  assert.ok(Math.abs(rd.i[5] / expect - 1) < 1e-5, `${rd.i[5]} vs ${expect}`);
  rd.fill(0.9, 2 * p.icut, 0.1 - 2 * p.icut);
  rd.step(M.kinetics(p), dt, 1);
  assert.ok(Math.abs(rd.i[5] - Math.fround(2 * p.icut) * (1 + dt * (p.beta * 0.9 - p.gamma))) < 1e-8);
});

test('endemic state: M3 values, Fourier symbol stable for every k > 0 (no Turing), zero mode at k = 0', () => {
  for (const pv of [{}, { Ds: 1 }, { beta: 0.5, omega: 0.02 }, { Ds: 2, Di: 0.1 }]) {
    const p = { ...P, ...pv }, e = M.endemic(p);
    assert.ok(Math.abs(e.s - p.gamma / p.beta) < 1e-15 && Math.abs(e.i - (p.omega * (1 - e.s)) / (p.gamma + p.omega)) < 1e-15);
    const ev0 = M.symbolEig(p, 0), J = M.jacEndemic(p), an = analyze(J);
    assert.ok(Math.abs(ev0[0].re) < 1e-12, 'zero mode (total s + i + r)');
    assert.ok(Math.abs(ev0[1].re - an.l1.re) < 1e-12 && Math.abs(Math.abs(ev0[1].im) - Math.abs(an.l1.im)) < 1e-12, 'the other two: the M3 focus');
    for (let k = 0.01; k < 5; k *= 1.3) assert.ok(M.symbolEig(p, k)[0].re < 0, `k = ${k}: unstable`);
  }
  // eig3 on a matrix with known spectrum
  const ev = M.eig3([[2, 1, 0], [-1, 2, 0], [0, 0, -3]]);
  assert.ok(Math.abs(ev[0].re - 2) < 1e-12 && Math.abs(Math.abs(ev[0].im) - 1) < 1e-12 && Math.abs(ev[2].re + 3) < 1e-12);
});

test('refractory time and tail estimate (closed forms)', () => {
  const R = M.R0(P), sInf = M.sBehind(P), T = M.refractory(P);
  // after T_ref, s = 1 − (1 − s∞)e^{−ωT} equals 1/R₀
  assert.ok(Math.abs(1 - (1 - sInf) * Math.exp(-P.omega * T) - 1 / R) < 1e-12);
  // the exponent is the integral of γ − βs(t) over [0, T_ref]
  let I = 0; const N = 20000;
  for (let k = 0; k < N; k++) { const t = ((k + 0.5) / N) * T; I += (P.gamma - P.beta * (1 - (1 - sInf) * Math.exp(-P.omega * t))) * (T / N); }
  assert.ok(Math.abs(M.tail(P).I - I) < 1e-6);
});

/** 2-D CPU run from an initial-condition kind; returns the mean and spatial sd of i at the end and the max of i. */
function run2D(pv, ic, T, n = 128) {
  const p = { ...P, ...pv }, num = { ...numericDefaults(M.spec), n }, g = M.grid(p, num), rd = new RD2(n, n, g.dx), a = M.initialState(p, num, ic, 3);
  for (let c = 0; c < n * n; c++) { rd.s[c] = a[4 * c]; rd.i[c] = a[4 * c + 1]; rd.r[c] = a[4 * c + 2]; }
  const m0 = rd.total();
  rd.step(M.kinetics(p), g.dt, Math.round(T / g.dt));
  let m = 0, m2 = 0, mx = 0;
  for (let c = 0; c < n * n; c++) { m += rd.i[c]; m2 += rd.i[c] ** 2; mx = Math.max(mx, rd.i[c]); }
  m /= n * n;
  return { mean: m, sd: Math.sqrt(Math.max(0, m2 / (n * n) - m * m)), max: mx, drift: Math.abs(rd.total() / m0 - 1) };
}

test('regimes (2-D, 128²): a spiral persists with the threshold; without it the field relaxes to the M3 endemic state', () => {
  const a = run2D({}, 'spiral', 3000);
  assert.ok(a.sd > 5e-3 && a.max > 0.08, `spiral gone: ${JSON.stringify(a)}`);
  const b = run2D({ icut: 1e-8 }, 'spiral', 3000);
  const e = M.endemic(P);
  assert.ok(b.sd < 3e-4 && Math.abs(b.mean / e.i - 1) < 0.02, `pure SIRS not uniform: ${JSON.stringify(b)}`);
  assert.ok(a.drift < 1e-4 && b.drift < 1e-4, `mass conservation (float32, 18 000 steps): ${a.drift}, ${b.drift}`);
});

test('initial data: kinds, seeds (random phase field reproducible), presets and the nondimensional map', () => {
  const num = numericDefaults(M.spec);
  for (const ic of M.IC_KINDS) {
    const a = M.initialState(P, num, ic, 7);
    let iSum = 0, ok = true;
    for (let c = 0; c < num.n * num.n; c++) { iSum += a[4 * c + 1]; ok &&= a[4 * c] >= 0 && a[4 * c + 2] >= 0 && Math.abs(a[4 * c] + a[4 * c + 1] + a[4 * c + 2] - 1) < 1e-6; }
    assert.ok(ok && iSum > 0, ic);
  }
  assert.deepEqual(M.initialState(P, num, 'random', 7), M.initialState(P, num, 'random', 7));
  assert.notDeepEqual(M.initialState(P, num, 'random', 7), M.initialState(P, num, 'random', 8));
  const q = M.toNondim(P), back = M.fromNondim(q, P);
  for (const k of Object.keys(P)) assert.ok(Math.abs(back[k] - P[k]) <= 1e-12 * Math.max(1, Math.abs(P[k])), k);
  assert.ok(M.spec.presets.length >= 3 && M.spec.presets.length <= 5);
});
