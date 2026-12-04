// M7: the lattice update rule (exact cases and the per-cell probability), the well-mixed chain against its
// mean-field limit, the map (conservation, Jacobian, fixed points, ODE limit), the pair approximation
// (pair-sum identities), the percolation estimate and the attack-rate scan.
import test from 'node:test';
import assert from 'node:assert/strict';
import * as M from '../js/models/lattice.js';
import * as M1 from '../js/models/sir.js';
import { defaults } from '../js/models/common.js';

const base = defaults(M.spec);
const P = (o) => ({ ...base, ...o });

test('synchronous rule, p = 1, q = 0: the infected set after k steps is the ball of radius k', () => {
  for (const [z, area] of [[4, (k) => 2 * k * k + 2 * k + 1], [8, (k) => (2 * k + 1) ** 2]]) {
    const L = new M.Lattice(64, z, 3).init(P({ z, r0: 0 }), 'seed'), p = P({ p: 1, q: 0, w: 0, z });
    for (let k = 1; k <= 10; k++) { L.step(p); assert.equal(L.I, area(k), `z = ${z}, k = ${k}`); }
    assert.equal(L.S + L.I + L.R, L.N);
  }
});

test('q = 1: every infective recovers in exactly one step; w = 1: every recovered cell returns', () => {
  const L = new M.Lattice(64, 4, 5).init(P({ i0: 0.2, r0: 0.3 }), 'random'), I0 = L.I, R0c = L.R;
  L.step(P({ p: 0, q: 1, w: 1 }));
  assert.equal(L.R, I0); assert.equal(L.S, L.N - I0); assert.equal(L.I, 0);
  assert.ok(R0c > 0);
});

test('Pr(S → I) = 1 − (1 − p)^k: checkerboard, every S cell has k = 4 infected neighbours', () => {
  const n = 256, L = new M.Lattice(n, 4, 7), p = P({ p: 0.13, q: 0, w: 0 });
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) L.a[y * n + x] = (x + y) & 1;   // S = 0, I = 1
  L.count();
  const S0 = L.S;
  L.step(p);
  const frac = (S0 - L.S) / S0, pr = 1 - (1 - p.p) ** 4, se = Math.sqrt((pr * (1 - pr)) / S0);
  assert.ok(Math.abs(frac - pr) < 5 * se, `${frac} vs ${pr} ± ${se}`);
});

test('random start is uncorrelated: C_SI ≈ 1; after spreading on the lattice C_SI < 1', () => {
  const p = P({ i0: 0.05 }), L = new M.Lattice(256, 4, 11).init(p, 'random');
  const c0 = M.corrSI(4, L.S / L.N, L.I / L.N, L.pairs().si);
  assert.ok(Math.abs(c0 - 1) < 0.02, `C_SI(0) = ${c0}`);
  for (let k = 0; k < 30; k++) L.step(p);
  const c = M.corrSI(4, L.S / L.N, L.I / L.N, L.pairs().si);
  assert.ok(c < 0.75, `C_SI(30) = ${c}`);
});

test('the map conserves s + i + r and its Jacobian matches finite differences', () => {
  const p = P({ w: 0.02, z: 8 }), y = [0.7, 0.1, 0.2];
  for (let k = 0; k < 50; k++) { M.mapStep(p, y); assert.ok(Math.abs(y[0] + y[1] + y[2] - 1) < 1e-13); }
  const g = (s, i) => { const v = [s, i, 1 - s - i]; M.mapStep(p, v); return [v[0], v[1]]; };
  const [s, i] = [0.4, 0.15], h = 1e-6, J = M.mapJacobian(p, s, i);
  const ds = g(s + h, i).map((v, j) => (v - g(s - h, i)[j]) / (2 * h)), di = g(s, i + h).map((v, j) => (v - g(s, i - h)[j]) / (2 * h));
  const fd = [ds[0], di[0], ds[1], di[1]];
  for (let j = 0; j < 4; j++) assert.ok(Math.abs(J[j] - fd[j]) < 1e-7, `J[${j}] ${J[j]} vs ${fd[j]}`);
});

test('endemic fixed point of the map: fixed, and stable (multipliers inside the unit circle) at the SIRS preset', () => {
  const p = P({ w: 0.01 }), e = M.mapEndemic(p);
  assert.ok(e.exists);
  const y = [e.s, e.i, e.r]; M.mapStep(p, y);
  assert.ok(Math.abs(y[0] - e.s) < 1e-12 && Math.abs(y[1] - e.i) < 1e-12);
  const m = M.multipliers(p, e.s, e.i);
  assert.ok(m.rho < 1 && m.an.l1.im !== 0, 'damped oscillation');
  // and the map's iterates converge to it
  const z = [0.99, 0.01, 0]; for (let k = 0; k < 6000; k++) M.mapStep(p, z);
  assert.ok(Math.abs(z[1] - e.i) < 1e-6);
});

test('ODE limit: with p, q → 0 at fixed zp/q the map final size tends to the M1 final size', () => {
  let prev = Infinity;
  for (const q of [0.05, 0.005, 0.0005]) {
    const R = 2.5, p = P({ q, p: (R * q) / 4, z: 4, w: 0 }), f = M.mapFinal(p, [0.999, 0.001, 0]);
    const rt = M.rates(p), sInf = M1.finalSize(rt.beta / rt.gamma, 0.999, 0.001);
    const d = Math.abs(f.sInf - sInf);
    assert.ok(d < prev, `q = ${q}: ${d} should shrink`); prev = d;
  }
  assert.ok(prev < 2e-3);
});

test('well-mixed chain → map (law of large numbers): final size and peak within 1 %', () => {
  const p = P({}), N = 256 * 256, ch = new M.Chain(N, 9).set(Math.round(0.99 * N), N - Math.round(0.99 * N), 0);
  const y0 = [ch.S / N, ch.I / N, 0], f = M.mapFinal(p, y0);
  let imax = 0;
  while (ch.I > 0) { ch.step(p); imax = Math.max(imax, ch.I / N); }
  assert.ok(Math.abs(ch.R / N - f.rInf) / f.rInf < 0.01);
  assert.ok(Math.abs(imax - f.imax) / f.imax < 0.01, `${imax} vs ${f.imax}`);
});

test('pair approximation: pair sums Σ_B x_AB = z x_A are invariants of the closed system', () => {
  for (const p of [P({ z: 4 }), P({ z: 8, w: 0.01, p: 0.05 })]) {
    const tr = M.pairRun(p, [0.98, 0.02, 0], 300);
    for (const k of [0, Math.floor(tr.n / 3), tr.n - 1]) {
      const y = [0, 1, 2, 3, 4, 5, 6, 7, 8].map((j) => tr.get(k, j)), [S, I, R, SS, SI, SR, II, IR, RR] = y, z = p.z;
      assert.ok(Math.abs(SS + SI + SR - z * S) < 1e-9, 'S pairs');
      assert.ok(Math.abs(SI + II + IR - z * I) < 1e-9, 'I pairs');
      assert.ok(Math.abs(SR + IR + RR - z * R) < 1e-9, 'R pairs');
    }
  }
});

test('the lattice is slower and smaller than mean field; the pair approximation is much closer in final size', () => {
  const p = P({}), L = new M.Lattice(256, 4, 1).init(p, 'random'), y0 = M.y0Of(p, L);
  while (L.I > 0) L.step(p);
  const lat = L.R / L.N, mf = M.mapFinal(p, y0).rInf, tr = M.pairRun(p, y0, 3000), pa = tr.get(tr.n - 1, 2);
  assert.ok(lat < mf - 0.005, `lattice ${lat} vs map ${mf}`);
  assert.ok(Math.abs(lat - pa) < Math.abs(lat - mf) / 3, `pairs ${pa}`);
});

test('bond-percolation estimate: T(p_c) = T_c, and p_c lies above the mean-field threshold q/z', () => {
  for (const z of [4, 8]) for (const q of [0.05, 0.3, 1]) {
    const p = P({ z, q }), pc = M.pcBond(p);
    assert.ok(Math.abs(M.transmissibility({ ...p, p: pc }) - M.BOND_PC[z]) < 1e-12);
    assert.ok(pc > q / z);
  }
  assert.equal(M.pcBond(P({ z: 4, q: 1 })), 0.5);
});

test('attack-rate scan: no outbreak below the mean-field threshold, large outbreaks well above p_c', () => {
  const p = P({ q: 0.2, z: 4, r0: 0 }), low = { ...p, p: 0.3 * (p.q / p.z) }, high = { ...p, p: Math.min(1, 2.2 * M.pcBond(p)) };
  const runs = (pp) => Array.from({ length: 12 }, (_, m) => M.attackRun(pp, 64, 100 + m));
  const a = M.attackStats(runs(low)), b = M.attackStats(runs(high));
  assert.ok(a.mean < 0.01, `below: ${a.mean}`);
  assert.ok(b.mean > 0.5 && b.big > 0.6, `above: ${b.mean}, ${b.big}`);
  const grid = M.scanGrid(p);
  assert.ok(grid[0] < p.q / p.z && grid[grid.length - 1] > M.pcBond(p));
});

test('theory rows: consistency rows graded, lattice-vs-approximation rows show a signed deviation', () => {
  const p = P({}), n = 64, K = 200, N = n * n, L = new M.Lattice(n, 4, 2).init(p, 'random'), ch = new M.Chain(N, 3).set(L.S, L.I, L.R);
  const rec = () => ({ s: [], i: [], r: [] }), a = rec(), b = rec();
  for (let k = 0; k <= K; k++) {
    for (const [o, x] of [[a, L], [b, ch]]) { o.s.push(x.S / N); o.i.push(x.I / N); o.r.push(x.R / N); }
    if (k < K) { L.step(p); ch.step(p); }
  }
  const rows = M.theory(p, 'dim', { done: true, N, tail: 0.5, ref: M.references(p, M.y0Of(p, null), K), lat: a, chain: b });
  assert.ok(rows.length >= 5);
  for (const r of rows) {
    if (r.cmp) assert.ok(r.grade === 'cmp' && /^[+−]\d/.test(r.errText), r.tex);
    else assert.ok(Number.isFinite(r.err) && !r.errText, r.tex);
  }
});
