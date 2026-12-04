// M5 spatial SIR: the explicit scheme (5-point Laplacian, Neumann boundaries, forward Euler) against closed forms —
// front speed c* = 2√(D_i(βs₀ − γ)), travelling-wave profile, susceptibles behind the front, discrete dispersion
// relation, the ν ≤ 1/4 stability bound and conservation of the total.
import test from 'node:test';
import assert from 'node:assert/strict';
import * as M from '../js/models/spatial.js';
import * as M1 from '../js/models/sir.js';
import { RD2, discreteSpeed } from '../js/core/rd.js';
import { defaults, numericDefaults } from '../js/models/common.js';

const base = defaults(M.spec), num0 = numericDefaults(M.spec);

/** Run the CPU stepper from the page's initial data; planar fronts on a 1-cell-high strip (exactly the 2-D scheme restricted to y-invariant data). */
function run(pv, { n = num0.n, nu = num0.nu, ic = 'stripe', T } = {}) {
  const p = { ...base, ...pv }, num = { ...num0, n, nu }, g = M.grid(p, num);
  const ny = ic === 'stripe' ? 1 : n, yRow = ic === 'stripe' ? 0 : n / 2;
  const st = M.initialState(p, num, ic, 1), rd = new RD2(n, ny, g.dx);
  for (let c = 0; c < n * ny; c++) { rd.s[c] = st[4 * c]; rd.i[c] = st[4 * c + 1]; rd.r[c] = st[4 * c + 2]; }
  const tr = M.tracker(p, num, ic), kin = M.kinetics(p), every = Math.max(1, Math.round(0.25 / g.dt)), row = new Float32Array(4 * n);
  const m0 = rd.total(), Tend = T ?? (2.6 * (p.L - tr.origin)) / M.cStar(p);
  let imax = 0, sb = NaN, k = 0;
  while (rd.t < Tend) {
    rd.step(kin, g.dt);
    if (++k % every) continue;
    for (let x = 0; x < n; x++) { const c = yRow * n + x; row[4 * x] = rd.s[c]; row[4 * x + 1] = rd.i[c]; row[4 * x + 2] = rd.r[c]; }
    tr.push(rd.t, row);
    if (tr.ok[tr.ok.length - 1]) { imax = 0; for (let x = 0; x < n; x++) imax = Math.max(imax, row[4 * x + 1]); }
    sb = M.sliceBehind(p, num, row, tr.origin);
  }
  return { p, num, fit: tr.fit(), tr, imax, sBehind: sb, mass: rd.total() / m0 - 1 };
}

const SETS = [
  { beta: 0.5, gamma: 0.1, Di: 1, s0: 1 },          // c* = 1.265 km/day
  { beta: 0.3, gamma: 0.1, Di: 0.5, s0: 1 },        // c* = 0.632
  { beta: 1, gamma: 0.2, Di: 2, s0: 0.8 },          // c* = 2.191
];

test('planar front speed within 5 % of c* = 2√(D_i(βs₀−γ)) for three parameter sets (page grid), within 1 % with the log correction', () => {
  for (const pv of SETS) {
    const r = run(pv), c = M.cStar(r.p), f = r.fit;
    assert.ok(f && f.m > 20, 'front tracked');
    const e = f.c / c - 1, eB = f.c / r.tr.predicted(c, f, r.p.Di) - 1;
    assert.ok(Math.abs(e) < 0.05, `${JSON.stringify(pv)}: c = ${f.c} vs c* = ${c} (${(e * 100).toFixed(2)} %)`);
    assert.ok(e < 0, 'a pulled front approaches c* from below');
    assert.ok(Math.abs(eB) < 0.01, `${JSON.stringify(pv)}: corrected ${(eB * 100).toFixed(2)} %`);
    assert.ok(Math.abs(r.mass) < 2e-5, `total conserved by the zero-flux scheme: ${r.mass}`);
  }
});

test('radial front: slower than c* by the log + curvature corrections', () => {
  const r = run({}, { ic: 'disc' }), c = M.cStar(r.p), f = r.fit;
  const e = f.c / c - 1, eB = f.c / r.tr.predicted(c, f, r.p.Di) - 1;
  assert.ok(e < -0.04 && e > -0.08, `radial speed ${(e * 100).toFixed(2)} % below c*`);
  assert.ok(Math.abs(eB) < 0.04, `corrected ${(eB * 100).toFixed(2)} % (early window; 0.16 % at L = 200, see the note)`);
  assert.ok(r.imax < r.p.s0 && r.imax < M.waveProfile(r.p).imax, 'curved front has a lower peak');
});

test('travelling wave by shooting: lands on (s₀, 0, 0), conserves K, matches the simulated peak', () => {
  for (const pv of SETS) {
    const p = { ...base, ...pv }, w = M.waveProfile(p), c = M.cStar(p), R = M.R0(p);
    assert.ok(Math.abs(w.sEnd - p.s0) < 1e-6, `s(+∞) = ${w.sEnd} vs s₀ = ${p.s0}`);
    const K = (k) => w.s[k] + w.i[k] - Math.log(w.s[k]) / R + (p.Di / c) * w.q[k], K0 = p.s0 - Math.log(p.s0) / R;
    let dK = 0; for (let k = 0; k < w.s.length; k++) dK = Math.max(dK, Math.abs(K(k) - K0));
    assert.ok(dK < 1e-8, `first integral drift ${dK}`);
    for (let k = 1; k < w.s.length; k++) assert.ok(w.s[k] >= w.s[k - 1] - 1e-15, 's increases monotonically ahead');
    const r = run(pv);
    assert.ok(Math.abs(r.imax / w.imax - 1) < 5e-3, `peak ${r.imax} vs wave ${w.imax}`);
  }
});

test('susceptibles behind the front obey the M1 final-size relation (D_s = 0); error is O(Δt)', () => {
  const e = (nu) => { const r = run({}, { nu }); return r.sBehind / M.sBehind(r.p) - 1; };
  const e1 = e(0.2), e2 = e(0.05);
  assert.ok(Math.abs(e1) < 0.02, `ν = 0.2: ${(e1 * 100).toFixed(2)} %`);
  assert.ok(Math.abs(e2) < 0.005 && Math.abs(e2) < Math.abs(e1) / 2.5, `ν = 0.05: ${(e2 * 100).toFixed(2)} % (first order in Δt)`);
  // and the relation itself: s₀ − s∞ = ln(s₀/s∞)/R₀
  for (const pv of SETS) { const p = { ...base, ...pv }, s = M.sBehind(p); assert.ok(Math.abs(p.s0 - s - Math.log(p.s0 / s) / M.R0(p)) < 1e-13); }
});

test('Neumann cosine modes are exact eigenvectors: growth per step 1 + Δt(r − (4D/Δx²)Σ sin²(πm/2n))', () => {
  const n = 64, dx = 0.5, p = { beta: 0.5, gamma: 0.1, Ds: 0, Di: 1 }, dt = 0.04, eps = 1e-9, steps = 100;
  for (const [mx, my] of [[0, 0], [3, 0], [5, 7], [63, 63]]) {
    const rd = new RD2(n, n, dx);
    rd.fill(1, 0, 0);
    const mode = (x, y) => Math.cos((Math.PI * mx * (x + 0.5)) / n) * Math.cos((Math.PI * my * (y + 0.5)) / n);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) rd.i[y * n + x] = eps * mode(x, y);
    rd.step(p, dt, steps);
    const lam = 0.4 - (4 * p.Di / (dx * dx)) * (Math.sin((Math.PI * mx) / (2 * n)) ** 2 + Math.sin((Math.PI * my) / (2 * n)) ** 2);
    const G = (1 + dt * lam) ** steps;
    let err = 0;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) err = Math.max(err, Math.abs(rd.i[y * n + x] - eps * G * mode(x, y)));
    assert.ok(err < 1e-5 * eps * Math.max(1, Math.abs(G)), `mode (${mx},${my}): ${err}`);
  }
});

test('explicit scheme: the highest Neumann mode is stable iff ν = DΔt/Δx² ≤ 1/4 (up to O(1/n²))', () => {
  // top mode cos(π(n−1)(x+½)/n)·cos(π(n−1)(y+½)/n): G = 1 − 8ν sin²(π(n−1)/2n) per step (pure diffusion is linear)
  const n = 32, top = Math.sin((Math.PI * (n - 1)) / (2 * n)) ** 2;
  const amp = (nu) => {
    const rd = new RD2(n, n, 1), p = { beta: 0, gamma: 0, Ds: 1, Di: 1 }, e = 0.1;
    rd.fill(0.5, 0.25, 0.25);
    const mode = (x, y) => Math.cos((Math.PI * (n - 1) * (x + 0.5)) / n) * Math.cos((Math.PI * (n - 1) * (y + 0.5)) / n);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) rd.s[y * n + x] += e * mode(x, y);
    rd.step(p, nu, 300);
    let a = 0; for (let k = 0; k < n * n; k++) a = Math.max(a, Math.abs(rd.s[k] - 0.5));
    return a / e;
  };
  const G = (nu) => Math.abs(1 - 8 * nu * top) ** 300;   // (max over the grid of the mode is 0.998, hence 5e-3 below)
  assert.ok(amp(0.24) < 1e-5, 'ν = 0.24 damps');
  const a25 = amp(0.25);
  assert.ok(a25 <= 1 && Math.abs(a25 / G(0.25) - 1) < 5e-3, `ν = 1/4: |G|³⁰⁰ = ${G(0.25)} vs ${a25}`);
  const a26 = amp(0.26);
  assert.ok(a26 > 1e8 && Math.abs(a26 / G(0.26) - 1) < 5e-3, `ν = 0.26 blows up like |1 − 8ν sin²|ⁿ: ${a26} vs ${G(0.26)}`);
});

test('discrete leading-edge speed → c* as Δx, Δt → 0; grid() honours ν and the kinetic cap', () => {
  const r = 0.4, D = 1, c = 2 * Math.sqrt(D * r);
  assert.ok(Math.abs(discreteSpeed(r, D, 1e-3) / c - 1) < 1e-6);
  assert.ok(discreteSpeed(r, D, 0.4) > c, 'space discretisation speeds the edge up');
  assert.ok(discreteSpeed(r, D, 1e-3, 0.03) < c, 'forward Euler slows it down');
  const p = { ...base }, g = M.grid(p, num0);
  assert.ok(Math.abs(g.nu - num0.nu) < 1e-12 && g.limitedBy === 'diffusion' && g.dt < g.dtMax);
  const g2 = M.grid({ ...p, Di: 0.01 }, num0);
  assert.equal(g2.limitedBy, 'kinetics'); assert.ok(g2.nu < 0.25);
});

test('initial data, presets and the dimensionless map', () => {
  const p = { ...base }, num = { ...num0, n: 64 };
  const a = M.initialState(p, num, 'sparks', 7), b = M.initialState(p, num, 'sparks', 7), c = M.initialState(p, num, 'sparks', 8);
  assert.deepEqual(a, b); assert.notDeepEqual(a, c);
  const st = M.initialState(p, num, 'stripe', 1);
  for (let y = 1; y < 64; y++) for (let x = 0; x < 64; x++) assert.equal(st[4 * (y * 64 + x) + 1], st[4 * x + 1]);
  for (let k = 0; k < 64 * 64; k++) assert.ok(Math.abs(st[4 * k] + st[4 * k + 1] + st[4 * k + 2] - 1) < 1e-6);
  for (const pr of M.spec.presets) { const q = M.constrain({ ...base, ...pr.values }); assert.deepEqual(q, { ...base, ...pr.values }); assert.ok(M.IC_KINDS.includes(pr.ic)); }
  const q = M.fromNondim(M.toNondim(p), p);
  for (const k of Object.keys(p)) assert.ok(Math.abs(q[k] - p[k]) <= 1e-12 * Math.abs(p[k]), k);
  // dimensionless speed 2√(R₀s₀ − 1) = c*/(γ ℓ_D)
  assert.ok(Math.abs(M.cStar(p) / (p.gamma * M.lengthScale(p)) - 2 * Math.sqrt(M.R0(p) * p.s0 - 1)) < 1e-12);
  assert.equal(M.cStar({ ...p, beta: 0.09 }), 0);
});
