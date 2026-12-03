import test from 'node:test';
import assert from 'node:assert/strict';
import * as M2 from '../js/models/sirVital.js';
import * as M3 from '../js/models/sirs.js';
import { defaults, numericDefaults } from '../js/models/common.js';
import { fdJacobian2, eig2 } from '../js/core/linalg.js';

const cases = (M) => M.spec.presets.map((x) => ({ name: x.name, p: { ...defaults(M.spec), ...x.values }, num: { ...numericDefaults(M.spec), ...(x.num || {}) } }));

for (const [name, M] of [['M2', M2], ['M3', M3]]) {
  test(`${name}: trajectory converges to the analytic equilibrium`, () => {
    for (const { name: pn, p, num } of cases(M)) {
      const { meas } = M.simulate(p, num);
      if (M.R0(p) > 1) {
        const e = M.endemic(p);
        assert.ok(Math.abs(meas.sT / e.s - 1) < 1e-3, `${pn}: s(T) = ${meas.sT} vs s* = ${e.s}`);
        assert.ok(Math.abs(meas.iT / e.i - 1) < 1e-3, `${pn}: i(T) = ${meas.iT} vs i* = ${e.i}`);
      } else {
        assert.ok(Math.abs(meas.sT - 1) < 1e-3 && meas.iT < 1e-6, `${pn}: → DFE`);
      }
      assert.ok(meas.consDrift < 1e-12, `${pn}: s+i+r drift ${meas.consDrift}`);
    }
  });

  test(`${name}: eigenvalues of a finite-difference Jacobian match the closed form to 1e-6`, () => {
    for (const { p } of cases(M)) {
      for (const eq of M.equilibriaAll(p)) {
        const Jfd = fdJacobian2(M.field(p), eq.s, eq.i, 1e-6);
        const a = eig2(...Jfd), b = eq.an;
        const sc = Math.max(1, Math.abs(b.l1.re), Math.abs(b.l1.im));
        for (const [x, y] of [[a.l1.re, b.l1.re], [a.l2.re, b.l2.re], [Math.abs(a.l1.im), Math.abs(b.l1.im)]]) {
          assert.ok(Math.abs(x - y) < 1e-6 * sc, `${eq.key}: FD ${x} vs closed form ${y}`);
        }
      }
    }
  });

  test(`${name}: measured oscillation period within 5 % of 2π/Im λ`, () => {
    let n = 0;
    for (const { name: pn, p, num } of cases(M)) {
      const lo = M.linearOsc(p);
      if (!(M.R0(p) > 1) || !Number.isFinite(lo.period)) continue;
      const { meas } = M.simulate(p, num);
      assert.ok(Math.abs(meas.period / lo.period - 1) < 0.05, `${pn}: period ${meas.period} vs ${lo.period}`);
      n++;
    }
    assert.ok(n >= 3, 'at least three oscillating presets');
  });

  test(`${name}: the stable branch flips at R0 = 1 (transcritical)`, () => {
    const p = defaults(M.spec);
    const at = (R) => M.equilibriaAll(M.setParam(p, 'R0', R));
    const [dfeB, eeB] = at(0.98), [dfeA, eeA] = at(1.02);
    assert.ok(dfeB.stable && !eeB.physical, 'R0 < 1: DFE stable, EE outside the simplex');
    assert.ok(!dfeA.stable && eeA.physical && eeA.stable, 'R0 > 1: DFE unstable (saddle), EE stable');
    assert.equal(dfeA.an.cls.key, 'saddle');
    const [d1, e1] = at(1);
    assert.ok(Math.abs(e1.i) < 1e-15 && Math.abs(d1.an.l1.re) < 1e-12, 'branches meet at (1, 0) with a zero eigenvalue');
  });
}

test('M2: Lyapunov function is non-increasing along the orbit; Dulac divergence < 0', () => {
  const p = defaults(M2.spec), { meas } = M2.simulate(p, numericDefaults(M2.spec));
  assert.ok(meas.dVmax <= 1e-12, `max ΔV = ${meas.dVmax}`);
  const g = M2.field(p), o = new Float64Array(2), h = 1e-6;
  for (let a = 1; a < 20; a++) for (let b = 1; b < 20 - a; b++) {
    const s = a / 20, i = b / 20, B = (x, y) => { g(x, y, o); return [o[0] / (x * y), o[1] / (x * y)]; };
    const div = (B(s + h, i)[0] - B(s - h, i)[0]) / (2 * h) + (B(s, i + h)[1] - B(s, i - h)[1]) / (2 * h);
    assert.ok(Math.abs(div - (-p.mu / (s * s * i))) < 1e-5 * Math.abs(div), 'div(f/(si)) = −μ/(s²i)');
  }
});

test('M3: J* → nilpotent [[0, −γ], [0, 0]] as ω → 0 (μ = 0), the degenerate point of M1', () => {
  const p = { ...defaults(M3.spec), mu: 0 };
  const J = M3.jacEndemic({ ...p, omega: 1e-9 });
  assert.ok(Math.abs(J[0]) < 1e-7 && Math.abs(J[1] + p.gamma) < 1e-7 && Math.abs(J[2]) < 1e-7 && J[3] === 0);
  // closed forms for μ = 0: tr = −ω(ω+β)/(ω+γ), det = ω(β − γ)
  const w = 0.01, a = M3.linearOsc({ ...p, omega: w }).an;
  assert.ok(Math.abs(a.tr + w * (w + p.beta) / (w + p.gamma)) < 1e-14 && Math.abs(a.det - w * (p.beta - p.gamma)) < 1e-14);
});

test('M2/M3: dimensional ↔ dimensionless round trip is exact', () => {
  for (const M of [M2, M3]) {
    const p = { ...defaults(M.spec), mu: 0.007 }, p2 = M.fromNondim(M.toNondim(p), p);
    for (const k of Object.keys(p)) assert.ok(Math.abs(p2[k] - p[k]) <= 1e-14 * Math.max(1, Math.abs(p[k])), `${k}`);
  }
});
