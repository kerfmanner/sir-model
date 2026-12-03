import test from 'node:test';
import assert from 'node:assert/strict';
import * as M from '../js/models/sir.js';
import { defaults, numericDefaults } from '../js/models/common.js';
import { fdJacobian2 } from '../js/core/linalg.js';

const num = numericDefaults(M.spec);           // RK4 with the default Δt
const cases = [defaults(M.spec), ...M.spec.presets.map((x) => ({ ...defaults(M.spec), ...x.values }))];

test('M1: s + i + r drift < 1e-9 per unit time (RK4, default Δt)', () => {
  for (const p of cases) {
    const { meas } = M.simulate(p, num);
    assert.ok(meas.consRate < 1e-9, `drift rate ${meas.consRate} for ${JSON.stringify(p)}`);
  }
});

test('M1: first-integral drift max|H − H0| < 1e-6 over the run', () => {
  for (const p of cases) {
    const { meas } = M.simulate(p, num);
    assert.ok(meas.Hdrift < 1e-6, `H drift ${meas.Hdrift} for ${JSON.stringify(p)}`);
  }
});

test('M1: simulated peak and final size within 0.5 % of the closed forms', () => {
  for (const p of cases) {
    const { meas } = M.simulate(p, num);
    const R = M.R0(p), pk = M.peak(R, p.s0, p.i0), sInf = M.finalSize(R, p.s0, p.i0);
    assert.ok(Math.abs(meas.imax / pk.imax - 1) < 5e-3, `peak ${meas.imax} vs ${pk.imax}`);
    assert.ok(Math.abs(meas.sInf / sInf - 1) < 5e-3, `s∞ ${meas.sInf} vs ${sInf}`);
    assert.ok(Math.abs((1 - meas.sInf) / (1 - sInf) - 1) < 5e-3, 'attack rate');
    if (!pk.atStart) assert.ok(Math.abs(meas.sPeak * R - 1) < 5e-3, 's at peak = 1/R0');
  }
});

test('M1: final-size equation, classic limit z = 1 − e^{−R0 z}', () => {
  for (const R of [0.5, 1.5, 2, 3, 10]) {
    const s = M.finalSize(R, 1 - 1e-12, 1e-12), z = 1 - s;
    if (R > 1) assert.ok(Math.abs(z - (1 - Math.exp(-R * z))) < 1e-9);
    else assert.ok(z < 1e-9);
  }
});

test('M1: adaptive DP45 agrees with closed forms', () => {
  const p = defaults(M.spec);
  const { meas, tr } = M.simulate(p, { ...num, method: 'rk45', tol: 1e-9 });
  const R = M.R0(p);
  assert.ok(Math.abs(meas.sInf / M.finalSize(R, p.s0, p.i0) - 1) < 1e-5);
  assert.ok(tr.steps < 5000);
});

test('M1: Jacobian on {i = 0} has eigenvalues 0 and βs − γ (finite differences)', () => {
  const p = defaults(M.spec), g = M.field(p);
  for (const s of [0.1, 1 / M.R0(p), 0.9]) {
    const J = fdJacobian2(g, s, 0);
    const Ja = M.jacobian(p, s, 0);
    J.forEach((v, k) => assert.ok(Math.abs(v - Ja[k]) < 1e-7));
    assert.ok(Math.abs(Ja[3] - (p.beta * s - p.gamma)) < 1e-15 && Ja[0] === 0 && Ja[2] === 0);
  }
});

test('M1: dimensional ↔ dimensionless round trip leaves the dynamics unchanged', () => {
  const p = defaults(M.spec), q = M.toNondim(p), p2 = M.fromNondim(q, p);
  for (const k of Object.keys(p)) assert.ok(Math.abs(p2[k] - p[k]) <= 1e-15 * Math.abs(p[k]));
});
