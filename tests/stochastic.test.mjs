import test from 'node:test';
import assert from 'node:assert/strict';
import * as M from '../js/models/stochastic.js';
import { Rng } from '../js/core/prng.js';
import { defaults, numericDefaults } from '../js/models/common.js';

const base = { beta: 0.2, gamma: 0.1, N: 10000, I0: 1, r0: 0 };
const ens = (p, num, seed = 5) => { const e = new M.Ensemble(p, { ...numericDefaults(M.spec), ...num }, { seed }); e.step(); return e.summary(); };

test('M4: sample paths are valid Markov-chain trajectories (all three methods)', () => {
  for (const method of ['ssa', 'leap', 'cle']) {
    const p = { ...base, N: 2000, I0: 5 }, G = 400;
    for (let k = 0; k < 20; k++) {
      const rec = { G, T: 400, S: new Float64Array(G), I: new Float64Array(G) };
      const o = M.samplePath(p, method, new Rng(M.runSeed(9, k)), { rec, h: 0.05, tCap: 1e6 });
      assert.equal(o.I, 0, `${method}: absorbed at I = 0`);
      for (let g = 0; g < G; g++) {
        assert.ok(rec.I[g] >= 0 && rec.S[g] >= 0 && rec.S[g] + rec.I[g] <= p.N + 1e-9, `${method}: state in the simplex`);
        // the jump chain only ever removes susceptibles; the diffusion approximation can move S both ways
        if (g && method !== 'cle') assert.ok(rec.S[g] <= rec.S[g - 1] + 1e-9, `${method}: S non-increasing`);
      }
      if (method !== 'cle') assert.ok(Number.isInteger(o.S) && Number.isInteger(o.cum) && o.cum === p.N - p.I0 - o.S, 'integer counts, cum = S(0) − S(T)');
    }
  }
});

test('M4: extinction fraction within the 95 % Wilson CI of (1/R0)^I0 (M = 2000, N = 1e4)', () => {
  for (const R of [1.5, 2, 3]) for (const I0 of [1, 3]) {
    const r = M.extinctionTrial({ ...base, beta: R * base.gamma, I0 }, 'ssa', 2000, 1);
    assert.ok(Math.abs(r.q - (1 / R) ** I0) < 1e-3, 'formula');
    assert.ok(r.q >= r.lo && r.q <= r.hi, `R0 = ${R}, I0 = ${I0}: q = ${r.q.toFixed(4)}, measured ${r.qHat.toFixed(4)} [${r.lo.toFixed(4)}, ${r.hi.toFixed(4)}]`);
  }
});

test('M4: major outbreaks — mean final size = ODE (LLN), sd = CLT; minor outbreaks — branching-process mean', () => {
  const p = { ...base, beta: 0.2 }, s = ens(p, { runs: 2000, method: 'ssa' }, 2);
  assert.ok(Math.abs(s.majorMean / M.odeFinal(p) - 1) < 0.003, `E[Z/N | major] = ${s.majorMean} vs ${M.odeFinal(p)}`);
  const seSd = s.majorSd / Math.sqrt(2 * s.nMajor);
  assert.ok(Math.abs(s.majorSd - M.cltSd(p)) < 4 * seSd, `sd ${s.majorSd} vs CLT ${M.cltSd(p)} (SE ${seSd})`);
  let v = 0; for (let k = 0; k < s.done; k++) if (!s.isMajor[k]) v += (s.final[k] - s.minorMean) ** 2;
  const seMin = Math.sqrt(v / (s.nMinor - 1) / s.nMinor);
  assert.ok(Math.abs(s.minorMean - M.minorMean(p)) < 4 * seMin, `E[Z | minor] ${s.minorMean} vs ${M.minorMean(p)} (SE ${seMin})`);
  // minor-outbreak size distribution: ballot-theorem pmf of the branching approximation
  let tot = 0; for (let k = 0; k < 4000; k++) tot += M.minorPmf(p, k);
  assert.ok(Math.abs(tot - M.extinctionProb(p)) < 1e-3, `Σ P(Z = n) = ${tot} vs q = ${M.extinctionProb(p)}`);
  for (let k = 0; k <= 3; k++) {
    const obs = Array.from(s.final).filter((z) => z === k).length / s.done, exp = M.minorPmf(p, k);
    assert.ok(Math.abs(obs - exp) < 4 * Math.sqrt(exp * (1 - exp) / s.done), `P(Z = ${k}): ${obs} vs ${exp}`);
  }
  // bimodality: nothing between the modes
  const gap = Array.from(s.final).filter((z) => z > 200 && z < 0.5 * M.odeFinal(p) * p.N).length;
  assert.equal(gap, 0, 'no runs between the minor and major modes');
});

test('M4: Kurtz — sup-norm deviation from the ODE scales like N^−1/2', () => {
  const p = { ...base, beta: 0.25 }, pts = M.KURTZ_NS.map((N) => M.kurtzPoint(p, N, 40, 3));
  const { slope } = M.kurtzFit(pts);
  assert.ok(Math.abs(slope + 0.5) < 0.05, `slope ${slope}`);
});

test('M4: τ-leap and CLE agree with the exact chain for large N', () => {
  const p = { ...base, beta: 0.25, N: 100000, I0: 100 };
  const z = M.odeFinal(p), q = M.extinctionProb(p);
  for (const method of ['leap', 'cle']) {
    const s = ens(p, { runs: 200, method, dt: 0.02 });
    assert.ok(Math.abs(s.majorMean / z - 1) < 0.003, `${method}: major mean ${s.majorMean} vs ${z}`);
    assert.ok(s.nMinor === 0 && q < 1e-30, `${method}: no minor outbreaks with I0 = 100`);
  }
  // leap extinction with one infective (small γΔt) matches 1/R0
  const r = M.extinctionTrial({ ...base, beta: 0.2, N: 100000, I0: 1 }, 'leap', 2000, 4, 0.01);
  assert.ok(r.q >= r.lo && r.q <= r.hi, `leap: q ${r.q} vs ${r.qHat} [${r.lo}, ${r.hi}]`);
});

test('M4: seeded reproducibility; presets and defaults are consistent', () => {
  const a = ens(base, { runs: 50 }, 7), b = ens(base, { runs: 50 }, 7), c = ens(base, { runs: 50 }, 8);
  assert.deepEqual(Array.from(a.final), Array.from(b.final));
  assert.notDeepEqual(Array.from(a.final), Array.from(c.final));
  for (const pr of [{ values: {} }, ...M.spec.presets]) {
    const p = { ...defaults(M.spec), ...pr.values }, q = { ...p };
    M.constrain(q);
    assert.deepEqual(q, p, `${pr.name || 'defaults'}: already integer / consistent`);
  }
  assert.equal(M.resolveMethod({ N: 1e4 }, { method: 'auto' }), 'ssa');
  assert.equal(M.resolveMethod({ N: 1e4 + 1 }, { method: 'auto' }), 'leap');
});
