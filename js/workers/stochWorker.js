// Web Worker for M4: ensembles, the extinction validation sweep and the Kurtz scaling demo run here,
// off the main thread, using exactly the code the Node tests run (js/models/stochastic.js).
// Work is done in ~50 ms chunks; between chunks the worker yields, so a newer request of the same
// kind supersedes the running one. Partial summaries are posted so the page fills in progressively.
import * as M from '../models/stochastic.js';

const current = { ensemble: 0, kurtz: 0, extinction: 0 };
const yieldNow = () => new Promise((r) => setTimeout(r, 0));

self.onmessage = (e) => {
  const m = e.data;
  current[m.cmd] = m.id;
  if (m.cmd === 'ensemble') ensemble(m);
  else if (m.cmd === 'kurtz') kurtz(m);
  else if (m.cmd === 'extinction') extinction(m);
};

async function ensemble({ id, p, num, seed }) {
  const ens = new M.Ensemble(p, num, { seed });
  let lastPost = 0, sumCost = 0;
  while (ens.done < ens.runs) {
    ens.step(50);
    const now = performance.now();
    if (now - lastPost > Math.max(160, 3 * sumCost)) {
      const t0 = performance.now(), s = ens.summary();
      sumCost = performance.now() - t0;
      self.postMessage({ cmd: 'ensemble', id, partial: true, summary: s });
      lastPost = performance.now();
    }
    await yieldNow();
    if (current.ensemble !== id) return;
  }
  self.postMessage({ cmd: 'ensemble', id, partial: false, summary: ens.summary() });
}

async function kurtz({ id, p, seed, runs = 60 }) {
  const points = [];
  for (const N of M.KURTZ_NS) {
    points.push(M.kurtzPoint(p, N, runs, seed));
    self.postMessage({ cmd: 'kurtz', id, partial: true, points: points.slice(), fit: points.length >= 2 ? M.kurtzFit(points) : null });
    await yieldNow();
    if (current.kurtz !== id) return;
  }
  self.postMessage({ cmd: 'kurtz', id, partial: false, points, fit: M.kurtzFit(points) });
}

/** The verification set of the project brief: M = 2000, N = 10⁴, R₀ ∈ {1.5, 2, 3}, I₀ ∈ {1, 3}. */
async function extinction({ id, p, seed, runs = 2000, N = 10000 }) {
  const out = [];
  for (const R of [1.5, 2, 3]) for (const I0 of [1, 3]) {
    const q = { ...p, beta: R * p.gamma, N, I0, r0: 0 };
    out.push({ R, I0, ...M.extinctionTrial(q, 'ssa', runs, seed) });
    self.postMessage({ cmd: 'extinction', id, partial: true, points: out.slice() });
    await yieldNow();
    if (current.extinction !== id) return;
  }
  self.postMessage({ cmd: 'extinction', id, partial: false, points: out });
}
