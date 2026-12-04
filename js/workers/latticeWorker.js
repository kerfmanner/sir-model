// Web Worker for M7: the attack-rate scan over p (single-seed SIR runs on an n × n lattice), off the main thread,
// with the code the Node tests run (js/models/lattice.js). Runs are interleaved across the p grid (one run per p
// per sweep), so the whole curve fills in at once and sharpens; a newer request supersedes the running one.
import * as M from '../models/lattice.js';

let current = 0;
const yieldNow = () => new Promise((r) => setTimeout(r, 0));

self.onmessage = (e) => { const m = e.data; current = m.id; if (m.cmd === 'scan') scan(m); };

/** Run m of point j gets seed (seed · 7919 + j · 1009 + m): reproducible however the work is split. */
async function scan({ id, p, ps, n, runs, seed }) {
  const a = ps.map(() => []), t0 = performance.now();
  let lastPost = 0;
  for (let m = 0; m < runs; m++) {
    for (let j = 0; j < ps.length; j++) {
      a[j].push(M.attackRun({ ...p, p: ps[j] }, n, (seed * 7919 + j * 1009 + m) >>> 0 || 1));
      const now = performance.now();
      if (now - lastPost > 250) {
        self.postMessage({ cmd: 'scan', id, partial: true, points: summary(ps, a), ms: now - t0 });
        lastPost = now;
        await yieldNow();
        if (current !== id) return;
      }
    }
  }
  self.postMessage({ cmd: 'scan', id, partial: false, points: summary(ps, a), ms: performance.now() - t0 });
}
const summary = (ps, a) => ps.map((pp, j) => ({ p: pp, ...M.attackStats(a[j].length ? a[j] : [NaN]), M: a[j].length }));
