// Bifurcation diagram: equilibrium value (default i*) against a parameter. Stable branches solid,
// unstable dashed, unphysical parts (outside the simplex) faint; vertical line at the current value.
import { C } from './colors.js';

/**
 * Sweep `setX(p, x)` over [lo, hi] and collect each equilibrium (by key) from `equilibriaAll`.
 * Returns { xs, branches: Map(key → { ys, stable, physical }) }.
 */
export function sweep(equilibriaAll, p, setX, lo, hi, { n = 260, log = true, value = (e) => e.i } = {}) {
  const xs = new Float64Array(n + 1), branches = new Map();
  for (let k = 0; k <= n; k++) {
    const x = log ? lo * (hi / lo) ** (k / n) : lo + (hi - lo) * k / n;
    xs[k] = x;
    for (const e of equilibriaAll(setX(p, x))) {
      if (!branches.has(e.key)) branches.set(e.key, { ys: new Float64Array(n + 1).fill(NaN), stable: new Uint8Array(n + 1), physical: new Uint8Array(n + 1), label: e.label });
      const b = branches.get(e.key);
      b.ys[k] = value(e); b.stable[k] = e.stable ? 1 : 0; b.physical[k] = e.physical ? 1 : 0;
    }
  }
  return { xs, branches };
}

export function drawBifurcation(P, { xs, branches }, { x, colors = {}, xLabel, yLabel, xLog = true, yRange = null, marks = [] }) {
  let ymin = 0, ymax = 0;
  for (const b of branches.values()) for (let k = 0; k < xs.length; k++) if (Number.isFinite(b.ys[k])) { ymin = Math.min(ymin, b.ys[k]); ymax = Math.max(ymax, b.ys[k]); }
  const [ya, yb] = yRange || [Math.max(ymin, -0.35 * ymax) - 0.05 * ymax, ymax * 1.12 || 1];
  P.set({ xLog, xLabel, yLabel }).setX(xs[0], xs[xs.length - 1]).setY(ya, yb).begin();
  P.hline(0, { color: C.axis, dash: null, alpha: 0.5 });
  P.clip();
  for (const [key, b] of branches) {
    const col = colors[key] || C.white;
    let k0 = 0;
    for (let k = 1; k <= xs.length; k++) {
      if (k === xs.length || b.stable[k] !== b.stable[k0] || b.physical[k] !== b.physical[k0]) {
        const k1 = Math.min(xs.length, k + 1);
        P.line(xs, b.ys, { k0, k1, color: col, width: b.stable[k0] ? 2.4 : 1.6, dash: b.stable[k0] ? null : [6, 5], alpha: b.physical[k0] ? 1 : 0.35 });
        k0 = k;
      }
    }
  }
  P.unclip();
  P.vline(x, { color: C.traj, dash: [3, 3] });
  for (const m of marks) P.marker(x, m.y, { style: m.stable ? 'filled' : 'hollow', color: m.color || C.white, r: 5 });
}
