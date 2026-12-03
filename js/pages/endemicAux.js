// Aux plots shared by M2 and M3: eigenvalue loci, bifurcation diagram, tooltips for equilibria.
import { el } from '../ui/dom.js';
import { tex } from '../ui/katex.js';
import { drawEigen } from '../viz/eigenPlot.js';
import { sweep, drawBifurcation } from '../viz/bifurcation.js';
import { legendBox } from '../viz/plot.js';
import { C } from '../viz/colors.js';
import { fmtNum, nondimParams, analyze } from '../models/common.js';
import { eigTex, clsPill } from '../ui/layout.js';

const f4 = (x) => fmtNum(x, 4);

/** Parameters that can be swept: R0 (through β) and every dimensional rate. */
export function sweepOptions(M) {
  const R = nondimParams(M.spec).find((q) => q.key === 'R0');
  const opts = [{ key: 'R0', label: 'R₀', lo: R.min, hi: R.max, log: true, get: (p) => M.R0(p) }];
  for (const q of M.spec.params) if (q.role !== 'ic') opts.push({ key: q.key, label: q.symbol.replace('\\', '').replace('beta', 'β').replace('gamma', 'γ').replace('omega', 'ω').replace('mu', 'μ'), lo: q.scale === 'log' ? q.min : Math.max(q.min, 1e-6), hi: q.max, log: q.scale === 'log', get: (p) => p[q.key] });
  return opts;
}

export function sweepSelect(M) {
  const opts = sweepOptions(M);
  return (st, redraw) => {
    const s = el('select', { title: 'bifurcation / sweep parameter' }, ...opts.map((o) => el('option', { value: o.key, text: 'sweep ' + o.label })));
    s.value = st.bif;
    s.addEventListener('change', () => { st.bif = s.value; redraw(); });
    return s;
  };
}

function current(M, st) { return sweepOptions(M).find((o) => o.key === st.bif) || sweepOptions(M)[0]; }

export function eigTab(M) {
  return {
    key: 'eig', label: 'λ-plane', controls: sweepSelect(M),
    draw(P, x) {
      const { p, ts, st } = x, o = current(M, st);
      const { xs } = sweep(M.equilibriaAll, p, (q, v) => M.setParam(q, o.key, v), o.lo, o.hi, { n: 160, log: o.log });
      const loci = { dfe: [[], [], [], []], ee: [[], [], [], []] };
      for (const v of xs) {
        for (const e of M.equilibriaAll(M.setParam(p, o.key, v))) {
          const L = loci[e.key], ok = e.physical;
          L[0].push(ok ? e.an.l1.re / ts : NaN); L[1].push(ok ? e.an.l1.im / ts : NaN);
          L[2].push(ok ? e.an.l2.re / ts : NaN); L[3].push(ok ? e.an.l2.im / ts : NaN);
        }
      }
      const pts = [];
      for (const e of M.equilibriaAll(p)) {
        if (!e.physical) continue;
        const col = e.key === 'dfe' ? C.S : C.I, name = e.key === 'dfe' ? 'DFE' : 'EE';
        for (const [l, k] of [[e.an.l1, 1], [e.an.l2, 2]]) pts.push({ re: l.re / ts, im: l.im / ts, color: col, style: l.re < 0 ? 'filled' : 'hollow', label: k === 1 ? `${name}: λ = ${f4(l.re / ts)}${l.im ? ` ± ${f4(Math.abs(l.im / ts))}i` : `, ${f4(e.an.l2.re / ts)}`}  (${e.an.cls.label})` : '' });
      }
      drawEigen(P, {
        loci: [
          { re: loci.dfe[0], im: loci.dfe[1], color: C.S }, { re: loci.dfe[2], im: loci.dfe[3], color: C.S },
          { re: loci.ee[0], im: loci.ee[1], color: C.I }, { re: loci.ee[2], im: loci.ee[3], color: C.I },
        ],
        points: pts,
      });
      const c = P.ctx; c.fillStyle = C.text; c.textAlign = 'center';
      c.fillText(`curves: eigenvalue loci as ${o.label} sweeps [${fmtNum(o.lo, 2)}, ${fmtNum(o.hi, 2)}]`, (P.pl + P.pr) / 2, P.pb - 24);
    },
  };
}

export function bifTab(M) {
  return {
    key: 'bif', label: 'bifurcation', controls: sweepSelect(M),
    draw(P, x) {
      const { p, st } = x, o = current(M, st);
      const data = sweep(M.equilibriaAll, p, (q, v) => M.setParam(q, o.key, v), o.lo, o.hi, { n: 300, log: o.log });
      const eqs = M.equilibriaAll(p).filter((e) => e.physical);
      drawBifurcation(P, data, {
        x: o.get(p), xLog: o.log, xLabel: o.label, yLabel: 'equilibrium i',
        colors: { dfe: C.S, ee: C.I },
        marks: eqs.map((e) => ({ y: e.i, stable: e.stable, color: e.key === 'dfe' ? C.S : C.I })),
      });
      legendBox(P, [[C.S, 'DFE  i = 0'], [C.I, 'endemic  i*'], [C.white, '— stable   - - unstable'], [C.faint, 'faint: outside the simplex']], { x: P.pl + 8, y: P.pt + 18 });
    },
  };
}

/** Tooltip for an equilibrium marker. */
export function describe(hv, p, mode, M) {
  if (hv.kind !== 'eq') return '';
  const e = hv.eq, ts = mode === 'nondim' ? M.timeScale(p) : 1, J = e.J.map((v) => v / ts), an = analyze(J);
  return `<div>${tex(e.label)} = ${tex(`(${f4(e.s)},\\ ${f4(e.i)})`)}</div>` +
    `<div>${tex(`J = \\begin{bmatrix} ${f4(J[0])} & ${f4(J[1])} \\\\ ${f4(J[2])} & ${f4(J[3])} \\end{bmatrix}`.replace(/−/g, '-'))}</div>` +
    `<div>${tex(eigTex(an))}</div><div>${clsPill(an.cls)}</div>`;
}
