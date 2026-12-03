// M2 page: SIR with vital dynamics.
import * as M from '../models/sirVital.js';
import { mountODE } from './odePage.js';
import { eigTab, bifTab, describe } from './endemicAux.js';
import { legendBox } from '../viz/plot.js';
import { C } from '../viz/colors.js';
import { tex } from '../ui/katex.js';

mountODE(M, {
  overlayLabel: 'level sets of ' + tex('V'),
  defaultLog: true,
  legendExtra: `<div><span class="sw" style="border-color:#d8c9ff;opacity:.6"></span>${tex('V = s - s^*\\ln s + i - i^*\\ln i')}</div>`,
  stopText: `Horizon ${tex('T = \\min(2\\cdot10^5,\\ \\max(60/(\\gamma+\\mu),\\ 14/|\\operatorname{Re}\\lambda|_{\\min}))')} days: about 14 e-folds of the slowest mode at the attracting equilibrium. For RK4, ${tex('\\Delta t \\ge T/(4\\cdot 10^5)')}.`,
  drift: (sim) => [['\\max|s+i+r-1|', sim.meas.consDrift], ...(Number.isFinite(sim.meas.dVmax) ? [['\\max_t \\Delta V', sim.meas.dVmax]] : [])],
  methodExtra: () => `<p>With ${tex('\\mu>0')} the plane ${tex('s+i+r=1')} is invariant and attracting (${tex('\\dot N = \\mu(1-N)')}). The disease time scale is ${tex('1/(\\gamma+\\mu)')}; the endemic spiral evolves on ${tex('1/\\sqrt{\\det J^*}')}, so for realistic ${tex('\\mu \\ll \\gamma')} the adaptive RK45 needs far fewer steps.</p>`,
  describe: (hv, p, mode) => describe(hv, p, mode, M),
  aux: [
    eigTab(M),
    bifTab(M),
    {
      key: 'lyap', label: 'Lyapunov V(t)',
      draw(P, x) {
        const { p, sim, ts } = x, tr = sim.tr, e = M.endemic(p);
        if (!(M.R0(p) > 1)) { P.setX(0, 1).setY(0, 1).begin(); P.ctx.fillStyle = C.text; P.ctx.textAlign = 'center'; P.ctx.fillText('R₀ ≤ 1: no endemic equilibrium, V undefined', (P.pl + P.pr) / 2, (P.pt + P.pb) / 2); return; }
        const Vs = M.lyapunov(p, e.s, e.i), stride = Math.max(1, Math.floor(tr.n / 1500));
        const t = [], v = [];
        for (let k = 0; k < tr.n; k += stride) { t.push(tr.t[k] * ts); v.push(Math.max(1e-16, M.lyapunov(p, tr.get(k, 0), tr.get(k, 1)) - Vs)); }
        const an = M.linearOsc(p).an, rate = 2 * an.l1.re;  // V − V* ~ |x − x*|² ~ e^{2 Re λ t}
        P.set({ yLog: true, xLabel: x.mode === 'nondim' ? 'τ' : 't [days]', yLabel: 'V − V*' }).setX(0, tr.tEnd * ts).setY(Math.max(1e-16, Math.min(...v) / 3), Math.max(...v) * 3).begin().clip();
        P.line(t, v, { color: '#d8c9ff', width: 1.6 });
        const tEnd = tr.tEnd, kRef = Math.floor(v.length * 0.6);
        P.fn((tt) => v[kRef] * Math.exp(rate * (tt / ts - t[kRef] / ts)), { color: C.traj, dash: [5, 4], width: 1.2 });
        P.unclip();
        legendBox(P, [['#d8c9ff', 'V(s(t), i(t)) − V(s*, i*)  (monotone: V̇ ≤ 0)'], [C.traj, `reference ∝ e^{2 Re λ t}, 2 Re λ = ${(rate / ts).toPrecision(3)}`]], { x: P.pr - 8, y: P.pt + 6, align: 'right' });
        void tEnd;
      },
    },
  ],
});
