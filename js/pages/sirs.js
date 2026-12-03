// M3 page: SIRS (waning immunity), optional demography.
import * as M from '../models/sirs.js';
import { mountODE } from './odePage.js';
import { eigTab, bifTab, describe } from './endemicAux.js';
import { legendBox } from '../viz/plot.js';
import { C } from '../viz/colors.js';
import { tex } from '../ui/katex.js';
import { fmtNum } from '../models/common.js';

mountODE(M, {
  overlayLabel: 'M1 orbits (ω = 0)',
  overlayDefault: false,
  defaultLog: true,
  bifDefault: 'omega',
  legendExtra: `<div><span class="sw" style="border-color:#9fb4d8;opacity:.6"></span>M1 orbits ${tex('H = \\text{const}')} (reference)</div>`,
  stopText: `Horizon ${tex('T \\approx 14/|\\operatorname{Re}\\lambda|_{\\min}')} at the attracting equilibrium (capped at ${tex('2\\cdot10^5')} days).`,
  drift: (sim) => [['\\max|s+i+r-1|', sim.meas.consDrift]],
  methodExtra: () => `<p>As ${tex('\\omega \\to 0')} the spiral becomes very slow (period ${tex('\\sim 2\\pi/\\sqrt{\\omega(\\beta-\\gamma)}')}) and RK4 needs ${tex('T/\\Delta t')} steps, while RK45 takes large steps along the slow orbit.</p>`,
  describe: (hv, p, mode) => describe(hv, p, mode, M),
  aux: [
    eigTab(M),
    {
      key: 'damp', label: 'damping vs ω',
      draw(P, x) {
        const { p, ts } = x;
        const zeta = (w) => M.linearOsc({ ...p, omega: w }).zeta;
        const per = (w) => M.linearOsc({ ...p, omega: w }).period * ts;
        P.set({ xLog: true, xLabel: 'ω', yLabel: 'ζ' }).setX(1e-4, 1).setY(0, 1.4).begin().clip();
        P.hline(1, { color: C.faint, alpha: 0.6, label: 'ζ = 1: spiral ↔ node' });
        P.fn((w) => Math.min(5, zeta(w)), { color: C.wan, width: 2.2, n: 260 });
        if (p.beta > p.gamma) P.fn((w) => (p.beta / (2 * p.gamma)) * Math.sqrt(w / (p.beta - p.gamma)), { color: C.white, dash: [4, 4], width: 1.2, alpha: 0.6, n: 200 });
        P.unclip();
        const z = zeta(p.omega);
        P.vline(p.omega, { color: C.traj, dash: [3, 3], label: `ω = ${fmtNum(p.omega, 3)}`, labelBottom: true });
        if (Number.isFinite(z)) P.marker(p.omega, Math.min(z, 1.4), { color: C.wan, r: 5 });
        legendBox(P, [[C.wan, `ζ(ω) = −tr J*/(2√det J*);  now ζ = ${fmtNum(z, 3)}`], [C.white, 'small-ω asymptote (β/2γ)·√(ω/(β−γ))  [μ = 0]'], [C.traj, `period 2π/Im λ = ${fmtNum(per(p.omega), 4)} ${x.mode === 'nondim' ? 'τ-units' : 'days'}`]], { x: P.pl + 8, y: P.pt + 6 });
      },
    },
    bifTab(M),
  ],
});
