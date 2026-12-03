// M1 page: classic SIR.
import * as M from '../models/sir.js';
import { mountODE } from './odePage.js';
import { drawEigen } from '../viz/eigenPlot.js';
import { C } from '../viz/colors.js';
import { tex } from '../ui/katex.js';
import { fmtNum } from '../models/common.js';
import { legendBox } from '../viz/plot.js';

const f4 = (x) => fmtNum(x, 4);

mountODE(M, {
  overlayLabel: 'level sets of ' + tex('H'),
  legendExtra: `<div><span class="sw" style="border-color:#c9d6ff;opacity:.5"></span>${tex('H(s,i) = \\text{const}')}</div>`,
  early: (p) => (t) => p.i0 * Math.exp(M.growthRate(p) * t),
  stopText: `Integration stops when ${tex('i < 10^{-6}\\max_t i')} and ${tex('\\dot i < 0')}; the remaining change of ${tex('s')} is below ${tex('10^{-6}')} relative (from ${tex('s_\\infty = s(T)\\,e^{-\\beta\\int_T^\\infty i}')}).`,
  drift: (sim) => [['\\max|s+i+r-1|', sim.meas.consDrift], ['\\max|H-H_0|', sim.meas.Hdrift]],
  methodExtra: () => `<p>Here the nonlinear invariant is ${tex('H = s + i - \\ln s / R_0')}; its drift ${tex('\\max_t|H(t)-H_0|')} measures the global error of the scheme (tab “numerical error”).</p>`,
  describe(hv, p, mode) {
    const s = hv.s, ts = mode === 'nondim' ? p.gamma : 1;
    const J = M.jacobian(p, s, 0).map((v) => v / ts);
    const lam = J[3];
    return `<div>${tex(`(s, i) = (${f4(s)}, 0)`)} on the line of equilibria ${tex('\\{i=0\\}')}</div>` +
      `<div>${tex(`J = \\begin{bmatrix} 0 & ${f4(J[1])} \\\\ 0 & ${f4(J[3])} \\end{bmatrix}`)}</div>` +
      `<div>${tex(`\\lambda_1 = 0\\ (\\text{along the line}),\\quad \\lambda_2 = ${mode === 'nondim' ? 'R_0 s - 1' : '\\beta s - \\gamma'} = ${f4(lam)}`)}</div>` +
      `<div>${lam < 0 ? '<span class="cls stable">transversally attracting (s &lt; 1/R₀)</span>' : '<span class="cls unstable">transversally repelling (s &gt; 1/R₀)</span>'}</div>`;
  },
  aux: [
    {
      key: 'eig', label: 'λ-plane',
      draw(P, x) {
        const { p, sim, ts } = x;
        const b = p.beta / ts, g = p.gamma / ts, l0 = b * p.s0 - g, lInf = b * sim.meas.sInf - g;
        drawEigen(P, {
          segments: [{ a: [-g, 0], b: [b - g, 0], color: C.white }],
          points: [
            { re: 0, im: 0, style: 'half', color: C.white, label: 'λ₁ = 0  (along {i = 0})' },
            { re: l0, im: 0, style: l0 < 0 ? 'filled' : 'hollow', color: C.I, label: `λ₂(s₀) = ${mode(x) ? 'R₀s₀ − 1' : 'βs₀ − γ'} = ${f4(l0)}` },
            { re: lInf, im: 0, style: 'filled', color: C.S, label: `λ₂(s∞) = ${f4(lInf)}` },
          ],
        });
        const c = P.ctx; c.fillStyle = C.text; c.textAlign = 'center';
        c.fillText(`bar = spectrum of J on {i = 0}: λ₂(s) ∈ [−${mode(x) ? '1' : 'γ'}, ${mode(x) ? 'R₀ − 1' : 'β − γ'}]`, (P.pl + P.pr) / 2, P.pb - 24);
      },
    },
    {
      key: 'final', label: 'final size vs R₀',
      draw(P, x) {
        const { p, sim } = x, R = M.R0(p);
        P.set({ xLog: true, xLabel: 'R₀', yLabel: 'attack rate 1 − s∞' }).setX(0.2, 20).setY(0, 1).begin().clip();
        P.fn((r) => Math.max(0, 1 - 1 / r), { color: C.wan, dash: [2, 3], width: 1.3, n: 200 });
        P.fn((r) => 1 - M.finalSize(r, 1, 0), { color: C.white, dash: [6, 4], width: 1.2, alpha: 0.6, n: 200 });
        P.fn((r) => 1 - M.finalSize(r, p.s0, p.i0), { color: C.R, width: 2.2, n: 240 });
        P.unclip();
        P.vline(R, { color: C.traj, dash: [3, 3], label: `R₀ = ${f4(R)}`, labelBottom: true });
        P.marker(R, 1 - M.finalSize(R, p.s0, p.i0), { color: C.R, r: 5 });
        P.marker(R, 1 - sim.meas.sInf, { style: 'hollow', color: C.traj, r: 8 });
        legendBox(P, [[C.R, '1 − s∞ for the current s₀, i₀'], [C.white, 's₀→1, i₀→0: z = 1 − exp(−R₀z)'], [C.wan, '1 − 1/R₀ (herd immunity)'], [C.traj, '○ simulation']], { x: P.pl + 8, y: P.pt + 18 });
      },
    },
    {
      key: 'err', label: 'numerical error',
      draw(P, x) {
        const { p, sim, ts } = x, tr = sim.tr, n = tr.n;
        const stride = Math.max(1, Math.floor(n / 1500));
        const t = [], eH = [], eC = [];
        const H0 = M.H(p, tr.get(0, 0), tr.get(0, 1));
        for (let k = 0; k < n; k += stride) {
          t.push(tr.t[k] * ts);
          eH.push(Math.max(1e-18, Math.abs(M.H(p, tr.get(k, 0), tr.get(k, 1)) - H0)));
          eC.push(Math.max(1e-18, Math.abs(tr.get(k, 0) + tr.get(k, 1) + tr.get(k, 2) - 1)));
        }
        const top = Math.max(1e-5, ...eH) * 10;
        P.set({ yLog: true, xLabel: mode(x) ? 'τ' : 't [days]', yLabel: 'absolute error' }).setX(0, tr.tEnd * ts).setY(1e-18, top).begin().clip();
        P.line(t, eC, { color: C.R, width: 1.4 });
        P.line(t, eH, { color: C.traj, width: 1.6 });
        P.unclip();
        P.hline(1e-6, { color: C.bad, alpha: 0.5, label: 'test bound 10⁻⁶' });
        const c = P.ctx; c.textAlign = 'left';
        c.fillStyle = C.traj; c.fillText('|H(t) − H₀|  (nonlinear invariant: O(Δt⁴))', P.pl + 8, P.pt + 9);
        c.fillStyle = C.R; c.fillText('|s + i + r − 1|  (linear invariant: round-off)', P.pl + 8, P.pt + 23);
      },
    },
  ],
});

function mode(x) { return x.mode === 'nondim'; }
