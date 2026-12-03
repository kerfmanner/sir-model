// Eigenvalues of the Jacobian in the complex plane. The imaginary axis Re λ = 0 (the stability
// boundary) is emphasised; the left half-plane is tinted green (decay), the right half red (growth).
import { C, rgba } from './colors.js';

/**
 * spec: {
 *   points:   [{re, im, color, label, style}]   current eigenvalues
 *   loci:     [{re: [], im: [], color, label}]  eigenvalue paths as a parameter sweeps
 *   segments: [{a: [re, im], b: [re, im], color, label}]
 *   span:     optional fixed half-width hint
 * }
 */
export function drawEigen(P, spec) {
  // target domain from everything drawn
  let xmin = 0, xmax = 0, ymax = 0;
  const grow = (re, im) => { if (!Number.isFinite(re)) return; xmin = Math.min(xmin, re); xmax = Math.max(xmax, re); ymax = Math.max(ymax, Math.abs(im || 0)); };
  for (const p of spec.points || []) grow(p.re, p.im);
  for (const l of spec.loci || []) for (let k = 0; k < l.re.length; k++) grow(l.re[k], l.im[k]);
  for (const s of spec.segments || []) { grow(s.a[0], s.a[1]); grow(s.b[0], s.b[1]); }
  let w = Math.max(xmax - xmin, 1e-9);
  xmin -= 0.12 * w; xmax += 0.12 * w;
  if (xmax < 0.18 * w) xmax = 0.18 * w;          // always show some of the right half-plane
  if (xmin > -0.18 * w) xmin = -0.18 * w;
  const aspect = (P.pb - P.pt) / Math.max(1, P.pr - P.pl) || 0.5;
  let yh = Math.max(ymax * 1.25, 0.5 * (xmax - xmin) * aspect);
  // smooth domain changes (eased per frame)
  const tgt = [xmin, xmax, yh], cur = P._eigDom || tgt;
  const ease = (a, b) => a + 0.25 * (b - a);
  const dom = P._eigDom ? [ease(cur[0], tgt[0]), ease(cur[1], tgt[1]), ease(cur[2], tgt[2])] : tgt;
  P._eigDom = dom;
  P.set({ xLabel: 'Re λ', yLabel: 'Im λ' }).setX(dom[0], dom[1]).setY(-dom[2], dom[2]);
  P.begin();
  const c = P.ctx;
  // half-plane tint
  const x0 = P.X(0);
  c.fillStyle = C.stableTint; c.fillRect(P.pl, P.pt, Math.max(0, x0 - P.pl), P.pb - P.pt);
  c.fillStyle = C.unstableTint; c.fillRect(Math.max(P.pl, x0), P.pt, Math.max(0, P.pr - Math.max(P.pl, x0)), P.pb - P.pt);
  P.hline(0, { color: C.axis, dash: null, alpha: 0.7 });
  P.vline(0, { color: '#ffd666', dash: null, width: 2, alpha: 0.9 });
  c.font = '10.5px Inter, system-ui, sans-serif'; c.fillStyle = rgba(C.ok, 0.75); c.textAlign = 'left';
  c.fillText('stable (Re λ < 0)', P.pl + 6, P.pb - 9);
  c.fillStyle = rgba(C.bad, 0.75); c.textAlign = 'right'; c.fillText('unstable', P.pr - 6, P.pb - 9);
  P.clip();
  for (const l of spec.loci || []) P.line(l.re, l.im, { color: l.color || C.white, alpha: 0.4, width: 1.3, dash: l.dash });
  for (const s of spec.segments || []) P.line([s.a[0], s.b[0]], [s.a[1], s.b[1]], { color: s.color || C.white, width: 3, alpha: 0.5 });
  P.unclip();
  let ly = P.pt + 24;
  for (const p of spec.points || []) {
    if (!Number.isFinite(p.re)) continue;
    P.marker(p.re, p.im, { style: p.style || 'filled', color: p.color || C.white, r: p.r || 5 });
    if (p.label) {
      c.fillStyle = p.color || C.white; c.textAlign = 'left';
      c.fillText(p.label, P.pl + 8, ly); ly += 14;
    }
  }
}
