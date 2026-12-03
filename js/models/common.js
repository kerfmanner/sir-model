// Helpers shared by all model modules (DOM-free).
import { integrateRK4, integrateDP45 } from '../core/ode.js';
import { eig2, classify2 } from '../core/linalg.js';

/** A parameter symbol inside an equation; hovering the slider of `key` highlights it (and vice versa). */
export const sym = (key, tex) => `\\htmlClass{sym sym-${key}}{${tex}}`;

/**
 * A term of an equation, coloured by flow kind:
 *   inf (infection, red) · rec (recovery, green-grey) · demo (birth/death, neutral) · wan (waning, purple) · diff (diffusion, blue-white)
 * `uses` lists the parameter keys appearing in the term (for term → slider linking).
 */
export const term = (kind, uses, tex) => `\\htmlClass{term term-${kind}${uses.map((u) => ' uses-' + u).join('')}}{${tex}}`;

/** Number → TeX with `sig` significant digits (scientific notation outside [1e-3, 1e5)). */
export function texNum(x, sig = 3) {
  if (!Number.isFinite(x)) return Number.isNaN(x) ? '\\text{—}' : (x > 0 ? '\\infty' : '-\\infty');
  if (x === 0) return '0';
  const ax = Math.abs(x);
  if (ax >= 1e-3 && ax < 1e5) return stripZeros(x.toPrecision(sig));
  const e = Math.floor(Math.log10(ax));
  let m = x / 10 ** e;
  let ms = stripZeros(m.toPrecision(sig));
  if (Math.abs(parseFloat(ms)) >= 10) { m /= 10; ms = stripZeros(m.toPrecision(sig)); return `${ms}\\times 10^{${e + 1}}`; }
  return ms === '1' ? `10^{${e}}` : ms === '-1' ? `-10^{${e}}` : `${ms}\\times 10^{${e}}`;
}

/** Number → plain text for HTML readouts. */
export function fmtNum(x, sig = 4) {
  if (!Number.isFinite(x)) return Number.isNaN(x) ? '—' : (x > 0 ? '∞' : '−∞');
  if (x === 0) return '0';
  const ax = Math.abs(x);
  let s;
  if (ax >= 1e-3 && ax < 1e6) s = stripZeros(x.toPrecision(sig));
  else {
    const e = Math.floor(Math.log10(ax));
    s = stripZeros((x / 10 ** e).toPrecision(Math.max(2, sig - 1))) + 'e' + e;
  }
  return s.replace('-', '−');
}

function stripZeros(s) {
  if (s.includes('e')) return s;
  return s.includes('.') ? s.replace(/0+$/, '').replace(/\.$/, '') : s;
}

/** A signed term for substituted equations: "+ 0.1" / "- 0.1". */
export function signed(x, body = '') {
  return (x < 0 ? '-' : '+') + texNum(Math.abs(x)) + body;
}

/**
 * Sum of terms for the substituted equations, skipping terms whose coefficient is exactly zero
 * (e.g. μ = 0 switches demography off). parts: [sign '+'|'-', coefficient value, tex]; empty sum → "0".
 */
export function sumTex(parts) {
  const kept = parts.filter(([, v]) => v !== 0);
  if (!kept.length) return '0';
  return kept.map(([sg, , t], k) => (k === 0 ? (sg === '-' ? '-' : '') : ` ${sg} `) + t).join('');
}
/** "c\,x" with the coefficient omitted when it is 1. */
export const coef = (c, x, ctex = texNum(c)) => (c === 1 ? x : `${ctex}\\, ${x}`);

/** Integrate y' = f(t, y) with the numerical settings chosen on the page. */
export function integrate(f, y0, num, { tMax, stop }) {
  if (num.method === 'rk45') {
    return integrateDP45(f, y0, { tMax, rtol: num.tol, atol: num.tol * 1e-3, h0: Math.min(num.dt, 0.1), hMax: Math.max(tMax / 200, 1e-3), stop });
  }
  return integrateRK4(f, y0, { dt: num.dt, tMax, stop });
}

/** Eigen-analysis of a 2×2 Jacobian [a, b, c, d]. */
export function analyze(J) {
  const e = eig2(J[0], J[1], J[2], J[3]);
  return { ...e, cls: classify2(e) };
}

/** Quadratic refinement of a discrete maximum at index k of samples (t_k, y_k). */
export function refineMax(t, y, k) {
  if (k <= 0 || k >= y.length - 1) return { t: t[k], y: y[k] };
  const t0 = t[k - 1], t1 = t[k], t2 = t[k + 1], y0 = y[k - 1], y1 = y[k], y2 = y[k + 1];
  // Lagrange parabola through the three points
  const d0 = (t0 - t1) * (t0 - t2), d1 = (t1 - t0) * (t1 - t2), d2 = (t2 - t0) * (t2 - t1);
  const A = y0 / d0 + y1 / d1 + y2 / d2;
  const B = -(y0 * (t1 + t2) / d0 + y1 * (t0 + t2) / d1 + y2 * (t0 + t1) / d2);
  const C = y0 * t1 * t2 / d0 + y1 * t0 * t2 / d1 + y2 * t0 * t1 / d2;
  if (A >= 0) return { t: t1, y: y1 };
  const ts = -B / (2 * A);
  if (ts < t0 || ts > t2) return { t: t1, y: y1 };
  return { t: ts, y: A * ts * ts + B * ts + C };
}

/** Relative error |measured − predicted| / |predicted|. */
export function relErr(measured, predicted) {
  if (!Number.isFinite(measured) || !Number.isFinite(predicted)) return NaN;
  if (predicted === 0) return Math.abs(measured);
  return Math.abs(measured - predicted) / Math.abs(predicted);
}

/** Resolve a spec's nondimensional parameter list ("s0" strings refer to dimensional entries). */
export function nondimParams(spec) {
  return spec.nondim.params.map((q) => (typeof q === 'string' ? spec.params.find((p) => p.key === q) : q));
}

export function defaults(spec) {
  const p = {};
  for (const q of spec.params) p[q.key] = q.default;
  return p;
}

export function numericDefaults(spec) {
  const n = { method: 'rk4' };
  for (const q of spec.numerics || []) n[q.key] = q.default;
  return n;
}
