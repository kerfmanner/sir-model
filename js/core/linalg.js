// 2×2 linear algebra: eigenvalues, classification of planar equilibria, finite-difference Jacobians.

/**
 * Eigen-data of J = [[a, b], [c, d]].
 * λ = (τ ± √Δ)/2 with τ = tr J, δ = det J, Δ = τ² − 4δ.
 */
export function eig2(a, b, c, d) {
  const tr = a + d, det = a * d - b * c, disc = tr * tr - 4 * det;
  let l1, l2;
  if (disc >= 0) {
    const sq = Math.sqrt(disc);
    // numerically stable form: avoid cancellation in (τ ∓ √Δ)/2
    const q = -0.5 * (tr + (tr >= 0 ? sq : -sq));
    const r1 = q === 0 ? 0 : det / q;          // = (τ ∓ √Δ)/2
    const r2 = q === 0 ? tr - r1 : -q;
    const hi = Math.max(r1, r2), lo = Math.min(r1, r2);
    l1 = { re: hi, im: 0 }; l2 = { re: lo, im: 0 };
  } else {
    const im = 0.5 * Math.sqrt(-disc);
    l1 = { re: tr / 2, im }; l2 = { re: tr / 2, im: -im };
  }
  return { tr, det, disc, l1, l2, J: [a, b, c, d] };
}

/**
 * Classification by (τ, δ, Δ). "Zero" is relative to the size of the entries of J.
 * Returns { key, label, stable } where stable ∈ {true, false, null (neutral/degenerate)}.
 */
export function classify2(e) {
  const scale = Math.max(...e.J.map(Math.abs), 1e-300);
  const eps = 1e-10 * scale;
  const { tr, det, disc } = e;
  if (Math.abs(det) <= 1e-12 * scale * scale) {
    // one zero eigenvalue: the other one, λ = τ, decides attraction transversally
    if (Math.abs(tr) <= eps) return { key: 'degenerate', label: 'degenerate (λ₁ = λ₂ = 0)', stable: null };
    return { key: 'nonisolated', label: tr < 0 ? 'non-isolated, attracting (λ = 0, τ < 0)' : 'non-isolated, repelling (λ = 0, τ > 0)', stable: null, transversal: tr < 0 ? 'stable' : 'unstable' };
  }
  if (det < 0) return { key: 'saddle', label: 'saddle', stable: false };
  if (Math.abs(tr) <= eps) return { key: 'center', label: 'linear center', stable: null };
  const stable = tr < 0;
  if (Math.abs(disc) <= 1e-12 * Math.max(tr * tr, 4 * det)) return { key: stable ? 'star-s' : 'star-u', label: (stable ? 'stable' : 'unstable') + ' degenerate node', stable };
  if (disc < 0) return { key: stable ? 'spiral-s' : 'spiral-u', label: (stable ? 'stable' : 'unstable') + ' spiral', stable };
  return { key: stable ? 'node-s' : 'node-u', label: (stable ? 'stable' : 'unstable') + ' node', stable };
}

/** Central-difference Jacobian of a planar field g(x, y, out[2]). Returns [a, b, c, d]. */
export function fdJacobian2(g, x, y, h = 1e-6) {
  const p = new Float64Array(2), m = new Float64Array(2);
  const hx = h * Math.max(1, Math.abs(x)), hy = h * Math.max(1, Math.abs(y));
  g(x + hx, y, p); g(x - hx, y, m);
  const a = (p[0] - m[0]) / (2 * hx), c = (p[1] - m[1]) / (2 * hx);
  g(x, y + hy, p); g(x, y - hy, m);
  const b = (p[0] - m[0]) / (2 * hy), d = (p[1] - m[1]) / (2 * hy);
  return [a, b, c, d];
}
