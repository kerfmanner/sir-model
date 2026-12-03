// Scalar root finding.

/** Bisection on [a, b] with f(a)·f(b) ≤ 0. */
export function bisect(f, a, b, { tol = 1e-14, maxIter = 200 } = {}) {
  let fa = f(a);
  const fb = f(b);
  if (fa === 0) return a;
  if (fb === 0) return b;
  if (fa * fb > 0) return NaN;
  for (let k = 0; k < maxIter; k++) {
    const m = 0.5 * (a + b), fm = f(m);
    if (fm === 0 || (b - a) / 2 < tol) return m;
    if (fa * fm < 0) b = m; else { a = m; fa = fm; }
  }
  return 0.5 * (a + b);
}

/** Newton iteration, falls back to the last iterate. */
export function newton(f, df, x0, { tol = 1e-14, maxIter = 50 } = {}) {
  let x = x0;
  for (let k = 0; k < maxIter; k++) {
    const dx = f(x) / df(x);
    x -= dx;
    if (Math.abs(dx) <= tol * Math.max(1, Math.abs(x))) break;
  }
  return x;
}
