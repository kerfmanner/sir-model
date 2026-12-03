// ODE integrators. Right-hand sides have the signature f(t, y, out) and write dy/dt into out.

/** One classical RK4 step: y_{n+1} = y_n + h/6 (k1 + 2k2 + 2k3 + k4). Writes into yOut. */
export function rk4Step(f, t, y, h, yOut, ws) {
  const n = y.length;
  const { k1, k2, k3, k4, tmp } = ws;
  f(t, y, k1);
  for (let j = 0; j < n; j++) tmp[j] = y[j] + 0.5 * h * k1[j];
  f(t + 0.5 * h, tmp, k2);
  for (let j = 0; j < n; j++) tmp[j] = y[j] + 0.5 * h * k2[j];
  f(t + 0.5 * h, tmp, k3);
  for (let j = 0; j < n; j++) tmp[j] = y[j] + h * k3[j];
  f(t + h, tmp, k4);
  for (let j = 0; j < n; j++) yOut[j] = y[j] + (h / 6) * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]);
}

export function rk4Workspace(n) {
  return { k1: new Float64Array(n), k2: new Float64Array(n), k3: new Float64Array(n), k4: new Float64Array(n), tmp: new Float64Array(n) };
}

/** Growable trajectory store: t[k], Y[k*dim + j]. */
export class Trajectory {
  constructor(dim, cap = 1024) {
    this.dim = dim; this.n = 0;
    this.t = new Float64Array(cap); this.Y = new Float64Array(cap * dim);
    this.steps = 0; this.rejected = 0; this.method = '';
  }
  push(t, y) {
    if (this.n === this.t.length) {
      const t2 = new Float64Array(this.t.length * 2); t2.set(this.t); this.t = t2;
      const Y2 = new Float64Array(this.Y.length * 2); Y2.set(this.Y); this.Y = Y2;
    }
    this.t[this.n] = t;
    for (let j = 0; j < this.dim; j++) this.Y[this.n * this.dim + j] = y[j];
    this.n++;
  }
  get(k, j) { return this.Y[k * this.dim + j]; }
  get tEnd() { return this.n ? this.t[this.n - 1] : 0; }
  /** Linear interpolation of the state at time t (binary search). */
  at(t, out = new Float64Array(this.dim)) {
    const n = this.n;
    if (n === 0) return out;
    if (t <= this.t[0]) { for (let j = 0; j < this.dim; j++) out[j] = this.Y[j]; return out; }
    if (t >= this.t[n - 1]) { for (let j = 0; j < this.dim; j++) out[j] = this.Y[(n - 1) * this.dim + j]; return out; }
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (this.t[mid] <= t) lo = mid; else hi = mid; }
    const w = (t - this.t[lo]) / (this.t[hi] - this.t[lo]);
    for (let j = 0; j < this.dim; j++) out[j] = (1 - w) * this.Y[lo * this.dim + j] + w * this.Y[hi * this.dim + j];
    return out;
  }
  /** Index of the last sample with time ≤ t. */
  indexAt(t) {
    let lo = 0, hi = this.n - 1;
    if (t >= this.t[hi]) return hi;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (this.t[mid] <= t) lo = mid; else hi = mid; }
    return lo;
  }
}

/**
 * Fixed-step RK4 from t = 0. Stops at tMax, after maxSteps, or when stop(t, y) returns true.
 */
export function integrateRK4(f, y0, { dt, tMax, stop = null, maxSteps = 400000 }) {
  const n = y0.length, ws = rk4Workspace(n);
  let y = Float64Array.from(y0), y2 = new Float64Array(n), t = 0;
  const tr = new Trajectory(n, Math.min(maxSteps + 1, Math.ceil(tMax / dt) + 2));
  tr.method = 'rk4';
  tr.push(t, y);
  for (let k = 0; k < maxSteps && t < tMax - 1e-12 * dt; k++) {
    const h = Math.min(dt, tMax - t);
    rk4Step(f, t, y, h, y2, ws);
    [y, y2] = [y2, y];
    t += h; tr.steps++;
    tr.push(t, y);
    if (stop && stop(t, y)) break;
  }
  return tr;
}

// Dormand–Prince 5(4) coefficients.
const A21 = 1 / 5,
  A31 = 3 / 40, A32 = 9 / 40,
  A41 = 44 / 45, A42 = -56 / 15, A43 = 32 / 9,
  A51 = 19372 / 6561, A52 = -25360 / 2187, A53 = 64448 / 6561, A54 = -212 / 729,
  A61 = 9017 / 3168, A62 = -355 / 33, A63 = 46732 / 5247, A64 = 49 / 176, A65 = -5103 / 18656,
  B1 = 35 / 384, B3 = 500 / 1113, B4 = 125 / 192, B5 = -2187 / 6784, B6 = 11 / 84,
  // error coefficients b − b̂
  E1 = 71 / 57600, E3 = -71 / 16695, E4 = 71 / 1920, E5 = -17253 / 339200, E6 = 22 / 525, E7 = -1 / 40;

/**
 * Adaptive Dormand–Prince RK45 (FSAL, local extrapolation, PI-free standard controller).
 * Error norm: RMS of e_j / (atol + rtol·max(|y_j|, |y'_j|)).
 */
export function integrateDP45(f, y0, { tMax, rtol = 1e-8, atol = 1e-10, h0 = 0.01, hMax = Infinity, stop = null, maxSteps = 200000 }) {
  const n = y0.length;
  const k1 = new Float64Array(n), k2 = new Float64Array(n), k3 = new Float64Array(n), k4 = new Float64Array(n),
    k5 = new Float64Array(n), k6 = new Float64Array(n), k7 = new Float64Array(n), tmp = new Float64Array(n);
  let y = Float64Array.from(y0), yn = new Float64Array(n), t = 0, h = Math.min(h0, hMax, tMax);
  const tr = new Trajectory(n);
  tr.method = 'rk45';
  tr.push(t, y);
  f(t, y, k1);
  for (let it = 0; it < maxSteps && t < tMax - 1e-14; it++) {
    h = Math.min(h, tMax - t);
    for (let j = 0; j < n; j++) tmp[j] = y[j] + h * A21 * k1[j];
    f(t + h / 5, tmp, k2);
    for (let j = 0; j < n; j++) tmp[j] = y[j] + h * (A31 * k1[j] + A32 * k2[j]);
    f(t + 3 * h / 10, tmp, k3);
    for (let j = 0; j < n; j++) tmp[j] = y[j] + h * (A41 * k1[j] + A42 * k2[j] + A43 * k3[j]);
    f(t + 4 * h / 5, tmp, k4);
    for (let j = 0; j < n; j++) tmp[j] = y[j] + h * (A51 * k1[j] + A52 * k2[j] + A53 * k3[j] + A54 * k4[j]);
    f(t + 8 * h / 9, tmp, k5);
    for (let j = 0; j < n; j++) tmp[j] = y[j] + h * (A61 * k1[j] + A62 * k2[j] + A63 * k3[j] + A64 * k4[j] + A65 * k5[j]);
    f(t + h, tmp, k6);
    for (let j = 0; j < n; j++) yn[j] = y[j] + h * (B1 * k1[j] + B3 * k3[j] + B4 * k4[j] + B5 * k5[j] + B6 * k6[j]);
    f(t + h, yn, k7);
    let err = 0;
    for (let j = 0; j < n; j++) {
      const e = h * (E1 * k1[j] + E3 * k3[j] + E4 * k4[j] + E5 * k5[j] + E6 * k6[j] + E7 * k7[j]);
      const sc = atol + rtol * Math.max(Math.abs(y[j]), Math.abs(yn[j]));
      err += (e / sc) ** 2;
    }
    err = Math.sqrt(err / n);
    if (err <= 1) {
      t += h; tr.steps++;
      [y, yn] = [yn, y];
      k1.set(k7); // FSAL
      tr.push(t, y);
      if (stop && stop(t, y)) break;
    } else tr.rejected++;
    const fac = err === 0 ? 5 : Math.min(5, Math.max(0.2, 0.9 * Math.pow(err, -0.2)));
    h = Math.min(hMax, h * fac);
    if (h < 1e-14) break;
  }
  return tr;
}
