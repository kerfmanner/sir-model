// Reaction–diffusion on a rectangular grid (CPU reference): fields s, i, r on n_x × n_y cells of size Δx,
// explicit (forward) Euler in time, 5-point Laplacian, homogeneous Neumann boundaries (ghost cell = boundary
// cell, i.e. zero flux). Kinetics: the SIRS family with demography,
//   s_t = μ(1 − s) − βsi + ωr + D_s ∇²s,   i_t = βsi − (γ+μ)i + D_i ∇²i,   r_t = γi − (ω+μ)r + D_s ∇²r,
// so M5 (spatial SIR) is ω = μ = 0 and M6 (spatial SIRS) is ω > 0. Optional transmission threshold i_c (p.icut):
// no new infections where i ≤ i_c (M6). The GPU kernel (js/viz/rdEngine.js) implements exactly the same update;
// the browser checks compare the two.

export class RD2 {
  constructor(nx, ny, dx) {
    this.nx = nx; this.ny = ny; this.dx = dx;
    const n = nx * ny;
    this.s = new Float32Array(n); this.i = new Float32Array(n); this.r = new Float32Array(n);
    this._s = new Float32Array(n); this._i = new Float32Array(n); this._r = new Float32Array(n);
    this.t = 0; this.steps = 0;
  }
  fill(s, i, r) { this.s.fill(s); this.i.fill(i); this.r.fill(r); this.t = 0; this.steps = 0; }
  /** k forward-Euler steps of size dt. p = {beta, gamma, omega, mu, Ds, Di, icut}. Float32 storage like the GPU. */
  step(p, dt, k = 1) {
    const { nx, ny } = this, h2 = 1 / (this.dx * this.dx);
    const b = p.beta, g = p.gamma, w = p.omega || 0, m = p.mu || 0, cs = p.Ds * h2, ci = p.Di * h2, cut = Math.fround(p.icut || 0);   // compared in float32, as in the shader
    for (let it = 0; it < k; it++) {
      const S = this.s, I = this.i, R = this.r, S2 = this._s, I2 = this._i, R2 = this._r;
      for (let y = 0; y < ny; y++) {
        const ym = (y > 0 ? y - 1 : 0) * nx, yp = (y < ny - 1 ? y + 1 : y) * nx, y0 = y * nx;
        for (let x = 0; x < nx; x++) {
          const c = y0 + x, xm = y0 + (x > 0 ? x - 1 : 0), xp = y0 + (x < nx - 1 ? x + 1 : x), u = ym + x, d = yp + x;
          const s = S[c], i = I[c], r = R[c];
          const lapS = S[xm] + S[xp] + S[u] + S[d] - 4 * s;
          const lapI = I[xm] + I[xp] + I[u] + I[d] - 4 * i;
          const lapR = R[xm] + R[xp] + R[u] + R[d] - 4 * r;
          const inf = cut <= 0 || i > cut ? b * s * i : 0;
          S2[c] = s + dt * (m * (1 - s) - inf + w * r + cs * lapS);
          I2[c] = i + dt * (inf - (g + m) * i + ci * lapI);
          R2[c] = r + dt * (g * i - (w + m) * r + cs * lapR);
        }
      }
      this.s = S2; this._s = S; this.i = I2; this._i = I; this.r = R2; this._r = R;
      this.t += dt; this.steps++;
    }
  }
  /** Sum of s + i + r over the grid (conserved by the scheme up to round-off when μ = 0). */
  total() { let a = 0; for (let k = 0; k < this.s.length; k++) a += this.s[k] + this.i[k] + this.r[k]; return a; }
}

/** Largest stable Δt of forward Euler for the 5-point Laplacian: D Δt/Δx² ≤ 1/4. */
export const dtMaxDiffusion = (dx, D) => (dx * dx) / (4 * D);

/**
 * Leading-edge position along a row of values i(x_k), k = 0…n−1 (cell centres at (k + ½)Δx): the largest x where
 * i crosses `level` from above, linearly interpolated. NaN if no cell exceeds the level.
 */
export function frontPosition(row, dx, level, stride = 1, offset = 0) {
  const n = Math.floor((row.length - offset) / stride);
  for (let k = n - 1; k >= 0; k--) {
    const v = row[offset + k * stride];
    if (v > level) {
      if (k === n - 1) return (k + 0.5) * dx;
      const v2 = row[offset + (k + 1) * stride], f = (v - level) / (v - v2);
      return (k + 0.5 + f) * dx;
    }
  }
  return NaN;
}

/**
 * Linear spreading speed of the discretised leading edge i_t = r i + D Δ_h i (5-point Laplacian, planar front along x):
 * a mode e^{−λx} grows like e^{σ(λ)t}, σ(λ) = r + D(2cosh(λΔx) − 2)/Δx², and c = min_λ σ(λ)/λ (→ 2√(Dr) as Δx → 0).
 * With dt > 0 forward Euler is included: growth per step 1 + Δt σ(λ), so c = min_λ ln(1 + Δt σ)/(λΔt).
 * Golden-section search on λ.
 */
export function discreteSpeed(r, D, dx, dt = 0) {
  const sig = (l) => r + D * (2 * Math.cosh(l * dx) - 2) / (dx * dx);
  const f = dt > 0 ? (l) => Math.log1p(dt * sig(l)) / (l * dt) : (l) => sig(l) / l;
  let a = 1e-6 * Math.sqrt(r / D), b = 4 * Math.sqrt(r / D) + 1 / dx;
  const g = (Math.sqrt(5) - 1) / 2;
  for (let it = 0; it < 200; it++) {
    const c = b - g * (b - a), d = a + g * (b - a);
    if (f(c) < f(d)) b = d; else a = c;
  }
  return f((a + b) / 2);
}

/**
 * Initial field (RGBA float, row-major, y = 0 first): the uniform background `bg` = [s, i, r] with seeds `sd` = [s, i, r]
 * in discs (or a stripe) of radius w. ic: 'stripe' (x < w, a planar front moving in +x), 'disc' (centre),
 * 'sparks' (k discs at positions drawn from the seeded PRNG `rng`), 'none'.
 */
export function seedState(n, L, bg, sd, ic, { w, rng = null, k = 7 } = {}) {
  const a = new Float32Array(4 * n * n), dx = L / n;
  for (let c = 0; c < n * n; c++) { a[4 * c] = bg[0]; a[4 * c + 1] = bg[1]; a[4 * c + 2] = bg[2]; a[4 * c + 3] = 1; }
  const put = (c) => { a[4 * c] = sd[0]; a[4 * c + 1] = sd[1]; a[4 * c + 2] = sd[2]; };
  const disc = (cx, cy) => {
    for (let y = Math.max(0, Math.floor((cy - w) / dx)); y <= Math.min(n - 1, Math.ceil((cy + w) / dx)); y++)
      for (let x = Math.max(0, Math.floor((cx - w) / dx)); x <= Math.min(n - 1, Math.ceil((cx + w) / dx)); x++)
        if (Math.hypot((x + 0.5) * dx - cx, (y + 0.5) * dx - cy) <= w) put(y * n + x);
  };
  if (ic === 'stripe') { for (let y = 0; y < n; y++) for (let x = 0; x < n && (x + 0.5) * dx <= w; x++) put(y * n + x); }
  else if (ic === 'disc') disc(L / 2, L / 2);
  else if (ic === 'sparks') for (let j = 0; j < k; j++) disc(w + rng.uniform() * (L - 2 * w), w + rng.uniform() * (L - 2 * w));
  return a;
}

/**
 * Front position along a slice in time, and its speed by least squares over the late half of the valid samples.
 * A sample is valid when the front is clear of the seed (dist > seed width + 4/λ*) and of the far wall (> 5/λ*),
 * where the Neumann wall would distort the leading edge. For a pulled front from compact initial data
 *   x(t) = c* t − ((d+2)/(2λ*)) ln t + O(1)          (Bramson; d = 1 planar, d = 2 radial)
 * so the fitted speed over [t_a, t_b] is c* − ((d+2)/(2λ*)) ln(t_b/t_a)/(t_b − t_a) + O(t^{-3/2}). For d = 2 the extra
 * (d−1)/(2λ*) ln t is the curvature term of the eikonal relation c_n = c* − Dκ, κ = 1/ρ, ρ ≈ c*t; at moderate times
 * the measured radius ρ(t) is used instead: c* − (3/(2λ*)) ln(t_b/t_a)/(t_b − t_a) − D⟨1/ρ⟩.
 */
export class FrontTracker {
  constructor({ L, dx, level, origin, d, lam, w }) {
    Object.assign(this, { L, dx, level, origin, d, lam, w });
    this.t = []; this.x = []; this.ok = [];
  }
  push(t, row, stride = 4, offset = 1) {
    const x = frontPosition(row, this.dx, this.level, stride, offset), dist = x - this.origin;
    this.t.push(t); this.x.push(x);
    this.ok.push(Number.isFinite(x) && dist > this.w + 4 / this.lam && x < this.L - 5 / this.lam);
    return x;
  }
  /** {c, ta, tb, m} or null (fewer than 6 valid samples, or the window spans less than 2 time units). */
  fit() {
    let tb = -Infinity;
    for (let k = 0; k < this.t.length; k++) if (this.ok[k]) tb = this.t[k];
    if (!Number.isFinite(tb)) return null;
    const ts = [], xs = [];
    for (let k = 0; k < this.t.length; k++) if (this.ok[k] && this.t[k] >= tb / 2) { ts.push(this.t[k]); xs.push(this.x[k]); }
    if (ts.length < 6 || ts[ts.length - 1] - ts[0] <= 0) return null;
    const ta = ts[0];
    let st = 0, sx = 0, stt = 0, stx = 0; const m = ts.length;
    for (let k = 0; k < m; k++) { st += ts[k]; sx += xs[k]; stt += ts[k] * ts[k]; stx += ts[k] * xs[k]; }
    let inv = 0;
    for (let k = 0; k < m; k++) inv += 1 / (xs[k] - this.origin);
    return { c: (m * stx - st * sx) / (m * stt - st * st), ta, tb: ts[m - 1], m, invRho: inv / m };
  }
  /** Finite-time prediction for the fitted speed (D: diffusivity of the invading species). */
  predicted(cStar, f, D) {
    const bram = (3 / (2 * this.lam)) * Math.log(f.tb / f.ta) / (f.tb - f.ta);
    return this.d === 1 ? cStar - bram : cStar - bram - (this.d - 1) * D * f.invRho;
  }
}
