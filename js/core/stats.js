// Small statistics toolkit (DOM-free).

export function mean(a) { let s = 0; for (let k = 0; k < a.length; k++) s += a[k]; return s / a.length; }

export function variance(a) {
  const m = mean(a); let s = 0;
  for (let k = 0; k < a.length; k++) s += (a[k] - m) ** 2;
  return s / Math.max(1, a.length - 1);
}

/** Quantile of a sorted array (linear interpolation, type 7). */
export function quantileSorted(sorted, q) {
  const n = sorted.length;
  if (n === 0) return NaN;
  const h = (n - 1) * q, lo = Math.floor(h), hi = Math.min(n - 1, lo + 1);
  return sorted[lo] + (h - lo) * (sorted[hi] - sorted[lo]);
}

/** Wilson score interval for a binomial proportion k/n at level given by z (1.96 → 95 %). */
export function wilson(k, n, z = 1.959963984540054) {
  if (n === 0) return [0, 1];
  const p = k / n, z2 = z * z, den = 1 + z2 / n;
  const c = (p + z2 / (2 * n)) / den, h = (z * Math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))) / den;
  return [Math.max(0, c - h), Math.min(1, c + h)];
}

/** Least-squares line y = a + b x. */
export function linfit(x, y) {
  const n = x.length;
  let sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
  for (let k = 0; k < n; k++) { sx += x[k]; sy += y[k]; sxx += x[k] * x[k]; sxy += x[k] * y[k]; syy += y[k] * y[k]; }
  const den = n * sxx - sx * sx;
  const b = (n * sxy - sx * sy) / den, a = (sy - b * sx) / n;
  const ssTot = syy - sy * sy / n;
  let ssRes = 0;
  for (let k = 0; k < n; k++) ssRes += (y[k] - a - b * x[k]) ** 2;
  return { a, b, r2: ssTot > 0 ? 1 - ssRes / ssTot : 1 };
}

/** In-place iterative radix-2 FFT. re, im: Float64Array of length 2^m. */
export function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = a + len / 2;
        const xr = re[b] * cr - im[b] * ci, xi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
        const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
      }
    }
  }
}

/**
 * Welch periodogram of a uniformly sampled signal (sampling step dt), Hann window, 50 % overlap.
 * Returns { f (cycles per unit time), P (one-sided power spectral density) }.
 */
export function welch(x, dt, segLen = 1024) {
  let L = 1; while (L * 2 <= Math.min(segLen, x.length)) L *= 2;
  const w = new Float64Array(L);
  let wss = 0;
  for (let k = 0; k < L; k++) { w[k] = 0.5 - 0.5 * Math.cos(2 * Math.PI * k / (L - 1)); wss += w[k] * w[k]; }
  const P = new Float64Array(L / 2 + 1);
  const re = new Float64Array(L), im = new Float64Array(L);
  let segs = 0;
  for (let start = 0; start + L <= x.length; start += L / 2) {
    let m = 0; for (let k = 0; k < L; k++) m += x[start + k]; m /= L;
    for (let k = 0; k < L; k++) { re[k] = (x[start + k] - m) * w[k]; im[k] = 0; }
    fft(re, im);
    for (let k = 0; k <= L / 2; k++) P[k] += (re[k] * re[k] + im[k] * im[k]);
    segs++;
  }
  const f = new Float64Array(L / 2 + 1);
  for (let k = 0; k <= L / 2; k++) {
    f[k] = k / (L * dt);
    P[k] *= (k === 0 || k === L / 2 ? 1 : 2) * dt / (wss * Math.max(1, segs));
  }
  return { f, P };
}

/** Histogram with `bins` equal bins on [lo, hi]. */
export function histogram(values, lo, hi, bins) {
  const c = new Float64Array(bins), w = (hi - lo) / bins;
  for (const v of values) {
    let k = Math.floor((v - lo) / w);
    if (k === bins && v === hi) k = bins - 1;
    if (k >= 0 && k < bins) c[k]++;
  }
  return { counts: c, lo, hi, width: w };
}
