// Marching squares: level sets of a scalar function on a rectangle, as lists of 2-point segments.

/**
 * @param fn     (x, y) → value (NaN outside the domain)
 * @param levels array of values
 * @returns      array (per level) of segments [[x0, y0], [x1, y1]]
 */
export function contour(fn, { x0, x1, y0, y1, nx = 120, ny = 120 }, levels) {
  const V = new Float64Array((nx + 1) * (ny + 1));
  const X = (a) => x0 + (x1 - x0) * a / nx, Y = (b) => y0 + (y1 - y0) * b / ny;
  for (let b = 0; b <= ny; b++) for (let a = 0; a <= nx; a++) V[b * (nx + 1) + a] = fn(X(a), Y(b));
  return levels.map((c) => {
    const segs = [];
    for (let b = 0; b < ny; b++) for (let a = 0; a < nx; a++) {
      const v00 = V[b * (nx + 1) + a], v10 = V[b * (nx + 1) + a + 1], v01 = V[(b + 1) * (nx + 1) + a], v11 = V[(b + 1) * (nx + 1) + a + 1];
      if (!(Number.isFinite(v00) && Number.isFinite(v10) && Number.isFinite(v01) && Number.isFinite(v11))) continue;
      const idx = (v00 > c ? 1 : 0) | (v10 > c ? 2 : 0) | (v11 > c ? 4 : 0) | (v01 > c ? 8 : 0);
      if (idx === 0 || idx === 15) continue;
      const xa = X(a), xb = X(a + 1), ya = Y(b), yb = Y(b + 1);
      const ix = (va, vb, p, q) => p + (q - p) * (c - va) / (vb - va);
      const bottom = () => [ix(v00, v10, xa, xb), ya], right = () => [xb, ix(v10, v11, ya, yb)];
      const top = () => [ix(v01, v11, xa, xb), yb], left = () => [xa, ix(v00, v01, ya, yb)];
      const center = (v00 + v10 + v01 + v11) / 4 > c;
      switch (idx) {
        case 1: case 14: segs.push([left(), bottom()]); break;
        case 2: case 13: segs.push([bottom(), right()]); break;
        case 3: case 12: segs.push([left(), right()]); break;
        case 4: case 11: segs.push([right(), top()]); break;
        case 6: case 9: segs.push([bottom(), top()]); break;
        case 7: case 8: segs.push([left(), top()]); break;
        case 5: if (center) { segs.push([left(), top()]); segs.push([bottom(), right()]); } else { segs.push([left(), bottom()]); segs.push([right(), top()]); } break;
        case 10: if (center) { segs.push([left(), bottom()]); segs.push([right(), top()]); } else { segs.push([left(), top()]); segs.push([bottom(), right()]); } break;
      }
    }
    return segs;
  });
}
