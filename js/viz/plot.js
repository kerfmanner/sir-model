// Lightweight 2-D canvas plot: axes, linear/log ticks, declarative layers. No dependencies.
import { fitCanvas } from '../ui/dom.js';
import { C, rgba } from './colors.js';

const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
const sup = (n) => String(n).split('').map((c) => SUP[c] ?? c).join('');

export function tickFmt(v, step) {
  if (v === 0) return '0';
  const av = Math.abs(v);
  if (av >= 1e5 || av < 1e-3) { const e = Math.floor(Math.log10(av)); const m = v / 10 ** e; return (Math.abs(m - 1) < 1e-9 ? '' : +m.toPrecision(2) + '·') + '10' + sup(e); }
  const d = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  return v.toFixed(Math.min(d, 6)).replace('-', '−');
}

function niceTicks(lo, hi, target = 6) {
  const span = hi - lo;
  if (!(span > 0)) return { ticks: [lo], step: 1 };
  const raw = span / target, mag = 10 ** Math.floor(Math.log10(raw)), r = raw / mag;
  const step = (r < 1.5 ? 1 : r < 3.5 ? 2 : r < 7.5 ? 5 : 10) * mag;
  const ticks = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) ticks.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return { ticks, step };
}

function logTicks(lo, hi) {
  const a = Math.floor(Math.log10(lo) + 1e-9), b = Math.ceil(Math.log10(hi) - 1e-9);
  const span = b - a, every = span > 12 ? 3 : span > 7 ? 2 : 1;
  const major = [], minor = [];
  for (let e = a; e <= b; e++) {
    if ((e - a) % every === 0) major.push(10 ** e);
    if (span <= 6) for (let m = 2; m < 10; m++) minor.push(m * 10 ** e);
  }
  if (span <= 1) {
    // less than a decade: label 1, 2, 5 multiples too
    for (const m of [2, 5]) major.push(m * 10 ** a);
  }
  return { major: major.filter((v) => v >= lo * 0.999 && v <= hi * 1.001), minor: minor.filter((v) => v >= lo && v <= hi) };
}

export class Plot {
  constructor(canvas, opts = {}) {
    this.cv = canvas;
    this.ctx = canvas.getContext('2d');
    this.o = { margin: { l: 46, r: 12, t: 10, b: 26 }, xLog: false, yLog: false, xLabel: '', yLabel: '', grid: true, ...opts };
    this.x0 = 0; this.x1 = 1; this.y0 = 0; this.y1 = 1;
  }
  set(opts) { Object.assign(this.o, opts); return this; }
  setX(a, b) { this.x0 = a; this.x1 = b; return this; }
  setY(a, b) { this.y0 = a; this.y1 = b; return this; }
  resize() {
    const { w, h, dpr } = fitCanvas(this.cv);
    this.w = w; this.h = h; this.dpr = dpr;
    const m = this.o.margin;
    this.pl = m.l; this.pr = w - m.r; this.pt = m.t; this.pb = h - m.b;
  }
  tx(v) { return this.o.xLog ? Math.log10(Math.max(v, 1e-300)) : v; }
  ty(v) { return this.o.yLog ? Math.log10(Math.max(v, 1e-300)) : v; }
  X(v) { const a = this.tx(this.x0), b = this.tx(this.x1); return this.pl + (this.tx(v) - a) / (b - a) * (this.pr - this.pl); }
  Y(v) { const a = this.ty(this.y0), b = this.ty(this.y1); return this.pb - (this.ty(v) - a) / (b - a) * (this.pb - this.pt); }
  invX(px) { const a = this.tx(this.x0), b = this.tx(this.x1), u = a + (px - this.pl) / (this.pr - this.pl) * (b - a); return this.o.xLog ? 10 ** u : u; }
  invY(py) { const a = this.ty(this.y0), b = this.ty(this.y1), u = a + (this.pb - py) / (this.pb - this.pt) * (b - a); return this.o.yLog ? 10 ** u : u; }

  /** Clear (unless clear = false: a second panel on the same canvas) and draw frame, grid, ticks, axis labels. */
  begin(clear = true) {
    this.resize();
    const c = this.ctx;
    c.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    if (clear) c.clearRect(0, 0, this.w, this.h);
    c.font = '10.5px Inter, system-ui, sans-serif';
    c.textBaseline = 'middle';
    // x ticks
    const xt = this.o.xLog ? logTicks(this.x0, this.x1) : null;
    const yt = this.o.yLog ? logTicks(this.y0, this.y1) : null;
    c.lineWidth = 1;
    if (xt) {
      c.strokeStyle = 'rgba(255,255,255,0.03)';
      for (const v of xt.minor) this._vl(this.X(v));
      this._xTicks(xt.major, (v) => tickFmt(v, v));
    } else { const { ticks, step } = niceTicks(this.x0, this.x1, Math.max(3, Math.round((this.pr - this.pl) / 80))); this._xTicks(ticks, (v) => (this.o.xFmt ? this.o.xFmt(v) : tickFmt(v, step))); }
    if (yt) {
      c.strokeStyle = 'rgba(255,255,255,0.03)';
      for (const v of yt.minor) this._hl(this.Y(v));
      this._yTicks(yt.major, (v) => tickFmt(v, v));
    } else { const { ticks, step } = niceTicks(this.y0, this.y1, Math.max(2, Math.round((this.pb - this.pt) / 42))); this._yTicks(ticks, (v) => (this.o.yFmt ? this.o.yFmt(v) : tickFmt(v, step))); }
    c.strokeStyle = C.axis;
    c.beginPath(); c.moveTo(this.pl + 0.5, this.pt); c.lineTo(this.pl + 0.5, this.pb + 0.5); c.lineTo(this.pr, this.pb + 0.5); c.stroke();
    c.fillStyle = C.text;
    if (this.o.xLabel) { c.textAlign = 'right'; c.fillText(this.o.xLabel, this.pr, this.h - 7); }
    if (this.o.yLabel) { c.textAlign = 'left'; c.fillText(this.o.yLabel, this.pl + 6, this.pt + 6); }
    return this;
  }
  _vl(x) { const c = this.ctx; c.beginPath(); c.moveTo(x + 0.5, this.pt); c.lineTo(x + 0.5, this.pb); c.stroke(); }
  _hl(y) { const c = this.ctx; c.beginPath(); c.moveTo(this.pl, y + 0.5); c.lineTo(this.pr, y + 0.5); c.stroke(); }
  _xTicks(ticks, fmt) {
    const c = this.ctx; c.textAlign = 'center';
    for (const v of ticks) {
      const x = this.X(v); if (x < this.pl - 1 || x > this.pr + 1) continue;
      if (this.o.grid) { c.strokeStyle = C.grid; this._vl(x); }
      c.fillStyle = C.text; c.fillText(fmt(v), x, this.pb + 11);
    }
  }
  _yTicks(ticks, fmt) {
    const c = this.ctx; c.textAlign = 'right';
    for (const v of ticks) {
      const y = this.Y(v); if (y < this.pt - 1 || y > this.pb + 1) continue;
      if (this.o.grid) { c.strokeStyle = C.grid; this._hl(y); }
      c.fillStyle = C.text; c.fillText(fmt(v), this.pl - 5, y);
    }
  }
  clip() { const c = this.ctx; c.save(); c.beginPath(); c.rect(this.pl, this.pt - 2, this.pr - this.pl + 2, this.pb - this.pt + 4); c.clip(); return this; }
  unclip() { this.ctx.restore(); return this; }

  /** Polyline through (xs[k], ys[k]) for k ∈ [k0, k1). Non-finite points break the line. */
  line(xs, ys, { color = C.white, width = 1.5, dash = null, alpha = 1, k0 = 0, k1 = xs.length, maxPts = 2400 } = {}) {
    const c = this.ctx;
    c.strokeStyle = color; c.globalAlpha = alpha; c.lineWidth = width; c.lineJoin = 'round';
    c.setLineDash(dash || []);
    c.beginPath();
    const stride = Math.max(1, Math.floor((k1 - k0) / maxPts));
    let pen = false;
    for (let k = k0; k < k1; k += stride) {
      const kk = Math.min(k, k1 - 1);
      const x = this.X(xs[kk]), y = this.Y(ys[kk]);
      if (!Number.isFinite(x) || !Number.isFinite(y) || (this.o.yLog && !(ys[kk] > 0))) { pen = false; continue; }
      if (pen) c.lineTo(x, y); else { c.moveTo(x, y); pen = true; }
      if (k + stride >= k1 && kk !== k1 - 1) { const xl = this.X(xs[k1 - 1]), yl = this.Y(ys[k1 - 1]); if (Number.isFinite(xl) && Number.isFinite(yl)) c.lineTo(xl, yl); }
    }
    c.stroke();
    c.setLineDash([]); c.globalAlpha = 1;
    return this;
  }
  /** Function graph y = f(x) on [a, b]. */
  fn(f, { a = this.x0, b = this.x1, n = 300, ...style } = {}) {
    const xs = new Float64Array(n + 1), ys = new Float64Array(n + 1);
    for (let k = 0; k <= n; k++) {
      const u = k / n;
      xs[k] = this.o.xLog ? a * (b / a) ** u : a + (b - a) * u;
      ys[k] = f(xs[k]);
    }
    return this.line(xs, ys, style);
  }
  band(xs, lo, hi, { color = C.white, alpha = 0.15, maxPts = 1200 } = {}) {
    const c = this.ctx, n = xs.length, stride = Math.max(1, Math.floor(n / maxPts));
    c.fillStyle = color; c.globalAlpha = alpha; c.beginPath();
    for (let k = 0; k < n; k += stride) c.lineTo(this.X(xs[k]), this.Y(hi[k]));
    for (let k = n - 1 - ((n - 1) % stride); k >= 0; k -= stride) c.lineTo(this.X(xs[k]), this.Y(lo[k]));
    c.closePath(); c.fill(); c.globalAlpha = 1;
    return this;
  }
  vline(x, { color = C.white, width = 1, dash = [4, 4], alpha = 0.8, label = '', labelBottom = false } = {}) {
    const c = this.ctx, px = this.X(x);
    if (px < this.pl - 1 || px > this.pr + 1) return this;
    c.strokeStyle = color; c.globalAlpha = alpha; c.lineWidth = width; c.setLineDash(dash || []);
    c.beginPath(); c.moveTo(px, this.pt); c.lineTo(px, this.pb); c.stroke(); c.setLineDash([]);
    if (label) { c.fillStyle = color; c.textAlign = px > (this.pl + this.pr) / 2 ? 'right' : 'left'; c.fillText(label, px + (c.textAlign === 'left' ? 4 : -4), labelBottom ? this.pb - 8 : this.pt + 8); }
    c.globalAlpha = 1;
    return this;
  }
  hline(y, { color = C.white, width = 1, dash = [4, 4], alpha = 0.8, label = '' } = {}) {
    const c = this.ctx, py = this.Y(y);
    if (py < this.pt - 1 || py > this.pb + 1) return this;
    c.strokeStyle = color; c.globalAlpha = alpha; c.lineWidth = width; c.setLineDash(dash || []);
    c.beginPath(); c.moveTo(this.pl, py); c.lineTo(this.pr, py); c.stroke(); c.setLineDash([]);
    if (label) { c.fillStyle = color; c.textAlign = 'right'; c.fillText(label, this.pr - 4, py - 7); }
    c.globalAlpha = 1;
    return this;
  }
  /** style: 'filled' (stable) · 'hollow' (unstable) · 'half' (non-isolated / neutral). */
  marker(x, y, { style = 'filled', color = C.white, r = 4.5, alpha = 1 } = {}) {
    return markerAt(this.ctx, this.X(x), this.Y(y), { style, color, r, alpha });
  }
  text(x, y, s, { color = C.text, align = 'left', dx = 0, dy = 0, font = null } = {}) {
    const c = this.ctx; c.fillStyle = color; c.textAlign = align; if (font) c.font = font;
    c.fillText(s, this.X(x) + dx, this.Y(y) + dy);
    return this;
  }
  bars(lo, width, counts, { color = C.white, alpha = 0.7, scale = 1 } = {}) {
    const c = this.ctx; c.fillStyle = color; c.globalAlpha = alpha;
    for (let k = 0; k < counts.length; k++) {
      if (!counts[k]) continue;
      const xa = this.X(lo + k * width), xb = this.X(lo + (k + 1) * width), y = this.Y(counts[k] * scale);
      c.fillRect(xa + 0.5, y, Math.max(1, xb - xa - 1), this.pb - y);
    }
    c.globalAlpha = 1;
    return this;
  }
}

/** Small legend block with a dark backdrop. items: [[colour, text]] */
export function legendBox(P, items, { x = P.pl + 8, y = P.pt + 6, align = 'left' } = {}) {
  const c = P.ctx; c.font = '11px Inter, system-ui, sans-serif'; c.textBaseline = 'middle';
  const w = Math.max(...items.map(([, t]) => c.measureText(t).width)) + 14, h = items.length * 14 + 6;
  const x0 = align === 'right' ? x - w : x;
  c.fillStyle = 'rgba(6,8,13,0.8)'; c.fillRect(x0, y, w, h);
  c.textAlign = 'left';
  items.forEach(([col, t], k) => { c.fillStyle = col; c.fillText(t, x0 + 7, y + 10 + 14 * k); });
}

export function markerAt(c, x, y, { style = 'filled', color = C.white, r = 4.5, alpha = 1 } = {}) {
  c.globalAlpha = alpha; c.lineWidth = 1.6; c.strokeStyle = color; c.fillStyle = color;
  c.beginPath(); c.arc(x, y, r, 0, 2 * Math.PI);
  if (style === 'filled') c.fill();
  else if (style === 'half') { c.save(); c.fillStyle = '#05070b'; c.fill(); c.restore(); c.beginPath(); c.arc(x, y, r, Math.PI / 2, 3 * Math.PI / 2); c.closePath(); c.fill(); c.beginPath(); c.arc(x, y, r, 0, 2 * Math.PI); }
  else { c.save(); c.fillStyle = '#05070b'; c.fill(); c.restore(); }
  c.stroke(); c.globalAlpha = 1;
}
