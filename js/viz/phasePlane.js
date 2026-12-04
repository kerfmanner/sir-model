// Phase plane in the (s, i) simplex with a windy-style particle flow.
//
// Layers (bottom → top):
//   bg  canvas — simplex, grid, level sets of a first integral / Lyapunov function, nullclines, equilibria
//   pc  canvas — particles advected by the vector field f(s, i) (RK2 midpoint); the layer fades by a
//                constant factor per frame, so each particle leaves a comet trail along the flow
//   fg  canvas — trajectories, playback head, velocity arrow at the head, hover highlight
//   HTML       — KaTeX labels, HUD (cursor position, f(s, i) at the cursor, fps), tooltips
import { fitCanvas, el } from '../ui/dom.js';
import { C, rgba, iceCss } from './colors.js';
import { markerAt } from './plot.js';
import { Rng } from '../core/prng.js';
import { tex } from '../ui/katex.js';
import { fmtNum } from '../models/common.js';

const NC = 7;          // colour buckets for |f|
const STEP_PX = 1.9;   // typical particle displacement per frame (px)

export class PhasePlane {
  constructor(stage, opts = {}) {
    this.o = {
      nParticles: 2600, particles: true, fade: 0.075, xName: 's', yName: 'i',
      xMax: 1, yMax: 1, simplex: true, onPick: null, describe: null, compact: false, fieldNames: ['\\dot s', '\\dot i'],
      aniso: false, headArrow: true, ...opts,
    };
    this.stage = stage;
    this.bg = el('canvas'); this.pc = el('canvas'); this.fg = el('canvas');
    this.labels = el('div.labels'); this.hud = el('div.hud'); this.tip = el('div.tip.hidden');
    stage.append(this.bg, this.pc, this.fg, this.labels, this.hud, this.tip);
    this.rng = new Rng(20240611);
    this.field = null; this.scene = { nullclines: [], overlays: [], sets: [], equilibria: [], through: null };
    this.cur = null; this.prev = []; this.headK = 0; this.head = null;
    this.frameNo = 0; this._o = new Float64Array(2); this.fps = 0; this._fpsT = performance.now(); this._fpsN = 0;
    this.mouse = null; this.dragging = false;
    this._colors = Array.from({ length: NC }, (_, c) => (a) => iceCss(0.12 + 0.88 * c / (NC - 1), a));
    new ResizeObserver(() => this.resize()).observe(stage);
    this._bindMouse();
    this.resize();
  }

  // ───────── geometry ─────────
  resize() {
    const { w, h, dpr } = fitCanvas(this.bg); fitCanvas(this.pc); fitCanvas(this.fg);
    this.w = w; this.h = h; this.dpr = dpr;
    const ml = this.o.compact ? 34 : 50, mb = this.o.compact ? 26 : 40, mt = this.o.compact ? 12 : 24, mr = this.o.compact ? 12 : 24;
    // isotropic: one scale L for s and i (the simplex keeps its shape); aniso: each axis fills the box
    const L = Math.max(40, Math.min((w - ml - mr) / this.o.xMax, (h - mt - mb) / this.o.yMax));
    this.Lx = this.o.aniso ? Math.max(40, (w - ml - mr) / this.o.xMax) : L;
    this.Ly = this.o.aniso ? Math.max(40, (h - mt - mb) / this.o.yMax) : L;
    this.L = this.Lx;
    this.ox = this.o.aniso ? ml : Math.max(ml, (w - L * this.o.xMax) / 2 - (this.o.compact ? 0 : 30));
    this.oy = mt + this.Ly * this.o.yMax + (this.o.aniso ? 0 : Math.max(0, (h - mt - mb - L * this.o.yMax) / 2));
    this.xVis = (w - this.ox) / this.Lx; this.yVis = this.oy / this.Ly;
    this._initParticles();
    this._estimateSpeed();
    this.drawBG();
  }
  X(s) { return this.ox + s * this.Lx; }
  Y(i) { return this.oy - i * this.Ly; }
  invX(px) { return (px - this.ox) / this.Lx; }
  invY(py) { return (this.oy - py) / this.Ly; }
  inDomain(s, i) { return s >= 0 && i >= 0 && (this.o.simplex ? s + i <= 1 + 1e-9 : s <= this.o.xMax && i <= this.o.yMax); }

  // ───────── inputs ─────────
  setField(g) { this.field = g; this._estimateSpeed(); }
  setScene(scene) { this.scene = { ...this.scene, ...scene }; this.drawBG(); }
  setTrajectory(cur, prev = []) { this.cur = cur; this.prev = prev; }
  /** Extra sample paths drawn under the orbit (e.g. stochastic runs): [{xs, ys, color, alpha, width}]. */
  setPaths(paths) { this.paths = paths; }
  /** Point cloud drawn under everything dynamic (e.g. the cells of a spatial model): {xs, ys, color, alpha, r} | null. */
  setPoints(pts) { this.points = pts; }
  /** Grid index at which every sample path gets a head dot (null: none). */
  setPathHead(k) { this.pathK = k; }
  setHead(k, s, i) { this.headK = k; this.head = [s, i]; }
  /** Extra velocity vectors drawn like the head tangent (same scale): [{s, i, v: [ṡ, i̇], color}] | null. */
  setArrows(list) { this.arrows = list; }
  /** Arrow for the velocity (vs, vi) at pixel (hx, hy), in the common scale of the particle flow (length ≤ 70 px). */
  _arrow(c, hx, hy, vs, vi, color, scale = 1) {
    const k = 26 * this.hStep * scale, vx = vs * this.Lx * k, vy = -vi * this.Ly * k, len = Math.hypot(vx, vy);
    if (!(len > 3)) return;
    const m = Math.min(1, 70 / len), ex = hx + vx * m, ey = hy + vy * m, ux = vx / len, uy = vy / len;
    c.strokeStyle = color; c.fillStyle = color; c.lineWidth = 1.6;
    c.beginPath(); c.moveTo(hx, hy); c.lineTo(ex, ey); c.stroke();
    c.beginPath(); c.moveTo(ex + ux * 2, ey + uy * 2); c.lineTo(ex - ux * 7 - uy * 4, ey - uy * 7 + ux * 4); c.lineTo(ex - ux * 7 + uy * 4, ey - uy * 7 - ux * 4); c.closePath(); c.fill();
  }
  setParticles(on, n) {
    this.o.particles = on;
    if (n && n !== this.o.nParticles) { this.o.nParticles = n; this._initParticles(); }
    if (!on) this.pc.getContext('2d').clearRect(0, 0, this.pc.width, this.pc.height);
  }

  /** Reference speed: 85th percentile of |f| over a grid on the domain. */
  _estimateSpeed() {
    if (!this.field) return;
    const sp = [], o = this._o, n = 28;
    for (let a = 0; a <= n; a++) for (let b = 0; b <= n; b++) {
      const s = this.o.xMax * (a + 0.5) / (n + 1), i = this.o.yMax * (b + 0.5) / (n + 1);
      if (this.o.simplex && s + i > 1) continue;
      this.field(s, i, o);
      const v = Math.hypot(o[0] * this.Lx, o[1] * this.Ly);      // speed in px per unit time
      if (Number.isFinite(v)) sp.push(v);
    }
    sp.sort((x, y) => x - y);
    const v = sp.length ? sp[Math.floor(0.85 * (sp.length - 1))] : 1;
    this.vRefPx = v > 0 ? v : 1;
    this.vRef = this.vRefPx / this.Lx;
    this.hStep = STEP_PX / this.vRefPx;
  }

  // ───────── particles ─────────
  // Classic "windy" rendering: the particle layer is faded by a constant factor every frame
  // (destination-out) and each particle adds one segment old → new position. ~N segments/frame.
  _initParticles() {
    const N = this.o.nParticles;
    this.N = N;
    this.px = new Float64Array(N); this.py = new Float64Array(N);
    this.qx = new Float32Array(N); this.qy = new Float32Array(N);   // previous pixel position
    this.rx = new Float32Array(N); this.ry = new Float32Array(N);   // current pixel position
    this.age = new Int32Array(N); this.life = new Int32Array(N); this.spd = new Float32Array(N);
    this.bucket = new Uint8Array(N); this.order = new Int32Array(N); this.counts = new Int32Array(2 * NC + 1);
    for (let p = 0; p < N; p++) { this._spawn(p); this.age[p] = Math.floor(this.rng.uniform() * this.life[p]); }
    if (this.pc.width) { const c = this.pc.getContext('2d'); c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, this.pc.width, this.pc.height); }
  }
  _spawn(p) {
    const r = this.rng;
    let s, i;
    if (r.uniform() < 0.78) {             // 78 % inside the physical domain
      s = r.uniform() * this.o.xMax; i = r.uniform() * this.o.yMax;
      if (this.o.simplex && s + i > 1) { s = 1 - s; i = 1 - i; }
    } else { s = r.uniform() * this.xVis; i = r.uniform() * this.yVis; }
    this.px[p] = s; this.py[p] = i; this.age[p] = 0; this.life[p] = 50 + Math.floor(r.uniform() * 130);
    this.qx[p] = this.rx[p] = this.X(s); this.qy[p] = this.ry[p] = this.Y(i);
  }
  _stepParticles() {
    const g = this.field, o = this._o, h = this.hStep, N = this.N, Lx = this.Lx, Ly = this.Ly, vRef = this.vRefPx;
    for (let p = 0; p < N; p++) {
      if (++this.age[p] > this.life[p]) { this._spawn(p); continue; }
      let x = this.px[p], y = this.py[p];
      g(x, y, o); const ax = o[0], ay = o[1];
      g(x + 0.5 * h * ax, y + 0.5 * h * ay, o);           // RK2 (midpoint)
      let dx = h * o[0], dy = h * o[1];
      const d = Math.hypot(dx * Lx, dy * Ly);                    // px; at most 7 px per frame
      if (d > 7) { dx *= 7 / d; dy *= 7 / d; }
      x += dx; y += dy;
      if (!(x >= 0 && y >= 0 && x <= this.xVis && y <= this.yVis)) { this._spawn(p); continue; }
      this.px[p] = x; this.py[p] = y;
      this.spd[p] = Math.hypot(ax * Lx, ay * Ly) / vRef;
      this.qx[p] = this.rx[p]; this.qy[p] = this.ry[p];
      this.rx[p] = this.ox + x * Lx; this.ry[p] = this.oy - y * Ly;
    }
  }
  _drawParticles() {
    const c = this.pc.getContext('2d');
    c.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    if (!this.o.particles || !this.field) { c.clearRect(0, 0, this.w, this.h); return; }
    c.globalCompositeOperation = 'destination-out';
    c.fillStyle = `rgba(0,0,0,${this.o.fade ?? 0.075})`;
    c.fillRect(0, 0, this.w, this.h);
    c.globalCompositeOperation = 'source-over';
    const N = this.N, cnt = this.counts, simplex = this.o.simplex;
    cnt.fill(0);
    for (let p = 0; p < N; p++) {
      const t = Math.pow(Math.min(1, this.spd[p] / 1.8), 0.55);
      let b = Math.min(NC - 1, Math.floor(t * NC));
      if (simplex && this.px[p] + this.py[p] > 1) b += NC;       // non-physical region: dimmer
      this.bucket[p] = b; cnt[b + 1]++;
    }
    for (let b = 0; b < 2 * NC; b++) cnt[b + 1] += cnt[b];
    const start = cnt.slice();
    for (let p = 0; p < N; p++) this.order[start[this.bucket[p]]++] = p;
    c.lineCap = 'round'; c.lineWidth = 1.5;
    for (let b = 0; b < 2 * NC; b++) {
      const lo = cnt[b], hi = cnt[b + 1];
      if (lo === hi) continue;
      c.strokeStyle = b < NC ? this._colors[b](0.9) : this._colors[b - NC](0.32);
      c.beginPath();
      for (let q = lo; q < hi; q++) {
        const p = this.order[q];
        if (this.age[p] === 0) continue;
        c.moveTo(this.qx[p], this.qy[p]); c.lineTo(this.rx[p], this.ry[p]);
      }
      c.stroke();
    }
  }

  // ───────── static layer ─────────
  drawBG() {
    if (!this.w) return;
    const c = this.bg.getContext('2d'), S = this.scene;
    c.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    c.clearRect(0, 0, this.w, this.h);
    const X = (s) => this.X(s), Y = (i) => this.Y(i);
    // domain
    c.beginPath();
    if (this.o.simplex) { c.moveTo(X(0), Y(0)); c.lineTo(X(1), Y(0)); c.lineTo(X(0), Y(1)); c.closePath(); }
    else c.rect(X(0), Y(this.o.yMax), this.o.xMax * this.Lx, this.o.yMax * this.Ly);
    c.fillStyle = 'rgba(120,150,210,0.035)'; c.fill();
    c.strokeStyle = 'rgba(255,255,255,0.22)'; c.lineWidth = 1; c.stroke();
    // grid + ticks
    c.font = '10.5px Inter, system-ui, sans-serif'; c.fillStyle = C.text; c.textBaseline = 'middle';
    if (!this.o.aniso) {
      const step = this.L > 300 ? 0.1 : 0.2;
      for (let v = step; v < 1 - 1e-9; v += step) {
        c.strokeStyle = 'rgba(255,255,255,0.045)';
        c.beginPath(); c.moveTo(X(v), Y(0)); c.lineTo(X(v), Y(this.o.simplex ? 1 - v : this.o.yMax)); c.stroke();
        c.beginPath(); c.moveTo(X(0), Y(v)); c.lineTo(X(this.o.simplex ? 1 - v : this.o.xMax), Y(v)); c.stroke();
      }
      for (let v = 0; v <= 1 + 1e-9; v += 0.2) {
        c.textAlign = 'center'; c.fillText(v.toFixed(1), X(v), Y(0) + 13);
        c.textAlign = 'right'; c.fillText(v.toFixed(1), X(0) - 7, Y(v));
      }
    } else {
      // each axis gets its own tick spacing (about five labelled ticks)
      const nice = (x) => { const m = 10 ** Math.floor(Math.log10(x)), r = x / m; return (r < 1.5 ? 1 : r < 3.5 ? 2 : r < 7.5 ? 5 : 10) * m; };
      const dec = (st) => Math.max(0, -Math.floor(Math.log10(st) + 1e-9));
      const sx = nice(this.o.xMax / 5), sy = nice(this.o.yMax / 4);
      c.strokeStyle = 'rgba(255,255,255,0.045)';
      for (let v = sx; v < this.o.xMax - 1e-9; v += sx) { c.beginPath(); c.moveTo(X(v), Y(0)); c.lineTo(X(v), Y(this.o.yMax)); c.stroke(); }
      for (let v = sy; v < this.o.yMax - 1e-9; v += sy) { c.beginPath(); c.moveTo(X(0), Y(v)); c.lineTo(X(this.o.xMax), Y(v)); c.stroke(); }
      c.textAlign = 'center';
      for (let v = 0; v <= this.o.xMax + 1e-9; v += sx) c.fillText(v.toFixed(dec(sx)), X(v), Y(0) + 13);
      c.textAlign = 'right';
      for (let v = 0; v <= this.o.yMax + 1e-9; v += sy) c.fillText(v.toFixed(dec(sy)), X(0) - 5, Y(v));
    }
    const lab = [];
    lab.push({ x: X(this.o.xMax) + 14, y: Y(0) + 13, html: tex(this.o.xName), cls: '' });
    lab.push(this.o.aniso ? { x: X(0) + 12, y: Y(this.o.yMax) + 9, html: tex(this.o.yName), cls: '' } : { x: X(0) - 2, y: Y(this.o.yMax) - 12, html: tex(this.o.yName), cls: '' });
    if (this.o.simplex && !this.o.compact) {
      lab.push({ x: X(0.62) + 18, y: Y(0.38) - 14, html: '<span style="color:#5d687c">' + tex('s+i=1') + '</span>' });
    }
    // overlays: level sets of a conserved / Lyapunov function
    for (const ov of S.overlays || []) {
      c.strokeStyle = rgba(ov.color || '#c9d6ff', 0.2); c.lineWidth = 1;
      for (const curve of ov.curves) for (const seg of curve) polyline(c, seg, X, Y);
      if (ov.through) {
        c.strokeStyle = rgba(C.traj, 0.18); c.lineWidth = 7;
        for (const seg of ov.through) polyline(c, seg, X, Y);
      }
    }
    // nullclines
    for (const nc of S.nullclines || []) {
      const col = C[nc.color] || nc.color || C.white;
      c.strokeStyle = col; c.lineWidth = 1.7; c.setLineDash([7, 5]); c.globalAlpha = 0.85;
      for (const seg of nc.polylines) polyline(c, seg, X, Y);
      c.setLineDash([]); c.globalAlpha = 1;
      if (!this.o.compact && nc.labelAt) lab.push({ x: X(nc.labelAt[0]) + 8, y: Y(nc.labelAt[1]), html: `<span style="color:${col}">${tex(nc.label)}</span>`, left: true });
    }
    // sets of equilibria (non-isolated): solid = transversally attracting, dashed = repelling
    for (const st of S.sets || []) {
      const [x0, y0] = st.from, [x1, y1] = st.to, sp = st.split;
      const mx = x0 + (x1 - x0) * sp, my = y0 + (y1 - y0) * sp;
      c.lineWidth = 3.2; c.strokeStyle = 'rgba(233,238,248,0.9)';
      c.beginPath(); c.moveTo(X(x0), Y(y0)); c.lineTo(X(mx), Y(my)); c.stroke();
      c.setLineDash([5, 5]); c.strokeStyle = 'rgba(233,238,248,0.55)';
      c.beginPath(); c.moveTo(X(mx), Y(my)); c.lineTo(X(x1), Y(y1)); c.stroke(); c.setLineDash([]);
      c.beginPath(); c.moveTo(X(mx), Y(my) - 6); c.lineTo(X(mx), Y(my) + 6); c.lineWidth = 1.5; c.stroke();
      if (!this.o.compact && st.splitLabel) lab.push({ x: X(mx), y: Y(my) + 26, html: `<span style="color:#e9eef8">${tex(st.splitLabel)}</span>` });
    }
    for (const e of S.equilibria || []) {
      markerAt(c, X(e.s), Y(e.i), { style: e.stability === 'stable' ? 'filled' : e.stability === 'unstable' ? 'hollow' : 'half', color: C.white, r: 5.5 });
      if (!this.o.compact && e.label) lab.push({ x: X(e.s) + 10, y: Y(e.i) - 14, html: `<span style="color:#cfd6e4">${tex(e.label)}</span>`, left: true });
    }
    this.labels.innerHTML = '';
    for (const l of lab) {
      const d = el('div.lbl', { html: l.html });
      d.style.left = l.x + 'px'; d.style.top = l.y + 'px';
      if (l.left) d.style.transform = 'translate(0,-50%)';
      this.labels.append(d);
    }
  }

  // ───────── dynamic layer ─────────
  _drawFG() {
    const c = this.fg.getContext('2d');
    c.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    c.clearRect(0, 0, this.w, this.h);
    const X = (s) => this.X(s), Y = (i) => this.Y(i);
    c.lineJoin = 'round'; c.lineCap = 'round';
    const P = this.points;
    if (P && P.xs.length) {
      c.fillStyle = rgba(P.color, P.alpha ?? 0.5);
      const r = P.r || 1.6, h = r / 2;
      for (let k = 0; k < P.xs.length; k++) c.fillRect(X(P.xs[k]) - h, Y(P.ys[k]) - h, r, r);
    }
    for (const p of this.paths || []) {
      c.strokeStyle = rgba(p.color, p.alpha ?? 0.3); c.lineWidth = p.width || 1;
      if (p.dash) c.setLineDash(p.dash);
      drawArr(c, p.xs, p.ys, 0, p.xs.length, X, Y);
      if (p.dash) c.setLineDash([]);
    }
    if (this.paths && this.pathK != null) {
      for (const p of this.paths) { const k = Math.min(p.xs.length - 1, this.pathK); markerAt(c, X(p.xs[k]), Y(p.ys[k]), { style: 'filled', color: rgba(p.color, 0.9), r: 2.3 }); }
    }
    this.prev.forEach((tr, k) => {
      c.strokeStyle = rgba(C.traj, Math.max(0.12, 0.42 - 0.06 * k)); c.lineWidth = 1.3;
      drawArr(c, tr.xs, tr.ys, 0, tr.xs.length, X, Y);
      markerAt(c, X(tr.xs[0]), Y(tr.ys[0]), { style: 'hollow', color: rgba(C.traj, 0.5), r: 2.5 });
    });
    const cur = this.cur;
    if (cur && cur.xs.length) {
      const n = cur.xs.length, k = Math.min(n, Math.max(1, this.headK + 1));
      c.strokeStyle = rgba(C.traj, 0.28); c.lineWidth = 1.4;
      drawArr(c, cur.xs, cur.ys, k - 1, n, X, Y);
      c.strokeStyle = rgba(C.traj, 0.22); c.lineWidth = 6;
      drawArr(c, cur.xs, cur.ys, 0, k, X, Y, this.head);
      c.strokeStyle = C.traj; c.lineWidth = 2;
      drawArr(c, cur.xs, cur.ys, 0, k, X, Y, this.head);
      markerAt(c, X(cur.xs[0]), Y(cur.ys[0]), { style: 'hollow', color: C.traj, r: 3.5 });
    }
    if (this.head) {
      const [s, i] = this.head, hx = X(s), hy = Y(i);
      if (this.field && this.o.headArrow) {           // tangent vector f(s, i) at the head
        this.field(s, i, this._o);
        this._arrow(c, hx, hy, this._o[0], this._o[1], '#fff3c4');
      }
      for (const a of this.arrows || []) this._arrow(c, X(a.s), Y(a.i), a.v[0], a.v[1], a.color, a.scale);
      const g = c.createRadialGradient(hx, hy, 0, hx, hy, 16);
      g.addColorStop(0, 'rgba(255,209,102,0.55)'); g.addColorStop(1, 'rgba(255,209,102,0)');
      c.fillStyle = g; c.beginPath(); c.arc(hx, hy, 16, 0, 2 * Math.PI); c.fill();
      c.fillStyle = '#fff6dc'; c.beginPath(); c.arc(hx, hy, 4, 0, 2 * Math.PI); c.fill();
    }
    if (this.hover) markerAt(c, X(this.hover.s), Y(this.hover.i), { style: 'hollow', color: '#ffd666', r: 9 });
  }

  /** One animation frame: advance + draw particles, redraw the dynamic layer, update the HUD. */
  frame() {
    this.frameNo++;
    if (this.o.particles && this.field) this._stepParticles();
    this._drawParticles();
    this._drawFG();
    this._fpsN++;
    const now = performance.now();
    if (now - this._fpsT > 500) { this.fps = (1000 * this._fpsN) / (now - this._fpsT); this._fpsN = 0; this._fpsT = now; this._hud(); }
  }
  _hud() {
    let s = `${this.fps.toFixed(0)} fps`;
    if (this.mouse && this.field) {
      const [x, y] = this.mouse;
      this.field(x, y, this._o);
      s += `   ${this.o.xName}=${x.toFixed(3)} ${this.o.yName}=${y.toFixed(3)}   f=(${fmtNum(this._o[0], 3)}, ${fmtNum(this._o[1], 3)})`;
    }
    this.hud.textContent = s;
  }

  // ───────── mouse ─────────
  _bindMouse() {
    const pos = (e) => { const r = this.fg.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    const pick = (e, phase) => {
      const [mx, my] = pos(e);
      let s = this.invX(mx), i = this.invY(my);
      s = Math.min(this.o.xMax, Math.max(1e-4, s)); i = Math.min(this.o.yMax, Math.max(1e-5, i));
      if (this.o.simplex && s + i > 1) { const k = 1 / (s + i); s *= k; i *= k; }
      this.o.onPick && this.o.onPick(s, i, phase);
    };
    this.fg.style.cursor = 'crosshair';
    this.fg.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 || !this.o.onPick) return;
      const [mx, my] = pos(e), s = this.invX(mx), i = this.invY(my);
      if (s < -0.05 || i < -0.05 || s > this.o.xMax + 0.05 || i > this.o.yMax + 0.05) return;
      this.dragging = true; this.fg.setPointerCapture(e.pointerId); pick(e, 'down');
    });
    this.fg.addEventListener('pointermove', (e) => {
      const [mx, my] = pos(e);
      this.mouse = [this.invX(mx), this.invY(my)];
      if (this.dragging) { pick(e, 'move'); return; }
      this._hover(mx, my);
    });
    this.fg.addEventListener('pointerup', (e) => { if (this.dragging) { this.dragging = false; pick(e, 'up'); } });
    this.fg.addEventListener('pointerleave', () => { this.mouse = null; this.hover = null; this.tip.classList.add('hidden'); });
  }
  _hover(mx, my) {
    let best = null, bd = 11;
    for (const e of this.scene.equilibria || []) {
      const d = Math.hypot(this.X(e.s) - mx, this.Y(e.i) - my);
      if (d < bd) { bd = d; best = { kind: 'eq', eq: e, s: e.s, i: e.i }; }
    }
    if (!best) for (const st of this.scene.sets || []) {
      // project the mouse on the segment
      const [x0, y0] = st.from, [x1, y1] = st.to;
      const ax = this.X(x0), ay = this.Y(y0), bx = this.X(x1), by = this.Y(y1);
      const t = Math.max(0, Math.min(1, ((mx - ax) * (bx - ax) + (my - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2)));
      const d = Math.hypot(ax + t * (bx - ax) - mx, ay + t * (by - ay) - my);
      if (d < 7) best = { kind: 'set', set: st, s: x0 + t * (x1 - x0), i: y0 + t * (y1 - y0) };
    }
    this.hover = best;
    if (best && this.o.describe) {
      this.tip.innerHTML = this.o.describe(best);
      this.tip.classList.remove('hidden');
      const tw = this.tip.offsetWidth, th = this.tip.offsetHeight;
      this.tip.style.left = Math.min(this.w - tw - 6, mx + 14) + 'px';
      this.tip.style.top = Math.max(6, my - th - 10) + 'px';
    } else this.tip.classList.add('hidden');
  }
}

function polyline(c, pts, X, Y) {
  if (pts.length < 2) return;
  c.beginPath(); c.moveTo(X(pts[0][0]), Y(pts[0][1]));
  for (let k = 1; k < pts.length; k++) c.lineTo(X(pts[k][0]), Y(pts[k][1]));
  c.stroke();
}
function drawArr(c, xs, ys, k0, k1, X, Y, endAt = null) {
  if (k1 - k0 < 1) return;
  c.beginPath(); c.moveTo(X(xs[k0]), Y(ys[k0]));
  for (let k = k0 + 1; k < k1; k++) c.lineTo(X(xs[k]), Y(ys[k]));
  if (endAt) c.lineTo(X(endAt[0]), Y(endAt[1]));
  c.stroke();
}
