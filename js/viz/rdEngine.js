// Reaction–diffusion engines for the spatial pages, one interface, two implementations:
//   GpuRD — WebGL2: state (s, i, r, 1) in two RGBA32F textures (ping-pong), one fragment pass per forward-Euler step;
//           needs EXT_color_buffer_float (float render targets).
//   CpuRD — the reference stepper of js/core/rd.js (the one the Node tests check), drawn through a 2-D canvas.
// The step shader is the same update as RD2.step: 5-point Laplacian, Neumann boundaries via clamped neighbour
// indices (ghost cell = boundary cell), kinetics
//   s' = μ(1−s) − βsi·1 + ωr + D_s∇²s,  i' = βsi·1 − (γ+μ)i + D_i∇²i,  r' = γi − (ω+μ)r + D_s∇²r,
// 1 = 1{i > i_c} (transmission threshold, M6; i_c = 0 is plain mass action).
// Grid row y = 0 is the bottom of the picture (mathematical orientation) in both engines.
import { RD2 } from '../core/rd.js';
import { SPATIAL } from './colors.js';

const VS = `#version 300 es
void main() { vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)); gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }`;

const HEAD = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
uniform sampler2D u_s; uniform ivec2 u_n;
out vec4 o;
`;

const STEP = HEAD + `
uniform float u_beta, u_gamma, u_omega, u_mu, u_cs, u_ci, u_dt, u_icut;
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy), m = u_n - 1;
  vec4 C = texelFetch(u_s, c, 0);
  vec4 lap = texelFetch(u_s, ivec2(max(c.x - 1, 0), c.y), 0) + texelFetch(u_s, ivec2(min(c.x + 1, m.x), c.y), 0)
           + texelFetch(u_s, ivec2(c.x, max(c.y - 1, 0)), 0) + texelFetch(u_s, ivec2(c.x, min(c.y + 1, m.y)), 0) - 4.0 * C;
  float s = C.x, i = C.y, r = C.z, inf = (u_icut <= 0.0 || i > u_icut) ? u_beta * s * i : 0.0;
  o = vec4(s + u_dt * (u_mu * (1.0 - s) - inf + u_omega * r + u_cs * lap.x),
           i + u_dt * (inf - (u_gamma + u_mu) * i + u_ci * lap.y),
           r + u_dt * (u_gamma * i - (u_omega + u_mu) * r + u_cs * lap.z), 1.0);
}`;

// tools: 0 infect (raise i to i₀, taken from s), 1 immunise (s → r), 2 erase (background state)
const BRUSH = HEAD + `
uniform vec2 u_c; uniform float u_rad; uniform int u_tool; uniform vec3 u_bg; uniform float u_i0;
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  vec4 v = texelFetch(u_s, c, 0);
  vec2 d = vec2(c) + 0.5 - u_c;
  if (dot(d, d) <= u_rad * u_rad) {
    if (u_tool == 0) { float a = clamp(u_i0 - v.y, 0.0, v.x); v.x -= a; v.y += a; }
    else if (u_tool == 1) { v.z += v.x; v.x = 0.0; }
    else v.xyz = u_bg;
  }
  o = v;
}`;

// colour maps (mirrored in colorAt below): 0 composite S/I/R (i linear, gain = 1/i_ref), 1 log₁₀ i, 2 s, 3 r
const DRAW = HEAD + `
uniform vec2 u_size; uniform int u_mode; uniform float u_gain;
uniform vec3 cS, cI, cR, cB;
vec3 heat(float t) {
  t = clamp(t, 0.0, 1.0);
  vec3 a = vec3(0.02, 0.02, 0.05), b = vec3(0.35, 0.05, 0.45), c = vec3(0.86, 0.2, 0.18), d = vec3(1.0, 0.62, 0.12), e = vec3(1.0, 0.97, 0.75);
  if (t < 0.25) return mix(a, b, t * 4.0);
  if (t < 0.5) return mix(b, c, t * 4.0 - 1.0);
  if (t < 0.75) return mix(c, d, t * 4.0 - 2.0);
  return mix(d, e, t * 4.0 - 3.0);
}
void main() {
  vec4 v = texture(u_s, gl_FragCoord.xy / u_size);
  float s = clamp(v.x, 0.0, 1.0), i = max(v.y, 0.0), r = clamp(v.z, 0.0, 1.0);
  vec3 col;
  if (u_mode == 1) col = heat((log(max(i, 1e-12)) / log(10.0) + 6.0) / 6.0);
  else if (u_mode == 2) col = mix(cB, mix(cS, vec3(0.75, 0.88, 1.0), 0.35), s);
  else if (u_mode == 3) col = mix(cB, mix(cR, vec3(0.8, 1.0, 0.95), 0.35), r);
  else {
    col = cB * max(0.0, 1.0 - s - r) + cS * s + cR * r;
    float a = clamp(u_gain * i, 0.0, 1.0);
    col = mix(col, cI, a) + cI * 0.22 * a * a;
  }
  if (v.x != v.x || v.y != v.y || abs(v.y) > 1e6) col = vec3(1.0, 0.0, 1.0);   // NaN / blow-up: magenta
  o = vec4(clamp(col, 0.0, 1.0), 1.0);
}`;

// block sums for the spatial means: one output texel per 16 × 16 block
const SUM = HEAD + `
void main() {
  ivec2 b = ivec2(gl_FragCoord.xy) * 16;
  vec4 acc = vec4(0.0);
  for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x++) {
    ivec2 c = b + ivec2(x, y);
    if (c.x < u_n.x && c.y < u_n.y) acc += texelFetch(u_s, c, 0);
  }
  o = acc;
}`;

const rgb = (a) => a.map((v) => v / 255);
const COL = { S: rgb(SPATIAL.S), I: rgb(SPATIAL.I), R: rgb(SPATIAL.R), B: rgb(SPATIAL.bg) };
export const MODES = { sir: 0, ilog: 1, s: 2, r: 3 };

/** JavaScript twin of the DRAW shader (CPU engine, legends). Returns [r, g, b] in 0…255. */
export function colorAt(mode, s, i, r, gain) {
  const mix = (a, b, t) => a.map((x, k) => x + (b[k] - x) * t);
  const cl = (x) => Math.min(1, Math.max(0, x));
  s = cl(s); r = cl(r); i = Math.max(i, 0);
  let c;
  if (mode === 1) c = heat((Math.log10(Math.max(i, 1e-12)) + 6) / 6);
  else if (mode === 2) c = mix(COL.B, mix(COL.S, [0.75, 0.88, 1], 0.35), s);
  else if (mode === 3) c = mix(COL.B, mix(COL.R, [0.8, 1, 0.95], 0.35), r);
  else {
    const w = Math.max(0, 1 - s - r);
    c = [0, 1, 2].map((k) => COL.B[k] * w + COL.S[k] * s + COL.R[k] * r);
    const a = cl(gain * i);
    c = mix(c, COL.I, a).map((x, k) => x + COL.I[k] * 0.22 * a * a);
  }
  if (!Number.isFinite(s + i) || i > 1e6) c = [1, 0, 1];
  return c.map((x) => Math.round(cl(x) * 255));
}
function heat(t) {
  t = Math.min(1, Math.max(0, t));
  const P = [[0.02, 0.02, 0.05], [0.35, 0.05, 0.45], [0.86, 0.2, 0.18], [1, 0.62, 0.12], [1, 0.97, 0.75]];
  const k = Math.min(3, Math.floor(t * 4)), u = t * 4 - k;
  return P[k].map((x, j) => x + (P[k + 1][j] - x) * u);
}
export const heatCss = (t) => { const c = heat(t).map((x) => Math.round(x * 255)); return `rgb(${c})`; };

/**
 * Engine factory: WebGL2 when float render targets are available (and not forced off), else the CPU stepper.
 * gpuOnly: throw instead of falling back (the landing background has its own fallback).
 */
export function createEngine(host, { forceCpu = false, gpuOnly = false } = {}) {
  if (gpuOnly) return new GpuRD(host);
  if (!forceCpu) {
    try { return new GpuRD(host); } catch (e) { console.warn('WebGL2 reaction–diffusion unavailable, using the CPU stepper:', e.message); }
  }
  return new CpuRD(host);
}

class GpuRD {
  constructor(host) {
    const cv = document.createElement('canvas');
    const gl = cv.getContext('webgl2', { antialias: false, alpha: false, depth: false, stencil: false, preserveDrawingBuffer: false, powerPreference: 'high-performance' });
    if (!gl) throw new Error('no WebGL2 context');
    if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('EXT_color_buffer_float missing');
    this.linear = !!gl.getExtension('OES_texture_float_linear');
    this.kind = 'gpu'; this.cv = cv; this.gl = gl;
    this.renderer = (() => { const e = gl.getExtension('WEBGL_debug_renderer_info'); return e ? gl.getParameter(e.UNMASKED_RENDERER_WEBGL) : 'WebGL2'; })();
    this.prog = { step: this._program(STEP), brush: this._program(BRUSH), draw: this._program(DRAW), sum: this._program(SUM) };
    this.vao = gl.createVertexArray();
    host.append(cv);
  }
  _program(fs) {
    const gl = this.gl, sh = (type, src) => {
      const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const p = gl.createProgram();
    gl.attachShader(p, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs)); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let k = 0; k < n; k++) { const name = gl.getActiveUniform(p, k).name; u[name] = gl.getUniformLocation(p, name); }
    return { p, u };
  }
  _tex(w, h, internal, format, type, filter) {
    const gl = this.gl, t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, type, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('framebuffer incomplete');
    return { t, fb, w, h };
  }
  init(n, dx) {
    const gl = this.gl;
    if (this.n !== n) {
      for (const b of [...(this.buf || []), this.sumBuf, this.thumbBuf].filter(Boolean)) { gl.deleteTexture(b.t); gl.deleteFramebuffer(b.fb); }
      const f = this.linear ? gl.LINEAR : gl.NEAREST;
      this.buf = [this._tex(n, n, gl.RGBA32F, gl.RGBA, gl.FLOAT, f), this._tex(n, n, gl.RGBA32F, gl.RGBA, gl.FLOAT, f)];
      const m = Math.ceil(n / 16);
      this.sumBuf = this._tex(m, m, gl.RGBA32F, gl.RGBA, gl.FLOAT, gl.NEAREST);
      this.thumbBuf = null;
      this.n = n; this.cur = 0;
    }
    this.dx = dx;
  }
  setState(a) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.buf[this.cur].t);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, this.n, this.n, gl.RGBA, gl.FLOAT, a);
  }
  _pass(prog, target, w, h) {
    const gl = this.gl;
    gl.useProgram(prog.p);
    gl.bindFramebuffer(gl.FRAMEBUFFER, target ? target.fb : null);
    gl.viewport(0, 0, w, h);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.buf[this.cur].t);
    gl.uniform1i(prog.u.u_s, 0);
    if (prog.u.u_n) gl.uniform2i(prog.u.u_n, this.n, this.n);
    gl.bindVertexArray(this.vao);
  }
  step(k, dt, steps) {
    const gl = this.gl, P = this.prog.step, h2 = 1 / (this.dx * this.dx);
    gl.useProgram(P.p);
    gl.uniform1f(P.u.u_beta, k.beta); gl.uniform1f(P.u.u_gamma, k.gamma); gl.uniform1f(P.u.u_omega, k.omega || 0); gl.uniform1f(P.u.u_mu, k.mu || 0);
    gl.uniform1f(P.u.u_cs, k.Ds * h2); gl.uniform1f(P.u.u_ci, k.Di * h2); gl.uniform1f(P.u.u_dt, dt); gl.uniform1f(P.u.u_icut, k.icut || 0);
    for (let j = 0; j < steps; j++) {
      const dst = this.buf[1 - this.cur];
      this._pass(P, dst, this.n, this.n);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      this.cur = 1 - this.cur;
    }
  }
  brush(x, y, rad, tool, bg, i0) {
    const gl = this.gl, P = this.prog.brush, dst = this.buf[1 - this.cur];
    this._pass(P, dst, this.n, this.n);
    gl.uniform2f(P.u.u_c, x, y); gl.uniform1f(P.u.u_rad, rad); gl.uniform1i(P.u.u_tool, tool);
    gl.uniform3f(P.u.u_bg, bg[0], bg[1], bg[2]); gl.uniform1f(P.u.u_i0, i0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this.cur = 1 - this.cur;
  }
  _draw(target, w, h, mode, gain) {
    const gl = this.gl, P = this.prog.draw;
    this._pass(P, target, w, h);
    gl.uniform2f(P.u.u_size, w, h); gl.uniform1i(P.u.u_mode, mode); gl.uniform1f(P.u.u_gain, gain);
    gl.uniform3fv(P.u.cS, COL.S); gl.uniform3fv(P.u.cI, COL.I); gl.uniform3fv(P.u.cR, COL.R); gl.uniform3fv(P.u.cB, COL.B);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
  /** Draw the field over the whole canvas (sized by the page). */
  render(mode, gain) { this._draw(null, this.cv.width, this.cv.height, mode, gain); }
  // ── readbacks. Synchronous ones stall the pipeline (tests only); the page uses the asynchronous ones:
  //    readPixels into a PIXEL_PACK_BUFFER + fence, fetched with getBufferSubData once the fence has signalled.
  _async(fb, x, y, w, h, type) {
    const gl = this.gl, n = 4 * w * h, out = type === gl.FLOAT ? new Float32Array(n) : new Uint8Array(n);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, buf);
    gl.bufferData(gl.PIXEL_PACK_BUFFER, out.byteLength, gl.STREAM_READ);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.readPixels(x, y, w, h, gl.RGBA, type, 0);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    return { buf, sync, out, ready: false };
  }
  /** True once the handle's data are in h.out (never blocks). */
  poll(h) {
    if (h.ready) return true;
    const gl = this.gl;
    if (gl.getSyncParameter(h.sync, gl.SYNC_STATUS) !== gl.SIGNALED) return false;
    gl.deleteSync(h.sync);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, h.buf);
    gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, h.out);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    gl.deleteBuffer(h.buf);
    h.ready = true;
    if (h.post) h.out = h.post(h.out);
    return true;
  }
  /** Release a handle that will not be polled again. */
  drop(h) { if (!h || h.ready) return; const gl = this.gl; gl.deleteSync(h.sync); gl.deleteBuffer(h.buf); h.ready = true; }
  readRowAsync(y) { return this._async(this.buf[this.cur].fb, 0, y, this.n, 1, this.gl.FLOAT); }
  readAllAsync() { return this._async(this.buf[this.cur].fb, 0, 0, this.n, this.n, this.gl.FLOAT); }
  /** Cells x…x+w−1, y…y+h−1 (clipped to the grid by the caller), RGBA rows from y upward. */
  readRectAsync(x, y, w, h) { return this._async(this.buf[this.cur].fb, x, y, w, h, this.gl.FLOAT); }
  sumsAsync() {
    const gl = this.gl, m = this.sumBuf.w;
    this._pass(this.prog.sum, this.sumBuf, m, m);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    const h = this._async(this.sumBuf.fb, 0, 0, m, m, gl.FLOAT);
    h.post = blockTotals;
    return h;
  }
  thumbAsync(m, mode, gain) {
    const gl = this.gl;
    if (!this.thumbBuf || this.thumbBuf.w !== m) this.thumbBuf = this._tex(m, m, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, gl.NEAREST);
    this._draw(this.thumbBuf, m, m, mode, gain);
    const h = this._async(this.thumbBuf.fb, 0, 0, m, m, gl.UNSIGNED_BYTE);
    h.post = (a) => flipRows(a, m);
    return h;
  }
  readRow(y, out = new Float32Array(4 * this.n)) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.buf[this.cur].fb);
    gl.readPixels(0, y, this.n, 1, gl.RGBA, gl.FLOAT, out);
    return out;
  }
  readAll(out = new Float32Array(4 * this.n * this.n)) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.buf[this.cur].fb);
    gl.readPixels(0, 0, this.n, this.n, gl.RGBA, gl.FLOAT, out);
    return out;
  }
  finish() { this.gl.finish(); }
}
/** [Σs, Σi, Σr] from the 16 × 16 block sums, accumulated in double precision. */
function blockTotals(a) {
  const out = [0, 0, 0];
  for (let k = 0; k < a.length; k += 4) { out[0] += a[k]; out[1] += a[k + 1]; out[2] += a[k + 2]; }
  return out;
}
/** Bottom-up RGBA rows (GL) → top-down Uint8ClampedArray (ImageData). */
function flipRows(a, m) {
  const out = new Uint8ClampedArray(a.length), row = 4 * m;
  for (let y = 0; y < m; y++) out.set(a.subarray((m - 1 - y) * row, (m - y) * row), y * row);
  return out;
}

class CpuRD {
  constructor(host) {
    this.kind = 'cpu'; this.renderer = 'CPU (js/core/rd.js)';
    this.cv = document.createElement('canvas'); this.ctx = this.cv.getContext('2d');
    this.off = document.createElement('canvas');
    host.append(this.cv);
  }
  init(n, dx) {
    if (this.n !== n) { this.rd = new RD2(n, n, dx); this.n = n; this.off.width = this.off.height = n; this.img = new ImageData(n, n); }
    this.rd.dx = dx; this.dx = dx;
  }
  setState(a) {
    const g = this.rd;
    for (let c = 0; c < this.n * this.n; c++) { g.s[c] = a[4 * c]; g.i[c] = a[4 * c + 1]; g.r[c] = a[4 * c + 2]; }
  }
  step(k, dt, steps) { this.rd.step(k, dt, steps); }
  brush(x, y, rad, tool, bg, i0) {
    const g = this.rd, n = this.n;
    for (let yy = Math.max(0, Math.floor(y - rad)); yy <= Math.min(n - 1, Math.ceil(y + rad)); yy++)
      for (let xx = Math.max(0, Math.floor(x - rad)); xx <= Math.min(n - 1, Math.ceil(x + rad)); xx++) {
        const dx = xx + 0.5 - x, dy = yy + 0.5 - y;
        if (dx * dx + dy * dy > rad * rad) continue;
        const c = yy * n + xx;
        if (tool === 0) { const a = Math.min(Math.max(i0 - g.i[c], 0), g.s[c]); g.s[c] -= a; g.i[c] += a; }
        else if (tool === 1) { g.r[c] += g.s[c]; g.s[c] = 0; }
        else { g.s[c] = bg[0]; g.i[c] = bg[1]; g.r[c] = bg[2]; }
      }
  }
  _paint(img, m, mode, gain) {
    const g = this.rd, n = this.n, d = img.data;
    for (let y = 0; y < m; y++) for (let x = 0; x < m; x++) {
      const c = Math.floor(((m - 1 - y) * n) / m) * n + Math.floor((x * n) / m), col = colorAt(mode, g.s[c], g.i[c], g.r[c], gain), o = 4 * (y * m + x);
      d[o] = col[0]; d[o + 1] = col[1]; d[o + 2] = col[2]; d[o + 3] = 255;
    }
  }
  render(mode, gain) {
    this._paint(this.img, this.n, mode, gain);
    this.off.getContext('2d').putImageData(this.img, 0, 0);
    const c = this.ctx; c.imageSmoothingEnabled = true;
    c.drawImage(this.off, 0, 0, this.cv.width, this.cv.height);
  }
  readRow(y, out = new Float32Array(4 * this.n)) {
    const g = this.rd, n = this.n;
    for (let x = 0; x < n; x++) { const c = y * n + x; out[4 * x] = g.s[c]; out[4 * x + 1] = g.i[c]; out[4 * x + 2] = g.r[c]; out[4 * x + 3] = 1; }
    return out;
  }
  readAll(out = new Float32Array(4 * this.n * this.n)) {
    const g = this.rd;
    for (let c = 0; c < this.n * this.n; c++) { out[4 * c] = g.s[c]; out[4 * c + 1] = g.i[c]; out[4 * c + 2] = g.r[c]; out[4 * c + 3] = 1; }
    return out;
  }
  sums() {
    const g = this.rd, out = [0, 0, 0];
    for (let c = 0; c < this.n * this.n; c++) { out[0] += g.s[c]; out[1] += g.i[c]; out[2] += g.r[c]; }
    return out;
  }
  thumb(m, mode, gain) { const img = new ImageData(m, m); this._paint(img, m, mode, gain); return img.data; }
  // asynchronous interface of the GPU engine: here the data are ready at once
  poll() { return true; }
  drop() {}
  readRowAsync(y) { return { ready: true, out: this.readRow(y) }; }
  readAllAsync() { return { ready: true, out: this.readAll() }; }
  readRectAsync(x, y, w, h) {
    const g = this.rd, n = this.n, out = new Float32Array(4 * w * h);
    for (let j = 0; j < h; j++) for (let k = 0; k < w; k++) { const c = (y + j) * n + x + k, o = 4 * (j * w + k); out[o] = g.s[c]; out[o + 1] = g.i[c]; out[o + 2] = g.r[c]; out[o + 3] = 1; }
    return { ready: true, out };
  }
  sumsAsync() { return { ready: true, out: this.sums() }; }
  thumbAsync(m, mode, gain) { return { ready: true, out: this.thumb(m, mode, gain) }; }
  finish() {}
}
