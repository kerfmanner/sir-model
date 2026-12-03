// Time series of s, i, r (…) with transport controls. The plot doubles as a scrubber; the head is
// synchronised with the phase-plane head.
import { el } from '../ui/dom.js';
import { Plot } from './plot.js';
import { C, rgba } from './colors.js';
import { fmtNum } from '../models/common.js';

const svg = (d) => `<svg viewBox="0 0 12 12" width="12" height="12" aria-hidden="true">${d}</svg>`;
export const ICON = {
  play: svg('<path d="M3 1.8l7 4.2-7 4.2z" fill="currentColor"/>'),
  pause: svg('<rect x="2.5" y="2" width="2.6" height="8" fill="currentColor"/><rect x="6.9" y="2" width="2.6" height="8" fill="currentColor"/>'),
  reset: svg('<rect x="2" y="2" width="1.7" height="8" fill="currentColor"/><path d="M10 2L4.4 6 10 10z" fill="currentColor"/>'),
  step: svg('<path d="M2 2l5.6 4L2 10z" fill="currentColor"/><rect x="8.3" y="2" width="1.7" height="8" fill="currentColor"/>'),
};

export class Timeline {
  constructor(host, { onScrub, onPlay, onStep, onReset, onSpeed, onToggle, toggles = [] }) {
    this.cb = { onScrub, onPlay, onStep, onReset, onSpeed, onToggle };
    this.play = el('button.btn.ico', { title: 'play / pause (space)', html: ICON.play });
    const reset = el('button.btn.ico', { title: 'reset to t = 0', html: ICON.reset });
    const step = el('button.btn.ico', { title: 'advance by one integrator step', html: ICON.step });
    this.speed = el('select', { title: 'playback speed' }, ...[0.25, 0.5, 1, 2, 4, 8].map((x) => el('option', { value: x, text: x + '×' })));
    this.speed.value = '1';
    this.scrub = el('input', { type: 'range', min: 0, max: 1000, step: 1, value: 0, 'aria-label': 'time' });
    this.tread = el('span.tread');
    this.tog = {};
    const togs = toggles.map((t) => {
      const cb = el('input', { type: 'checkbox' });
      cb.addEventListener('change', () => onToggle(t.key, cb.checked));
      this.tog[t.key] = cb;
      return el('label.tog', { title: t.title || '', html: '' }, cb, el('span', { html: t.label }));
    });
    this.bar = el('div.bar', {}, reset, this.play, step, this.speed, this.scrub, this.tread, ...togs);
    this.cv = el('canvas');
    this.box = el('div.plotbox', {}, this.cv);
    host.append(this.bar, this.box);
    this.plot = new Plot(this.cv, { margin: { l: 44, r: 12, t: 8, b: 24 } });
    this.play.addEventListener('click', () => onPlay());
    reset.addEventListener('click', () => onReset());
    step.addEventListener('click', () => onStep());
    this.speed.addEventListener('change', () => onSpeed(+this.speed.value));
    this.scrub.addEventListener('input', () => onScrub((+this.scrub.value / 1000) * this.tMax));
    let drag = false;
    const scrubAt = (e) => { const r = this.cv.getBoundingClientRect(); onScrub(Math.max(0, Math.min(this.tMax, this.plot.invX(e.clientX - r.left) / this.ts))); };
    this.cv.addEventListener('pointerdown', (e) => { drag = true; this.cv.setPointerCapture(e.pointerId); scrubAt(e); });
    this.cv.addEventListener('pointermove', (e) => { if (drag) scrubAt(e); });
    this.cv.addEventListener('pointerup', () => { drag = false; });
    this.cv.style.cursor = 'ew-resize';
    this.data = null; this.t = 0; this.tMax = 1; this.ts = 1;
    new ResizeObserver(() => this.draw()).observe(this.box);
  }
  setToggle(key, on) { if (this.tog[key]) this.tog[key].checked = on; }
  setSpeed(x) { this.speed.value = String(x); }
  /**
   * data: { t: Float64Array, series: [{name, ys, color}], tMax, ts (time-scale factor for the axis),
   *         tLabel, log, yMin, overlays: [{fn | xs/ys, color, dash, label}] }
   */
  setData(d) { this.data = d; this.tMax = d.tMax; this.ts = d.ts || 1; this.dirty = true; }
  setTime(t, playing) {
    if (t !== this.t || playing !== this.playing) this.dirty = true;
    this.t = t; this.playing = playing;
    if (this._pl !== playing) { this._pl = playing; this.play.innerHTML = playing ? ICON.pause : ICON.play; }
    this.scrub.value = Math.round((t / (this.tMax || 1)) * 1000);
  }
  draw() {
    const d = this.data;
    if (!d) return;
    this.dirty = false;
    const P = this.plot, ts = this.ts, n = d.t.length;
    P.set({ yLog: !!d.log, xLabel: d.tLabel, yLabel: '' });
    P.setX(0, this.tMax * ts);
    P.setY(d.log ? (d.yMin || 1e-6) : 0, d.yMax || 1);
    P.begin().clip();
    const xs = d.tScaled || (d.tScaled = Float64Array.from(d.t, (v) => v * ts));
    // head index
    let k = 0, lo = 0, hi = n - 1;
    if (this.t >= d.t[hi]) k = hi; else { while (hi - lo > 1) { const m = (lo + hi) >> 1; if (d.t[m] <= this.t) lo = m; else hi = m; } k = lo; }
    for (const ov of d.overlays || []) {
      if (ov.fn) P.fn((x) => ov.fn(x / ts), { color: ov.color, dash: ov.dash || [5, 4], width: 1.4, alpha: 0.9 });
      else if (ov.band) P.band(ov.xs, ov.lo, ov.hi, { color: ov.color, alpha: ov.alpha || 0.15 });
      else P.line(ov.xs, ov.ys, { color: ov.color, dash: ov.dash, width: ov.width || 1.2, alpha: ov.alpha ?? 0.9 });
    }
    for (const s of d.series) {
      P.line(xs, s.ys, { color: s.color, width: 1.6, alpha: 0.28 });
      P.line(xs, s.ys, { color: s.color, width: 2, k0: 0, k1: k + 1 });
    }
    P.unclip();
    P.vline(this.t * ts, { color: C.traj, dash: null, alpha: 0.7 });
    // readout at the head
    const c = P.ctx; c.font = '11.5px Inter, system-ui, sans-serif'; c.textAlign = 'left';
    const items = d.series.map((s) => { const v = interp(d.t, s.ys, this.t); return { v, color: s.color, txt: `${s.name} = ${fmtNum(v, 3)}`, s }; });
    for (const ov of d.overlays || []) if (ov.label) items.push({ color: ov.color, txt: ov.label });
    const wTot = items.reduce((a, it) => a + c.measureText(it.txt).width + 14, -14);
    let x = Math.max(P.pl + 6, (P.pl + P.pr) / 2 - wTot / 2);
    c.fillStyle = 'rgba(6,8,13,0.78)'; c.fillRect(x - 6, P.pt + 1, wTot + 12, 17);
    for (const it of items) {
      c.fillStyle = it.color; c.fillText(it.txt, x, P.pt + 10);
      x += c.measureText(it.txt).width + 14;
      if (it.s && Number.isFinite(it.v) && (!d.log || it.v > 0)) P.marker(this.t * ts, it.v, { color: it.color, r: 3 });
    }
    this.tread.textContent = `${d.tSym || 't'} = ${fmtNum(this.t * ts, 4)}`;
  }
}

export function interp(t, y, tq) {
  const n = t.length;
  if (tq <= t[0]) return y[0];
  if (tq >= t[n - 1]) return y[n - 1];
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (t[m] <= tq) lo = m; else hi = m; }
  const w = (tq - t[lo]) / (t[hi] - t[lo]);
  return y[lo] + w * (y[hi] - y[lo]);
}
