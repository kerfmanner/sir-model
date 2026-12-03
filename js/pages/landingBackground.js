// Landing-page background: windy particles following the SIRS vector field (endemic stable spiral),
// stretched over the viewport. Rendered at low opacity behind the content.
import { Rng } from '../core/prng.js';
import { iceCss } from '../viz/colors.js';

export function start(cv) {
  const c = cv.getContext('2d'), rng = new Rng(7);
  const beta = 0.5, gamma = 0.1, omega = 0.02, N = 1800;
  const f = (s, i, o) => { const r = 1 - s - i; o[0] = -beta * s * i + omega * r; o[1] = beta * s * i - gamma * i; };
  let w = 0, h = 0;
  const px = new Float64Array(N), py = new Float64Array(N), age = new Int32Array(N), o = new Float64Array(2);
  const spawn = (k) => { px[k] = rng.uniform(); py[k] = rng.uniform() * 0.6; age[k] = Math.floor(rng.uniform() * 200); };
  for (let k = 0; k < N; k++) spawn(k);
  const resize = () => { w = cv.width = innerWidth; h = cv.height = innerHeight; };
  addEventListener('resize', resize); resize();
  const X = (s) => s * w, Y = (i) => h - (i / 0.6) * h;
  function frame() {
    c.globalCompositeOperation = 'destination-out'; c.fillStyle = 'rgba(0,0,0,0.05)'; c.fillRect(0, 0, w, h);
    c.globalCompositeOperation = 'source-over'; c.lineWidth = 1.3;
    for (let b = 0; b < 4; b++) {
      c.strokeStyle = iceCss(0.35 + 0.2 * b, 0.9); c.beginPath();
      for (let k = b; k < N; k += 4) {
        if (++age[k] > 260) { spawn(k); continue; }
        f(px[k], py[k], o);
        const v = Math.hypot(o[0], o[1]) + 1e-9, hstep = 0.0016 / Math.max(v, 0.004);
        const x0 = X(px[k]), y0 = Y(py[k]);
        px[k] += o[0] * hstep; py[k] += o[1] * hstep;
        if (px[k] < 0 || py[k] < 0 || px[k] + py[k] > 1.05) { spawn(k); continue; }
        c.moveTo(x0, y0); c.lineTo(X(px[k]), Y(py[k]));
      }
      c.stroke();
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}
