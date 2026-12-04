// Landing-page background: M6 spiral waves, simulated live on the GPU (spatial SIRS with the transmission threshold,
// the defaults of params/spatial-sirs.json on a 1000 km square, the seeded "random" phase field), drawn with the page's S·I·R colours at
// low opacity behind the content. A watchdog reseeds if the waves die out or the field turns uniform.
// prefers-reduced-motion: one still frame of developed spirals. Without WebGL2 float render targets: the earlier
// particle background (the SIRS vector field).
import { Rng } from '../core/prng.js';
import { iceCss } from '../viz/colors.js';

const RATE = 60;              // simulated days per wall-clock second
const WARM = 1500;            // days simulated before the first frame (spirals formed)

export async function start(cv) {
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  try {
    await spirals(cv, still);
  } catch {
    particles(cv, still);
  }
}

async function spirals(cv, still) {
  const [M, C, E] = await Promise.all([import('../models/spatialSirs.js'), import('../models/common.js'), import('../viz/rdEngine.js')]);
  // the page defaults on a domain twice as wide (same Δx = 1.95 km): more spiral arms across the screen
  const p = { ...C.defaults(M.spec), L: 1000 }, num = { ...C.numericDefaults(M.spec), n: 512 }, g = M.grid(p, num), kin = M.kinetics(p);
  const eng = E.createEngine(document.createElement('div'), { gpuOnly: true });   // throws without WebGL2 float targets
  eng.init(g.n, g.dx);
  const gain = 1 / (0.85 * (M.thresholdWave(p)?.imax ?? 0.15));
  const st = { t: 0, seed: 11, reseeds: 0, warm: 0, dead: 0, req: null, lastCheck: 0, eng };
  const reseed = () => { eng.setState(M.initialState(p, num, 'random', st.seed)); st.t = 0; st.warm = 0; };
  reseed();

  const fc = eng.cv;
  fc.id = 'bg'; fc.className = 'field'; fc.width = fc.height = g.n; fc.setAttribute('aria-hidden', 'true');
  cv.replaceWith(fc);
  window.__bg = st;

  const warmSteps = Math.ceil(WARM / g.dt), chunk = 300;
  let last = performance.now(), carry = 0;
  const frame = (now) => {
    const wall = Math.max(0, Math.min(0.05, (now - last) / 1000)); last = now;
    if (st.warm < warmSteps) {                         // spin up in chunks, hidden
      const n = Math.min(chunk, warmSteps - st.warm);
      eng.step(kin, g.dt, n); st.warm += n; st.t += n * g.dt;
      if (st.warm >= warmSteps) { eng.render(0, gain); fc.classList.add('on'); if (still) return; }
      requestAnimationFrame(frame);
      return;
    }
    carry += (RATE * wall) / g.dt;
    const n = Math.min(12, Math.floor(carry)); carry -= Math.floor(carry);
    if (n > 0) { eng.step(kin, g.dt, n); st.t += n * g.dt; eng.render(0, gain); }
    watchdog(now);
    requestAnimationFrame(frame);
  };
  // every 6 s read two rows; three dead readings in a row (max i below i_c, or no spatial contrast) → new seed
  const watchdog = (now) => {
    if (st.req) {
      if (!st.req.every((h) => eng.poll(h))) return;
      let mx = 0, m = 0, m2 = 0, N = 0;
      for (const h of st.req) for (let k = 1; k < h.out.length; k += 4) { const i = h.out[k]; mx = Math.max(mx, i); m += i; m2 += i * i; N++; }
      m /= N;
      const sd = Math.sqrt(Math.max(0, m2 / N - m * m));
      st.dead = mx < p.icut || sd < 1e-3 ? st.dead + 1 : 0;
      st.req = null;
      if (st.dead >= 3) { st.seed++; st.reseeds++; st.dead = 0; reseed(); fc.classList.remove('on'); }
      return;
    }
    if (now - st.lastCheck > 6000) { st.lastCheck = now; st.req = [eng.readRowAsync(Math.floor(g.n / 3)), eng.readRowAsync(Math.floor((2 * g.n) / 3))]; }
  };
  requestAnimationFrame(frame);
}

// fallback: windy particles following the SIRS vector field (endemic stable spiral), stretched over the viewport
function particles(cv, still) {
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
  function draw() {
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
  }
  if (still) { for (let k = 0; k < 120; k++) draw(); return; }
  const frame = () => { draw(); requestAnimationFrame(frame); };
  requestAnimationFrame(frame);
}
