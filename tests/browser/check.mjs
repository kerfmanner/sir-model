#!/usr/bin/env node
// Browser checks (headless Chrome via puppeteer-core; not part of `npm test`).
//
//   npm i --no-save puppeteer-core
//   python -m http.server 8000 &
//   CHROME=/usr/bin/google-chrome node tests/browser/check.mjs smoke [ids]   # every preset × mode × aux tab:
//                                                                            # console and KaTeX errors, URL hash round trip
//   CHROME=… node tests/browser/check.mjs persist                           # M6 spirals ≥ 60 s wall clock (page and landing)
//   CHROME=… GPU=1 node tests/browser/check.mjs fps [ids]                   # animation frames per second, 5 s per page
//
// Environment: BASE (default http://127.0.0.1:8000), CHROME (browser binary), GPU=1 (hardware WebGL2 in headless mode
// through ANGLE on Vulkan; the fps run prints the renderer it got), SWIFTSHADER=1 (all GL in software, for machines
// without a GPU: correct but the compositor is slow, so fps is meaningless), HEADFUL=1 (a visible window).
// Without GPU or SWIFTSHADER, Chrome falls back to software WebGL by itself and warns about it on WebGL pages.
import puppeteer from 'puppeteer-core';

const BASE = process.env.BASE || 'http://127.0.0.1:8000';
const ALL = ['sir', 'sir-vital', 'sirs', 'stochastic-sir', 'spatial-sir', 'spatial-sirs', 'lattice'];
const [cmd = 'smoke', idArg] = process.argv.slice(2);
const ids = idArg ? idArg.split(',') : ALL;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const args = ['--no-sandbox', '--window-size=1366,768'];
if (process.env.GPU) args.push('--use-angle=vulkan', '--enable-features=Vulkan', '--ignore-gpu-blocklist', '--enable-gpu');
if (process.env.SWIFTSHADER) args.push('--enable-unsafe-swiftshader', '--use-angle=swiftshader', '--ignore-gpu-blocklist');
const browser = await puppeteer.launch({ executablePath: process.env.CHROME || '/usr/bin/google-chrome', headless: !process.env.HEADFUL, args });

async function open(path) {
  const page = await browser.newPage();
  await page.setViewport({ width: 1366, height: 768 });
  const errors = [];
  page.on('console', (m) => { if (['error', 'warning', 'warn'].includes(m.type())) errors.push(`${m.type()}: ${m.text()}`); });
  page.on('pageerror', (e) => errors.push(`pageerror: ${e.message}`));
  await page.goto(`${BASE}/${path}`, { waitUntil: 'load' });
  return { page, errors };
}

/** Every preset × {dim, nondim} × aux tab: no console or KaTeX errors; the URL hash reproduces the state exactly. */
async function smoke() {
  let bad = 0;
  for (const id of ids) {
    const { page, errors } = await open(`models/${id}.html`);
    await sleep(800);
    const nPre = await page.$$eval('button.preset', (b) => b.length), nTab = await page.$$eval('div.tabs > *', (b) => b.length);
    const modes = await page.$$eval('.topbar .seg button[data-mode]', (b) => b.map((x) => x.dataset.mode));
    let combos = 0;
    for (const mode of modes.length ? modes : [null]) {
      if (mode) await page.click(`.topbar .seg button[data-mode="${mode}"]`);
      for (let k = 0; k < nPre; k++) {
        await page.evaluate((k) => document.querySelectorAll('button.preset')[k].click(), k);
        for (let t = 0; t < nTab; t++) { await page.evaluate((t) => document.querySelectorAll('div.tabs > *')[t].click(), t); await sleep(120); combos++; }
        const kerr = await page.$$eval('.katex-error', (x) => x.map((e) => e.title || e.textContent).slice(0, 3));
        if (kerr.length) errors.push(`KaTeX error (${mode}, preset ${k}): ${kerr.join(' | ')}`);
        await sleep(1500);                                          // hash writes are debounced
        const st = await page.evaluate(() => ({ a: JSON.stringify(window.__app.stateObject()), h: location.hash }));
        const { page: p2 } = await open(`models/${id}.html${st.h}`);
        const b = await p2.evaluate(() => JSON.stringify(window.__app.stateObject()));
        await p2.close();
        if (b !== st.a) errors.push(`hash round trip (${mode}, preset ${k}): ${st.a} != ${b}`);
      }
    }
    console.log(`${id}: ${combos} states; ${errors.length ? 'ERRORS\n  ' + errors.join('\n  ') : 'no errors'}`);
    bad += errors.length;
    await page.close();
  }
  return bad;
}

/** M6: the default spirals still move after 60 s of wall clock, on the page and in the landing background. */
async function persist() {
  let bad = 0;
  const field = (expr) => `(() => { const e = ${expr}, a = e.readAll(), n = e.n; let m = 0, m2 = 0, mx = 0;
    for (let c = 0; c < n * n; c++) { const i = a[4 * c + 1]; m += i; m2 += i * i; mx = Math.max(mx, i); }
    m /= n * n; return { sd: Math.sqrt(Math.max(0, m2 / (n * n) - m * m)), max: mx }; })()`;
  {
    const { page, errors } = await open('models/spatial-sirs.html');
    await sleep(60000);
    const s = await page.evaluate(`({ t: window.__app.sim.t, ...${field('window.__app.eng')} })`);
    const ok = s.sd > 5e-3 && s.max > IC_M6 && !errors.length;
    console.log(`M6 page after 60 s: t = ${s.t.toFixed(0)} d, sd(i) = ${s.sd.toFixed(4)}, max i = ${s.max.toFixed(3)} ${ok ? 'ok' : 'FAILED'}${errors.length ? '\n  ' + errors.join('\n  ') : ''}`);
    bad += ok ? 0 : 1;
    await page.close();
  }
  {
    const { page, errors } = await open('index.html');
    await page.waitForFunction(() => window.__bg && document.getElementById('bg').classList.contains('on'), { timeout: 300000, polling: 500 });
    await sleep(60000);
    const s = await page.evaluate(`({ t: window.__bg.t, reseeds: window.__bg.reseeds, ...${field('window.__bg.eng')} })`);
    const ok = s.sd > 5e-3 && s.reseeds === 0 && !errors.length;
    console.log(`landing background after 60 s: t = ${s.t.toFixed(0)} d, sd(i) = ${s.sd.toFixed(4)}, reseeds = ${s.reseeds} ${ok ? 'ok' : 'FAILED'}${errors.length ? '\n  ' + errors.join('\n  ') : ''}`);
    bad += ok ? 0 : 1;
    await page.close();
  }
  return bad;
}
const IC_M6 = 0.01;                                             // i_c of the M6 defaults

/** Frames per second of the page's animation loop, measured over 5 s after a 3 s warm-up. */
async function fps() {
  {
    const { page } = await open('index.html');
    const r = await page.evaluate(() => {
      const gl = document.createElement('canvas').getContext('webgl2'), ext = gl && gl.getExtension('WEBGL_debug_renderer_info');
      return gl ? (ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER)) : 'no WebGL2 (CPU fallback)';
    });
    console.log(`WebGL2 renderer: ${r}`);
    await page.close();
  }
  for (const id of ids) {
    const { page, errors } = await open(`models/${id}.html`);
    await sleep(3000);
    const f = await page.evaluate(() => new Promise((res) => {
      let n = 0; const t0 = performance.now();
      const tick = () => { n++; const dt = performance.now() - t0; if (dt < 5000) requestAnimationFrame(tick); else res(n / (dt / 1000)); };
      requestAnimationFrame(tick);
    }));
    console.log(`${id}: ${f.toFixed(1)} fps${errors.length ? ' — ' + errors.join('; ') : ''}`);
    await page.close();
  }
  return 0;
}

const bad = await ({ smoke, persist, fps }[cmd] || (() => { console.error(`unknown command ${cmd}`); return 1; }))();
await browser.close();
process.exit(bad ? 1 : 0);
