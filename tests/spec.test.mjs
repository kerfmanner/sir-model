// Parameter specs are the single source of truth: check their validity, that every slider symbol
// appears in the displayed equations (rendered with the same KaTeX version as the site), that the
// generated LaTeX tables are current, and that the URL hash round-trips exactly.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import katex from 'katex';
import { encodeState, decodeState } from '../js/ui/urlState.js';
import { paramTable } from '../scripts/gen-latex-params.mjs';
import { defaults, numericDefaults, nondimParams } from '../js/models/common.js';
import { MACROS } from '../js/ui/texMacros.js';

const specs = readdirSync('params').filter((f) => f.endsWith('.json')).map((f) => JSON.parse(readFileSync('params/' + f, 'utf8')));
const MODELS = { sir: '../js/models/sir.js', 'sir-vital': '../js/models/sirVital.js', sirs: '../js/models/sirs.js', 'stochastic-sir': '../js/models/stochastic.js', 'spatial-sir': '../js/models/spatial.js', 'spatial-sirs': '../js/models/spatialSirs.js', lattice: '../js/models/lattice.js' };

const render = (src) => katex.renderToString(src, { trust: true, strict: false, throwOnError: true, displayMode: true, macros: { ...MACROS } });

test('specs are well-formed', () => {
  for (const s of specs) {
    for (const p of [...s.params, ...(s.numerics || []), ...(s.nondim ? nondimParams(s) : [])]) {
      for (const k of ['key', 'symbol', 'name', 'meaning', 'units', 'min', 'max', 'step', 'default', 'scale']) assert.ok(p[k] !== undefined, `${s.id}.${p.key}: missing ${k}`);
      assert.ok(p.meaning.trim().split(/\s+/).length <= 6, `${s.id}.${p.key}: meaning longer than 6 words`);
      assert.ok(p.min < p.max && p.default >= p.min && p.default <= p.max, `${s.id}.${p.key}: range`);
      assert.ok(p.scale === 'linear' || (p.scale === 'log' && p.min > 0), `${s.id}.${p.key}: scale`);
      render(p.symbol); if (p.units !== '1') render(p.units);
    }
    for (const pr of s.presets) for (const k of Object.keys(pr.values)) assert.ok(s.params.some((p) => p.key === k), `${s.id} preset ${pr.name}: unknown ${k}`);
  }
});

test('every formula a model emits parses (all presets, both modes)', async () => {
  for (const s of specs) {
    const M = await import(MODELS[s.id]);
    for (const pr of [{ values: {} }, ...s.presets]) {
      const p = { ...defaults(s), ...pr.values }, num = { ...numericDefaults(s), ...(pr.num || {}) };
      let sim;
      if (M.kind === 'ode') sim = M.simulate(p, num);
      else if (M.kind === 'stochastic') { const e = new M.Ensemble(p, { ...num, runs: 40 }, { seed: 1 }); e.step(); sim = e.summary(); }
      else if (M.kind === 'spatial') {
        // a synthetic measurement covers every row (planar and radial trackers), plus "no measurement yet"
        const sims = [null, ...['stripe', 'disc'].map((ic) => ({ tracker: M.tracker(p, num, ic), fit: { c: 1, ta: 10, tb: 20, m: 30, invRho: 0.05 }, sBehind: 0.1, imax: 0.3, mass: 1, mass0: 1 }))];
        for (const mode of s.nondim ? ['dim', 'nondim'] : ['dim']) for (const sm of sims) {
          const srcs = [...M.equations(mode), ...M.substituted(p, mode), ...M.derived(p, mode, sm, num).map((r) => r.tex), ...M.theory(p, mode, sm && sm.tracker ? sm : null).map((r) => r.tex)];
          for (const src of srcs.filter(Boolean)) assert.doesNotThrow(() => render(src), `${s.id} ${pr.name || 'defaults'} (${mode}): ${src}`);
        }
        continue;
      } else if (M.kind === 'lattice') {
        // a short run of lattice and chain on a small torus, with the references over the same steps
        const n = 64, K = 60, N = n * n, lat = new M.Lattice(n, p.z, 1).init(p, pr.ic || 'random'), ch = new M.Chain(N, 2).set(lat.S, lat.I, lat.R);
        const rec = () => ({ s: new Float64Array(K + 1), i: new Float64Array(K + 1), r: new Float64Array(K + 1) }), L = rec(), Ch = rec();
        for (let k = 0; k <= K; k++) {
          for (const [o, x] of [[L, lat], [Ch, ch]]) { o.s[k] = x.S / N; o.i[k] = x.I / N; o.r[k] = x.R / N; }
          if (k < K) { lat.step(p); ch.step(p); }
        }
        sim = { done: true, N, tail: 0.5, ref: M.references(p, M.y0Of(p, null), K), lat: L, chain: Ch };
      } else continue;
      for (const mode of s.nondim ? ['dim', 'nondim'] : ['dim']) {
        const srcs = [...M.equations(mode), ...M.substituted(p, mode), ...M.derived(p, mode, sim, num).map((r) => r.tex), ...M.theory(p, mode, sim).map((r) => r.tex)];
        for (const src of srcs.filter(Boolean)) assert.doesNotThrow(() => render(src), `${s.id} ${pr.name || 'defaults'} (${mode}): ${src}`);
      }
    }
  }
});

test('every slider symbol appears in the displayed equations (both modes)', async () => {
  for (const s of specs) {
    const M = await import(MODELS[s.id]);
    const p = defaults(s);
    for (const mode of s.nondim ? ['dim', 'nondim'] : ['dim']) {
      const html = [...M.equations(mode), ...M.substituted(p, mode)].map(render).join('');
      const keys = (mode === 'dim' ? s.params : nondimParams(s)).map((q) => q.key);
      for (const k of keys) assert.ok(html.includes(`sym-${k}`), `${s.id} (${mode}): slider ${k} has no symbol in the equations`);
    }
  }
});

test('generated LaTeX parameter tables are up to date', () => {
  for (const s of specs) assert.equal(readFileSync(`latex/generated/${s.id}-params.tex`, 'utf8'), paramTable(s), `run: npm run gen (${s.id})`);
});

test('URL hash round trip is exact', () => {
  const obj = { mode: 'nondim', beta: 0.1 + 0.2, gamma: 1 / 3, i0: 1e-7, s0: 0.123456789012345, pt: true, ov: false, prev: ['0.5_0.25', '0.1_1e-5'] };
  const schema = { mode: 'string', beta: 'number', gamma: 'number', i0: 'number', s0: 'number', pt: 'bool', ov: 'bool', prev: 'list' };
  const back = decodeState('#' + encodeState(obj), schema);
  assert.deepEqual(back, obj);
  for (let k = 0; k < 1000; k++) {
    const x = Math.random() * 10 ** (Math.random() * 20 - 10);
    assert.equal(decodeState('#' + encodeState({ x }), { x: 'number' }).x, x);
  }
});
