#!/usr/bin/env node
// params/<id>.json → latex/generated/<id>-params.tex
// The website builds its sliders from the same JSON, so the LaTeX table and the sliders cannot disagree.
// Usage: node scripts/gen-latex-params.mjs [--check]   (--check: fail if a generated file is stale)
import { readFileSync, writeFileSync, readdirSync, mkdirSync, existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const check = process.argv.includes('--check');

export function texNumber(x) {
  if (x === 0) return '0';
  const ax = Math.abs(x);
  if (ax >= 1e-3 && ax < 1e5) return String(Number(x.toPrecision(6)));
  const e = Math.floor(Math.log10(ax)), m = Number((x / 10 ** e).toPrecision(4));
  return m === 1 ? `10^{${e}}` : `${m}\\cdot 10^{${e}}`;
}

// plain text → LaTeX text: escape specials; Greek letters, subscripts and arrows go to math mode
const GREEK = { α: 'alpha', β: 'beta', γ: 'gamma', δ: 'delta', ε: 'varepsilon', λ: 'lambda', μ: 'mu', ν: 'nu', ω: 'omega', σ: 'sigma', τ: 'tau', Δ: 'Delta', '≤': 'le', '≥': 'ge', '×': 'times' };
const esc = (s) => s.replace(/[&%#_]/g, (c) => '\\' + c).replace(/₀/g, '$_0$').replace(/→/g, '$\\to$')
  .replace(/[αβγδελμνωστΔ≤≥×]/g, (c) => `$\\${GREEK[c]}$`);
const units = (u) => (!u || u === '1' ? '--' : `$${u}$`);
const range = (p) => `$[${texNumber(p.min)},\\ ${texNumber(p.max)}]$${p.scale === 'log' ? ' log' : ''}`;
const row = (p, extra = '') => `$${p.symbol}$ & ${esc(p.name)}${extra} & ${esc(p.meaning)} & ${units(p.units)} & ${range(p)} & $${texNumber(p.default)}$ \\\\`;

export function paramTable(spec) {
  const lines = [
    `% Generated from params/${spec.id}.json by scripts/gen-latex-params.mjs. Do not edit by hand.`,
    '\\begin{center}\\footnotesize',
    '\\begin{tabularx}{\\linewidth}{@{}l l X l l l@{}}',
    '\\toprule',
    'symbol & name & meaning & units & slider range & default \\\\',
    '\\midrule',
    `\\multicolumn{6}{@{}l}{\\emph{model parameters and initial data}} \\\\`,
    ...spec.params.map((q) => row(q)),
  ];
  if (spec.nondim) {
    const nd = spec.nondim.params.filter((q) => typeof q !== 'string');
    if (nd.length) {
      lines.push('\\midrule', `\\multicolumn{6}{@{}l}{\\emph{dimensionless mode: $${spec.nondim.time.def}$, held fixed: ${spec.nondim.heldTex ? '$' + spec.nondim.heldTex + '$' : spec.nondim.held.map((k) => '$' + spec.params.find((p) => p.key === k).symbol + '$').join(', ')}}} \\\\`);
      for (const q of nd) lines.push(row(q, q.def ? ` ($${q.def}$)` : ''));
    }
  }
  if (spec.numerics && spec.numerics.length) {
    lines.push('\\midrule', '\\multicolumn{6}{@{}l}{\\emph{numerical settings}} \\\\', ...spec.numerics.map((q) => row(q)));
  }
  lines.push('\\bottomrule', '\\end{tabularx}', '\\end{center}', '');
  return lines.join('\n');
}

function main() {
  const outDir = join(root, 'latex', 'generated');
  if (!existsSync(outDir)) mkdirSync(outDir, { recursive: true });
  let stale = 0;
  for (const f of readdirSync(join(root, 'params')).filter((x) => x.endsWith('.json')).sort()) {
    const spec = JSON.parse(readFileSync(join(root, 'params', f), 'utf8'));
    const out = join(outDir, `${spec.id}-params.tex`), tex = paramTable(spec);
    const old = existsSync(out) ? readFileSync(out, 'utf8') : '';
    if (old !== tex) {
      if (check) { console.error(`stale: ${out}`); stale++; } else { writeFileSync(out, tex); console.log(`wrote ${out}`); }
    }
  }
  if (stale) process.exit(1);
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) main();
