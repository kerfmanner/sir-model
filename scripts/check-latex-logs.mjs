#!/usr/bin/env node
// Fail if any latex/NN-*.log reports an error or an overfull \hbox wider than 5 pt.
import { readFileSync, readdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const dir = join(dirname(fileURLToPath(import.meta.url)), '..', 'latex');
const logs = readdirSync(dir).filter((f) => /^\d\d-.*\.log$/.test(f));
let bad = 0;
if (!logs.length) { console.error('no LaTeX logs found'); process.exit(1); }
for (const f of logs) {
  const txt = readFileSync(join(dir, f), 'latin1');
  const errors = txt.split('\n').filter((l) => l.startsWith('!'));
  const over = [...txt.matchAll(/Overfull \\hbox \(([\d.]+)pt too wide\)[^\n]*/g)];
  const worst = over.reduce((m, x) => Math.max(m, +x[1]), 0);
  const tooWide = over.filter((x) => +x[1] > 5);
  console.log(`${f}: ${errors.length} errors, ${over.length} overfull boxes (max ${worst.toFixed(1)} pt)`);
  for (const e of errors) console.log('   ' + e);
  for (const o of tooWide) console.log('   ' + o[0]);
  if (errors.length || tooWide.length) bad++;
}
process.exit(bad ? 1 : 0);
