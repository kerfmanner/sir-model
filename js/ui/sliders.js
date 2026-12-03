// Slider panel generated from a parameter spec (params/<id>.json). Labels are the KaTeX symbols
// that appear in the equations; hovering a row highlights the symbol and its terms there.
import { el } from './dom.js';
import { tex } from './katex.js';
import { fmtNum } from '../models/common.js';
import { highlight } from './linking.js';

const RES = 1000;

export function toPos(sp, v) {
  const x = sp.scale === 'log' ? Math.log(v / sp.min) / Math.log(sp.max / sp.min) : (v - sp.min) / (sp.max - sp.min);
  return Math.round(Math.max(0, Math.min(1, x)) * RES);
}
export function fromPos(sp, pos) {
  const x = pos / RES;
  const v = sp.scale === 'log' ? sp.min * (sp.max / sp.min) ** x : sp.min + x * (sp.max - sp.min);
  return snap(sp, v);
}
/** Linear sliders snap to `step`; log sliders to 3 significant digits. */
export function snap(sp, v) {
  if (sp.scale === 'log') return Math.min(sp.max, Math.max(sp.min, Number(v.toPrecision(3))));
  const k = Math.round((v - sp.min) / sp.step);
  return Math.min(sp.max, Math.max(sp.min, Number((sp.min + k * sp.step).toPrecision(12))));
}

export class SliderPanel {
  constructor(host, { onInput }) {
    this.host = host; this.onInput = onInput; this.rows = new Map();
  }
  build(specs, values) {
    this.host.innerHTML = '';
    this.rows.clear();
    for (const sp of specs) {
      const range = el('input', { type: 'range', min: 0, max: RES, step: 1, 'aria-label': sp.name });
      const val = el('input.val', { type: 'text', spellcheck: 'false', 'aria-label': sp.name + ' value' });
      const units = sp.units && sp.units !== '1' ? ' · ' + tex(sp.units) : '';
      const row = el('div.srow', { 'data-key': sp.key, title: `${sp.name}: ${sp.meaning}` },
        el('div.lab', { html: tex(sp.symbol) }), range, val,
        el('div.cap', { html: `${sp.name}${units}` }));
      range.addEventListener('input', () => this.onInput(sp.key, fromPos(sp, +range.value)));
      val.addEventListener('change', () => {
        const x = Number(val.value.replace('−', '-'));
        if (Number.isFinite(x)) this.onInput(sp.key, Math.min(sp.max, Math.max(sp.min, x)));
        else val.value = fmtNum(this._v[sp.key], 4);
      });
      val.addEventListener('keydown', (e) => { if (e.key === 'Enter') val.blur(); });
      row.addEventListener('mouseenter', () => highlight([sp.key], true));
      row.addEventListener('mouseleave', () => highlight([sp.key], false));
      this.rows.set(sp.key, { row, range, val, sp });
      this.host.append(row);
    }
    this.set(values);
  }
  set(values) {
    this._v = values;
    for (const [k, r] of this.rows) {
      const v = values[k];
      if (v === undefined) continue;
      const pos = toPos(r.sp, v);
      if (+r.range.value !== pos) r.range.value = pos;
      r.range.style.setProperty('--pct', (pos / RES) * 100 + '%');
      if (document.activeElement !== r.val) r.val.value = fmtNum(v, 4);
    }
  }
}
