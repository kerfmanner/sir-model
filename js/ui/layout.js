// Page frame shared by all model pages: top bar, left controls, stage, bottom strip, right math column.
import { el } from './dom.js';
import { tex, render } from './katex.js';
import { apply as applyHighlights, bindEquationHover } from './linking.js';
import { fmtNum } from '../models/common.js';

export function buildLayout({ spec, hasNondim = !!spec.nondim, onMode, onShare }) {
  const modeSeg = hasNondim
    ? el('div.seg', { title: 'Switch parameterisation. The dynamics do not change; only the parameters and the time axis do.' },
      el('button', { 'data-mode': 'dim', text: 'dimensional' }), el('button', { 'data-mode': 'nondim', text: 'dimensionless' }))
    : null;
  if (modeSeg) modeSeg.addEventListener('click', (e) => { const m = e.target.dataset.mode; if (m) onMode(m); });
  const share = el('button.btn', { text: '⧉ Copy link', title: 'Copy a link that reproduces this exact configuration', onclick: onShare });
  const top = el('header.topbar', {},
    el('a.home', { href: '../index.html', text: '◂ SIR family' }),
    el('div.title', { html: `<span class="badge">M${spec.number}</span>${spec.title}<span class="sub">${spec.subtitle || ''}</span>` }),
    el('div.spacer'),
    modeSeg,
    el('a.btn', { href: `../pdf/${spec.pdf}`, target: '_blank', rel: 'noopener', text: '∫ PDF note' }),
    share);
  const left = el('aside.left'), stage = el('div.stage'), bottom = el('div.bottom'), right = el('aside.right');
  const app = el('div.app', {}, top, left, stage, bottom, right);
  document.body.append(app);
  return {
    app, top, left, stage, bottom, right, share,
    setMode(m) { if (modeSeg) for (const b of modeSeg.children) b.classList.toggle('on', b.dataset.mode === m); },
  };
}

export function card(title, extra = null, cls = '') {
  const body = el('div');
  const h = el('h3', { html: title }, extra);
  const c = el('section.card' + cls, {}, h, body);
  return { card: c, body, h };
}

/** Equation card: governing equations, initial condition, same equations with numbers substituted. */
export class EquationPanel {
  constructor(host) {
    this.gov = el('div.eq'); this.ic = el('div'); this.sub = el('div.eq');
    this.subWrap = el('div.sub', {}, el('div.tag', { text: 'with the current values' }), this.sub);
    const key = el('div.termkey', {
      html: [['inf', 'infection'], ['rec', 'recovery'], ['demo', 'birth / death'], ['wan', 'waning immunity'], ['diff', 'diffusion']]
        .map(([k, n]) => `<span><i style="background:var(--t-${k})"></i>${n}</span>`).join(''),
    });
    this.root = el('div.eqs', {}, this.gov, this.ic, this.subWrap, key);
    host.append(this.root);
    bindEquationHover(this.root);
  }
  update(gov, sub) {
    render(this.gov, gov[0], true);
    const extra = gov.slice(1);
    while (this.ic.children.length < extra.length) this.ic.append(el('div.eq'));
    while (this.ic.children.length > extra.length) this.ic.lastChild.remove();
    extra.forEach((src, k) => render(this.ic.children[k], src, false));
    render(this.sub, sub[0], true);
    if (!this._subIc) { this._subIc = el('div.eq'); this.subWrap.append(this._subIc); }
    render(this._subIc, sub[1] || '', false);
    applyHighlights();
  }
}

/** Derived-quantities list: rows {tex, value, unit, note} | {type:'heading'} | {type:'formula'} | {type:'jac', J, an}. */
export function renderDerived(host, rows) {
  const parts = [];
  for (const r of rows) {
    if (r.type === 'heading') { parts.push(`<div class="h">${r.text}</div>`); continue; }
    if (r.type === 'formula') {
      parts.push(`<div class="wide">${tex(r.tex)}${r.note ? ` <span class="note">${r.note}</span>` : ''}</div>`);
      continue;
    }
    if (r.type === 'jac') { parts.push(jacHTML(r)); continue; }
    if (r.type === 'text') { parts.push(`<div class="f">${tex(r.tex)}</div><div class="v">${r.text}</div>`); continue; }
    const v = r.value;
    parts.push(`<div class="f">${tex(r.tex)}</div><div class="v">${fmtNum(v, 4)}${r.unit ? `<small>${r.unit}</small>` : ''}</div>`);
    if (r.note) parts.push(`<div class="n">${r.note}</div>`);
  }
  const html = parts.join('');
  if (host._html !== html) { host._html = html; host.innerHTML = html; }
}

export function eigTex(an) {
  const f = (z) => (z.im === 0 ? texN(z.re) : `${texN(z.re)} ${z.im < 0 ? '-' : '+'} ${texN(Math.abs(z.im))}i`);
  if (an.l1.im !== 0) return `\\lambda_{1,2} = ${texN(an.l1.re)} \\pm ${texN(Math.abs(an.l1.im))}\\,i`;
  return `\\lambda_1 = ${f(an.l1)},\\; \\lambda_2 = ${f(an.l2)}`;
}
export function clsPill(cls) {
  const k = cls.stable === true ? 'stable' : cls.stable === false ? 'unstable' : 'neutral';
  return `<span class="cls ${k}">${cls.label}</span>`;
}
function texN(x) { return fmtNum(x, 4).replace('−', '-').replace(/e(-?\d+)/, '\\times10^{$1}'); }

export function jacHTML(r) {
  const [a, b, c, d] = r.J, an = r.an;
  const m = `${r.tex} = \\begin{bmatrix} ${texN(a)} & ${texN(b)} \\\\ ${texN(c)} & ${texN(d)} \\end{bmatrix}`;
  const inv = `\\operatorname{tr} = ${texN(an.tr)},\\; \\det = ${texN(an.det)},\\; \\Delta = ${texN(an.disc)}`;
  return `<div class="wide">${tex(m)}</div><div class="wide">${tex(inv)}</div>` +
    `<div class="wide">${tex(eigTex(an))} ${clsPill(an.cls)}</div>` + (r.note ? `<div class="n">${r.note}</div>` : '');
}

/** Theory-vs-simulation table. rows: {tex, pred, meas, err, abs?, note?, grade?, errText?}; grade overrides the colour (statistical rows), errText replaces the error column (bounds). */
export function renderTheory(host, rows) {
  const cls = (r) => {
    if (r.grade) return r.grade;
    if (!Number.isFinite(r.err)) return '';
    if (r.abs) return r.err < 1e-6 ? 'good' : r.err < 1e-3 ? 'mid' : 'bad';
    return r.err < 5e-3 ? 'good' : r.err < 5e-2 ? 'mid' : 'bad';
  };
  const body = rows.map((r) => `<tr><td>${tex(r.tex)}${r.note ? ` <span class="note">${r.note}</span>` : ''}</td>` +
    `<td>${fmtNum(r.pred, 5)}</td><td>${fmtNum(r.meas, 5)}</td>` +
    `<td class="e ${cls(r)}">${r.errText ? r.errText : r.abs ? fmtNum(r.err, 2) : Number.isFinite(r.err) ? (r.err * 100 < 0.001 ? '<0.001' : fmtNum(r.err * 100, 2)) + ' %' : '—'}</td></tr>`).join('');
  const html = `<table class="tv"><thead><tr><th>quantity</th><th>formula</th><th>simulation</th><th>error</th></tr></thead><tbody>${body}</tbody></table>`;
  if (host._html !== html) { host._html = html; host.innerHTML = html; }
}
