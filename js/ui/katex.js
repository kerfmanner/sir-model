// KaTeX from the CDN, with \htmlClass enabled (used for term ↔ slider linking).
import katex from 'https://cdn.jsdelivr.net/npm/katex@0.19.1/dist/katex.mjs';
import { MACROS } from './texMacros.js';

const OPTS = { trust: true, strict: false, throwOnError: false, output: 'html', macros: MACROS };
const cache = new Map();

/** TeX → HTML string (memoised). */
export function tex(src, display = false) {
  const key = (display ? 'D' : 'I') + src;
  let html = cache.get(key);
  if (html === undefined) {
    html = katex.renderToString(src, { ...OPTS, displayMode: display });
    if (cache.size > 4000) cache.clear();
    cache.set(key, html);
  }
  return html;
}

/** Render into an element, skipping the DOM write when the source did not change. */
export function render(el, src, display = false) {
  if (el._tex === src) return;
  el._tex = src;
  el.innerHTML = tex(src, display);
}
