// Term ↔ slider linking. Parameter symbols in equations carry class "sym sym-<key>", terms carry
// "term term-<kind> uses-<key>…", slider rows carry data-key="<key>". Highlighting is by key, so it
// works across the governing equations, the substituted equations and the slider panel at once.

const active = new Map();   // key → count of active highlight sources

export function highlight(keys, on) {
  for (const k of keys) {
    const n = (active.get(k) || 0) + (on ? 1 : -1);
    if (n <= 0) active.delete(k); else active.set(k, n);
  }
  apply();
}

/** Re-apply after any re-render of equations (KaTeX replaces the nodes). */
export function apply() {
  document.querySelectorAll('.hl').forEach((e) => {
    const keep = [...active.keys()].some((k) => e.classList.contains('sym-' + k) || e.classList.contains('uses-' + k) || e.dataset.key === k);
    if (!keep) e.classList.remove('hl');
  });
  for (const k of active.keys()) {
    document.querySelectorAll(`.sym-${k}, .uses-${k}, .srow[data-key="${k}"]`).forEach((e) => e.classList.add('hl'));
  }
}

/** Hovering a term or symbol inside `root` highlights the matching sliders (and the term itself). */
export function bindEquationHover(root) {
  let cur = [];
  root.addEventListener('mouseover', (e) => {
    const t = e.target.closest('.term, .sym');
    const keys = [];
    if (t) {
      for (const c of t.classList) {
        if (c.startsWith('uses-')) keys.push(c.slice(5));
        if (c.startsWith('sym-')) keys.push(c.slice(4));
      }
      // a symbol inside a term: also light up the enclosing term's keys
      const outer = t.parentElement && t.parentElement.closest('.term');
      if (outer) for (const c of outer.classList) if (c.startsWith('uses-')) keys.push(c.slice(5));
    }
    const uniq = [...new Set(keys)];
    if (uniq.join() === cur.join()) return;
    if (cur.length) highlight(cur, false);
    cur = uniq;
    if (cur.length) highlight(cur, true);
  });
  root.addEventListener('mouseleave', () => { if (cur.length) highlight(cur, false); cur = []; });
}
