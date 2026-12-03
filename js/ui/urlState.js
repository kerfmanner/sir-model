// URL-hash state: every parameter, numerical setting and view toggle, encoded so that a pasted
// link reproduces the exact configuration (numbers use the shortest round-trip representation).

/** Flat object → "a=1&b=x". Numbers via String(x) (exact round trip for IEEE doubles). */
export function encodeState(obj) {
  const parts = [];
  for (const [k, v] of Object.entries(obj)) {
    if (v === undefined || v === null) continue;
    let s;
    if (typeof v === 'boolean') s = v ? '1' : '0';
    else if (Array.isArray(v)) s = v.join(',');
    else s = String(v);
    parts.push(encodeURIComponent(k) + '=' + encodeURIComponent(s).replace(/%2C/g, ','));
  }
  return parts.join('&');
}

/**
 * "a=1&b=x" → object, typed by `schema` ({key: 'number' | 'string' | 'bool' | 'list'}).
 * Unknown keys and malformed numbers are dropped.
 */
export function decodeState(hash, schema) {
  const out = {};
  const h = hash.replace(/^#/, '');
  if (!h) return out;
  for (const part of h.split('&')) {
    const eq = part.indexOf('=');
    if (eq < 0) continue;
    const k = decodeURIComponent(part.slice(0, eq)), raw = decodeURIComponent(part.slice(eq + 1));
    const type = schema[k];
    if (!type) continue;
    if (type === 'number') { const x = Number(raw); if (raw !== '' && Number.isFinite(x)) out[k] = x; }
    else if (type === 'bool') out[k] = raw === '1' || raw === 'true';
    else if (type === 'list') out[k] = raw ? raw.split(',') : [];
    else out[k] = raw;
  }
  return out;
}

/** Write the hash without adding a history entry (debounced by the caller). */
export function writeHash(obj) {
  const h = '#' + encodeState(obj);
  if (location.hash !== h) history.replaceState(null, '', h);
}
