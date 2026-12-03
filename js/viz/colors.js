// One colour code everywhere: S blue · I red-orange · R teal.
export const C = {
  S: '#4ea8ff', I: '#ff5d3d', R: '#2fc6a6', N: '#c8ccd4',
  inf: '#ff7a5c', rec: '#92d4a0', wan: '#b893ff', demo: '#c2c7d0', diff: '#93c9ff',
  traj: '#ffd166', white: '#e9eef8', text: '#97a2b6', faint: '#4b5568',
  grid: 'rgba(255,255,255,0.055)', axis: 'rgba(255,255,255,0.28)',
  ok: '#5fd39a', bad: '#ff6b6b', warn: '#f2c14e', accent: '#8ab4ff',
  stableTint: 'rgba(95,211,154,0.06)', unstableTint: 'rgba(255,107,107,0.06)',
};

export function rgba(hex, a) {
  const h = hex.replace('#', '');
  const n = parseInt(h.length === 3 ? h.split('').map((c) => c + c).join('') : h, 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

/** "Ice" ramp for |f|: slow = deep slate, fast = near-white. t ∈ [0, 1]. */
const ICE = [[0, 38, 52, 92], [0.3, 58, 104, 178], [0.6, 120, 178, 246], [0.85, 196, 226, 255], [1, 250, 252, 255]];
export function ice(t) {
  t = Math.max(0, Math.min(1, t));
  for (let k = 1; k < ICE.length; k++) {
    if (t <= ICE[k][0]) {
      const a = ICE[k - 1], b = ICE[k], w = (t - a[0]) / (b[0] - a[0]);
      return [a[1] + w * (b[1] - a[1]), a[2] + w * (b[2] - a[2]), a[3] + w * (b[3] - a[3])];
    }
  }
  return ICE[ICE.length - 1].slice(1);
}
export const iceCss = (t, a = 1) => { const [r, g, b] = ice(t); return `rgba(${r | 0},${g | 0},${b | 0},${a})`; };

/** Perceptual blend for spatial models: S deep blue, I bright orange-red, R desaturated teal. */
export const SPATIAL = { S: [18, 44, 110], I: [255, 120, 50], R: [70, 150, 140], bg: [4, 6, 12] };
