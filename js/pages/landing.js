// Landing page: model hierarchy diagram (nodes link to the pages, show the defining equation) and table.
import { el } from '../ui/dom.js';
import { tex } from '../ui/katex.js';

export const MODELS = [
  { n: 1, id: 'sir', pdf: '01-sir.pdf', title: 'Classic SIR', pos: [2, 1, 2], ready: true,
    eq: '\\dot s = -\\beta s i,\\quad \\dot i = \\beta s i - \\gamma i',
    what: 'first integral H, peak, final size, threshold R₀s₀ = 1' },
  { n: 2, id: 'sir-vital', pdf: '02-sir-vital.pdf', title: 'SIR + vital dynamics', pos: [1, 2], ready: true,
    eq: '\\dot s = \\mu - \\beta s i - \\mu s',
    what: 'endemic equilibrium, transcritical bifurcation, Lyapunov & Dulac' },
  { n: 3, id: 'sirs', pdf: '03-sirs.pdf', title: 'SIRS', pos: [2, 2], ready: true,
    eq: '\\dot s = -\\beta s i + \\omega r',
    what: 'waning immunity, damping of the endemic spiral' },
  { n: 4, id: 'stochastic-sir', pdf: '04-stochastic-sir.pdf', title: 'Stochastic SIR', pos: [3, 2], ready: true,
    eq: '(S,I)\\xrightarrow{\\beta SI/N}(S{-}1,I{+}1)',
    what: 'Gillespie, extinction probability (1/R₀)^I₀, Kurtz limit' },
  { n: 5, id: 'spatial-sir', pdf: '05-spatial-sir.pdf', title: 'Spatial SIR', pos: [4, 2], ready: true,
    eq: 'i_t = \\beta s i - \\gamma i + D_i\\nabla^2 i',
    what: 'WebGL2 fronts, c* = 2√(D_i(βs₀ − γ)) vs. measured' },
  { n: 7, id: 'lattice', pdf: '07-lattice.pdf', title: 'Lattice model', pos: [3, 3], ready: true, optional: true,
    eq: '\\Pr(S\\to I) = 1-(1-p)^{k}',
    what: 'cellular automaton vs. mean-field map, ODE limit and pair approximation; C_SI < 1; percolation threshold' },
  { n: 6, id: 'spatial-sirs', pdf: '06-spatial-sirs.pdf', title: 'Spatial SIRS', pos: [4, 3], ready: true,
    eq: 'i_t = \\beta s i\\,\\mathbf 1_{\\{i>i_c\\}} - \\gamma i + D_i\\nabla^2 i',
    what: 'threshold i_c makes an excitable medium: spiral waves; M3 phase portrait of a clicked cell' },
];
const EDGES = [[1, 2, '+μ'], [1, 3, '+ω'], [1, 4, 'noise'], [1, 5, '+space'], [5, 6, '+ω, threshold'], [4, 7, ''], [5, 7, '']];

function buildHierarchy(host) {
  const grid = el('div.grid');
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  const nodes = new Map();
  for (const m of MODELS) {
    const tag = m.ready ? 'a.node' : 'div.node';
    const node = el(tag + (m.optional ? '.opt' : ''), m.ready ? { href: `models/${m.id}.html` } : { title: 'in progress' },
      el('div.num', { text: `M${m.n}${m.optional ? ' · optional' : ''}${m.ready ? '' : ' · in progress'}` }),
      el('h2', { text: m.title }),
      el('div.eqn', { html: tex(m.eq) }),
      el('div.what', { text: m.what }));
    if (m.ready) node.append(el('a.pdf', { href: `pdf/${m.pdf}`, target: '_blank', rel: 'noopener', text: 'PDF', onclick: (e) => e.stopPropagation() }));
    else node.style.opacity = '0.55';
    node.style.gridColumn = `${m.pos[0]} / span ${m.pos[2] || 1}`;
    node.style.gridRow = String(m.pos[1]);
    if (m.pos[2]) { node.style.justifySelf = 'center'; node.style.width = '50%'; node.style.minWidth = '260px'; }
    nodes.set(m.n, node);
    grid.append(node);
  }
  host.append(svg, grid);
  const draw = () => {
    const hb = host.getBoundingClientRect();
    svg.innerHTML = '';
    for (const [a, b, label] of EDGES) {
      const A = nodes.get(a).getBoundingClientRect(), B = nodes.get(b).getBoundingClientRect();
      const x1 = A.left + A.width / 2 - hb.left, y1 = A.bottom - hb.top, x2 = B.left + B.width / 2 - hb.left, y2 = B.top - hb.top;
      const sameRow = Math.abs(A.top - B.top) < 5;
      const path = document.createElementNS(svg.namespaceURI, 'path');
      const my = (y1 + y2) / 2;
      path.setAttribute('d', sameRow ? '' : `M${x1},${y1} C${x1},${my} ${x2},${my} ${x2},${y2 - 6}`);
      path.setAttribute('fill', 'none'); path.setAttribute('stroke', '#3b4a66'); path.setAttribute('stroke-width', '1.6');
      path.setAttribute('marker-end', 'url(#arr)');
      svg.append(path);
      if (label) {
        const t = document.createElementNS(svg.namespaceURI, 'text');
        t.setAttribute('x', (x1 + x2) / 2 + 6); t.setAttribute('y', my + 4); t.setAttribute('class', 'edge-label');
        t.textContent = label; svg.append(t);
      }
    }
    svg.insertAdjacentHTML('afterbegin', '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="#3b4a66"/></marker></defs>');
  };
  new ResizeObserver(draw).observe(host);
  draw();
}

function buildTable(host) {
  host.append(el('tr', {}, ...['', 'model', 'defining equation', 'what the page shows', 'note'].map((h) => el('th', { text: h }))));
  for (const m of [...MODELS].sort((a, b) => a.n - b.n)) {
    host.append(el('tr', {},
      el('td', { text: `M${m.n}` }),
      el('td', {}, m.ready ? el('a', { href: `models/${m.id}.html`, text: m.title }) : el('span', { text: m.title + ' (in progress)' })),
      el('td', { html: tex(m.eq) }),
      el('td', { text: m.what }),
      el('td', {}, m.ready ? el('a', { href: `pdf/${m.pdf}`, text: m.pdf }) : '')));
  }
}

for (const s of document.querySelectorAll('.m')) s.innerHTML = tex(s.textContent);
buildHierarchy(document.getElementById('hier'));
buildTable(document.getElementById('models'));
import('./landingBackground.js').then((m) => m.start(document.getElementById('bg'))).catch(() => {});
