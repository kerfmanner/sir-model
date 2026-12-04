# The SIR family: epidemic models as dynamical systems

**Live site:** https://kerfmanner.github.io/sir-model/

An interactive website and a set of LaTeX notes for a university project on dynamical systems and
differential equations. Each page is one model of the SIR family. Every slider is a symbol in the
equations on that page. Every derived number (R₀, equilibria, Jacobian eigenvalues, peak, final size,
extinction probability, wave speed) is computed from a closed-form formula and shown next to the
simulation it predicts, with the relative error.

| | Model | Page | Note | Math on the page |
|---|---|---|---|---|
| M1 | Classic SIR | [`models/sir.html`](models/sir.html) | [`latex/01-sir.tex`](latex/01-sir.tex) | first integral *H*, peak, final size, threshold R₀s₀ = 1, line of non-isolated equilibria |
| M2 | SIR with vital dynamics | [`models/sir-vital.html`](models/sir-vital.html) | [`latex/02-sir-vital.tex`](latex/02-sir-vital.tex) | endemic equilibrium, transcritical bifurcation at R₀ = 1, Lyapunov function, Dulac criterion |
| M3 | SIRS | [`models/sirs.html`](models/sirs.html) | [`latex/03-sirs.tex`](latex/03-sirs.tex) | waning immunity, damping of the endemic spiral, ω → 0 limit |
| M4 | Stochastic SIR | [`models/stochastic-sir.html`](models/stochastic-sir.html) | [`latex/04-stochastic-sir.tex`](latex/04-stochastic-sir.tex) | Gillespie / τ-leap / CLE, extinction probability (1/R₀)^I₀, Kurtz N^{-1/2} scaling |
| M5 | Spatial SIR (PDE) | [`models/spatial-sir.html`](models/spatial-sir.html) | [`latex/05-spatial-sir.tex`](latex/05-spatial-sir.tex) | reaction–diffusion on the GPU, minimal front speed c* = 2√(D_i(βs₀ − γ)) vs. measured (Bramson correction), final size behind the front, ν ≤ 1/4 |
| M6 | Spatial SIRS (PDE) | [`models/spatial-sirs.html`](models/spatial-sirs.html) | [`latex/06-spatial-sirs.tex`](latex/06-spatial-sirs.tex) | transmission threshold i_c → excitable medium, persistent spiral waves; M3 phase portrait of a clicked cell with kinetic vs. diffusive velocity; threshold wave speed by shooting vs. measured; no Turing instability (Routh–Hurwitz); regime map |
| M7 | Lattice model (optional) | [`models/lattice.html`](models/lattice.html) | [`latex/07-lattice.tex`](latex/07-lattice.tex) | probabilistic cellular automaton vs. a well-mixed chain, the mean-field map, its ODE limit (β = zp/Δt, γ = −ln(1−q)/Δt) and the pair approximation; the S–I correlation C_SI < 1 explains the gap; attack-rate scan: mean-field vs. pair vs. bond-percolation threshold; immunity as site dilution |

## Run locally

No build step. Any static server works:

```sh
python -m http.server 8000      # then open http://localhost:8000/
```

Tests (Node ≥ 22) and the symbolic checks (Python 3 + SymPy):

```sh
npm ci                     # installs KaTeX, used by the tests to render the equations
npm test                   # numerics vs. closed-form results, spec ↔ equation coverage, URL round trip
python latex/checks/run_all.py
```

Browser checks (headless Chrome, with the site served on port 8000; `GPU=1` uses the hardware GPU through
ANGLE/Vulkan, `SWIFTSHADER=1` forces software GL on machines without one):

```sh
npm i --no-save puppeteer-core
CHROME=/usr/bin/google-chrome node tests/browser/check.mjs smoke       # presets × modes × tabs: errors, URL round trip
CHROME=/usr/bin/google-chrome node tests/browser/check.mjs persist     # M6 spirals after 60 s (page and landing)
CHROME=/usr/bin/google-chrome GPU=1 node tests/browser/check.mjs fps   # frames per second, with the WebGL renderer
```

LaTeX notes (TeX Live with `latexmk`):

```sh
npm run gen                                     # params/*.json → latex/generated/*-params.tex
cd latex && latexmk -pdf [0-9][0-9]-*.tex
node scripts/check-latex-logs.mjs               # no errors, no overfull boxes > 5 pt
./scripts/build-site.sh                         # assemble _site/ exactly as deployed (PDFs under /pdf/)
```

## Deployment

`git push` to `main` is enough. The workflow `.github/workflows/pages.yml` runs the tests and the
SymPy checks, compiles every note, checks the LaTeX logs, assembles `_site/` (site + `/pdf/`) and
deploys it to GitHub Pages. One-time setup: in the repository settings, set
*Pages → Build and deployment → Source* to **GitHub Actions**.

## Layout

```
index.html                 landing page: model hierarchy + table; background = live M6 spirals (js/pages/landingBackground.js)
models/<id>.html           one page per model (thin HTML shell)
params/<id>.json           single source of truth for parameters (sliders AND LaTeX tables)
js/core/                   PRNG (xoshiro128**, exact Poisson/binomial), RK4 / Dormand–Prince, roots, 2×2 eigen-analysis, statistics,
                           rd.js (CPU reaction–diffusion stepper + front tracker: the reference for the GPU kernel;
                           kinetics with ω, μ and the M6 transmission threshold)
js/models/<id>.js          model: RHS, Jacobian, equilibria, closed forms, KaTeX equations, (non)dimensional maps
js/viz/                    phase plane + windy particles, plots, eigenvalue plane, bifurcation diagram,
                           rdEngine.js (WebGL2 ping-pong RGBA32F fields, async readbacks; CPU fallback)
js/ui/                     sliders, equation panel (term ↔ slider linking), layout, URL-hash state
js/pages/                  page composition (odePage.js is shared by M1–M3; stochastic.js is M4; spatial.js is M5;
                           spirals.js is M6; lattice.js is M7)
js/workers/                Web Workers, same code as the tests (stochWorker.js: M4 ensembles; latticeWorker.js: M7 attack-rate scan)
latex/                     preamble.tex, NN-<id>.tex, generated/ (tables), checks/ (SymPy)
tests/                     node --test suites; tests/browser/check.mjs (headless Chrome: smoke, persistence, fps)
scripts/                   gen-latex-params.mjs, check-latex-logs.mjs, build-site.sh
```

## Adding a model

1. **Spec.** Write `params/<id>.json`: `params` (each with `key`, LaTeX `symbol`, `name`, `meaning` ≤ 6 words,
   `units`, `min`, `max`, `step`, `default`, `scale` = `linear` | `log`, optional `role: "ic"`), optional
   `nondim` (time rescaling, held parameters, dimensionless groups), `numerics`, and 3–5 `presets`.
2. **Model.** Write `js/models/<id>.js` (DOM-free): `rhs`, `field`, `jacobian`, `equilibria`, `nullclines`,
   `toNondim` / `fromNondim`, `equations(mode)` / `substituted(p, mode)` (wrap parameter symbols with
   `sym(key, tex)` and terms with `term(kind, keys, tex)`), `derived`, `theory`, `simulate`.
3. **Page.** Add `models/<id>.html` and `js/pages/<id>.js`. Planar ODE models only need a config for
   `mountODE` (aux plots, tooltips).
4. **Note.** `npm run gen`, then write `latex/NN-<id>.tex` with the fixed ten-section structure and
   `\input{generated/<id>-params.tex}`. Add `latex/checks/check_NN_<id>.py` for every derivation.
5. **Tests.** Add `tests/<id>.test.mjs` comparing the simulation with the closed forms. Register the model in
   `tests/spec.test.mjs` and on the landing page (`js/pages/landing.js`).

`tests/spec.test.mjs` fails if a slider has no matching symbol in the displayed equations, if a
generated table is stale, or if a spec field is missing.
