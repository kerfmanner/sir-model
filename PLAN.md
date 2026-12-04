# Plan

Goal: every visual on the site is a picture of one mathematical object of the SIR family
(vector field, first integral, equilibrium, eigenvalue, travelling-wave speed, …), and every number
shown is computed from a closed-form formula and compared live with the simulation.

## Architecture (no build step)

| Layer | Path | Notes |
|---|---|---|
| Parameter specs (single source of truth) | `params/<id>.json` | sliders **and** LaTeX tables generated from it |
| Numerics (DOM-free, tested in Node) | `js/core/` | PRNG, RK4/RK45, roots, 2×2 linear algebra, Gillespie/τ-leap/Euler–Maruyama, RD stepper, statistics |
| Models (DOM-free) | `js/models/<id>.js` | RHS, Jacobian, equilibria, closed forms, KaTeX strings, (non)dimensional maps |
| Visual components | `js/viz/` | phase plane + windy particles, plots, eigenvalue plane, bifurcation diagram, WebGL grid |
| UI | `js/ui/` | slider panel, equation panel (term ↔ slider linking), derived box, transport, URL hash |
| Pages | `models/<id>.html` + `js/pages/<id>.js` | composition only |
| Notes | `latex/NN-<id>.tex` | shared `preamble.tex`, generated tables in `latex/generated/`, SymPy checks in `latex/checks/` |
| Tests | `tests/*.test.mjs` | `node --test`, numerics vs closed forms |
| CI | `.github/workflows/pages.yml` | tests → SymPy → LaTeX → assemble `_site/` (+`/pdf/`) → Pages |

Shared conventions: colours S blue / I red-orange / R teal; infection terms red, recovery green-grey,
demography neutral, waning purple. All randomness through a seeded PRNG. State encoded in the URL hash.

## Order (each model complete before the next)

1. Core numerics + tests.
2. **M1 Classic SIR** end to end: spec → model → page (phase plane, time series, λ-plane, final-size
   curve, equation panel, derived box, theory-vs-simulation) → tests → LaTeX → CI deploy.
3. M2 SIR with vital dynamics (transcritical bifurcation, Lyapunov, Dulac).
4. M3 SIRS (waning immunity, damping vs ω).
5. M4 Stochastic SIR (Gillespie / τ-leap / CLE in a Web Worker, extinction probability, Kurtz scaling).
6. M5 Spatial SIR (WebGL2 reaction–diffusion, front speed vs c\*).
7. M6 Spatial SIRS (spiral waves, single-cell phase portrait).
8. M7 Lattice model (optional), landing page polish, final verification report.

## Verification

Automated (`npm test`): conservation drift, first-integral drift, peak/final size vs formulas,
endemic equilibria, FD-Jacobian eigenvalues vs closed form, oscillation period, branch exchange at R₀ = 1,
extinction probability vs (1/R₀)^{I₀}, N^{-1/2} fluctuation slope, front speed vs c\*, spec ↔ equation
symbol coverage, URL round trip, generated LaTeX up to date.
Browser (`tests/browser/check.mjs`, puppeteer-core, run by hand, not in CI): `smoke` (every preset × mode × aux
tab: no console or KaTeX errors, URL hash round trip), `persist` (M6 spirals still moving after 60 s of wall clock,
page and landing background), `fps` (animation frame rate per page with the WebGL renderer it ran on;
meaningful only on a hardware GPU, `GPU=1`).
