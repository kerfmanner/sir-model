"""SymPy verification of every derivation in latex/02-sir-vital.tex (M2, SIR with vital dynamics)."""
import sympy as sp

s, i, r, N, t = sp.symbols('s i r N t', real=True)
beta, gamma, mu = sp.symbols('beta gamma mu', positive=True)
R0, eps = sp.symbols('R_0 varepsilon', positive=True)

f_s = mu - beta * s * i - mu * s
f_i = beta * s * i - (gamma + mu) * i
f_r = gamma * i - mu * r

# 3. total population: N = s + i + r obeys N' = mu (1 - N)  ->  N == 1 is invariant and attracting
assert sp.simplify((f_s + f_i + f_r).subs(r, N - s - i) - mu * (1 - N)) == 0
# positivity: s' = mu > 0 on s = 0, i' = 0 on i = 0, r' = gamma i >= 0 on r = 0
assert f_s.subs(s, 0) == mu and f_i.subs(i, 0) == 0

# 4. nondimensionalisation: tau = (gamma + mu) t, R0 = beta/(gamma + mu), eps = mu/(gamma + mu)
Ts = sp.symbols('T', positive=True)  # T = gamma + mu, then gamma = (1 - eps) T, mu = eps T, beta = R0 T
nd = {beta: R0 * Ts, gamma: (1 - eps) * Ts, mu: eps * Ts}
fs_nd, fi_nd, fr_nd = (sp.simplify(f.subs(nd, simultaneous=True) / Ts) for f in (f_s, f_i, f_r))
assert sp.simplify(fs_nd - (eps * (1 - s) - R0 * s * i)) == 0, fs_nd
assert sp.simplify(fi_nd - (R0 * s - 1) * i) == 0, fi_nd
assert sp.simplify(fr_nd - ((1 - eps) * i - eps * r)) == 0, fr_nd

# 5. equilibria: DFE (1, 0) and EE (1/R0, eps (1 - 1/R0)) = (1/R0, mu (R0 - 1)/beta)
Rb = beta / (gamma + mu)
sol = sp.solve([f_s, f_i], [s, i], dict=True)
assert {(sp.simplify(d[s]), sp.simplify(d[i])) for d in sol} == {(1, 0), (sp.simplify(1 / Rb), sp.simplify(mu * (Rb - 1) / beta))}, sol
s_st, i_st = 1 / Rb, mu * (Rb - 1) / beta
assert sp.simplify(i_st - (mu / (gamma + mu)) * (1 - 1 / Rb)) == 0  # = eps (1 - 1/R0)
assert sp.simplify(sp.diff(i_st.subs(beta, R0 * (gamma + mu)), R0).subs(R0, 1) - mu / (gamma + mu)) == 0  # branch slope eps at R0 = 1
r_st = gamma * i_st / mu
assert sp.simplify(s_st + i_st + r_st - 1) == 0

# 6. Jacobian
J = sp.Matrix([f_s, f_i]).jacobian([s, i])
assert J == sp.Matrix([[-beta * i - mu, -beta * s], [beta * i, beta * s - gamma - mu]])
J0 = J.subs({s: 1, i: 0})
assert set(J0.eigenvals()) == {-mu, beta - gamma - mu}
assert sp.simplify((beta - gamma - mu) - (gamma + mu) * (Rb - 1)) == 0
Js = sp.simplify(J.subs({s: s_st, i: i_st}))
Rs = sp.symbols('R_0', positive=True)
Js_R = sp.simplify(Js.subs(beta, Rs * (gamma + mu)))
assert sp.simplify(Js_R - sp.Matrix([[-mu * Rs, -(gamma + mu)], [mu * (Rs - 1), 0]])) == sp.zeros(2, 2), Js_R
tr, det = Js_R.trace(), sp.simplify(Js_R.det())
assert sp.simplify(tr + mu * Rs) == 0 and sp.simplify(det - mu * (gamma + mu) * (Rs - 1)) == 0
disc = sp.expand(tr ** 2 - 4 * det)
assert sp.simplify(disc - (mu ** 2 * Rs ** 2 - 4 * mu * (gamma + mu) * (Rs - 1))) == 0
# nondimensional J* = J*/(gamma + mu)
Jnd = sp.simplify(Js_R.subs({gamma: (1 - eps) * Ts, mu: eps * Ts}, simultaneous=True) / Ts)
assert sp.simplify(Jnd - sp.Matrix([[-eps * Rs, -1], [eps * (Rs - 1), 0]])) == sp.zeros(2, 2), Jnd
# spiral <=> eps R0^2 < 4 (R0 - 1)
assert sp.simplify(sp.expand(Jnd.trace() ** 2 - 4 * Jnd.det()) - (eps ** 2 * Rs ** 2 - 4 * eps * (Rs - 1))) == 0
# eps -> 0: Im lambda ~ sqrt(eps (R0 - 1)), Re lambda = -eps R0/2  (period 2 pi / sqrt(eps (R0 - 1)))
lam = sp.Rational(1, 2) * (Jnd.trace() + sp.sqrt(sp.expand(Jnd.trace() ** 2 - 4 * Jnd.det())))
im_part = sp.sqrt(4 * eps * (Rs - 1) - eps ** 2 * Rs ** 2) / 2
dR = sp.symbols('delta', positive=True)  # R0 = 1 + delta > 1
assert sp.simplify(sp.limit((im_part / sp.sqrt(eps * (Rs - 1))).subs(Rs, 1 + dR), eps, 0, '+')) == 1
# period in days: 2 pi sqrt(A D), A = 1/(mu (R0 - 1)) (mean age at infection), D = 1/(gamma + mu)
A, D = 1 / (mu * (Rs - 1)), 1 / (gamma + mu)
assert sp.simplify(det - 1 / (A * D)) == 0

# 7. spiral <=> R_- < R0 < R_+,  R_pm = 2(1 pm sqrt(1 - eps))/eps;  R_- = 1 + eps/4 + O(eps^2), R_+ = 4/eps - 1 + O(eps)
x = sp.symbols('x', positive=True)
roots = sp.solve(eps * x ** 2 - 4 * (x - 1), x)
Rm, Rp = 2 * (1 - sp.sqrt(1 - eps)) / eps, 2 * (1 + sp.sqrt(1 - eps)) / eps
assert {sp.simplify(q) for q in roots} == {sp.simplify(Rm), sp.simplify(Rp)}, roots
assert sp.simplify(sp.series(Rm, eps, 0, 2).removeO() - (1 + eps / 4)) == 0
assert sp.simplify(sp.series(Rp * eps, eps, 0, 2).removeO() - (4 - eps)) == 0
# zeta = (R0/2) sqrt(eps/(R0 - 1))
zeta = -Jnd.trace() / (2 * sp.sqrt(Jnd.det()))
assert sp.simplify((zeta - Rs / 2 * sp.sqrt(eps / (Rs - 1))).subs(Rs, 1 + dR)) == 0

# 7. transcritical at R0 = 1: det J0 = -mu (gamma + mu)(R0 - 1) changes sign, EE crosses DFE
assert sp.simplify(J0.subs(beta, Rs * (gamma + mu)).det() + mu * (gamma + mu) * (Rs - 1)) == 0
assert sp.simplify(i_st.subs(beta, gamma + mu)) == 0

# 8. Lyapunov: V = s - s* ln s + i - i* ln i,  V' = -mu R0 (s - s*)^2 / s
ss, ii = sp.symbols('s^* i^*', positive=True)
V = s - ss * sp.log(s) + i - ii * sp.log(i)
fs_eq = mu - beta * s * i - mu * s
fi_eq = beta * s * i - (gamma + mu) * i
Vdot = sp.diff(V, s) * fs_eq + sp.diff(V, i) * fi_eq
Vdot = Vdot.subs({ss: s_st, ii: i_st})
assert sp.simplify(Vdot + mu * Rb * (s - s_st) ** 2 / s) == 0, sp.simplify(Vdot)

# 8. Dulac: B = 1/(s i), div(B f) = -mu/(s^2 i) < 0
div = sp.diff(f_s / (s * i), s) + sp.diff(f_i / (s * i), i)
assert sp.simplify(div + mu / (s ** 2 * i)) == 0

# 9. RK4 preserves the affine invariant N = 1: N' = mu (1 - N) is linear, so N_n - 1 = R(-mu h)^n (N_0 - 1)
h = sp.symbols('h', positive=True)
z = -mu * h
Rz = 1 + z + z ** 2 / 2 + z ** 3 / 6 + z ** 4 / 24
Nn = sp.symbols('N_n', real=True)
F = lambda y: mu * (1 - y)  # noqa: E731
k1 = F(Nn); k2 = F(Nn + h / 2 * k1); k3 = F(Nn + h / 2 * k2); k4 = F(Nn + h * k3)
N1 = Nn + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
assert sp.simplify((N1 - 1) - Rz * (Nn - 1)) == 0
print('check_02_sir_vital: ok')
