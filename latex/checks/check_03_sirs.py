"""SymPy verification of every derivation in latex/03-sirs.tex (M3, SIRS with optional vital dynamics)."""
import sympy as sp

s, i, r, N = sp.symbols('s i r N', real=True)
beta, gamma, omega = sp.symbols('beta gamma omega', positive=True)
mu = sp.symbols('mu', nonnegative=True)
R0, eps, w, Ts = sp.symbols('R_0 varepsilon omegahat T', positive=True)

f_s3 = mu - beta * s * i - mu * s + omega * r
f_i3 = beta * s * i - (gamma + mu) * i
f_r3 = gamma * i - (omega + mu) * r

# 3. N' = mu (1 - N); with N = 1 the planar field
assert sp.simplify((f_s3 + f_i3 + f_r3).subs(r, N - s - i) - mu * (1 - N)) == 0
f_s = sp.expand(f_s3.subs(r, 1 - s - i))
f_i = f_i3
assert sp.simplify(f_s - (mu * (1 - s) - beta * s * i + omega * (1 - s - i))) == 0
# positivity on the boundary of the simplex
assert sp.simplify(f_s.subs(s, 0) - (mu + omega * (1 - i))) == 0 and f_i.subs(i, 0) == 0
assert sp.simplify(f_r3.subs(r, 0) - gamma * i) == 0

# 4. nondimensionalisation tau = (gamma + mu) t
nd = {beta: R0 * Ts, gamma: (1 - eps) * Ts, mu: eps * Ts, omega: w * Ts}
fs_nd, fi_nd, fr_nd = (sp.simplify(f.subs(nd, simultaneous=True) / Ts) for f in (f_s3, f_i3, f_r3))
assert sp.simplify(fs_nd - (eps * (1 - s) - R0 * s * i + w * r)) == 0, fs_nd
assert sp.simplify(fi_nd - (R0 * s - 1) * i) == 0
assert sp.simplify(fr_nd - ((1 - eps) * i - w * r - eps * r)) == 0

# 5. equilibria
Rb = beta / (gamma + mu)
s_st = 1 / Rb
i_st = (omega + mu) * (1 - 1 / Rb) / (omega + mu + gamma)
r_st = gamma * i_st / (omega + mu)
assert sp.simplify(f_s.subs({s: s_st, i: i_st})) == 0 and sp.simplify(f_i.subs({s: s_st, i: i_st})) == 0
assert sp.simplify(f_r3.subs({i: i_st, r: r_st})) == 0 and sp.simplify(s_st + i_st + r_st - 1) == 0
sol = sp.solve([f_s, f_i], [s, i], dict=True)
assert len(sol) == 2 and any(sp.simplify(d[s] - 1) == 0 and d[i] == 0 for d in sol)
# nondimensional forms: i* = (w + eps)(1 - 1/R0)/(1 + w), r* = (1 - eps) i*/(w + eps)
assert sp.simplify(i_st.subs(nd, simultaneous=True) - (w + eps) * (1 - 1 / R0) / (1 + w)) == 0
assert sp.simplify(r_st.subs(nd, simultaneous=True) - (1 - eps) * i_st.subs(nd, simultaneous=True) / (w + eps)) == 0
# i* increases with omega towards 1 - 1/R0 (mu = 0)
i0st = i_st.subs(mu, 0)
assert sp.simplify(sp.diff(i0st, omega) - gamma * (1 - gamma / beta) / (omega + gamma) ** 2) == 0
assert sp.limit(i0st, omega, sp.oo) == 1 - gamma / beta

# 6. Jacobians
J = sp.Matrix([f_s, f_i]).jacobian([s, i])
assert sp.simplify(J - sp.Matrix([[-mu - beta * i - omega, -beta * s - omega], [beta * i, beta * s - gamma - mu]])) == sp.zeros(2, 2)
J0 = J.subs({s: 1, i: 0})
assert set(J0.eigenvals()) == {-(mu + omega), beta - gamma - mu}
Js = sp.simplify(J.subs({s: s_st, i: i_st}))
bi = beta * i_st
assert sp.simplify(Js - sp.Matrix([[-(mu + omega + bi), -(gamma + mu + omega)], [bi, 0]])) == sp.zeros(2, 2)
tr, det = sp.simplify(Js.trace()), sp.simplify(Js.det())
assert sp.simplify(tr + mu + omega + bi) == 0 and sp.simplify(det - bi * (gamma + mu + omega)) == 0
# mu = 0 closed forms
assert sp.simplify(tr.subs(mu, 0) + omega * (omega + beta) / (omega + gamma)) == 0
assert sp.simplify(det.subs(mu, 0) - omega * (beta - gamma)) == 0
# nondimensional J*
Jnd = sp.simplify(Js.subs(nd, simultaneous=True) / Ts)
ind = (w + eps) * (1 - 1 / R0) / (1 + w)
assert sp.simplify(Jnd - sp.Matrix([[-(eps + w + R0 * ind), -(1 + w)], [R0 * ind, 0]])) == sp.zeros(2, 2)
assert sp.simplify(Jnd.trace().subs(eps, 0) + w * (w + R0) / (1 + w)) == 0
assert sp.simplify(Jnd.det().subs(eps, 0) - w * (R0 - 1)) == 0

# 6. omega -> 0 (mu = 0): EE -> (1/R0, 0), J* -> nilpotent [[0, -gamma], [0, 0]]
Jlim = Js.subs(mu, 0).applyfunc(lambda e: sp.limit(e, omega, 0))
assert Jlim == sp.Matrix([[0, -gamma], [0, 0]]) and Jlim ** 2 == sp.zeros(2, 2)

# 8. damping ratio zeta = -tr/(2 sqrt(det)) ~ beta/(2 gamma) sqrt(omega/(beta - gamma)) as omega -> 0 (mu = 0)
d = sp.symbols('d', positive=True)  # beta = gamma + d > gamma
zeta = (-tr / (2 * sp.sqrt(det))).subs(mu, 0).subs(beta, gamma + d)
asym = ((gamma + d) / (2 * gamma)) * sp.sqrt(omega / d)
assert sp.limit(sp.simplify(zeta / asym), omega, 0, "+") == 1
# period 2 pi / Im lambda ~ 2 pi / sqrt(omega (beta - gamma)): Im lambda^2 = det - tr^2/4, tr^2 = O(omega^2)
im2 = (det - tr ** 2 / 4).subs(mu, 0).subs(beta, gamma + d)
assert sp.limit(sp.simplify(im2 / (omega * d)), omega, 0, "+") == 1
# node for large omega (mu = 0): Delta = tr^2 - 4 det > 0 eventually
Dl = sp.limit(sp.simplify((tr ** 2 - 4 * det).subs(mu, 0) / omega ** 2), omega, sp.oo)
assert Dl == 1

# 7. transcritical at R0 = 1: i* = 0 and det J0 = 0 there, det J0 < 0 for R0 > 1
assert sp.simplify(i_st.subs(beta, gamma + mu)) == 0
assert sp.simplify(J0.det() + (mu + omega) * (beta - gamma - mu)) == 0

# 8. Dulac: B = 1/i, div(B f) = -beta - (mu + omega)/i < 0
div = sp.diff(f_s / i, s) + sp.diff(f_i / i, i)
assert sp.simplify(div + beta + (mu + omega) / i) == 0

# 8. omega -> 0, mu = 0 recovers M1 exactly
assert sp.simplify(f_s.subs({omega: 0, mu: 0}) + beta * s * i) == 0
assert sp.simplify(f_i.subs({mu: 0}) - (beta * s - gamma) * i) == 0
# 3./8. M1's first integral H = s + i - ln(s)/(beta/gamma) drifts at rate omega r (1 - gamma/(beta s))  (mu = 0)
H = s + i - sp.log(s) * gamma / beta
Hdot = (sp.diff(H, s) * f_s3 + sp.diff(H, i) * f_i3).subs(mu, 0)
assert sp.simplify(Hdot - omega * r * (1 - gamma / (beta * s))) == 0

# 5. s-nullcline: i = (eps + w)(1 - s)/(R0 s + w)  (dimensionless, r = 1 - s - i)
fs_nd2 = fs_nd.subs(r, 1 - s - i)
assert sp.simplify(sp.solve(fs_nd2, i)[0] - (eps + w) * (1 - s) / (R0 * s + w)) == 0

# 8. omega -> oo (mu = 0): SIS limit, i* -> 1 - 1/R0, r* -> 0
assert sp.limit(r_st.subs(mu, 0), omega, sp.oo) == 0
print('check_03_sirs: ok')
