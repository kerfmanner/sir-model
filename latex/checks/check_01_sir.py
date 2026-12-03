"""SymPy verification of every derivation in latex/01-sir.tex (M1, classic SIR)."""
import sympy as sp

s, i, r, t, tau = sp.symbols('s i r t tau', real=True)
beta, gamma, R0, s0, i0 = sp.symbols('beta gamma R_0 s_0 i_0', positive=True)

f_s = -beta * s * i
f_i = beta * s * i - gamma * i
f_r = gamma * i

# 3. linear invariant: d/dt (s + i + r) = 0
assert sp.simplify(f_s + f_i + f_r) == 0

# 3. first integral H = s + i - ln(s)/R0 with R0 = beta/gamma
H = s + i - sp.log(s) / (beta / gamma)
dH = sp.diff(H, s) * f_s + sp.diff(H, i) * f_i
assert sp.simplify(dH) == 0, dH
# orbit slope di/ds = -1 + 1/(R0 s)
assert sp.simplify(f_i / f_s - (-1 + gamma / (beta * s))) == 0

# 4. nondimensionalisation: t = tau/gamma, beta = R0 gamma
sub = {beta: R0 * gamma}
assert sp.simplify(f_s.subs(sub) / gamma - (-R0 * s * i)) == 0
assert sp.simplify(f_i.subs(sub) / gamma - (R0 * s - 1) * i) == 0
assert sp.simplify(f_r.subs(sub) / gamma - i) == 0

# 5. equilibria: f = 0  <=>  i = 0
sol = sp.solve([f_s, f_i], [s, i], dict=True)
assert all(d.get(i, None) == 0 for d in sol), sol

# 6. Jacobian, on the line i = 0
J = sp.Matrix([f_s, f_i]).jacobian([s, i])
assert J == sp.Matrix([[-beta * i, -beta * s], [beta * i, beta * s - gamma]])
J0 = J.subs(i, 0)
ev = J0.eigenvals()
assert set(ev.keys()) == {0, beta * s - gamma}, ev
assert sp.simplify(J0.trace() - (beta * s - gamma)) == 0 and J0.det() == 0
# eigenvector of lambda_2 = beta s - gamma
v2 = sp.Matrix([-beta * s, beta * s - gamma])
assert sp.simplify(J0 * v2 - (beta * s - gamma) * v2) == sp.zeros(2, 1)
# at s = 1/R0: nilpotent (both eigenvalues 0, J != 0)
Jc = J0.subs(s, gamma / beta)
assert Jc ** 2 == sp.zeros(2, 2) and Jc != sp.zeros(2, 2)

# 8. peak: H conserved, at s = 1/R0
Hn = s + i - sp.log(s) / R0
i_peak = sp.solve(sp.Eq(Hn.subs({s: 1 / R0}), Hn.subs({s: s0, i: i0})), i)[0]
assert sp.simplify(i_peak - (s0 + i0 - 1 / R0 - sp.log(R0 * s0) / R0)) == 0
# second derivative of i along the orbit is negative at the peak: d2i/ds2 = -1/(R0 s^2) < 0
assert sp.simplify(sp.diff(-1 + 1 / (R0 * s), s) + 1 / (R0 * s ** 2)) == 0

# 8. final size: H(s0, i0) = H(s_inf, 0)  <=>  ln(s0/s_inf) = R0 (s0 + i0 - s_inf)
sinf = sp.symbols('s_infty', positive=True)
lhs = Hn.subs({s: s0, i: i0}) - Hn.subs({s: sinf, i: 0})
assert sp.simplify(sp.expand_log(R0 * lhs - (R0 * (s0 + i0 - sinf) - sp.log(s0 / sinf)), force=True)) == 0
# g(x) = ln(s0/x) - R0 (s0 + i0 - x) is convex with minimum at x = 1/R0
x = sp.symbols('x', positive=True)
g = sp.log(s0 / x) - R0 * (s0 + i0 - x)
assert sp.simplify(sp.diff(g, x, 2) - 1 / x ** 2) == 0
assert sp.solve(sp.diff(g, x), x) == [1 / R0]

# 7. transcritical branch of z = 1 - exp(-R0 z) at R0 = 1: z = 2 eps + O(eps^2), R0 = 1 + eps
eps, a, b = sp.symbols('epsilon a b')
z = a * eps + b * eps ** 2
res = sp.series(z - (1 - sp.exp(-(1 + eps) * z)), eps, 0, 3).removeO()
cs = sp.solve([res.coeff(eps, 2), res.coeff(eps, 3)], [a, b], dict=True)
assert any(d[a] == 2 for d in cs), cs
# stability of the fixed point z = 0 of the map: derivative = R0
assert sp.diff(1 - sp.exp(-R0 * x), x).subs(x, 0) == R0

# 8. early phase: linearisation at (s0, 0) gives i' = (beta s0 - gamma) i
assert sp.simplify(sp.diff(f_i, i).subs({i: 0, s: s0}) - (beta * s0 - gamma)) == 0

# 9. RK4 preserves the linear invariant: if 1^T f = 0 then 1^T k_j = 0 for all stages
h = sp.symbols('h', positive=True)
F = sp.Matrix([f_s, f_i, f_r])
Y = sp.Matrix([s, i, r])
def Fat(y):
    return F.subs({s: y[0], i: y[1], r: y[2]}, simultaneous=True)
k1 = Fat(Y); k2 = Fat(Y + h / 2 * k1); k3 = Fat(Y + h / 2 * k2); k4 = Fat(Y + h * k3)
inc = h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
assert sp.simplify(sum(inc)) == 0

print('check_01_sir: all assertions passed')
