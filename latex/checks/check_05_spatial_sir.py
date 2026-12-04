"""SymPy verification of the derivations in latex/05-spatial-sir.tex (M5, spatial SIR)."""
import math
import sympy as sp

beta, gamma, Di, Ds, L = sp.symbols('beta gamma D_i D_s L', positive=True)
s, i, r, s0, sinf, c, lam, k, h, dt = sp.symbols('s i r s_0 s_infty c lambda k h Delta_t', positive=True)
R0 = beta / gamma
rr = beta * s0 - gamma                                   # growth rate at the leading edge

# 3. pointwise identity for D_s = 0: d/dt [ln s + R0 r] = 0 when s_t = -beta s i, r_t = gamma i
st_, rt_ = -beta * s * i, gamma * i
assert sp.simplify(st_ / s + R0 * rt_) == 0

# 4. nondimensionalisation: t = tau/gamma, x = l_D xi, l_D = sqrt(D_i/gamma)
lD = sp.sqrt(Di / gamma)
assert sp.simplify(beta / gamma - R0) == 0
assert sp.simplify(Di / (gamma * lD**2)) == 1            # coefficient of the i-Laplacian
assert sp.simplify(Ds / (gamma * lD**2) - Ds / Di) == 0  # delta
cst = 2 * sp.sqrt(Di * rr)
assert sp.simplify(cst / (gamma * lD) - 2 * sp.sqrt(R0 * s0 - 1)) == 0   # c~* = 2 sqrt(R0 s0 - 1)

# 6. linearisation about (s, 0, r) with Fourier mode e^{ik.x}: block-triangular symbol
J = sp.Matrix([[-beta * i - Ds * k**2, -beta * s, 0],
               [beta * i, beta * s - gamma - Di * k**2, 0],
               [0, gamma, -Ds * k**2]]).subs(i, 0)
ev = J.eigenvals()
assert ev == {-Ds * k**2: 2, beta * s - gamma - Di * k**2: 1}
kc = sp.sqrt((beta * s - gamma) / Di)
assert sp.simplify((beta * s - gamma - Di * k**2).subs(k, kc)) == 0      # band edge

# 7./8. travelling wave: leading edge i ~ e^{-lam xi}: D lam^2 - c lam + r = 0; double root at c = c*
poly = Di * lam**2 - c * lam + rr
disc = sp.discriminant(poly, lam)
assert sp.simplify(disc - (c**2 - 4 * Di * rr)) == 0
assert sp.simplify(disc.subs(c, cst)) == 0
lam_star = sp.solve(poly.subs(c, cst), lam)
assert len(lam_star) == 1 and sp.simplify(lam_star[0] - sp.sqrt(rr / Di)) == 0 and sp.simplify(lam_star[0] - cst / (2 * Di)) == 0

# 8. first integral of the wave ODE (D_s = 0): s' = beta s i/c, i' = q, q' = (-c q - (beta s - gamma) i)/D_i
q = sp.symbols('q')
S_, I_, Q_ = beta * s * i / c, q, (-c * q - (beta * s - gamma) * i) / Di
K = s + i - sp.log(s) / R0 + (Di / c) * q
dK = sp.diff(K, s) * S_ + sp.diff(K, i) * I_ + sp.diff(K, q) * Q_
assert sp.simplify(dK) == 0
# K(sinf,0,0) = K(s0,0,0)  <=>  s0 - sinf = ln(s0/sinf)/R0 (the M1 final-size relation)
assert sp.simplify((K.subs({s: sinf, i: 0, q: 0}) - K.subs({s: s0, i: 0, q: 0})) - (sinf - s0 + sp.log(s0 / sinf) / R0)) == 0
# along the wave H(s,i) = H0 - (D_i/c) i'
H = s + i - sp.log(s) / R0
assert sp.simplify(K - H - (Di / c) * q) == 0

# 8. rest state behind the front: unstable direction mu > 0 of D mu^2 + c mu + (beta sinf - gamma) = 0
mu = sp.symbols('mu')
muv = (-c + sp.sqrt(c**2 - 4 * Di * (beta * sinf - gamma))) / (2 * Di)
assert sp.simplify((Di * mu**2 + c * mu + beta * sinf - gamma).subs(mu, muv)) == 0

# 8. radial fronts: u = rho^{-(d-1)/2} v turns the radial Laplacian into v'' - (d-1)(d-3)/(4 rho^2) v
rho, d = sp.symbols('rho d', positive=True)
v = sp.Function('v')
u = rho**(-(d - 1) / 2) * v(rho)
radial = sp.diff(u, rho, 2) + (d - 1) / rho * sp.diff(u, rho)
target = rho**(-(d - 1) / 2) * (sp.diff(v(rho), rho, 2) - (d - 1) * (d - 3) / (4 * rho**2) * v(rho))
assert sp.simplify(radial - target) == 0
# eikonal: (1/(2 lam*)) d/dt ln(rho) = D/rho * (rho'/c*) since 1/(2 lam*) = D/c*
assert sp.simplify(1 / (2 * cst / (2 * Di)) - Di / cst) == 0

# 9. discrete Laplacian with zero-flux ghost cells: columns sum to zero (conservation), cosine eigenvectors
for n in (5, 8):
    A = sp.zeros(n, n)
    for j in range(n):
        for nb in (max(j - 1, 0), min(j + 1, n - 1)):
            A[j, nb] += 1
        A[j, j] -= 2
    assert all(sum(A[:, j]) == 0 for j in range(n))
    for m in range(n):
        vec = sp.Matrix([sp.cos(sp.pi * m * (j + sp.Rational(1, 2)) / n) for j in range(n)])
        lamm = -4 * sp.sin(sp.pi * m / (2 * n))**2
        assert all(abs(sp.N(x, 30)) < 1e-25 for x in (A * vec - lamm * vec))
# forward Euler on the 2-D symbol: worst mode 1 - 8 nu >= -1  <=>  nu <= 1/4
nu = sp.symbols('nu', positive=True)
assert sp.solve(sp.Eq(1 - 8 * nu, -1), nu) == [sp.Rational(1, 4)]

# 9. discrete leading-edge growth: sigma_h = r + D(2cosh(lam h) - 2)/h^2 = r + D lam^2 + D lam^4 h^2/12 + O(h^4)
sig_h = rr + Di * (2 * sp.cosh(lam * h) - 2) / h**2
assert sp.simplify(sp.series(sig_h, h, 0, 4).removeO() - (rr + Di * lam**2 + Di * lam**4 * h**2 / 12)) == 0
sig = sp.symbols('sigma', positive=True)
assert sp.simplify(sp.series(sp.log(1 + dt * sig) / dt, dt, 0, 2).removeO() - (sig - dt * sig**2 / 2)) == 0
# s_inf bias of forward Euler: ln prod(1 - dt beta i_n) = -beta sum(i_n dt) - (dt beta^2/2) sum(i_n^2 dt) + O(dt^2)
x = sp.symbols('x')
assert sp.simplify(sp.series(sp.log(1 - x), x, 0, 3).removeO() - (-x - x**2 / 2)) == 0

# numbers quoted in the note (beta = 0.5, gamma = 0.1, D_i = 1, s0 = 1)
vals = {beta: 0.5, gamma: 0.1, Di: 1, s0: 1}
assert abs(float(cst.subs(vals)) - 1.264911) < 1e-6
sv = sp.nsolve(1 - x - sp.log(1 / x) / 5, x, 0.007)
assert abs(sv - 0.0069770) < 1e-6
# wave peak by shooting (plain RK4, ODE of section 8): i_max = 0.4762
b_, g_, D_, c_ = 0.5, 0.1, 1.0, 2 * math.sqrt(0.4)
sv = float(sv)
mu_ = (-c_ + math.sqrt(c_**2 - 4 * D_ * (b_ * sv - g_))) / (2 * D_)
eps = 1e-8
y = [sv + b_ * sv * eps / (c_ * mu_), eps, mu_ * eps]
f = lambda y: [b_ * y[0] * y[1] / c_, y[2], (-c_ * y[2] - (b_ * y[0] - g_) * y[1]) / D_]
hh, imax = 0.01, 0.0
for _ in range(80000):
    k1 = f(y); k2 = f([y[j] + hh / 2 * k1[j] for j in range(3)]); k3 = f([y[j] + hh / 2 * k2[j] for j in range(3)]); k4 = f([y[j] + hh * k3[j] for j in range(3)])
    y = [y[j] + hh / 6 * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]) for j in range(3)]
    imax = max(imax, y[1])
    if y[2] < 0 and y[1] < 1e-7 * imax:
        break
assert abs(imax - 0.47617) < 2e-4, imax
assert abs(y[0] - 1) < 1e-5, y[0]          # lands on s0 = 1
print('check_05_spatial_sir: ok')
