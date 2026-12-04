"""SymPy verification of the derivations in latex/06-spatial-sirs.tex (M6, spatial SIRS with a transmission threshold)."""
import math
import sympy as sp

beta, gamma, omega, Di, Ds = sp.symbols('beta gamma omega D_i D_s', positive=True)
s, i, r, s0, sinf, c, K, lam, kap, mu, ic, xi, t = sp.symbols('s i r s_0 s_infty c K lambda kappa mu i_c xi t', positive=True)
th = sp.symbols('theta')                                 # value of the indicator 1{i > i_c}: 0 or 1
R0 = beta / gamma

# 3. the reaction terms sum to zero whatever the indicator (total mass); positivity on the faces of the orthant
fs, fi, fr = -beta * s * i * th + omega * r, beta * s * i * th - gamma * i, gamma * i - omega * r
assert sp.simplify(fs + fi + fr) == 0
assert fs.subs(s, 0) == omega * r and fi.subs(i, 0) == 0 and fr.subs(r, 0) == gamma * i
# local total n = s + i + r obeys n_t = D_s lap n + (D_i - D_s) lap i: conserved pointwise only when D_s = D_i
assert sp.simplify((Ds * sp.Symbol('Ls') + Di * sp.Symbol('Li') + Ds * sp.Symbol('Lr'))
                   - (Ds * (sp.Symbol('Ls') + sp.Symbol('Li') + sp.Symbol('Lr')) + (Di - Ds) * sp.Symbol('Li'))) == 0

# 4. nondimensionalisation: t = tau/gamma, x = l_D xi, l_D = sqrt(D_i/gamma)
lD = sp.sqrt(Di / gamma)
assert sp.simplify(Di / (gamma * lD**2)) == 1 and sp.simplify(Ds / (gamma * lD**2) - Ds / Di) == 0
cst = 2 * sp.sqrt(Di * (beta * s0 - gamma))
assert sp.simplify(cst / (gamma * lD) - 2 * sp.sqrt(R0 * s0 - 1)) == 0
assert sp.simplify(omega / gamma * gamma - omega) == 0   # w = omega/gamma: the waning term becomes w r

# 5. equilibria. Endemic: (1/R0, omega(1 - 1/R0)/(gamma + omega), gamma i*/omega), on s + i + r = 1
ss, ii = 1 / R0, omega * (1 - 1 / R0) / (gamma + omega)
rr = gamma * ii / omega
sub = {s: ss, i: ii, r: rr, th: 1}
assert all(sp.simplify(f.subs(sub)) == 0 for f in (fs, fi, fr)) and sp.simplify(ss + ii + rr - 1) == 0
# with the indicator off the only uniform rest state on s + i + r = 1 is (1, 0, 0)
su, iu = sp.symbols('s_u i_u')                          # unrestricted sign, so i = 0 is admitted
assert sp.solve([f.subs({th: 0, r: 1 - s - i}).subs({s: su, i: iu}) for f in (fs, fi)], [su, iu], dict=True) == [{su: 1, iu: 0}]
# disease-free state in (s, i), r = 1 - s - i: with the threshold J = [[-omega, -omega], [0, -gamma]]; without, i grows at beta - gamma
Jd = sp.Matrix([fs, fi]).subs(r, 1 - s - i).jacobian([s, i]).subs({s: 1, i: 0})
assert Jd.subs(th, 0) == sp.Matrix([[-omega, -omega], [0, -gamma]])
assert sp.simplify(Jd.subs(th, 1)[1, 1] - (beta - gamma)) == 0
# case table (one cell, r = 1 - s - i): disease-free without threshold, and the endemic state with a = beta i*
assert sp.simplify(Jd.subs(th, 1) - sp.Matrix([[-omega, -beta - omega], [0, beta - gamma]])) == sp.zeros(2, 2)
assert sp.simplify(Jd.subs(th, 1).det() + omega * (beta - gamma)) == 0
assert sp.simplify(Jd.subs(th, 0).trace() + gamma + omega) == 0 and sp.simplify(Jd.subs(th, 0).det() - gamma * omega) == 0
Je = sp.Matrix([fs, fi]).subs(r, 1 - s - i).jacobian([s, i]).subs({s: ss, i: ii, th: 1})
ae = beta * ii
assert sp.simplify(Je - sp.Matrix([[-ae - omega, -gamma - omega], [ae, 0]])) == sp.zeros(2, 2)
assert sp.simplify(Je.trace() + ae + omega) == 0 and sp.simplify(Je.det() - ae * (gamma + omega)) == 0

# 6. Fourier symbol at the endemic state, K = |k|^2: with a = beta i* the Routh-Hurwitz quantities are positive polynomials
a = sp.symbols('a', positive=True)
assert sp.simplify(beta * ii - omega * (beta - gamma) / (gamma + omega)) == 0      # a > 0 iff R0 > 1
J3 = sp.Matrix([fs, fi, fr]).jacobian([s, i, r]).subs(sub)
Jk = J3 - K * sp.diag(Ds, Di, Ds)
charp = sp.expand((lam * sp.eye(3) - Jk).det())
Ja = sp.Matrix([[-a - Ds * K, -gamma, omega], [a, -Di * K, 0], [0, gamma, -omega - Ds * K]])
charp_a = sp.expand((lam * sp.eye(3) - Ja).det())
assert sp.simplify(charp - charp_a.subs(a, beta * ii)) == 0
a0, a1, a2, a3 = sp.Poly(charp_a, lam).all_coeffs()
assert a0 == 1
for e in (a1, a2, a3, sp.expand(a1 * a2 - a3)):
    assert all(cf > 0 for _, cf in sp.Poly(e, a, gamma, omega, Di, Ds, K).terms())
assert sp.expand(a3 - K * (Di * a * omega + Ds * a * gamma + Ds * Di * K * (a + omega) + Di * Ds**2 * K**2)) == 0
# k = 0: (1, 1, 1) J3 = 0 (zero mode: total mass) and the rest is the M3 focus, lambda^2 + (a + omega) lambda + a(gamma + omega)
assert sp.simplify(sp.Matrix([[1, 1, 1]]) * J3) == sp.zeros(1, 3)
assert sp.expand(charp_a.subs(K, 0) - lam * (lam**2 + (a + omega) * lam + a * (gamma + omega))) == 0

# 8. ahead of the cut-off point (indicator off): i = i_c e^{-kappa xi}, r = A e^{-kappa xi}, s = s0 + omega A/(c kappa) e^{-kappa xi}
A = gamma * ic / (c * kap + omega)
I_, R_, S_ = ic * sp.exp(-kap * xi), A * sp.exp(-kap * xi), s0 + omega * A / (c * kap) * sp.exp(-kap * xi)
kap_root = (c + sp.sqrt(c**2 + 4 * Di * gamma)) / (2 * Di)
ode_s = -c * sp.diff(S_, xi) - omega * R_                                  # s_t = omega r, s_t = -c s'
ode_i = -c * sp.diff(I_, xi) - (Di * sp.diff(I_, xi, 2) - gamma * I_)       # i_t = D_i i'' - gamma i
ode_r = -c * sp.diff(R_, xi) - (gamma * I_ - omega * R_)                     # r_t = gamma i - omega r
assert sp.simplify(ode_s) == 0 and sp.simplify(ode_r) == 0
assert sp.simplify(ode_i.subs(kap, kap_root)) == 0
assert sp.simplify((Di * kap**2 - c * kap - gamma).subs(kap, kap_root)) == 0
# both D kappa^2 - c kappa - gamma and D mu^2 + c mu - gamma have roots of product -gamma/D < 0: one positive root each
z = sp.symbols('z')                                      # unrestricted sign: both roots
assert sp.simplify(sp.prod(sp.solve(Di * z**2 - c * z - gamma, z)) + gamma / Di) == 0
assert sp.simplify(sp.prod(sp.solve(Di * z**2 + c * z - gamma, z)) + gamma / Di) == 0

# 8. refractory time and tail: r = (1 - s_inf) e^{-omega t}, s = 1 - r reaches 1/R0 at T_ref
Tref = sp.log((1 - sinf) / (1 - 1 / R0)) / omega
assert sp.simplify((1 - (1 - sinf) * sp.exp(-omega * Tref)) - 1 / R0) == 0
integral = sp.integrate(gamma - beta * (1 - (1 - sinf) * sp.exp(-omega * t)), (t, 0, Tref))
closed = (gamma * (1 - R0 * sinf) - (beta - gamma) * sp.log((1 - sinf) / (1 - 1 / R0))) / omega
assert sp.simplify(sp.expand_log(integral - closed, force=True)) == 0

# 8. Brunet-Derrida: v(g) = (rho + D g^2)/g, g* = sqrt(rho/D); pi^2 g*^2 v''(g*)/2 = pi^2 D g*
g, rho = sp.symbols('g rho', positive=True)
v = (rho + Di * g**2) / g
gs = sp.sqrt(rho / Di)
assert sp.simplify(sp.diff(v, g).subs(g, gs)) == 0 and sp.simplify(v.subs(g, gs) - 2 * sp.sqrt(Di * rho)) == 0
assert sp.simplify(sp.pi**2 * gs**2 * sp.diff(v, g, 2).subs(g, gs) / 2 - sp.pi**2 * Di * gs) == 0

# numbers quoted in the note (defaults beta = 0.2, gamma = 0.1, omega = 0.005, D_i = 1, i_c = 0.01, s0 = 1)
b_, g_, w_, D_, ic_ = 0.2, 0.1, 0.005, 1.0, 0.01
vals = {beta: b_, gamma: g_, omega: w_, Di: D_, s0: 1}
assert abs(float(cst.subs(vals)) - 0.632456) < 1e-6
x = sp.symbols('x')
si_ = float(sp.nsolve(1 - x - sp.log(1 / x) / 2, x, 0.2))
assert abs(si_ - 0.203188) < 1e-6
assert abs(float(Tref.subs(vals).subs(sinf, si_)) - 93.2) < 0.05
assert abs(float(ii.subs(vals)) - 0.0238095) < 1e-7
a_ = float((beta * ii).subs(vals))
assert abs(2 * math.pi / math.sqrt(a_ * (g_ + w_) - (a_ + w_)**2 / 4) - 287.9) < 0.05         # single-cell period
imax_m1 = 1 - (1 + math.log(2)) / 2
ratio = imax_m1 * math.exp(-float(closed.subs(vals).subs(sinf, si_))) / ic_
assert abs(ratio - 1.195) < 5e-4, ratio
cbd = 2 * math.sqrt(D_ * (b_ - g_)) - math.pi**2 * D_ * math.sqrt((b_ - g_) / D_) / math.log(ic_)**2
assert abs(cbd - 0.4853) < 1e-4


def shoot(c_, b_=b_, g_=g_, w_=w_, D_=D_, ic_=ic_, s0_=1.0):
    """Integrate the wave ODE from the cut-off point toward xi -> -infinity (plain RK4, switch located in the step).
    Returns -1 if i turns negative, +1 if i grows again (or blows up), 0 if the pulse decays."""
    lamst = math.sqrt((b_ * s0_ - g_) / D_)
    kp = (c_ + math.sqrt(c_ * c_ + 4 * D_ * g_)) / (2 * D_)
    A_ = g_ * ic_ / (c_ * kp + w_)
    y = [s0_ + w_ * A_ / (c_ * kp), ic_, -kp * ic_, A_]
    h, state = 0.02 / lamst, {'th': 1}

    def f(Y):
        t_ = state['th']
        return [-(b_ * Y[0] * Y[1] * t_ - w_ * Y[3]) / c_, -Y[2], (c_ * Y[2] + (b_ * Y[0] * t_ - g_) * Y[1]) / D_, -(w_ * Y[3] - g_ * Y[1]) / c_]

    def rk4(Y, dh):
        k1 = f(Y); k2 = f([Y[j] + dh / 2 * k1[j] for j in range(4)])
        k3 = f([Y[j] + dh / 2 * k2[j] for j in range(4)]); k4 = f([Y[j] + dh * k3[j] for j in range(4)])
        return [Y[j] + dh / 6 * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]) for j in range(4)]

    peaked = False
    for _ in range(int(400 / (lamst * h))):
        y1 = rk4(y, h)
        if (y1[1] <= ic_) if state['th'] == 1 else (y1[1] > ic_):
            fr = min(1.0, max(0.0, (y[1] - ic_) / (y[1] - y1[1])))
            y = rk4(y, fr * h); state['th'] = 1 - state['th']; y1 = rk4(y, (1 - fr) * h)
        y = y1
        peaked = peaked or y[2] > 0
        if y[1] < 0:
            return -1
        if (peaked and y[2] < 0) or y[1] > 2:
            return 1
        if peaked and y[1] < 1e-9 * ic_:
            return 0
    return 1


# the fast pulse: no sign change from c* down to 0.45, a sign change by 0.43; bisection gives c_{i_c}
assert all(shoot(cc) >= 0 for cc in (0.62, 0.58, 0.54, 0.50, 0.47, 0.45)) and shoot(0.43) < 0
lo_, hi_ = 0.43, 0.45
for _ in range(30):
    m_ = 0.5 * (lo_ + hi_)
    lo_, hi_ = (m_, hi_) if shoot(m_) < 0 else (lo_, m_)
assert abs(0.5 * (lo_ + hi_) - 0.4414886) < 1e-6, 0.5 * (lo_ + hi_)
# 9. discrete sub-threshold step: i' = (1 - 4 nu - gamma dt) i + nu * (sum of 4 neighbours); weights sum to 1 - gamma dt
nu_, gdt = sp.symbols('nu gdt', nonnegative=True)
assert sp.simplify((1 - 4 * nu_ - gdt) + 4 * nu_ - (1 - gdt)) == 0
assert abs(4 * 1.0 * (1 / 6) / (500 / 256)**2 + 0.1 / 6 - 0.191) < 1e-3          # defaults: 4 nu_i + gamma dt
print('check_06_spatial_sirs: ok')
