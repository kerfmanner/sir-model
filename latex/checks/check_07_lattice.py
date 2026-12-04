"""SymPy verification of the derivations in latex/07-lattice.tex (M7, lattice SIR(S) cellular automaton)."""
import math
import sympy as sp

p, q, w, s, i, r, x, dt = sp.symbols('p q w s i r x Delta_t', positive=True)
k, l = sp.symbols('k l', integer=True, positive=True)


def F(s_, i_, r_, z_):
    """The mean-field map (s, i, r) -> (s e + w r, s (1 - e) + (1 - q) i, q i + (1 - w) r), e = (1 - p i)^z."""
    e = (1 - p * i_)**z_
    return s_ * e + w * r_, s_ * (1 - e) + (1 - q) * i_, q * i_ + (1 - w) * r_


for z in (4, 8):
    # 3. the map conserves s + i + r
    sp_, ip_, rp_ = F(s, i, r, z)
    assert sp.expand(sp_ + ip_ + rp_ - (s + i + r)) == 0
    # closure: if k ~ Bin(z, i), E (1 - p)^k = (1 - p i)^z (binomial theorem)
    Ek = sum(sp.binomial(z, j) * i**j * (1 - i)**(z - j) * (1 - p)**j for j in range(z + 1))
    assert sp.expand(Ek - (1 - p * i)**z) == 0
    # small p: 1 - (1 - p)^k = k p + O(p^2)
    assert sp.series(1 - (1 - p)**k, p, 0, 2).removeO() - k * p == 0

    # 4. small-step limit: s_{k+1} - s_k = -z p s i + w r + O(p^2)
    ds = sp.series(sp_ - s, p, 0, 2).removeO()
    assert sp.expand(ds - (-z * p * s * i + w * r)) == 0

    # 6. Jacobian in (s, i) with r = 1 - s - i: [[e - w, -d - w], [1 - e, 1 - q + d]], d = z p s (1 - p i)^(z-1)
    S2, I2 = F(s, i, 1 - s - i, z)[:2]
    J = sp.Matrix([S2, I2]).jacobian([s, i])
    e, d = (1 - p * i)**z, z * p * s * (1 - p * i)**(z - 1)
    assert sp.simplify(J - sp.Matrix([[e - w, -d - w], [1 - e, 1 - q + d]])) == sp.zeros(2, 2)
    # case table: (s, 0) with w = 0, and (1, 0) with w > 0
    J0 = J.subs(i, 0)
    assert sp.simplify(J0.subs(w, 0) - sp.Matrix([[1, -z * p * s], [0, 1 + z * p * s - q]])) == sp.zeros(2, 2)
    assert set(J0.subs(w, 0).eigenvals()) == {1, 1 + z * p * s - q}
    J1 = J0.subs(s, 1)
    assert sp.simplify(J1 - sp.Matrix([[1 - w, -z * p - w], [0, 1 + z * p - q]])) == sp.zeros(2, 2)
    assert sp.expand(J1.trace()**2 - 4 * J1.det() - (z * p - q + w)**2) == 0
    # disease-free direction: mu = 1 + z p s - q vs e^{lambda dt} = e^{z p s}(1 - q) agree to first order
    lam_dt = z * p * s + sp.log(1 - q)                        # (beta s - gamma) dt with beta = zp/dt, gamma = -ln(1-q)/dt
    diff = sp.series(sp.series(sp.exp(lam_dt) - (1 + z * p * s - q), p, 0, 2).removeO(), q, 0, 2).removeO()
    assert sp.expand(diff - (-z * p * s * q)) == 0              # the residual is second order (pq)

    # 5. endemic uniqueness: phi(x) = (1 - (1 - x)^z)/x is decreasing because 1 - (1 - x)^z is concave with value 0 at 0
    g = 1 - (1 - x)**z
    assert sp.simplify(sp.diff(g, x, 2) + z * (z - 1) * (1 - x)**(z - 2)) == 0
    phi = g / x
    num = sp.factor(sp.together(sp.diff(phi, x)) * x**2)        # sign of phi' = sign of x g' - g
    assert sp.expand(num - (x * sp.diff(g, x) - g)) == 0
    assert sp.diff(x * sp.diff(g, x) - g, x).equals(x * sp.diff(g, x, 2))   # x g' - g starts at 0 and decreases
    assert sp.limit(phi, x, 0) == z

# 5. final size of the map (w = 0): r_inf - r_0 = q sum i_k and ln(s_inf/s_0) = z sum ln(1 - p i_k) <= -z p sum i_k
assert sp.series(sp.log(1 - x), x, 0, 3).removeO() == -x - x**2 / 2      # ln(1 - x) <= -x


def map_final(p_, q_, z_, y0, tol=1e-15):
    s_, i_, r_ = y0
    while i_ > tol:
        e_ = (1 - p_ * i_)**z_
        s_, i_, r_ = s_ * e_, s_ * (1 - e_) + (1 - q_) * i_, q_ * i_ + r_
    return s_


def ode_final(R, s0, r0):
    lo_, hi_ = 0.0, s0
    for _ in range(200):
        m_ = 0.5 * (lo_ + hi_)
        lo_, hi_ = (m_, hi_) if m_ - s0 * math.exp(-R * (1 - r0 - m_)) < 0 else (lo_, m_)
    return 0.5 * (lo_ + hi_)


for p_, q_, z_ in ((0.1, 0.05, 4), (0.05, 0.05, 8), (0.035, 0.05, 4), (0.3, 0.5, 4), (0.9, 0.9, 8)):
    sm, so = map_final(p_, q_, z_, (0.99, 0.01, 0.0)), ode_final(z_ * p_ / q_, 0.99, 0.0)
    assert sm <= so, (p_, q_, z_, sm, so)
assert abs(map_final(0.1, 0.05, 4, (0.99, 0.01, 0.0)) - 2.85e-4) < 1e-6 and abs(ode_final(8, 0.99, 0) - 3.33e-4) < 1e-6
# and s_inf^map -> s_inf^ODE as p, q -> 0 at fixed R0 = zp/q
gaps = [abs(map_final(2.5 * q_ / 4, q_, 4, (0.999, 0.001, 0.0)) - ode_final(2.5, 0.999, 0.0)) for q_ in (0.05, 0.005)]
assert gaps[1] < gaps[0] / 5, gaps

# 7. transmissibility: L ~ Geom(q) on {1, 2, ...}, T = 1 - E (1 - p)^L = p / (p + q - p q)
EL = sp.summation(q * (1 - q)**(l - 1) * (1 - p)**l, (l, 1, sp.oo))
assert sp.simplify(sp.piecewise_fold(1 - EL).args[0][0] - p / (p + q - p * q)) == 0
Tc = sp.symbols('T_c', positive=True)
pc = sp.solve(sp.Eq(p / (p + q - p * q), Tc), p)
assert len(pc) == 1 and sp.simplify(pc[0] - Tc * q / (1 - Tc * (1 - q))) == 0
assert sp.simplify((Tc * q / (1 - Tc * (1 - q))).subs({Tc: sp.Rational(1, 2), q: 1}) - sp.Rational(1, 2)) == 0
# pair threshold (tree-like): (z - 1) tau/(tau + gamma) = 1 with tau = -ln(1-p)/dt, gamma = -ln(1-q)/dt
for z in (4, 8):
    pp = 1 - (1 - q)**(sp.Rational(1, z - 2))
    tau, gam = -sp.log(1 - pp) / dt, -sp.log(1 - q) / dt
    assert sp.simplify(sp.expand_log((z - 1) * tau / (tau + gam), force=True) - 1) == 0
# q = 0.05, z = 4: 0.0125 < 0.0253 < 0.0476
v = (0.05 / 4, 1 - 0.95**0.5, 0.5 * 0.05 / (1 - 0.5 * 0.95))
assert v[0] < v[1] < v[2] and abs(v[1] - 0.0253) < 1e-4 and abs(v[2] - 0.0476) < 1e-4
# Moore clustering: 12 of the 28 pairs of the 8 neighbours are themselves Moore neighbours
nb = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]
adj = sum(1 for u in range(8) for v_ in range(u + 1, 8) if max(abs(nb[u][0] - nb[v_][0]), abs(nb[u][1] - nb[v_][1])) == 1)
assert adj == 12 and sp.Rational(adj, 28) == sp.Rational(3, 7)

# 8. pair approximation with the normalised closure: the pair sums sum_B x_AB = z x_A are invariant
xS, xI, xR, SS, SI, SR, II, IR, RR, tau, gam, om, phi_, z_ = sp.symbols('x_S x_I x_R SS SI SR II IR RR tau gamma omega varphi z', positive=True)
C = lambda xac, xa, xc: xac / (z_ * xa * xc)
wS, wI, wR = SS * (1 - phi_ + phi_ * C(SI, xS, xI)), SI * (1 - phi_ + phi_ * C(II, xI, xI)), SR * (1 - phi_ + phi_ * C(IR, xR, xI))
kk = (z_ - 1) * SI / (wS + wI + wR)
SSI, ISI, ISR = kk * wS, kk * wI, kk * wR
dS, dI, dR = -tau * SI + om * xR, tau * SI - gam * xI, gam * xI - om * xR
dSS = -2 * tau * SSI + 2 * om * SR
dSI = tau * (SSI - ISI - SI) - gam * SI + om * IR
dSR = -tau * ISR + gam * SI - om * SR + om * RR
dII = 2 * tau * (ISI + SI) - 2 * gam * II
dIR = tau * ISR + gam * II - gam * IR - om * IR
dRR = 2 * gam * IR - 2 * om * RR
# deviations D_A = sum_B x_AB - z x_A obey a closed linear system (the closure gives sum_A x_ASI = (z - 1) x_SI exactly),
# so D(0) = 0 (the start x_AB = z x_A x_B) implies D = 0 for all t
DS, DI, DR = SS + SI + SR - z_ * xS, SI + II + IR - z_ * xI, SR + IR + RR - z_ * xR
assert sp.simplify(SSI + ISI + ISR - (z_ - 1) * SI) == 0
assert sp.simplify(dSS + dSI + dSR - z_ * dS - om * DR) == 0
assert sp.simplify(dSI + dII + dIR - z_ * dI + gam * DI) == 0
assert sp.simplify(dSR + dIR + dRR - z_ * dR - (gam * DI - om * DR)) == 0
# phi = 0: the closure is (z - 1)/z [AS][SI]/[S] once the pair sums hold (SS + SI + SR = z x_S)
assert sp.simplify((SSI.subs(phi_, 0) - (z_ - 1) / z_ * SS * SI / xS).subs(SR, z_ * xS - SS - SI)) == 0

# 8. mean-field limit: the chain's conditional mean is the map (E Bin(S, pi) = S pi), variance of one coordinate <= 1/(2N)
assert sp.maximum(x * (1 - x), x, sp.Interval(0, 1)) == sp.Rational(1, 4)

# 6. numbers of the SIRS preset (p = 0.1, q = 0.05, w = 0.01, z = 4): endemic point, Jacobian, multipliers
P, Q, W, Z = 0.1, 0.05, 0.01, 4
gfun = lambda i_: (1 - i_ * (1 + Q / W)) * (1 - (1 - P * i_)**Z) - Q * i_
lo_, hi_ = 1e-14, W / (W + Q) * (1 - 1e-12)
for _ in range(200):
    m_ = 0.5 * (lo_ + hi_)
    lo_, hi_ = (m_, hi_) if gfun(m_) > 0 else (lo_, m_)
ie = 0.5 * (lo_ + hi_)
se = 1 - ie * (1 + Q / W)
assert abs(ie - 0.14537) < 1e-5 and abs(se - 0.12776) < 1e-5
e_, d_ = (1 - P * ie)**Z, Z * P * se * (1 - P * ie)**(Z - 1)
tr_, det_ = (e_ - W) + (1 - Q + d_), (e_ - W) * (1 - Q + d_) - (-d_ - W) * (1 - e_)
mu = complex(tr_ / 2, math.sqrt(max(0.0, det_ - tr_**2 / 4)))
assert abs(tr_ - 1.93201) < 1e-5 and abs(det_ - 0.93544) < 1e-5 and abs(tr_**2 - 4 * det_ + 9.08e-3) < 1e-5
assert abs(abs(mu) - 0.96718) < 1e-5 and abs(2 * math.pi / math.atan2(mu.imag, mu.real) - 127.5) < 0.1
assert det_ < 1 and 1 - tr_ + det_ > 0 and 1 + tr_ + det_ > 0                       # Jury
# ODE limit endemic level i* = omega (1 - gamma/beta)/(gamma + omega)
b_, g_, o_ = Z * P, -math.log(1 - Q), -math.log(1 - W)
assert abs(o_ * (1 - g_ / b_) / (g_ + o_) - 0.14283) < 1e-5
# defaults, s0 = 0.99: ln mu = ln(1 + z p s0 - q) vs lambda = beta s0 - gamma
assert abs(math.log(1 + Z * P * 0.99 - Q) - 0.29714) < 1e-5 and abs(Z * P * 0.99 - g_ - 0.34471) < 1e-5
print('check_07_lattice: ok')
