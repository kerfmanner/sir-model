"""SymPy verification of the derivations in latex/04-stochastic-sir.tex (M4, stochastic SIR)."""
import sympy as sp
import mpmath as mp

S, I, N, x, R, h = sp.symbols('S I N x R h', positive=True)
beta, gamma = sp.symbols('beta gamma', positive=True)
a1, a2 = beta * S * I / N, gamma * I

# 2./3. transitions conserve N; drift of the chain = N × ODE right-hand side in s = S/N, i = I/N
nu = [sp.Matrix([-1, 1]), sp.Matrix([0, -1])]          # (S, I) jumps of infection, recovery
drift = nu[0] * a1 + nu[1] * a2
s, i = sp.symbols('s i', positive=True)
ode = sp.Matrix([-beta * s * i, beta * s * i - gamma * i])
assert sp.simplify(drift.subs({S: N * s, I: N * i}) - N * ode) == sp.zeros(2, 1)

# 4. embedded jump chain depends on R0 = beta/gamma and s only (time-scale free)
R0 = sp.symbols('R_0', positive=True)
p_inf = sp.simplify((a1 / (a1 + a2)).subs(beta, R0 * gamma))
assert sp.simplify(p_inf - R0 * S / (R0 * S + N)) == 0

# 6. early phase: linear birth–death; offspring of one infective is geometric with p = R/(1+R)
k = sp.symbols('k', integer=True, nonnegative=True)
p = R / (1 + R)
pk = (1 - p) * p ** k
assert sp.simplify(sp.summation(pk, (k, 0, sp.oo))) == 1
f = 1 / (1 + R * (1 - x))                                   # pgf; its Taylor coefficients are the pmf
ser = sp.series(f, x, 0, 7).removeO()
assert all(sp.simplify(ser.coeff(x, n) - pk.subs(k, n)) == 0 for n in range(7))
fp, fpp = sp.diff(f, x), sp.diff(f, x, 2)
assert sp.simplify(fp.subs(x, 1) - R) == 0                                    # mean offspring R
assert sp.simplify((fpp + fp - fp ** 2).subs(x, 1) - R * (1 + R)) == 0        # variance R(1+R)
# 7. fixed points of the pgf map: x = 1 and x = 1/R; f'(1) = R, f'(1/R) = 1/R  (exchange of stability at R = 1)
assert set(sp.solve(sp.Eq(f, x), x)) == {1, 1 / R}
assert sp.simplify(fp.subs(x, 1 / R) - 1 / R) == 0

# 8. minor outbreaks: ballot theorem P(Z = n) = a/(2n+a) C(2n+a, n) p^n (1-p)^(n+a)
def pmf(n, a, Rv):
    pv = mp.mpf(Rv) / (1 + Rv)
    return mp.mpf(a) / (2 * n + a) * mp.binomial(2 * n + a, n) * pv ** n * (1 - pv) ** (n + a)

mp.mp.dps = 30
for Rv in (mp.mpf('1.5'), mp.mpf(2), mp.mpf(3), mp.mpf('0.8')):
    for a in (1, 2, 3):
        tot = mp.nsum(lambda n: pmf(n, a, Rv), [0, mp.inf])
        q = min(1, 1 / Rv) ** a
        assert abs(tot - q) < mp.mpf('1e-20'), (Rv, a, tot, q)
        mean = mp.nsum(lambda n: n * pmf(n, a, Rv), [0, mp.inf]) / tot
        target = a / (Rv - 1) if Rv > 1 else a * Rv / (1 - Rv)
        assert abs(mean - target) < mp.mpf('1e-15'), (Rv, a, mean, target)
# small cases by hand: P(Z=0) = (1-p)^a (all ancestors recover first), P(Z=1 | a=1) = p (1-p)^2
assert abs(pmf(0, 3, 2) - mp.mpf(1) / 27) < 1e-25 and abs(pmf(1, 1, 2) - mp.mpf(2) / 27) < 1e-25

# 8. diffusion approximation: B = sum nu nu^T a = [[a1, -a1], [-a1, a1 + a2]]; two-channel noise reproduces it
B = nu[0] * nu[0].T * a1 + nu[1] * nu[1].T * a2
assert sp.simplify(B - sp.Matrix([[a1, -a1], [-a1, a1 + a2]])) == sp.zeros(2, 2)
G = sp.Matrix([[-sp.sqrt(a1), 0], [sp.sqrt(a1), -sp.sqrt(a2)]])
assert sp.simplify(G * G.T - B) == sp.zeros(2, 2)

# 8. CLT variance of the final size: positive, -> 0 as R -> oo, blows up as R -> 1+
tau = sp.symbols('tau', positive=True)
sig2 = tau * (1 - tau) * (1 + R ** 2 * (1 - tau)) / (1 - R * (1 - tau)) ** 2
for Rv in (1.2, 1.5, 2, 3, 6):
    tv = sp.nsolve(1 - x - sp.exp(-Rv * x), x, 0.9)
    assert 0 < tv < 1 and sig2.subs({R: Rv, tau: tv}) > 0
    assert Rv * (1 - tv) < 1                                     # denominator stays positive: R s_inf < 1
assert sig2.subs({R: 1.01, tau: sp.nsolve(1 - x - sp.exp(-1.01 * x), x, 0.02)}) > 50
# value used on the site for R = 2: sigma = 0.9128 (sd of Z/N at N = 10^4 is 9.13e-3)
t2 = sp.nsolve(1 - x - sp.exp(-2 * x), x, 0.8)
assert abs(sp.sqrt(sig2.subs({R: 2, tau: t2})) - 0.9128) < 1e-3

# 9. binomial tau-leap: E = S(1 - e^{-beta I h/N}) = a1 h + O(h^2), Var = a1 h + O(h^2)  (weak order 1)
pl = 1 - sp.exp(-beta * I * h / N)
assert sp.simplify(sp.series(S * pl, h, 0, 2).removeO() - a1 * h) == 0
assert sp.simplify(sp.series(S * pl * (1 - pl), h, 0, 2).removeO() - a1 * h) == 0
# Euler–Maruyama increments match the chain's first two moments to O(h)
# (chain over a short step: E dS = -a1 h + O(h^2), Var dS = a1 h + O(h^2))
print('check_04_stochastic_sir: ok')
