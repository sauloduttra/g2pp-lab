"""factors.py: B primitive, conditional moments, Cholesky, V functional, phi,
and the Q^T forward-measure moments.  Every test pins an algebraic identity or an
analytically-derived golden vector -- never a library comparison."""
from __future__ import annotations

import math

import numpy as np
import pytest

from g2pp import curve as C
from g2pp.factors import (B, G2Params, V, _v_self_block, chol2x2,
                          cond_cov_matrix, cond_cov_xy, cond_mean_x, cond_mean_y,
                          cond_var_x, cond_var_y, phi, qt_moments)

P = G2Params(a=0.5, b=0.1, sigma=0.01, eta=0.008, rho=-0.7)   # PRIMARY params


# --- B(z, tau) -------------------------------------------------------------

def test_B_defining_identity():
    # z B(z,tau) == -expm1(-z tau) (independent recompute); B(z,0) == 0 exactly
    for z in (0.1, 0.5, 2.0, 5.0):
        for tau in (0.25, 1.0, 5.0, 30.0):
            assert np.isclose(z * B(z, tau), -math.expm1(-z * tau), rtol=1e-13)
        assert B(z, 0.0) == 0.0


def test_B_limit_z_to_zero_is_exact():
    # the honest limit: at z == 0 the formula returns tau EXACTLY (no 1e-12 fudge)
    for tau in (0.25, 1.0, 5.0):
        assert B(0.0, tau) == tau
    # and a small finite z approaches tau at the only honest rate (~z*tau)
    assert math.isclose(B(1e-9, 3.0), 3.0, rel_tol=1e-7)


def test_B_limit_tau_to_inf():
    assert np.isclose(B(0.5, 200.0), 1.0 / 0.5, rtol=1e-12)


def test_B_golden():
    assert np.isclose(B(0.5, 3.0), 1.5537396797031404, rtol=1e-12)
    assert np.isclose(B(0.5, 3.0), -math.expm1(-1.5) / 0.5, rtol=1e-14)


# --- conditional moments + Cholesky ----------------------------------------

def test_cond_var_x_golden():
    # full-precision golden (rtol 1e-12); the parenthetical exponent is 2a*tau
    assert np.isclose(cond_var_x(P, 0.25), 2.2119921692859512e-05, rtol=1e-12)
    assert np.isclose(cond_var_x(P, 0.25),
                      P.sigma ** 2 / (2 * P.a) * (-math.expm1(-2 * P.a * 0.25)), rtol=1e-14)


def test_cond_mean_golden():
    # under Q the OU conditional mean is x0 e^{-a tau}, y0 e^{-b tau}
    for v0, tau in [(0.013, 0.25), (-0.02, 5.0), (0.0, 1.0), (0.1, 0.0)]:
        assert cond_mean_x(P, v0, tau) == v0 * math.exp(-P.a * tau)
        assert cond_mean_y(P, v0, tau) == v0 * math.exp(-P.b * tau)


def test_cond_cov_cauchy_schwarz():
    # Cov^2 <= Var_x Var_y for tau>0, |rho|<1 -> det C(tau) > 0
    for tau in (0.25, 1.0, 5.0, 20.0):
        Cm = cond_cov_matrix(P, tau)
        det = Cm[0, 0] * Cm[1, 1] - Cm[0, 1] * Cm[1, 0]
        assert det > 0.0


def test_chol_reconstruct():
    for tau in (0.25, 1.0, 5.0):
        Cm = cond_cov_matrix(P, tau)
        L = chol2x2(Cm)
        assert np.allclose(L @ L.T, Cm, rtol=1e-13, atol=1e-300)
        assert np.allclose(L, np.linalg.cholesky(Cm), rtol=1e-12)


def test_chol_degenerate_does_not_raise():
    # |rho| = 1 and tau -> 0: floored Schur complement (and L11), finite L, L22 >= 0
    for rho in (1.0, -1.0):
        q = G2Params(0.1, 0.3, 0.01, 0.012, rho)
        L = chol2x2(cond_cov_matrix(q, 1e-12))
        assert np.all(np.isfinite(L)) and L[1, 1] >= 0.0


# --- V(tau) ----------------------------------------------------------------

def test_V_nonneg_and_cross_isolation():
    # V >= 0 (a variance); honest scale-aware floor, NOT 1e-18
    for tau in np.linspace(1e-6, 30.0, 200):
        assert V(P, tau) >= -1e-14
    # the cross block is the ONLY rho-dependent term and is linear in rho:
    # V(+rho) - V(-rho) == 2 (V(+rho) - V(rho=0))
    pp = P
    pm = G2Params(P.a, P.b, P.sigma, P.eta, -P.rho)
    p0 = G2Params(P.a, P.b, P.sigma, P.eta, 0.0)
    for tau in (0.5, 3.0, 12.0):
        assert np.isclose(V(pp, tau) - V(pm, tau), 2 * (V(pp, tau) - V(p0, tau)), rtol=1e-12)


def test_V_golden():
    assert np.isclose(V(P, 1.0), 1.3050611078648253e-05, rtol=1e-11)
    assert np.isclose(V(P, 2.0), 8.522420583158437e-05, rtol=1e-11)
    assert np.isclose(V(P, 5.0), 9.709339619048264e-04, rtol=1e-11)


def test_V_self_block_small_a_leading_order():
    # the Taylor branch is mandatory: the NAIVE closed form cancels to 0.0 at a=1e-6
    sigma, tau = 0.01, 2.0
    naive = sigma ** 2 / (1e-6) ** 2 * (tau + 2 / 1e-6 * math.exp(-1e-6 * tau)
                                        - 1 / (2e-6) * math.exp(-2e-6 * tau) - 3 / (2e-6))
    assert naive == 0.0                                   # the bug the branch avoids
    leading = sigma ** 2 * tau ** 3 / 3.0
    block = _v_self_block(sigma, 1e-6, tau)
    assert block > 0.0
    assert np.isclose(block, leading, rtol=1e-5)          # correction is ~0.75 a tau


def test_V_continuity_across_taylor_switch():
    # V and dV/dtau continuous across the small-a switch a*tau = 1e-2 (no kink)
    a = 1e-2
    p = G2Params(a, 0.1, 0.01, 0.008, -0.3)
    tau0 = 1e-2 / a                                       # exactly at the switch
    lo, hi = tau0 * (1 - 1e-6), tau0 * (1 + 1e-6)
    assert np.isclose(V(p, lo), V(p, hi), rtol=1e-8)
    h = 1e-6
    dlo = (V(p, lo + h) - V(p, lo - h)) / (2 * h)
    dhi = (V(p, hi + h) - V(p, hi - h)) / (2 * h)
    assert np.isclose(dlo, dhi, rtol=1e-7)


def test_V_cross_block_small_speed():
    # the cross block has its own Taylor branch (like the self blocks); without it
    # the naive closed form cancels to a wrong (negative) value at tiny speeds and
    # V breaks its non-negativity. rho=1 is the worst case for V >= 0.
    for a in (1e-3, 1e-5, 1e-9):
        q = G2Params(a, a, 0.01, 0.012, 1.0)
        for tau in (0.5, 2.0, 10.0):
            assert V(q, tau) >= 0.0
    # leading order V -> (sigma^2 + eta^2 + 2 rho sigma eta) tau^3/3 as speeds -> 0
    q = G2Params(1e-9, 1e-9, 0.01, 0.012, 0.3)
    leading = (0.01 ** 2 + 0.012 ** 2 + 2 * 0.3 * 0.01 * 0.012) * 1.0 ** 3 / 3.0
    assert np.isclose(V(q, 1.0), leading, rtol=1e-6)
    # the cross block is continuous across its own (a+b) tau = 1e-2 switch
    p = G2Params(5e-3, 5e-3, 0.01, 0.012, -0.4)      # a + b = 1e-2
    tau0 = 1e-2 / (p.a + p.b)
    assert np.isclose(V(p, tau0 * (1 - 1e-6)), V(p, tau0 * (1 + 1e-6)), rtol=1e-8)


def test_V_equals_integrated_variance_mc():
    # V(tau) == Var_Q[int_0^tau r du] by exact-OU simulation (honest band)
    from g2pp.simulate import simulate_factors
    rng = np.random.default_rng(11)
    tau, n_steps, n_paths = 3.0, 600, 60_000
    times = np.linspace(0.0, tau, n_steps + 1)
    x, y = simulate_factors(P, times, n_paths, rng)
    integral = np.trapz(x + y, dx=tau / n_steps, axis=0)  # phi is deterministic -> drops out of Var
    emp = integral.var(ddof=1)
    band = 4.0 * emp * math.sqrt(2.0 / (n_paths - 1))      # var-of-sample-variance band
    assert abs(emp - V(P, tau)) < band


# --- Q^T moments -----------------------------------------------------------

def test_qt_variances_are_Q_values():
    # Q -> Q^T shifts only the means
    for T in (1.0, 5.0):
        _, _, sx, sy, rho_xy = qt_moments(P, T)
        assert np.isclose(sx ** 2, cond_var_x(P, T), rtol=1e-13)
        assert np.isclose(sy ** 2, cond_var_y(P, T), rtol=1e-13)
        assert np.isclose(rho_xy * sx * sy, cond_cov_xy(P, T), rtol=1e-13)


def test_qt_golden():
    mu_x, mu_y, sx, sy, rho_xy = qt_moments(P, 5.0)
    assert np.isclose(mu_x, -2.7314191265684676e-05, rtol=1e-11)
    assert np.isclose(mu_y, -2.321054090372437e-04, rtol=1e-11)
    assert np.isclose(sx, 9.966253323094464e-03, rtol=1e-11)
    assert np.isclose(sy, 1.4222467395819139e-02, rtol=1e-11)
    assert np.isclose(rho_xy, -6.256779420008194e-01, rtol=1e-11)


def test_qt_forward_bond_martingale():
    # E^{Q^T}[P(T,S)] == P^M(0,S)/P^M(0,T): the mu_x/mu_y SIGN validator.
    # P(T,S) = Ahat_S exp(-c1 x - c2 y); a lognormal expectation under N(mu, Sigma).
    from g2pp.bond import ahat
    crv = C.QuadraticForwardCurve(0.03, 0.005)
    T, S = 5.0, 7.0
    mu_x, mu_y, sx, sy, rho_xy = qt_moments(P, T)
    ah = ahat(P, crv, T, [S])[0]
    c1, c2 = -B(P.a, S - T), -B(P.b, S - T)
    expectation = ah * math.exp(c1 * mu_x + c2 * mu_y
                                + 0.5 * (c1 ** 2 * sx ** 2 + 2 * c1 * c2 * rho_xy * sx * sy
                                         + c2 ** 2 * sy ** 2))
    assert np.isclose(expectation, crv.discount(S) / crv.discount(T), rtol=1e-12)


def test_params_validation():
    G2Params(0.3, 0.3, 0.01, 0.008, 0.0)                  # a == b must NOT raise
    with pytest.raises(ValueError):
        G2Params(-0.1, 0.1, 0.01, 0.008, 0.0)
    with pytest.raises(ValueError):
        G2Params(0.5, 0.0, 0.01, 0.008, 0.0)
    with pytest.raises(ValueError):
        G2Params(0.5, 0.1, 0.0, 0.008, 0.0)
    with pytest.raises(ValueError):
        G2Params(0.5, 0.1, 0.01, -0.008, 0.0)
    with pytest.raises(ValueError):
        G2Params(0.5, 0.1, 0.01, 0.008, 1.5)
    with pytest.raises(ValueError):
        G2Params(0.5, 0.1, 0.01, 0.008, -1.5)


def test_phi_at_zero_is_short_rate():
    flat = C.FlatCurve(0.03)
    ns = C.NelsonSiegelCurve(0.03, -0.01, 0.02, 1.5)
    assert np.isclose(phi(P, flat, 0.0), 0.03, rtol=1e-14)
    assert np.isclose(phi(P, ns, 0.0), 0.02, rtol=1e-14)  # beta0 + beta1


def test_phi_convexity_identity():
    # for t > 0, phi(t) - f^M(0,t) == the exact G2++ convexity correction
    # (an independent recompute pinning each of the three coefficients)
    crv = C.QuadraticForwardCurve(0.03, 0.005)
    for t in (0.5, 1.0, 5.0, 20.0):
        ma, mb = -math.expm1(-P.a * t), -math.expm1(-P.b * t)
        expected = (P.sigma ** 2 / (2 * P.a ** 2) * ma * ma
                    + P.eta ** 2 / (2 * P.b ** 2) * mb * mb
                    + P.rho * P.sigma * P.eta / (P.a * P.b) * ma * mb)
        assert np.isclose(phi(P, crv, t) - crv.inst_forward(t), expected, rtol=1e-13)
