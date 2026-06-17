"""simulate.py: the exact-OU Monte Carlo cross-checks.  E_Q[exp(-int r)] == the
market discount factor (and the bond price via the tower property), and the
exact sampler reproduces the closed-form factor moments with zero bias.  All
honest 4-sigma bands -- never a point value, never 1e-12 on Monte Carlo."""
from __future__ import annotations

import math

import numpy as np

from g2pp import curve as C
from g2pp.factors import (G2Params, cond_cov_xy, cond_var_x, cond_var_y, qt_moments)
from g2pp.simulate import (joint_increment_cov, mc_bond_price, mc_discount_factor,
                           simulate_factors)

P = G2Params(a=0.5, b=0.1, sigma=0.01, eta=0.008, rho=-0.7)
QUAD = C.QuadraticForwardCurve(0.03, 0.005)


def test_mc_discount_factor_matches_curve():
    # E_Q[exp(-int_0^T r)] == P^M(0,T); z < 4 across several seeds
    for T in (2.0, 5.0):
        target = QUAD.discount(T)
        for seed in (1, 17, 2026):
            rng = np.random.default_rng(seed)
            mc, se = mc_discount_factor(P, QUAD, T, 300, 150_000, rng)
            assert abs(mc - target) < 4.0 * se


def test_mc_bond_price_tower():
    # E_Q[exp(-int_0^{T_s} r) P(T_s,T_e)] == P^M(0,T_e)
    target = QUAD.discount(5.0)
    for seed in (3, 29):
        rng = np.random.default_rng(seed)
        mc, se = mc_bond_price(P, QUAD, 2.0, 5.0, 300, 150_000, rng)
        assert abs(mc - target) < 4.0 * se


def test_exact_sampler_moments():
    # one exact step to T reproduces the closed-form factor moments (no bias)
    T, n = 5.0, 400_000
    rng = np.random.default_rng(42)
    x, y = simulate_factors(P, [0.0, T], n, rng)
    xT, yT = x[-1], y[-1]
    vx, vy = cond_var_x(P, T), cond_var_y(P, T)
    cxy = cond_cov_xy(P, T)
    # 4-sigma bands for the variance/cov estimators
    assert abs(xT.var(ddof=1) - vx) < 4.0 * vx * math.sqrt(2.0 / (n - 1))
    assert abs(yT.var(ddof=1) - vy) < 4.0 * vy * math.sqrt(2.0 / (n - 1))
    emp_cov = np.cov(xT, yT, ddof=1)[0, 1]
    se_cov = math.sqrt((vx * vy + cxy ** 2) / n)
    assert abs(emp_cov - cxy) < 4.0 * se_cov


def test_empirical_correlation_matches_rho_xy():
    T, n = 5.0, 400_000
    rng = np.random.default_rng(101)
    x, y = simulate_factors(P, [0.0, T], n, rng)
    rho_xy = qt_moments(P, T)[4]
    emp = np.corrcoef(x[-1], y[-1])[0, 1]
    se = (1.0 - rho_xy ** 2) / math.sqrt(n)               # Fisher-ish SE of r
    assert abs(emp - rho_xy) < 4.0 * se


def test_joint_increment_cov_is_conditional_cov():
    from g2pp.factors import cond_cov_matrix
    for dt in (0.01, 0.5, 2.0):
        assert np.array_equal(joint_increment_cov(P, dt), cond_cov_matrix(P, dt))


def test_rho_one_runs():
    # rho = +-1 (singular covariance) must simulate without LinAlgError
    for rho in (1.0, -1.0):
        q = G2Params(0.5, 0.1, 0.01, 0.008, rho)
        rng = np.random.default_rng(0)
        x, y = simulate_factors(q, np.linspace(0, 1, 20), 1000, rng)
        assert np.all(np.isfinite(x)) and np.all(np.isfinite(y))
