"""bond.py: the curve-consistent zero-coupon bond.  The headline identity
P(0,T) == P^M(0,T) exactly (the model fits today's curve), plus A(0,T)=0,
P(t,t)=1, term-structure monotonicity, and the ahat coefficients."""
from __future__ import annotations

import math

import numpy as np

from g2pp import curve as C
from g2pp.bond import ahat, bond_A, bond_price, short_rate
from g2pp.factors import V, G2Params, phi

P = G2Params(a=0.5, b=0.1, sigma=0.01, eta=0.008, rho=-0.7)
QUAD = C.QuadraticForwardCurve(0.03, 0.005)
FLAT = C.FlatCurve(0.03)


def test_A_at_zero_is_zero():
    for T in (0.25, 1.0, 5.0, 30.0):
        assert bond_A(P, 0.0, T, 0.0, 0.0) == 0.0


def test_curve_fit_is_exact():
    # P(0,T) == P^M(0,T) for all T, on both curves -- THE headline identity
    for crv in (FLAT, QUAD):
        for T in (0.25, 1.0, 5.0, 10.0, 30.0):
            assert abs(bond_price(P, crv, 0.0, T, 0.0, 0.0) - crv.discount(T)) == 0.0


def test_self_maturity_is_one():
    for t, x, y in [(0.0, 0.0, 0.0), (2.0, 0.01, -0.02), (5.0, -0.03, 0.015)]:
        assert np.isclose(bond_price(P, QUAD, t, t, x, y), 1.0, rtol=1e-13)


def test_term_structure_monotone():
    grid = np.linspace(0.25, 30.0, 60)
    prices = np.array([bond_price(P, QUAD, 0.0, T, 0.0, 0.0) for T in grid])
    assert np.all(np.diff(prices) < 0.0)               # strictly decreasing


def test_ahat_consistency_and_golden():
    T, pay = 5.0, [5.5, 6.0, 6.5, 7.0]
    ah = ahat(P, QUAD, T, pay)
    # cross-check: Ahat_i (at x=y=0) reproduces P(T, t_i) with x=y=0
    for ahi, ti in zip(ah, pay):
        assert np.isclose(ahi, bond_price(P, QUAD, T, ti, 0.0, 0.0), rtol=1e-12)
    # independent recompute from the (P^M ratio)*exp(convexity) definition
    VT = V(P, T)
    for ahi, ti in zip(ah, pay):
        conv = 0.5 * (V(P, ti - T) - V(P, ti) + VT)
        ref = math.exp(QUAD.log_discount(ti) - QUAD.log_discount(T) + conv)
        assert np.isclose(ahi, ref, rtol=1e-13)
    # 7-sig-fig golden
    assert np.allclose(ah, [0.9721308, 0.9438403, 0.9152131, 0.8863320], rtol=1e-6)


def test_short_rate_decomposition():
    # r(t) = x + y + phi(t)
    assert np.isclose(short_rate(P, QUAD, 3.0, 0.01, -0.02),
                      0.01 - 0.02 + phi(P, QUAD, 3.0), rtol=1e-14)
