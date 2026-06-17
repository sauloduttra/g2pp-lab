"""swaption.py (flagship): the three independent pricing routes must agree.

The headline identity is ``swaption_bm == swaption_quad2d`` -- the Brigo--Mercurio
1-D semi-analytic reduction equals a brute 2-D adaptive quadrature that shares no
code path with it, proving the reduction is exact (there is no Jamshidian
decomposition in two factors).  Monte Carlo confirms within an honest band, and
payer-receiver parity recovers the model-free forward swap value."""
from __future__ import annotations

import numpy as np
import pytest

from g2pp import curve as C
from g2pp.factors import G2Params
from g2pp.swaption import (exercise_boundary, forward_swap_value, swap_coeffs,
                           swaption_bm, swaption_mc, swaption_quad2d)
from g2pp.bond import ahat
from g2pp.factors import B

P = G2Params(a=0.5, b=0.1, sigma=0.01, eta=0.008, rho=-0.7)
QUAD = C.QuadraticForwardCurve(0.03, 0.005)
T = 5.0
PAY = [5.5, 6.0, 6.5, 7.0]
ACC = [0.5, 0.5, 0.5, 0.5]
K = 0.04
SW = dict(T=T, pay_dates=PAY, accruals=ACC, K=K)


def test_flagship_1d_equals_2d():
    # the 1-D reduction == the brute 2-D quadrature (no shared price algorithm);
    # they actually agree to ~1e-13, so pin 1e-9 (not the loose 1e-7)
    for payer in (True, False):
        bm = swaption_bm(P, QUAD, payer=payer, **SW)
        q2 = swaption_quad2d(P, QUAD, payer=payer, **SW)
        assert np.isclose(bm, q2, rtol=1e-9)
    # deep out-of-the-money (price ~1e-40): the tail-aware box keeps quad2d valid
    # where a fixed +-8 sigma box would truncate the exercise region entirely
    bm = swaption_bm(P, QUAD, T, PAY, ACC, 0.20, payer=True)
    q2 = swaption_quad2d(P, QUAD, T, PAY, ACC, 0.20, payer=True)
    assert bm > 0.0 and np.isclose(bm, q2, rtol=1e-7)


def test_swap_coeffs_vector():
    # c_i = K tau_i (i < n), c_n = 1 + K tau_n (notional at the last payment)
    assert np.allclose(swap_coeffs(0.04, [0.5, 0.5, 0.5, 0.5]), [0.02, 0.02, 0.02, 1.02])
    assert np.allclose(swap_coeffs(0.04, [0.5]), [1.02])


def test_negative_strike_rejected():
    # K < 0 makes a coupon negative -> the exercise boundary is not monotone;
    # rejected rather than silently hanging the bracket expansion
    with pytest.raises(ValueError):
        swaption_bm(P, QUAD, T, PAY, ACC, -0.5, payer=True)


def test_payer_receiver_parity():
    # PS_payer - PS_receiver == forward swap value (model-free)
    bm_p = swaption_bm(P, QUAD, payer=True, **SW)
    bm_r = swaption_bm(P, QUAD, payer=False, **SW)
    fwd = forward_swap_value(P, QUAD, T, PAY, ACC, K)
    assert np.isclose(bm_p - bm_r, fwd, rtol=1e-12)


def test_goldens():
    assert np.isclose(swaption_bm(P, QUAD, payer=True, **SW), 3.14287102618928e-02, rtol=1e-9)
    assert np.isclose(swaption_bm(P, QUAD, payer=False, **SW), 1.37060592729693e-04, rtol=1e-9)
    assert np.isclose(forward_swap_value(P, QUAD, T, PAY, ACC, K),
                      3.1291649669163e-02, rtol=1e-9)


def test_mc_within_band():
    bm = swaption_bm(P, QUAD, payer=True, **SW)
    for seed in (1, 7, 2026):
        rng = np.random.default_rng(seed)
        mc, se = swaption_mc(P, QUAD, payer=True, n_steps=250, n_paths=120_000, rng=rng, **SW)
        assert abs(mc - bm) < 4.0 * se


def test_sandwich_and_strike_monotone():
    p0T = QUAD.discount(T)
    for k in (0.02, 0.03, 0.04, 0.05):                    # K >= 0
        ps = swaption_bm(P, QUAD, T, PAY, ACC, k, payer=True)
        assert -1e-14 <= ps <= p0T + 1e-14
    ks = [0.03, 0.035, 0.04]
    vals = [swaption_bm(P, QUAD, T, PAY, ACC, k, payer=True) for k in ks]
    assert vals[0] - vals[1] > 1e-10 and vals[1] - vals[2] > 1e-10   # decreasing in K


def test_degenerate_T_to_zero():
    # T -> 0: measure collapses to a point mass -> intrinsic forward-swap value.
    # K below par so the payer intrinsic is strictly positive.
    Tt, k = 1e-7, 0.02
    pay = [0.5, 1.0, 1.5, 2.0]
    bm = swaption_bm(P, QUAD, Tt, pay, ACC, k, payer=True)
    intrinsic = QUAD.discount(Tt) * max(forward_swap_value(P, QUAD, Tt, pay, ACC, k), 0.0)
    assert intrinsic > 1e-3                               # genuinely in the money
    assert np.isclose(bm, intrinsic, rtol=1e-6)


def test_exercise_boundary_unique_and_decreasing():
    # the boundary LHS sum_i lambda_i e^{-bb_i y} is strictly decreasing in y,
    # and the returned ybar is a genuine root (residual ~ 0)
    from g2pp.factors import qt_moments
    mu_x = qt_moments(P, T)[0]
    c = swap_coeffs(K, ACC)
    ah = ahat(P, QUAD, T, PAY)
    ba = np.array([B(P.a, ti - T) for ti in PAY])
    bb = np.array([B(P.b, ti - T) for ti in PAY])
    for x in (mu_x - 0.02, mu_x, mu_x + 0.02):           # deep ITM / ATM / OTM
        lam = c * ah * np.exp(-ba * x)
        ys = np.linspace(-0.5, 0.5, 50)
        lhs = np.array([float(lam @ np.exp(-bb * y)) for y in ys])
        assert np.all(np.diff(lhs) < 0.0)                # strictly decreasing
        ybar = exercise_boundary(lam, bb)
        assert abs(float(lam @ np.exp(-bb * ybar)) - 1.0) < 1e-10
