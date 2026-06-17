"""capfloor.py: caplets/floorlets as ZCB options, cap/floor sums, swap value,
the par-rate identity, strike monotonicity, and the synthetic-strike guard."""
from __future__ import annotations

import numpy as np
import pytest

from g2pp import curve as C
from g2pp.bond import bond_price
from g2pp.capfloor import (cap, caplet, floor, floorlet, forward_swap_rate,
                           swap_value)
from g2pp.factors import G2Params

P = G2Params(a=0.5, b=0.1, sigma=0.01, eta=0.008, rho=-0.7)
QUAD = C.QuadraticForwardCurve(0.03, 0.005)

RESETS = [1.0, 1.5, 2.0, 2.5]
ACCR = [0.5, 0.5, 0.5, 0.5]
PAY = [1.5, 2.0, 2.5, 3.0]
SWAP = dict(T_start=1.0, pay_dates=PAY, accruals=ACCR)


def test_caplet_floorlet_swaplet_parity():
    # caplet - floorlet == P(t,T) - (1+X tau) P(t,T+tau)  (single-period swap),
    # via put-call parity on the underlying ZCB option
    T, tau, X = 1.0, 0.5, 0.04
    lhs = caplet(P, QUAD, T, tau, X) - floorlet(P, QUAD, T, tau, X)
    rhs = bond_price(P, QUAD, 0, T, 0, 0) - (1 + X * tau) * bond_price(P, QUAD, 0, T + tau, 0, 0)
    assert np.isclose(lhs, rhs, atol=1e-15)


def test_caplet_floorlet_goldens():
    assert np.isclose(caplet(P, QUAD, 1.0, 0.5, 0.04), 4.672264267516535e-04, rtol=1e-10)
    assert np.isclose(floorlet(P, QUAD, 1.0, 0.5, 0.04), 2.092570291317952e-03, rtol=1e-10)


def test_cap_is_sum_and_cap_minus_floor_is_swap():
    X = 0.04
    explicit = sum(caplet(P, QUAD, T, tau, X) for T, tau in zip(RESETS, ACCR))
    assert np.isclose(cap(P, QUAD, RESETS, ACCR, X), explicit, rtol=1e-13)
    # cap - floor == value of the (payer) swap struck at X over the same schedule
    swp = swap_value(P, QUAD, RESETS[0], PAY, ACCR, X, payer=True)
    assert np.isclose(cap(P, QUAD, RESETS, ACCR, X) - floor(P, QUAD, RESETS, ACCR, X),
                      swp, rtol=1e-11)


def test_par_rate_zeroes_swap():
    par = forward_swap_rate(P, QUAD, **SWAP)
    assert np.isclose(swap_value(P, QUAD, K=par, payer=True, **SWAP), 0.0, atol=1e-15)
    assert np.isclose(swap_value(P, QUAD, K=par, payer=False, **SWAP), 0.0, atol=1e-15)


def test_strike_monotonicity_near_atm():
    # cap decreasing in X, floor increasing in X; assert strict only at coarse
    # near-ATM strikes (deep-OTM gaps legitimately underflow below any fixed floor)
    par = forward_swap_rate(P, QUAD, **SWAP)
    ks = [par - 0.01, par, par + 0.01]
    caps = [cap(P, QUAD, RESETS, ACCR, k) for k in ks]
    floors = [floor(P, QUAD, RESETS, ACCR, k) for k in ks]
    assert caps[0] - caps[1] > 1e-8 and caps[1] - caps[2] > 1e-8
    assert floors[1] - floors[0] > 1e-8 and floors[2] - floors[1] > 1e-8


def test_synthetic_strike_guard():
    with pytest.raises(ValueError):
        caplet(P, QUAD, 1.0, 0.5, -2.0)         # 1 + X tau = 1 - 1 = 0
    with pytest.raises(ValueError):
        floorlet(P, QUAD, 1.0, 0.5, -3.0)       # 1 + X tau < 0
