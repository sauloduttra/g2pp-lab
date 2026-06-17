"""curve.py: the discount-curve abstraction and its analytic instantaneous
forward.  Identities: discount/yield round-trip, analytic forward vs central
difference, the forward-integral consistency, and the loading limits."""
from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad

from g2pp import curve as C

FLAT = C.FlatCurve(0.03)
QUAD = C.QuadraticForwardCurve(0.03, 0.005)
NS = C.NelsonSiegelCurve(0.03, -0.01, 0.02, 1.5)
ALL = (FLAT, QUAD, NS)


def test_discount_at_zero_is_one():
    for crv in ALL:
        assert np.isclose(crv.discount(0.0), 1.0, rtol=1e-15)


def test_zero_yield_roundtrip():
    for crv in ALL:
        for T in (0.25, 1.0, 5.0, 10.0, 30.0):
            assert np.isclose(math.exp(-crv.zero_yield(T) * T), crv.discount(T), rtol=1e-13)


def test_flat_forward_equals_rate():
    for T in (0.0, 1.0, 10.0):
        assert FLAT.inst_forward(T) == 0.03
        assert FLAT.zero_yield(T) == 0.03


def test_quadratic_forward_and_yield():
    # f(T) = c0 + c1 T ;  y(T) = c0 + c1 T/2 ;  -log P = c0 T + c1 T^2/2
    for T in (0.5, 4.0, 12.0):
        assert np.isclose(QUAD.inst_forward(T), 0.03 + 0.005 * T, rtol=1e-15)
        assert np.isclose(QUAD.zero_yield(T), 0.03 + 0.0025 * T, rtol=1e-15)
        assert np.isclose(-QUAD.log_discount(T), 0.03 * T + 0.0025 * T * T, rtol=1e-15)


def test_ns_forward_vs_central_difference():
    # analytic inst_forward == -d/dT log_discount, O(h^2) central difference
    h = 1e-6
    for T in (0.5, 2.0, 4.0, 10.0):
        fd = -(NS.log_discount(T + h) - NS.log_discount(T - h)) / (2 * h)
        assert np.isclose(NS.inst_forward(T), fd, rtol=1e-7)


def test_ns_forward_integral():
    # int_0^T f^M du == -ln P^M(0,T) == y(T) T
    for T in (1.0, 5.0, 15.0):
        val, _ = quad(NS.inst_forward, 0.0, T, epsabs=1e-13, epsrel=1e-12)
        assert np.isclose(val, -NS.log_discount(T), rtol=1e-10)


def test_ns_golden_and_loading_limits():
    assert np.isclose(NS.inst_forward(4.0), 0.0330109496, rtol=1e-7)
    assert np.isclose(NS.inst_forward(0.0), 0.02, rtol=1e-14)     # beta0 + beta1
    assert np.isclose(NS.zero_yield(0.0), 0.02, rtol=1e-14)
    # NS loading L(T) -> 1 as T -> 0 (exact branch) and is continuous there
    # (expm1 is cancellation-free for all T > 0, so no Taylor branch is needed)
    assert NS._loading(0.0) == 1.0
    assert np.isclose(NS._loading(1e-9), 1.0, rtol=1e-8)
