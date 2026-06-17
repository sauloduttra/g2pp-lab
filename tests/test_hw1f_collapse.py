"""Cross-model identity: G2++ with eta = rho = 0 collapses term-by-term to the
one-factor Hull--White model.  The y- and cross-blocks of V and Sigma^2 vanish
(they are literal-0.0 additions), so the surviving x-block equals the standalone
HW1F closed forms, and the ZCB option reduces to the HW1F Jamshidian value."""
from __future__ import annotations

import math

import numpy as np

from g2pp import curve as C
from g2pp.factors import G2Params, V, _v_cross_block, _v_self_block
from g2pp.options import option_variance, zcb_call

QUAD = C.QuadraticForwardCurve(0.03, 0.005)
HW = G2Params.hw1f(a=0.5, sigma=0.01, b=1.0)              # eta = 0, rho = 0


def _hw1f_V(sigma, a, tau):
    """Standalone HW1F variance of the integrated short rate (the x-block)."""
    return (sigma ** 2 / a ** 2
            * (tau + (2 / a) * math.exp(-a * tau)
               - (1 / (2 * a)) * math.exp(-2 * a * tau) - 3 / (2 * a)))


def _hw1f_Sigma2(sigma, a, t, T, S):
    return sigma ** 2 / (2 * a ** 3) * (1 - math.exp(-a * (S - T))) ** 2 * (1 - math.exp(-2 * a * (T - t)))


def test_V_collapses_to_hw1f():
    for tau in (0.5, 3.0, 10.0):
        # the structural collapse: the y-block and cross-block are LITERALLY 0.0
        assert _v_self_block(HW.eta, HW.b, tau) == 0.0
        assert _v_cross_block(HW, tau) == 0.0
        # so V(hw) == its x-block bit-for-bit ...
        assert V(HW, tau) == _v_self_block(HW.sigma, HW.a, tau)
        # ... and that x-block matches the textbook HW1F closed form (to rounding)
        assert np.isclose(V(HW, tau), _hw1f_V(HW.sigma, HW.a, tau), rtol=1e-13)


def test_Sigma_collapses_to_hw1f():
    for t, T, S in [(0.0, 1.0, 2.0), (0.0, 2.0, 5.0), (1.0, 3.0, 7.0)]:
        assert np.isclose(option_variance(HW, t, T, S),
                          _hw1f_Sigma2(HW.sigma, HW.a, t, T, S), rtol=1e-13)


def test_zcb_call_collapses_to_hw1f_jamshidian():
    # G2++(eta=0) ZCB call == the HW1F Jamshidian bond-option Black formula
    # (same P^M, same collapsed Sigma) -- the x-coordinate collapse.
    t, T, S, K = 0.0, 1.0, 3.0, 0.95
    sig = math.sqrt(_hw1f_Sigma2(HW.sigma, HW.a, t, T, S))
    pS, pT = QUAD.discount(S), QUAD.discount(T)
    d_plus = math.log(pS / (K * pT)) / sig + 0.5 * sig
    ref = pS * 0.5 * math.erfc(-d_plus / math.sqrt(2)) \
        - K * pT * 0.5 * math.erfc(-(d_plus - sig) / math.sqrt(2))
    assert np.isclose(zcb_call(HW, QUAD, t, T, S, K), ref, rtol=1e-13)
