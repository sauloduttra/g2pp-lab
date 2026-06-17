"""European options on a zero-coupon bond, in closed form.

A call expiring at ``T`` on a bond maturing at ``S > T``, struck at ``K``, valued
at ``t`` with factors ``(x, y)``, is a Black-style formula in the total log-bond
volatility ``Sigma`` (Brigo--Mercurio 2006, eq. 4.31)::

    Sigma^2 = sigma^2/(2a^3)(1-e^{-a(S-T)})^2(1-e^{-2a(T-t)})
            + eta^2/(2b^3)(1-e^{-b(S-T)})^2(1-e^{-2b(T-t)})
            + 2 rho sigma eta/(ab(a+b))(1-e^{-a(S-T)})(1-e^{-b(S-T)})(1-e^{-(a+b)(T-t)})
    d+- = ln(P(t,S)/(K P(t,T)))/Sigma +- Sigma/2
    ZBC = P(t,S) N(d+) - K P(t,T) N(d-)
    ZBP = K P(t,T) N(-d-) - P(t,S) N(-d+)

``Sigma`` is a **total** standard deviation (not annualized).  It is built from
``B``-factored pieces -- ``(1-e^{-a(S-T)})^2/a^3 = a B(a,S-T)^2``... -- so nothing
blows up as ``a -> 0`` (the limit is ``sigma^2 (S-T)^2 (T-t)``).

``zcb_call`` and ``zcb_put`` are computed from their **own** ``N(.)`` terms, so
put-call parity ``ZBC - ZBP = P(t,S) - K P(t,T)`` is a genuine cross-check rather
than a tautology.

Note on monotonicity: ``ZBC`` always increases in the *total* ``Sigma``, but not
necessarily in ``sigma`` or ``eta`` individually -- ``d(Sigma^2)/d sigma`` can be
negative when ``rho`` is sufficiently negative (the cross term dominates).
"""
from __future__ import annotations

import math

from g2pp.bond import bond_price
from g2pp.factors import B, G2Params


def _norm_cdf(z: float) -> float:
    """Standard normal CDF via ``erfc`` (no SciPy dependency on the hot path)."""
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def option_variance(p: G2Params, t: float, T: float, S: float) -> float:
    """``Sigma^2``, the variance of ``ln P(T,S)`` accrued over ``[t,T]``.

    Built ``B``-factored: each ``(1-e^{-a(S-T)})/a`` is ``B(a, S-T)`` and each
    ``(1-e^{-2a(T-t)})/(2a)`` is computed by ``-expm1`` directly, so there is no
    ``1/a^3``.  Equivalently ``= B(a,S-T)^2 Var[x] + B(b,S-T)^2 Var[y]
    + 2 B(a,S-T) B(b,S-T) Cov`` over ``[t,T]`` (the test recomputes it that way)."""
    a, b, s, e, rho = p.a, p.b, p.sigma, p.eta, p.rho
    tau = T - t
    ba = B(a, S - T)                 # = (1 - e^{-a(S-T)}) / a
    bb = B(b, S - T)
    var_x = -math.expm1(-2.0 * a * tau) / (2.0 * a)   # (1-e^{-2a tau})/(2a)
    var_y = -math.expm1(-2.0 * b * tau) / (2.0 * b)
    cov = -math.expm1(-(a + b) * tau) / (a + b)        # (1-e^{-(a+b)tau})/(a+b)
    x_block = s * s * ba * ba * var_x
    y_block = e * e * bb * bb * var_y
    cross = 2.0 * rho * s * e * ba * bb * cov
    return x_block + y_block + cross


def option_Sigma(p: G2Params, t: float, T: float, S: float) -> float:
    """Total log-bond volatility ``Sigma = sqrt(Sigma^2)``; ``0`` at ``T = t`` or
    ``S = T`` (no time, or zero-maturity underlying)."""
    return math.sqrt(option_variance(p, t, T, S))


def zcb_call(p: G2Params, curve, t: float, T: float, S: float, K: float,
             x: float = 0.0, y: float = 0.0) -> float:
    """European **call** expiring ``T`` on the ``S``-bond, strike ``K``.

    ``Sigma = 0`` (``T = t`` or ``S = T``) returns the intrinsic value
    ``max(P(t,S) - K P(t,T), 0)`` with no divide-by-zero."""
    p_tS = bond_price(p, curve, t, S, x, y)
    p_tT = bond_price(p, curve, t, T, x, y)
    sig = option_Sigma(p, t, T, S)
    if sig <= 0.0:
        return max(p_tS - K * p_tT, 0.0)
    d_plus = math.log(p_tS / (K * p_tT)) / sig + 0.5 * sig
    d_minus = d_plus - sig
    return p_tS * _norm_cdf(d_plus) - K * p_tT * _norm_cdf(d_minus)


def zcb_put(p: G2Params, curve, t: float, T: float, S: float, K: float,
            x: float = 0.0, y: float = 0.0) -> float:
    """European **put** expiring ``T`` on the ``S``-bond, strike ``K``, computed
    from its own ``N(-d)`` terms (so parity with :func:`zcb_call` is a real test).
    ``Sigma = 0`` returns ``max(K P(t,T) - P(t,S), 0)``."""
    p_tS = bond_price(p, curve, t, S, x, y)
    p_tT = bond_price(p, curve, t, T, x, y)
    sig = option_Sigma(p, t, T, S)
    if sig <= 0.0:
        return max(K * p_tT - p_tS, 0.0)
    d_plus = math.log(p_tS / (K * p_tT)) / sig + 0.5 * sig
    d_minus = d_plus - sig
    return K * p_tT * _norm_cdf(-d_minus) - p_tS * _norm_cdf(-d_plus)
