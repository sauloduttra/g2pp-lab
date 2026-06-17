"""Zero-coupon bond mechanics in the G2++ model.

The curve-consistent bond price (Brigo--Mercurio 2006, eq. 4.14)::

    P(t,T) = (P^M(0,T) / P^M(0,t)) exp(A(t,T))
    A(t,T) = 1/2 [V(T-t) - V(T) + V(t)] - B(a, T-t) x(t) - B(b, T-t) y(t)

Because ``A(0,T) = 0`` and ``x(0) = y(0) = 0``, ``P(0,T) = P^M(0,T)`` **exactly**
-- the model fits today's curve by construction (the headline identity).  This
module also exposes the short rate ``r(t) = x + y + phi(t)`` and the ``ahat``
coefficients that re-express each ``P(T, t_i)`` as ``Ahat_i e^{-B(a,.) x - B(b,.) y}``
for the swaption.

Numerics: the price stays in log space (``exp`` of ``log P^M(0,T) - log P^M(0,t)
+ A``) rather than dividing two tiny discount factors.

Identities pinned::

    A(0,T) == 0;  P(0,T) == P^M(0,T) exactly;  P(t,t) == 1
    eta=0, rho=0  ->  V loses its y/cross blocks == standalone HW1F variance (bit-exact)
"""
from __future__ import annotations

import math

import numpy as np

from g2pp.factors import B, G2Params, V, phi


def bond_A(p: G2Params, t: float, T: float, x: float, y: float) -> float:
    """``A(t,T) = 1/2 [V(T-t) - V(T) + V(t)] - B(a,T-t) x - B(b,T-t) y``.

    ``A(0,T) = 0`` exactly (``x(0)=y(0)=0``, ``V(0)=0``) and ``A(t,t) = 0``."""
    tau = T - t
    convexity = 0.5 * (V(p, tau) - V(p, T) + V(p, t))
    return convexity - B(p.a, tau) * x - B(p.b, tau) * y


def bond_price(p: G2Params, curve, t: float, T: float, x: float, y: float) -> float:
    """Curve-consistent zero-coupon bond price ``P(t,T)``.

    ``= (P^M(0,T)/P^M(0,t)) exp(A(t,T))``, evaluated in log space.  At
    ``t = 0, x = y = 0`` returns ``P^M(0,T)`` to machine precision (``A = 0`` and
    the log-discount difference is exact)."""
    log_ratio = curve.log_discount(T) - curve.log_discount(t)
    return math.exp(log_ratio + bond_A(p, t, T, x, y))


def short_rate(p: G2Params, curve, t: float, x: float, y: float) -> float:
    """The short rate ``r(t) = x + y + phi(t)``."""
    return x + y + phi(p, curve, t)


def ahat(p: G2Params, curve, T: float, pay_dates) -> np.ndarray:
    """Coefficients ``Ahat_i`` such that ``P(T, t_i) = Ahat_i exp(-B(a,t_i-T) x(T)
    - B(b,t_i-T) y(T))`` for each ``t_i`` in ``pay_dates``.

    ``Ahat_i = (P^M(0,t_i)/P^M(0,T)) exp(1/2 [V(t_i-T) - V(t_i) + V(T)])`` -- the
    state-independent part of :func:`bond_price` at valuation time ``T``."""
    logPT = curve.log_discount(T)
    VT = V(p, T)
    out = np.empty(len(pay_dates), dtype=float)
    for i, ti in enumerate(pay_dates):
        conv = 0.5 * (V(p, ti - T) - V(p, ti) + VT)
        out[i] = math.exp(curve.log_discount(ti) - logPT + conv)
    return out
