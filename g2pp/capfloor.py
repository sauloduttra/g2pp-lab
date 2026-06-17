"""Caps, floors and the underlying swap, from the ZCB-option building block.

A caplet on the simple forward rate over ``[T, T+tau]`` with strike ``X`` is, by
the standard identity, ``(1 + X tau)`` puts on the zero-coupon bond ``P(T, T+tau)``
struck at the inverse moneyness ``1/(1 + X tau)``::

    Caplet  = (1 + X tau) * ZBP(t, T, T+tau, 1/(1 + X tau))
    Floorlet= (1 + X tau) * ZBC(t, T, T+tau, 1/(1 + X tau))

so a cap/floor is just a sum of ZCB options.  Cap--floor parity reproduces the
value of the underlying swap, and the forward swap rate is the fixed rate that
zeroes that swap -- both computed directly from the market curve (model-free).

Identities pinned::

    caplet - floorlet == P(t,T) - (1+X tau) P(t,T+tau)   (single-period swap)
    cap - floor       == swap value
    swap_value(K = forward_swap_rate) == 0
"""
from __future__ import annotations

from g2pp.bond import bond_price
from g2pp.factors import G2Params
from g2pp.options import zcb_call, zcb_put


def _synthetic_strike(X: float, tau: float) -> float:
    """``1/(1 + X tau)`` -- the ZCB strike a caplet/floorlet maps to.  Raises if
    ``1 + X tau <= 0`` (a non-positive synthetic strike has no option meaning)."""
    g = 1.0 + X * tau
    if g <= 0.0:
        raise ValueError("require 1 + X*tau > 0 (got %.6g)" % g)
    return 1.0 / g


def caplet(p: G2Params, curve, T: float, tau: float, X: float,
           t: float = 0.0, x: float = 0.0, y: float = 0.0) -> float:
    """Caplet: reset ``T``, accrual ``tau``, simple strike ``X``.  ``= (1 + X tau)
    ZBP(t, T, T+tau, 1/(1+X tau))``."""
    g = 1.0 + X * tau
    K = _synthetic_strike(X, tau)
    return g * zcb_put(p, curve, t, T, T + tau, K, x, y)


def floorlet(p: G2Params, curve, T: float, tau: float, X: float,
             t: float = 0.0, x: float = 0.0, y: float = 0.0) -> float:
    """Floorlet: ``= (1 + X tau) ZBC(t, T, T+tau, 1/(1+X tau))``."""
    g = 1.0 + X * tau
    K = _synthetic_strike(X, tau)
    return g * zcb_call(p, curve, t, T, T + tau, K, x, y)


def cap(p: G2Params, curve, reset_dates, accruals, X: float,
        t: float = 0.0, x: float = 0.0, y: float = 0.0) -> float:
    """Cap = sum of caplets over ``(reset_dates[j], accruals[j])``."""
    return sum(caplet(p, curve, Tj, tauj, X, t, x, y)
               for Tj, tauj in zip(reset_dates, accruals))


def floor(p: G2Params, curve, reset_dates, accruals, X: float,
          t: float = 0.0, x: float = 0.0, y: float = 0.0) -> float:
    """Floor = sum of floorlets over ``(reset_dates[j], accruals[j])``."""
    return sum(floorlet(p, curve, Tj, tauj, X, t, x, y)
               for Tj, tauj in zip(reset_dates, accruals))


def swap_value(p: G2Params, curve, T_start: float, pay_dates, accruals, K: float,
               payer: bool = True, t: float = 0.0, x: float = 0.0, y: float = 0.0) -> float:
    """Value of a forward-start interest-rate swap.

    Payer (pay fixed ``K``, receive float): ``[P(t,T_start) - P(t,t_n)]
    - K sum_i tau_i P(t,t_i)``.  Receiver is its negative."""
    p_start = bond_price(p, curve, t, T_start, x, y)
    p_end = bond_price(p, curve, t, pay_dates[-1], x, y)
    annuity = sum(tau_i * bond_price(p, curve, t, t_i, x, y)
                  for t_i, tau_i in zip(pay_dates, accruals))
    float_minus_fixed = (p_start - p_end) - K * annuity
    return float_minus_fixed if payer else -float_minus_fixed


def forward_swap_rate(p: G2Params, curve, T_start: float, pay_dates, accruals,
                      t: float = 0.0, x: float = 0.0, y: float = 0.0) -> float:
    """The par (forward) swap rate ``(P(t,T_start) - P(t,t_n)) / sum tau_i P(t,t_i)``
    -- the fixed rate that makes :func:`swap_value` zero."""
    p_start = bond_price(p, curve, t, T_start, x, y)
    p_end = bond_price(p, curve, t, pay_dates[-1], x, y)
    annuity = sum(tau_i * bond_price(p, curve, t, t_i, x, y)
                  for t_i, tau_i in zip(pay_dates, accruals))
    return (p_start - p_end) / annuity
