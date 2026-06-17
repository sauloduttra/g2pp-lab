"""European swaptions in G2++ -- the flagship: priced three independent ways.

A two-factor model has **no Jamshidian decomposition**: the exercise region is a
curve in ``(x, y)``-space, not a single critical rate, so a coupon-bond option
does not separate into a portfolio of zero-bond options the way it does in any
one-factor model.  The price is therefore a genuine 2-D expectation under the
``T``-forward measure,

    PS = P(0,T) E^{Q^T}[ max(omega (1 - sum_i c_i P(T,t_i)), 0) ],

with ``c_i = K tau_i`` (``i < n``), ``c_n = 1 + K tau_n`` the coupon-bond
cashflows, ``omega = +1`` payer / ``-1`` receiver, and ``(x(T), y(T))`` jointly
Gaussian under ``Q^T`` (means from :func:`g2pp.factors.qt_moments`).

This module prices it three ways that **must agree**:

* :func:`swaption_quad2d` -- the brute, transparent 2-D Gauss--Hermite quadrature
  of the payoff against the bivariate-Gaussian factor density.  No special
  structure; this is the reference.
* :func:`swaption_bm` -- the Brigo--Mercurio (2006, eq. 4.31) **1-D** semi-analytic
  integral: integrate over ``x``, and for each ``x`` collapse the inner ``y``
  expectation to a sum of Gaussian CDFs around the exercise boundary
  ``ybar(x)``.  Shares no code path with the quadrature.
* :func:`swaption_mc` -- full risk-neutral path Monte Carlo (exact OU steps,
  discount the payoff): the empirical ground truth.

Identities pinned::

    swaption_bm == swaption_quad2d                      (the 1-D reduction is exact)
    swaption_mc within a 4-sigma band of swaption_bm
    PS_payer - PS_receiver == forward swap value         (model-free parity)
"""
from __future__ import annotations

import math

import numpy as np
from scipy.integrate import dblquad
from scipy.optimize import brentq

from g2pp.bond import ahat
from g2pp.factors import B, G2Params, qt_moments
from g2pp.simulate import _simulate_discount

# Gauss--Hermite nodes/weights for int e^{-z^2} f(z) dz ~ sum w_i f(z_i).
# E_{N(0,1)}[g] = (1/sqrt(pi)) sum w_i g(sqrt(2) z_i).
_GH_N = 80
_GH_Z, _GH_W = np.polynomial.hermite.hermgauss(_GH_N)
_SQRT2 = math.sqrt(2.0)
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)


def swap_coeffs(K: float, accruals) -> np.ndarray:
    """Coupon-bond cashflows of the fixed leg: ``c_i = K tau_i`` for ``i < n`` and
    ``c_n = 1 + K tau_n`` (notional returned at the last payment).  The payer swap
    value at expiry is ``1 - sum_i c_i P(T, t_i)``."""
    c = K * np.asarray(accruals, dtype=float)
    c[-1] += 1.0
    return c


def _norm_cdf(z):
    """Vectorized standard-normal CDF via ``erfc``."""
    from scipy.special import erfc
    return 0.5 * erfc(-np.asarray(z) / _SQRT2)


def _loadings(p: G2Params, T: float, pay_dates):
    """The factor loadings ``B(a, t_i - T)``, ``B(b, t_i - T)`` of each ``P(T,t_i)``."""
    ba = np.array([B(p.a, ti - T) for ti in pay_dates])
    bb = np.array([B(p.b, ti - T) for ti in pay_dates])
    return ba, bb


def forward_swap_value(p: G2Params, curve, T: float, pay_dates, accruals, K: float) -> float:
    """The forward (payer) swap value from the market curve:
    ``P^M(0,T) - sum_i c_i P^M(0,t_i)`` -- model-free, equal to
    ``PS_payer - PS_receiver``."""
    c = swap_coeffs(K, accruals)
    val = curve.discount(T)
    for ci, ti in zip(c, pay_dates):
        val -= ci * curve.discount(ti)
    return val


def swaption_quad2d(p: G2Params, curve, T: float, pay_dates, accruals, K: float,
                    payer: bool = True, n_sigma: float = 8.0) -> float:
    """Swaption by brute adaptive 2-D quadrature of the payoff against the ``Q^T``
    bivariate-Gaussian factor density -- the transparent reference.

    Integrates ``max(omega (1 - sum_i c_i Ahat_i e^{-ba_i x - bb_i y}), 0)``
    times the bivariate-normal density with :func:`scipy.integrate.dblquad` under
    pure relative control (``epsabs = 0``, so tiny deep-OTM prices are not pinned
    to an absolute floor).  Fully numerical: the price integral does no analytic
    inner collapse, so it shares no algorithm with :func:`swaption_bm` and their
    agreement genuinely validates the 1-D reduction.

    The ``y``-box is sized to contain the exercise boundary, not just ``+-n_sigma``:
    a deep-OTM payoff lives many sigma from ``mu_y`` and a fixed box would truncate
    it.  ``exercise_boundary`` (monotone in ``x``, so the ``x``-extremes bound it)
    is used *only* to size the box -- the price itself is still the independent
    brute quadrature."""
    omega = 1.0 if payer else -1.0
    mu_x, mu_y, sx, sy, rho_xy = qt_moments(p, T)
    c = swap_coeffs(K, accruals)
    ah = ahat(p, curve, T, pay_dates)
    ba, bb = _loadings(p, T, pay_dates)
    p0T = curve.discount(T)
    coupon = c * ah                                     # c_i Ahat_i

    one_m_rho2 = max(1.0 - rho_xy * rho_xy, 0.0)
    inv = 1.0 / (2.0 * one_m_rho2)
    norm = 1.0 / (2.0 * math.pi * sx * sy * math.sqrt(one_m_rho2))

    def integrand(y, x):
        swapval = 1.0 - float(coupon @ np.exp(-ba * x - bb * y))
        payoff = omega * swapval
        if payoff <= 0.0:
            return 0.0
        dx = (x - mu_x) / sx
        dy = (y - mu_y) / sy
        dens = norm * math.exp(-inv * (dx * dx - 2.0 * rho_xy * dx * dy + dy * dy))
        return payoff * dens

    x_lo, x_hi = mu_x - n_sigma * sx, mu_x + n_sigma * sx
    ybars = [exercise_boundary(coupon * np.exp(-ba * x), bb) for x in (x_lo, x_hi)]
    y_lo = min(mu_y - n_sigma * sy, min(ybars) - 4.0 * sy)
    y_hi = max(mu_y + n_sigma * sy, max(ybars) + 4.0 * sy)
    val, _ = dblquad(integrand, x_lo, x_hi, lambda x: y_lo, lambda x: y_hi,
                     epsabs=0.0, epsrel=1e-11)
    return p0T * val


def exercise_boundary(coupon: np.ndarray, bb: np.ndarray) -> float:
    """Solve ``sum_i coupon_i e^{-bb_i y} = 1`` for ``y``.

    With all ``coupon_i >= 0`` (and ``bb_i > 0``) the left side is strictly
    decreasing in ``y``, spanning ``(0, inf)``, so the root is unique -- the case
    for any swap with ``K >= 0`` (then ``c_i = K tau_i >= 0`` and
    ``c_n = 1 + K tau_n > 0``).  A negative coupon (``K < 0``) breaks both the
    monotonicity and the bracket expansion, so it is rejected.  The boundary is
    independent of the measure and of payer/receiver -- the same routine serves
    both.  Found by :func:`scipy.optimize.brentq` on an auto-expanding bracket."""
    coupon = np.asarray(coupon, dtype=float)
    if np.any(coupon < 0.0):
        raise ValueError("exercise_boundary requires coupon_i >= 0 (i.e. K >= 0); "
                         "a negative coupon breaks the monotone bracket")

    def f(y):
        return float(coupon @ np.exp(-bb * y)) - 1.0
    lo, hi = -1.0, 1.0
    while f(lo) < 0.0:
        lo *= 2.0
    while f(hi) > 0.0:
        hi *= 2.0
    return brentq(f, lo, hi, xtol=1e-14, rtol=1e-15)


def swaption_bm(p: G2Params, curve, T: float, pay_dates, accruals, K: float,
                payer: bool = True) -> float:
    """Swaption by the Brigo--Mercurio 1-D semi-analytic integral.

    Integrate over ``x ~ N(mu_x, sigma_x)``; for each ``x`` the inner ``y``
    expectation collapses to ``N(-omega h1) - sum_i lambda_i e^{kappa_i}
    N(-omega h2_i)`` around the exercise boundary ``ybar(x)``.  Degenerates
    cleanly to the intrinsic value as ``T -> 0`` (point-mass measure)."""
    omega = 1.0 if payer else -1.0
    mu_x, mu_y, sx, sy, rho_xy = qt_moments(p, T)
    c = swap_coeffs(K, accruals)
    ah = ahat(p, curve, T, pay_dates)
    ba, bb = _loadings(p, T, pay_dates)
    p0T = curve.discount(T)

    if sx < 1e-12 or sy < 1e-12:                        # measure collapses to a point
        swapval = 1.0 - float((c * ah) @ np.exp(-ba * mu_x - bb * mu_y))
        return p0T * max(omega * swapval, 0.0)

    root = math.sqrt(max(1.0 - rho_xy * rho_xy, 0.0))
    x_nodes = mu_x + sx * _SQRT2 * _GH_Z
    total = 0.0
    for j in range(_GH_N):
        x = x_nodes[j]
        lam = c * ah * np.exp(-ba * x)                  # lambda_i(x)
        ybar = exercise_boundary(lam, bb)
        h1 = (ybar - mu_y) / (sy * root) - rho_xy * (x - mu_x) / (sx * root)
        h2 = h1 + bb * sy * root
        kappa = -bb * (mu_y - 0.5 * (1.0 - rho_xy * rho_xy) * sy * sy * bb
                       + rho_xy * sy * (x - mu_x) / sx)
        inner = _norm_cdf(-omega * h1) - float((lam * np.exp(kappa)) @ _norm_cdf(-omega * h2))
        total += _GH_W[j] * inner
    return omega * p0T * _INV_SQRT_PI * total


def swaption_mc(p: G2Params, curve, T: float, pay_dates, accruals, K: float,
                payer: bool = True, n_steps: int = 400, n_paths: int = 400_000,
                rng=None) -> tuple:
    """Full risk-neutral path Monte Carlo: exact OU steps to ``T``, discount the
    payoff ``max(omega (1 - sum_i c_i P(T,t_i)), 0)``.  Returns ``(price, SE)``."""
    if rng is None:
        rng = np.random.default_rng(0)
    omega = 1.0 if payer else -1.0
    c = swap_coeffs(K, accruals)
    ah = ahat(p, curve, T, pay_dates)
    ba, bb = _loadings(p, T, pay_dates)
    disc, xT, yT = _simulate_discount(p, curve, T, n_steps, n_paths, rng)
    coupon = (c * ah)[:, None] * np.exp(-np.outer(ba, xT) - np.outer(bb, yT))  # (n, paths)
    swapval = 1.0 - coupon.sum(axis=0)
    payoff = disc * np.maximum(omega * swapval, 0.0)
    return float(payoff.mean()), float(payoff.std(ddof=1) / math.sqrt(n_paths))
