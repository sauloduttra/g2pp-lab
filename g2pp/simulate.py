"""Exact Monte Carlo of the G2++ factors -- the statistical cross-check.

The joint law of ``(x, y)`` is Gaussian, so the OU transition is simulated
*exactly* (no Euler bias on the factors): over a step ``dt``,

    x_{k+1} = x_k e^{-a dt} + L . Z,    (x,y increment) ~ N(0, C(dt)),

with ``C(dt)`` the conditional covariance and ``L`` its closed-form Cholesky
(:func:`g2pp.factors.chol2x2`, floored so ``rho = +-1`` and ``dt -> 0`` never
raise).  The only discretization error is the ``O(dt^2)`` trapezoid on the
discount integral ``int_0^T r du`` -- keep ``n_steps`` large enough that this bias
sits well inside the Monte Carlo standard error.

Identities pinned (all honest 4-sigma bands, never a point value)::

    mc_discount_factor(T)        ~ P^M(0,T)        (E_Q[exp(-int_0^T r)] = P(0,T))
    mc_bond_price(T_s, T_e)      ~ P^M(0,T_e)       (tower property)
    empirical (Var x_T, Var y_T, Cov)  ~ the closed-form factor moments (exact law)
"""
from __future__ import annotations

import math

import numpy as np

from g2pp.bond import ahat
from g2pp.factors import B, G2Params, chol2x2, cond_cov_matrix, phi


def joint_increment_cov(p: G2Params, dt: float) -> np.ndarray:
    """Covariance of the ``(x, y)`` increment over a step ``dt`` (= the
    conditional covariance :func:`g2pp.factors.cond_cov_matrix`)."""
    return cond_cov_matrix(p, dt)


def simulate_factors(p: G2Params, times, n_paths: int, rng):
    """Exact joint paths of ``(x, y)`` on the grid ``times`` (must start at 0).

    Returns ``(x, y)`` each of shape ``(len(times), n_paths)``.  Each step uses
    the exact Gaussian OU transition, so the terminal law has *zero* discretization
    bias -- a one-step call ``times=[0, T]`` samples ``(x(T), y(T))`` exactly."""
    times = np.asarray(times, dtype=float)
    n = len(times)
    x = np.zeros((n, n_paths))
    y = np.zeros((n, n_paths))
    for k in range(1, n):
        dt = times[k] - times[k - 1]
        L = chol2x2(joint_increment_cov(p, dt))
        ea = math.exp(-p.a * dt)
        eb = math.exp(-p.b * dt)
        Z = rng.standard_normal((2, n_paths))
        x[k] = x[k - 1] * ea + L[0, 0] * Z[0]
        y[k] = y[k - 1] * eb + L[1, 0] * Z[0] + L[1, 1] * Z[1]
    return x, y


def _simulate_discount(p: G2Params, curve, T: float, n_steps: int, n_paths: int, rng):
    """Simulate to ``T`` and return ``(disc, x_T, y_T)``: the path discount factor
    ``exp(-int_0^T r du)`` (trapezoid) and the terminal factors.  Accumulates the
    integral step-by-step so only ``O(n_paths)`` memory is used."""
    dt = T / n_steps
    ea = math.exp(-p.a * dt)
    eb = math.exp(-p.b * dt)
    L = chol2x2(cond_cov_matrix(p, dt))
    x = np.zeros(n_paths)
    y = np.zeros(n_paths)
    integral = np.zeros(n_paths)
    r_prev = x + y + phi(p, curve, 0.0)          # phi(0) since x = y = 0
    for k in range(1, n_steps + 1):
        Z = rng.standard_normal((2, n_paths))
        x = x * ea + L[0, 0] * Z[0]
        y = y * eb + L[1, 0] * Z[0] + L[1, 1] * Z[1]
        r_cur = x + y + phi(p, curve, k * dt)
        integral += 0.5 * (r_prev + r_cur) * dt   # trapezoid
        r_prev = r_cur
    return np.exp(-integral), x, y


def mc_discount_factor(p: G2Params, curve, T: float, n_steps: int, n_paths: int,
                       rng) -> tuple:
    """Monte Carlo ``E_Q[exp(-int_0^T r du)]``, which equals ``P^M(0,T)``.  Returns
    ``(mean, standard_error)``."""
    disc, _, _ = _simulate_discount(p, curve, T, n_steps, n_paths, rng)
    return float(disc.mean()), float(disc.std(ddof=1) / math.sqrt(n_paths))


def mc_bond_price(p: G2Params, curve, T_s: float, T_e: float, n_steps: int,
                  n_paths: int, rng) -> tuple:
    """Monte Carlo ``E_Q[exp(-int_0^{T_s} r) P(T_s, T_e)]`` -- the tower property,
    equal to ``P^M(0, T_e)``.  Returns ``(mean, standard_error)``."""
    disc, xT, yT = _simulate_discount(p, curve, T_s, n_steps, n_paths, rng)
    ah = ahat(p, curve, T_s, [T_e])[0]
    p_se = ah * np.exp(-B(p.a, T_e - T_s) * xT - B(p.b, T_e - T_s) * yT)
    payoff = disc * p_se
    return float(payoff.mean()), float(payoff.std(ddof=1) / math.sqrt(n_paths))
