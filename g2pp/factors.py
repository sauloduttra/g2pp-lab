"""G2++ (two-additive-factor Gaussian) model: the factor layer.

Brigo--Mercurio (2006), ch. 4.  Under the risk-neutral measure Q the short rate
is the sum of two correlated Ornstein--Uhlenbeck factors plus a deterministic
shift::

    r(t) = x(t) + y(t) + phi(t)
    dx = -a x dt + sigma dW1,   x(0) = 0
    dy = -b y dt + eta   dW2,   y(0) = 0
    dW1 dW2 = rho dt

``phi`` is fitted to today's curve so the model reprices it exactly (see
:mod:`g2pp.curve` / :mod:`g2pp.bond`).  This module owns every quantity that is a
pure function of the parameters and a horizon: the reusable primitive
``B(z, tau)``, the conditional moments of ``(x, y)`` under Q, the 2x2 conditional
covariance with its closed-form Cholesky, the variance functional
``V(tau) = Var_Q[int_0^tau r du]`` (with its mandatory small-argument series),
``phi``, and the forward-measure means ``qt_moments``.

Numerics
--------
``B`` is ``-expm1(-z tau)/z`` -- accurate to machine epsilon for *every* ``z tau``
(that is exactly what :func:`math.expm1` buys), with an exact ``z == 0 -> tau``
branch.  No Taylor branch is needed for ``B``: the naive ``(1 - e^{-z tau})/z``
loses ~5 digits to cancellation near ``z tau = 0``, but ``expm1`` does not.

``V``'s self-blocks are a difference of ``O(1/a^3)`` terms collapsing to
``O(tau^3)``; the naive closed form returns *exactly* ``0.0`` at ``a = 1e-6``
(total cancellation), so for ``z tau < 1e-2`` each self-block uses its derived
Taylor series ``sigma^2 tau^3 (1/3 - w/4 + 7 w^2/60 - w^3/24 + ...)`` with
``w = z tau`` -- the same pattern shortrate-lab uses in ``vasicek.A``.

Identities the test suite pins::

    z B(z, tau)        == -expm1(-z tau);  B(0, tau) == tau  exactly
    V(tau)             >= 0;  V(+rho) - V(-rho) == 2 * cross-block
    V self-block       -> sigma^2 tau^3 / 3  as a -> 0  (Taylor branch mandatory)
    sigma_x^2          == cond_var_x(T)      (Q -> Q^T shifts only the means)
    E^{Q^T}[P(T,S)]    == P^M(0,S)/P^M(0,T)  (the mu_x/mu_y sign validator)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
#  Parameters
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class G2Params:
    """Risk-neutral G2++ parameters.

    ``dx = -a x dt + sigma dW1``, ``dy = -b y dt + eta dW2``, ``dW1 dW2 = rho dt``.
    Requires ``a, b, sigma, eta > 0`` and ``rho in [-1, 1]``.

    ``a == b`` is **admissible** and is not guarded: every formula here uses
    ``a``, ``b`` and ``a + b`` only -- never ``a - b`` -- so ``V``, ``Sigma`` and
    the bond price are smooth straight through ``a == b``.  The usual ``a != b``
    recommendation is a *calibration identifiability* caveat, not a numerical
    one."""
    a: float
    b: float
    sigma: float
    eta: float
    rho: float

    def __post_init__(self) -> None:
        if self.a <= 0.0 or self.b <= 0.0:
            raise ValueError("require a > 0 and b > 0")
        if self.sigma <= 0.0 or self.eta <= 0.0:
            raise ValueError("require sigma > 0 and eta > 0")
        if not -1.0 <= self.rho <= 1.0:
            raise ValueError("require rho in [-1, 1]")

    @classmethod
    def hw1f(cls, a: float, sigma: float, b: "float | None" = None) -> "G2Params":
        """Degenerate G2++ that collapses to one-factor Hull--White.

        Builds ``(a, b, sigma, eta=0, rho=0)`` *bypassing* the ``eta > 0`` check
        (a one-factor model has no second factor).  With ``eta = rho = 0`` the
        ``y``- and cross-blocks of ``V`` and ``Sigma^2`` vanish term-by-term, so
        the remaining ``x``-block equals the standalone HW1F closed form
        bit-for-bit.  Use this factory *only* for the HW1F-collapse cross-model
        tests; ``qt_moments`` (which divides by ``sigma_y``) is undefined here."""
        if a <= 0.0 or sigma <= 0.0:
            raise ValueError("require a > 0 and sigma > 0")
        bb = 2.0 * a if b is None else b
        if bb <= 0.0:
            raise ValueError("require b > 0")
        obj = object.__new__(cls)
        object.__setattr__(obj, "a", a)
        object.__setattr__(obj, "b", bb)
        object.__setattr__(obj, "sigma", sigma)
        object.__setattr__(obj, "eta", 0.0)
        object.__setattr__(obj, "rho", 0.0)
        return obj


# ---------------------------------------------------------------------------
#  The shared primitive  B(z, tau) = (1 - e^{-z tau}) / z
# ---------------------------------------------------------------------------

def B(z: float, tau: float) -> float:
    """``B(z, tau) = (1 - e^{-z tau}) / z``, the model's most-reused primitive.

    Implemented as ``-expm1(-z tau)/z`` (cancellation-free for all ``z tau``)
    with an exact ``z == 0 -> tau`` limit.  ``B(z, 0) = 0``; ``B -> 1/z`` as
    ``tau -> inf``.  Every ``(1 - e^{-c d})/c`` in the model -- in ``V``'s cross
    block, ``Sigma^2``, the bond exponents and the swaption boundary -- routes
    through here."""
    if z == 0.0:
        return tau
    return -math.expm1(-z * tau) / z


def _one_minus_exp(z: float, t: float) -> float:
    """``1 - e^{-z t}`` via ``-expm1`` (cancellation-free near 0)."""
    return -math.expm1(-z * t)


# ---------------------------------------------------------------------------
#  Conditional first/second moments of (x, y) under Q
# ---------------------------------------------------------------------------

def cond_mean_x(p: G2Params, x_s: float, tau: float) -> float:
    """``E[x(s+tau) | x(s)] = x(s) e^{-a tau}``."""
    return x_s * math.exp(-p.a * tau)


def cond_mean_y(p: G2Params, y_s: float, tau: float) -> float:
    """``E[y(s+tau) | y(s)] = y(s) e^{-b tau}``."""
    return y_s * math.exp(-p.b * tau)


def cond_var_x(p: G2Params, tau: float) -> float:
    """``Var[x(s+tau)] = sigma^2/(2a) (1 - e^{-2a tau})`` (state-independent)."""
    return p.sigma * p.sigma / (2.0 * p.a) * _one_minus_exp(2.0 * p.a, tau)


def cond_var_y(p: G2Params, tau: float) -> float:
    """``Var[y(s+tau)] = eta^2/(2b) (1 - e^{-2b tau})``."""
    return p.eta * p.eta / (2.0 * p.b) * _one_minus_exp(2.0 * p.b, tau)


def cond_cov_xy(p: G2Params, tau: float) -> float:
    """``Cov[x(s+tau), y(s+tau)] = rho sigma eta/(a+b) (1 - e^{-(a+b) tau})``."""
    return (p.rho * p.sigma * p.eta / (p.a + p.b)
            * _one_minus_exp(p.a + p.b, tau))


def cond_cov_matrix(p: G2Params, tau: float) -> np.ndarray:
    """The 2x2 conditional covariance ``[[Var x, Cov], [Cov, Var y]]`` of the
    ``(x, y)`` increment over a step of length ``tau``."""
    vx = cond_var_x(p, tau)
    vy = cond_var_y(p, tau)
    c = cond_cov_xy(p, tau)
    return np.array([[vx, c], [c, vy]], dtype=float)


def chol2x2(C: np.ndarray) -> np.ndarray:
    """Closed-form lower Cholesky of a 2x2 SPD-ish matrix.

    ``L11 = sqrt(C11)``, ``L21 = C21/L11``, ``L22 = sqrt(max(C22 - L21^2, 0))``.
    Both the Schur complement *and* ``L11`` are floored at 0 so the degenerate
    boundaries ``tau -> 0`` (zero variance) and ``|rho| -> 1`` (singular) return a
    finite ``L`` with ``L22 >= 0`` instead of raising -- ``numpy.linalg.cholesky``
    raises on the rounding-induced tiny-negative Schur complement these produce."""
    c11 = C[0, 0]
    l11 = math.sqrt(c11) if c11 > 0.0 else 0.0
    l21 = C[1, 0] / l11 if l11 > 0.0 else 0.0
    schur = C[1, 1] - l21 * l21
    l22 = math.sqrt(schur) if schur > 0.0 else 0.0
    return np.array([[l11, 0.0], [l21, l22]], dtype=float)


# ---------------------------------------------------------------------------
#  V(tau) = Var_Q[ int_0^tau r(u) du ]   (the convexity / variance functional)
# ---------------------------------------------------------------------------

# switch below which a self-block uses its Taylor series instead of the
# cancellation-prone closed form (both are accurate to ~1e-12 here).
_V_TAYLOR_SWITCH = 1e-2


def _v_self_block(vol: float, z: float, tau: float) -> float:
    """One self (auto) block of ``V``::

        vol^2/z^2 [tau + (2/z) e^{-z tau} - (1/2z) e^{-2z tau} - 3/2z]
        == vol^2/z^2 [tau - 2 B(z, tau) + B(2z, tau)]            (stable identity)
        == vol^2 int_0^tau B(z, s)^2 ds                          (it is a variance)

    For ``z tau < 1e-2`` the closed forms cancel to a few digits (returning 0.0 at
    ``z = 1e-6``), so the derived Taylor series is used::

        vol^2 tau^3 (1/3 - w/4 + 7 w^2/60 - w^3/24 + 31 w^4/2520 - w^5/320),  w = z tau
    """
    w = z * tau
    if w < _V_TAYLOR_SWITCH:
        t3 = tau * tau * tau
        series = (1.0 / 3.0 - w / 4.0 + 7.0 * w * w / 60.0 - w ** 3 / 24.0
                  + 31.0 * w ** 4 / 2520.0 - w ** 5 / 320.0)
        return vol * vol * t3 * series
    return vol * vol / (z * z) * (tau - 2.0 * B(z, tau) + B(2.0 * z, tau))


def _v_cross_block(p: G2Params, tau: float) -> float:
    """The single rho-dependent (cross) block of ``V``::

        2 rho sigma eta/(ab) [tau - B(a, tau) - B(b, tau) + B(a+b, tau)]

    Like the self blocks, this bracket is a difference of large terms collapsing
    to ``O(tau^3)`` -- it cancels catastrophically (and goes sign-negative) as the
    speeds vanish -- so for ``(a+b) tau < 1e-2`` it uses the derived series::

        2 rho sigma eta tau^3 (1/3 - (a+b)tau/8 + (2a^2+3ab+2b^2)tau^2/60
                               - (a^3+2a^2 b+2a b^2+b^3)tau^3/144 + ...)

    leading order ``2 rho sigma eta tau^3/3``; otherwise the closed form (the
    ``ab`` cancels against the prefactor in the series branch)."""
    a, b = p.a, p.b
    pref = 2.0 * p.rho * p.sigma * p.eta
    if (a + b) * tau < _V_TAYLOR_SWITCH:
        t3 = tau * tau * tau
        series = (1.0 / 3.0
                  - (a + b) * tau / 8.0
                  + (2.0 * a * a + 3.0 * a * b + 2.0 * b * b) * tau * tau / 60.0
                  - (a ** 3 + 2.0 * a * a * b + 2.0 * a * b * b + b ** 3) * tau ** 3 / 144.0)
        return pref * t3 * series
    return pref / (a * b) * (tau - B(a, tau) - B(b, tau) + B(a + b, tau))


def V(p: G2Params, tau: float) -> float:
    """``V(tau) = Var_Q[int_0^tau r du]`` -- the variance of the integrated short
    rate, a function of the horizon only.  Three additive blocks (x-auto, y-auto,
    xy-cross); ``>= 0`` for all ``tau`` (it is a variance) with leading order
    ``(sigma^2 + eta^2 + 2 rho sigma eta) tau^3/3``.  ``V(0) = 0``."""
    return (_v_self_block(p.sigma, p.a, tau)
            + _v_self_block(p.eta, p.b, tau)
            + _v_cross_block(p, tau))


# ---------------------------------------------------------------------------
#  phi(t): the deterministic shift fitting the model to today's curve
# ---------------------------------------------------------------------------

def phi(p: G2Params, curve, t: float) -> float:
    """``phi(t) = f^M(0,t) + sigma^2/(2a^2)(1-e^{-at})^2 + eta^2/(2b^2)(1-e^{-bt})^2
    + rho sigma eta/(ab)(1-e^{-at})(1-e^{-bt})``.

    ``curve`` supplies the analytic instantaneous forward ``f^M(0,t)``.  Every
    correction term carries a vanishing factor at ``t = 0``, so
    ``phi(0) = f^M(0,0) = r(0)``."""
    a, b = p.a, p.b
    ma = _one_minus_exp(a, t)
    mb = _one_minus_exp(b, t)
    fwd = curve.inst_forward(t)
    return (fwd
            + p.sigma * p.sigma / (2.0 * a * a) * ma * ma
            + p.eta * p.eta / (2.0 * b * b) * mb * mb
            + p.rho * p.sigma * p.eta / (a * b) * ma * mb)


# ---------------------------------------------------------------------------
#  Forward-measure moments of (x(T), y(T)) under Q^T
# ---------------------------------------------------------------------------

def qt_moments(p: G2Params, T: float):
    """Return ``(mu_x, mu_y, sigma_x, sigma_y, rho_xy)`` of ``(x(T), y(T))`` under
    the ``T``-forward measure ``Q^T``.

    The change of numeraire ``Q -> Q^T`` shifts only the **means**; ``sigma_x``,
    ``sigma_y`` and ``rho_xy`` are the Q values
    (``sigma_x^2 = cond_var_x(T)`` etc.).  The means are::

        mu_x = -(sigma^2/a^2 + rho sigma eta/(ab))(1-e^{-aT})
               + sigma^2/(2a^2)(1-e^{-2aT}) + rho sigma eta/(b(a+b))(1-e^{-(a+b)T})
        mu_y :  a <-> b, sigma <-> eta.

    The signs are pinned by the forward-bond martingale identity
    ``E^{Q^T}[P(T,S)] = P^M(0,S)/P^M(0,T)`` (the ``test_qt_forward_bond_martingale``
    test)."""
    a, b, s, e, rho = p.a, p.b, p.sigma, p.eta, p.rho
    sigma_x = math.sqrt(cond_var_x(p, T))
    sigma_y = math.sqrt(cond_var_y(p, T))
    rho_xy = cond_cov_xy(p, T) / (sigma_x * sigma_y)
    mu_x = (-(s * s / (a * a) + rho * s * e / (a * b)) * _one_minus_exp(a, T)
            + s * s / (2.0 * a * a) * _one_minus_exp(2.0 * a, T)
            + rho * s * e / (b * (a + b)) * _one_minus_exp(a + b, T))
    mu_y = (-(e * e / (b * b) + rho * s * e / (a * b)) * _one_minus_exp(b, T)
            + e * e / (2.0 * b * b) * _one_minus_exp(2.0 * b, T)
            + rho * s * e / (a * (a + b)) * _one_minus_exp(a + b, T))
    return mu_x, mu_y, sigma_x, sigma_y, rho_xy
