"""The market discount curve ``P^M(0, .)`` and its analytic instantaneous forward.

G2++ is a *curve-fitting* model: the deterministic shift ``phi`` is chosen so the
model reprices today's curve exactly, and the curve enters every price only
through the discount factors ``P^M(0, T)`` and the instantaneous forward
``f^M(0, T) = -d/dT ln P^M(0, T)``.  This module provides a small ``ZeroCurve``
abstraction and three concrete curves.

The instantaneous forward is **always returned in closed form**, never by finite
difference, so the curve-fit identity ``P(0,T) = P^M(0,T)`` and ``phi`` carry zero
numerical-differentiation noise.  Each curve also exposes ``log_discount`` so the
bond price can stay in log space (``exp`` of a cancelling difference) rather than
divide two tiny discount factors.

Curves
------
``FlatCurve(r)``               -- ``f^M == r``; the golden-vector workhorse.
``QuadraticForwardCurve(c0,c1)`` -- ``f^M(0,T) = c0 + c1 T`` (linear forward,
                                  quadratic log-discount); the PRIMARY fixture,
                                  non-flat yet analytic.
``NelsonSiegelCurve(...)``     -- the classic 4-parameter shape; a genuinely
                                  curved analytic forward.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass


class ZeroCurve(ABC):
    """A market discount curve ``P^M(0, T)`` with ``P^M(0, 0) = 1``."""

    @abstractmethod
    def log_discount(self, T: float) -> float:
        """``ln P^M(0, T)`` (closed form; ``0`` at ``T = 0``)."""

    @abstractmethod
    def inst_forward(self, T: float) -> float:
        """The instantaneous forward ``f^M(0, T) = -d/dT ln P^M(0, T)`` (analytic)."""

    def discount(self, T: float) -> float:
        """``P^M(0, T) = exp(log_discount(T))``."""
        return math.exp(self.log_discount(T))

    def zero_yield(self, T: float) -> float:
        """Continuously-compounded spot yield ``-ln P^M(0,T)/T``; ``-> f^M(0,0)``
        as ``T -> 0``."""
        if T == 0.0:
            return self.inst_forward(0.0)
        return -self.log_discount(T) / T


@dataclass(frozen=True)
class FlatCurve(ZeroCurve):
    """Flat continuously-compounded curve: ``P^M(0,T) = e^{-r T}``,
    ``f^M(0,T) = zero_yield(T) = r`` for all ``T``."""
    r: float

    def log_discount(self, T: float) -> float:
        return -self.r * T

    def inst_forward(self, T: float) -> float:
        return self.r

    def zero_yield(self, T: float) -> float:
        return self.r


@dataclass(frozen=True)
class QuadraticForwardCurve(ZeroCurve):
    """Linear instantaneous forward ``f^M(0,T) = c0 + c1 T``.

    Then ``int_0^T f = c0 T + c1 T^2/2`` so ``P^M(0,T) = exp(-(c0 T + c1 T^2/2))``
    -- both the discount and the forward are closed form, giving a genuinely
    non-flat yet noise-free fixture.  ``f^M(0,0) = c0``."""
    c0: float
    c1: float

    def log_discount(self, T: float) -> float:
        return -(self.c0 * T + 0.5 * self.c1 * T * T)

    def inst_forward(self, T: float) -> float:
        return self.c0 + self.c1 * T

    def zero_yield(self, T: float) -> float:
        if T == 0.0:
            return self.c0
        return self.c0 + 0.5 * self.c1 * T


@dataclass(frozen=True)
class NelsonSiegelCurve(ZeroCurve):
    """Nelson--Siegel (1987) zero curve.

    ``y(T) = beta0 + beta1 L(T) + beta2 (L(T) - e^{-T/lam})`` with the loading
    ``L(T) = (1 - e^{-T/lam})/(T/lam)``, and ``P^M(0,T) = e^{-y(T) T}``.  The
    instantaneous forward is the closed form
    ``f^M(0,T) = beta0 + beta1 e^{-T/lam} + beta2 (T/lam) e^{-T/lam}``;
    ``f^M(0,0) = y(0) = beta0 + beta1``."""
    beta0: float
    beta1: float
    beta2: float
    lam: float

    def _loading(self, T: float) -> float:
        x = T / self.lam
        if x == 0.0:
            return 1.0                             # L -> 1 as x -> 0
        return -math.expm1(-x) / x                 # cancellation-free for all x>0

    def zero_yield(self, T: float) -> float:
        ell = self._loading(T)
        return self.beta0 + self.beta1 * ell + self.beta2 * (ell - math.exp(-T / self.lam))

    def log_discount(self, T: float) -> float:
        return -self.zero_yield(T) * T

    def inst_forward(self, T: float) -> float:
        d = math.exp(-T / self.lam)
        return self.beta0 + self.beta1 * d + self.beta2 * (T / self.lam) * d
