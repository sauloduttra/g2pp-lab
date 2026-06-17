"""The defining property of G2++: it reprices today's curve exactly.

Shows ``P(0,T) == P^M(0,T)`` to machine precision on a non-flat curve, the
deterministic shift ``phi(t)`` that achieves it (and ``phi(0) = r(0)``), and the
two-factor correlation structure that a one-factor model cannot produce.

    PYTHONPATH=. python examples/yield_and_curvefit.py
"""
from __future__ import annotations

from g2pp import bond, curve, factors
from g2pp.factors import G2Params

p = G2Params(a=0.5, b=0.1, sigma=0.01, eta=0.008, rho=-0.7)
crv = curve.QuadraticForwardCurve(c0=0.03, c1=0.005)   # f^M(0,T) = 3% + 0.5% * T

print("G2++ a=0.5 b=0.1 sigma=1% eta=0.8% rho=-0.7;  curve f^M(0,T)=3%+0.5%T\n")
print("the model fits the curve exactly: P(0,T) == P^M(0,T)")
print(f"  {'T':>4}  {'P^M(0,T)':>12}  {'P(0,T)':>12}  {'abs diff':>9}")
for T in (1.0, 2.0, 5.0, 10.0, 30.0):
    pm = crv.discount(T)
    pmod = bond.bond_price(p, crv, 0.0, T, 0.0, 0.0)
    print(f"  {T:>4.0f}  {pm:>12.9f}  {pmod:>12.9f}  {abs(pm - pmod):>9.0e}")

print("\nthe deterministic shift phi(t) (phi(0) = f^M(0,0) = r(0)):")
print(f"  {'t':>4}  {'f^M(0,t)':>10}  {'phi(t)':>10}  {'convexity':>10}")
for t in (0.0, 1.0, 5.0, 20.0):
    f = crv.inst_forward(t)
    ph = factors.phi(p, crv, t)
    print(f"  {t:>4.0f}  {f:>10.6f}  {ph:>10.6f}  {ph - f:>10.2e}")

print("\ntwo-factor terminal correlation Corr[x(T), y(T)] under Q^T")
print("(a single-factor model is stuck at +-1; G2++ spans the curve):")
for T in (0.5, 2.0, 10.0, 30.0):
    rho_xy = factors.qt_moments(p, T)[4]
    print(f"  T={T:>4.0f}:  rho_xy = {rho_xy:+.4f}")
