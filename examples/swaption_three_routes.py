"""The flagship: a European swaption priced THREE independent ways that agree.

A two-factor model has no Jamshidian decomposition, so the swaption is a genuine
2-D expectation.  We price it by (1) the Brigo--Mercurio 1-D semi-analytic
integral, (2) a brute 2-D adaptive quadrature that shares no code path with it,
and (3) full risk-neutral path Monte Carlo.  Their agreement is the proof that
the 1-D reduction is exact.  Payer - Receiver recovers the model-free forward
swap value.

    PYTHONPATH=. python examples/swaption_three_routes.py
"""
from __future__ import annotations

import numpy as np

from g2pp import curve, swaption
from g2pp.factors import G2Params

p = G2Params(a=0.5, b=0.1, sigma=0.01, eta=0.008, rho=-0.7)
crv = curve.QuadraticForwardCurve(c0=0.03, c1=0.005)

T = 5.0                                  # swaption expiry = swap start
pay = [5.5, 6.0, 6.5, 7.0]               # semiannual payments
acc = [0.5, 0.5, 0.5, 0.5]
K = 0.04                                 # fixed rate

bm = swaption.swaption_bm(p, crv, T, pay, acc, K, payer=True)
q2 = swaption.swaption_quad2d(p, crv, T, pay, acc, K, payer=True)
rng = np.random.default_rng(2026)
mc, se = swaption.swaption_mc(p, crv, T, pay, acc, K, payer=True,
                              n_steps=400, n_paths=400_000, rng=rng)

print(f"5y->2y payer swaption, semiannual, fixed {K:.0%}\n")
print("  route                         price          vs BM")
print(f"  Brigo-Mercurio 1-D       {bm:.10f}        --")
print(f"  brute 2-D quadrature     {q2:.10f}   {abs(q2 - bm) / bm:.1e}  (rel)")
print(f"  path Monte Carlo         {mc:.10f}   z = {(mc - bm) / se:+.2f}  (+/-{se:.1e})")

recv = swaption.swaption_bm(p, crv, T, pay, acc, K, payer=False)
fwd = swaption.forward_swap_value(p, crv, T, pay, acc, K)
print(f"\n  payer - receiver = {bm - recv:+.8f}")
print(f"  forward swap     = {fwd:+.8f}   (model-free; residual {abs((bm - recv) - fwd):.1e})")
