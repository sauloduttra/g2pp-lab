"""A G2++ zero-coupon bond option with put-call parity, and a cap/floor whose
difference recovers the underlying swap.

    PYTHONPATH=. python examples/bond_option_and_caps.py
"""
from __future__ import annotations

from g2pp import capfloor, curve, options
from g2pp.bond import bond_price
from g2pp.factors import G2Params

p = G2Params(a=0.5, b=0.1, sigma=0.01, eta=0.008, rho=-0.7)
crv = curve.QuadraticForwardCurve(c0=0.03, c1=0.005)

# --- ZCB option + put-call parity (call & put computed independently) ---
t, T, S, K = 0.0, 1.0, 3.0, 0.9
call = options.zcb_call(p, crv, t, T, S, K)
put = options.zcb_put(p, crv, t, T, S, K)
sig = options.option_Sigma(p, t, T, S)
pS, pT = bond_price(p, crv, t, S, 0, 0), bond_price(p, crv, t, T, 0, 0)

print(f"ZCB option: expiry {T:.0f}y on a {S:.0f}y bond, strike {K}")
print(f"  total log-bond vol Sigma = {sig:.6f}")
print(f"  call = {call:.8f}")
print(f"  put  = {put:.8f}")
print(f"  put-call parity:  call - put          = {call - put:+.8f}")
print(f"                    P(0,S) - K P(0,T)    = {pS - K * pT:+.8f}")
print(f"  (independent N(.) forms; residual {abs((call - put) - (pS - K * pT)):.1e})")

# --- cap - floor == swap (a 2y semiannual schedule) ---
resets = [1.0, 1.5, 2.0, 2.5]
accr = [0.5, 0.5, 0.5, 0.5]
pay = [1.5, 2.0, 2.5, 3.0]
X = 0.04
cap = capfloor.cap(p, crv, resets, accr, X)
floor = capfloor.floor(p, crv, resets, accr, X)
swp = capfloor.swap_value(p, crv, resets[0], pay, accr, X, payer=True)
par = capfloor.forward_swap_rate(p, crv, resets[0], pay, accr)

print(f"\n2y semiannual cap/floor, strike {X:.0%}  (par swap rate {par:.4%})")
print(f"  cap         = {cap:.8f}")
print(f"  floor       = {floor:.8f}")
print(f"  cap - floor = {cap - floor:+.8f}")
print(f"  swap value  = {swp:+.8f}   (residual {abs((cap - floor) - swp):.1e})")
