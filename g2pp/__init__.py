"""g2pp-lab: the two-additive-factor Gaussian (G2++) short-rate model from first
principles.

The model (Brigo--Mercurio 2006, ch. 4), risk-neutral Q::

    r(t) = x(t) + y(t) + phi(t)
    dx = -a x dt + sigma dW1,  dy = -b y dt + eta dW2,  dW1 dW2 = rho dt,  x(0)=y(0)=0

The modules share an intentional API surface, so they are used module-qualified::

    from g2pp import factors, curve, bond, options, capfloor, swaption, simulate

    p = factors.G2Params(a=0.5, b=0.1, sigma=0.01, eta=0.008, rho=-0.7)
    crv = curve.QuadraticForwardCurve(c0=0.03, c1=0.005)
    bond.bond_price(p, crv, 0.0, 5.0, 0.0, 0.0)          # == crv.discount(5.0) exactly
    swaption.swaption_bm(p, crv, 5.0, [5.5, 6, 6.5, 7], [0.5]*4, K=0.04)
"""
from g2pp import bond, capfloor, curve, factors, options, simulate, swaption
from g2pp.curve import (FlatCurve, NelsonSiegelCurve, QuadraticForwardCurve,
                        ZeroCurve)
from g2pp.factors import G2Params

__version__ = "0.1.0"

__all__ = [
    "bond", "capfloor", "curve", "factors", "options", "simulate", "swaption",
    "G2Params", "ZeroCurve", "FlatCurve", "QuadraticForwardCurve", "NelsonSiegelCurve",
    "__version__",
]
