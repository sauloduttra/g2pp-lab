"""options.py: European ZCB options.  Sigma recomputed via the factor moments
(genuine cross-derivation), put-call parity from independent N(.) forms, the
no-arbitrage sandwich, strike/vol monotonicity (vega qualified for rho sign),
the small-a limit, and the Sigma=0 intrinsic boundary."""
from __future__ import annotations

import math

import numpy as np

from g2pp import curve as C
from g2pp.bond import bond_price
from g2pp.factors import (B, G2Params, cond_cov_xy, cond_var_x, cond_var_y)
from g2pp.options import option_Sigma, option_variance, zcb_call, zcb_put

P = G2Params(a=0.5, b=0.1, sigma=0.01, eta=0.008, rho=-0.7)
QUAD = C.QuadraticForwardCurve(0.03, 0.005)
ARGS = dict(t=0.0, T=1.0, S=3.0, K=0.9)


def test_sigma_recompute_two_ways():
    t, T, S = 0.0, 1.0, 3.0
    tau = T - t
    # (1) the variance-of-log-forward-bond decomposition:
    #     Sigma^2 == B(a,S-T)^2 Var[x] + B(b,S-T)^2 Var[y] + 2 B B Cov over [t,T]
    ba, bb = B(P.a, S - T), B(P.b, S - T)
    decomp = (ba ** 2 * cond_var_x(P, tau) + bb ** 2 * cond_var_y(P, tau)
              + 2 * ba * bb * cond_cov_xy(P, tau))
    assert np.isclose(option_variance(P, t, T, S), decomp, rtol=1e-12)
    # (2) the verbatim Brigo-Mercurio closed form with explicit 1/a^3, 1/(ab(a+b))
    #     -- the expression the implementation deliberately avoids, so this is a
    #     genuinely independent code path that pins the cross-term coefficient
    a, b, s, e, rho = P.a, P.b, P.sigma, P.eta, P.rho
    verbatim = (s ** 2 / (2 * a ** 3) * (1 - math.exp(-a * (S - T))) ** 2 * (1 - math.exp(-2 * a * tau))
                + e ** 2 / (2 * b ** 3) * (1 - math.exp(-b * (S - T))) ** 2 * (1 - math.exp(-2 * b * tau))
                + 2 * rho * s * e / (a * b * (a + b)) * (1 - math.exp(-a * (S - T)))
                * (1 - math.exp(-b * (S - T))) * (1 - math.exp(-(a + b) * tau)))
    assert np.isclose(option_variance(P, t, T, S), verbatim, rtol=1e-12)


def test_sigma_golden():
    assert np.isclose(option_Sigma(P, 0.0, 1.0, 3.0), 9.930883328128677e-03, rtol=1e-12)


def test_sigma_small_a_no_explosion():
    # x-block stays finite and -> sigma^2 (S-T)^2 (T-t) as a -> 0 (B-factored, no
    # 1/a^3 blowup). The leading-term comparison carries an O(a) correction
    # (~a((S-T)+(T-t))), so the honest tolerance scales with a -- it is NOT 1e-12.
    S, T, t = 5.0, 2.0, 0.0
    leading = 0.01 ** 2 * (S - T) ** 2 * (T - t)
    for a in (1e-4, 1e-6, 1e-8):
        q = G2Params(a, 0.1, 0.01, 0.008, 0.0)         # rho=0 isolates the x-block
        x_block = option_variance(q, t, T, S) - (
            B(q.b, S - T) ** 2 * cond_var_y(q, T - t))
        assert math.isfinite(x_block) and x_block > 0.0
        assert abs(x_block - leading) / leading < 6.0 * a * ((S - T) + (T - t))


def test_put_call_parity():
    call = zcb_call(P, QUAD, **ARGS)
    put = zcb_put(P, QUAD, **ARGS)
    rhs = (bond_price(P, QUAD, 0.0, 3.0, 0.0, 0.0)
           - 0.9 * bond_price(P, QUAD, 0.0, 1.0, 0.0, 0.0))
    assert np.isclose(call - put, rhs, atol=1e-15)      # independent forms -> real test


def test_option_goldens():
    assert np.isclose(zcb_call(P, QUAD, **ARGS), 2.2391992976379282e-02, rtol=1e-10)
    assert np.isclose(zcb_put(P, QUAD, **ARGS), 1.4850716039071198e-05, rtol=1e-10)


def test_no_arb_and_strike_monotonicity():
    pS = bond_price(P, QUAD, 0.0, 3.0, 0.0, 0.0)
    call = zcb_call(P, QUAD, **ARGS)
    assert -1e-15 <= call <= pS + 1e-15
    # strikes straddling the forward bond (~0.923) so both call and put carry
    # non-negligible value and monotone gaps (deep-OTM options underflow to 0)
    c = [zcb_call(P, QUAD, 0.0, 1.0, 3.0, K) for K in (0.88, 0.90, 0.92)]
    pu = [zcb_put(P, QUAD, 0.0, 1.0, 3.0, K) for K in (0.88, 0.90, 0.92)]
    assert c[0] - c[1] > 1e-10 and c[1] - c[2] > 1e-10  # call decreasing in K
    assert pu[1] - pu[0] > 1e-10 and pu[2] - pu[1] > 1e-10  # put increasing in K


def test_vega_qualified_by_rho_sign():
    # ZBC always increases in the TOTAL Sigma; it increases in sigma individually
    # only when rho >= 0 (with rho<0 the cross term can flip d(Sigma^2)/d sigma < 0)
    lo = zcb_call(G2Params(0.5, 0.1, 0.008, 0.008, 0.3), QUAD, **ARGS)
    hi = zcb_call(G2Params(0.5, 0.1, 0.012, 0.008, 0.3), QUAD, **ARGS)
    assert hi - lo > 1e-10
    # total-Sigma vega (holds for ANY rho, incl the negative PRIMARY): scale both vols
    base = zcb_call(P, QUAD, **ARGS)
    bigger = zcb_call(G2Params(0.5, 0.1, 0.02, 0.016, -0.7), QUAD, **ARGS)
    assert option_Sigma(G2Params(0.5, 0.1, 0.02, 0.016, -0.7), 0, 1, 3) > option_Sigma(P, 0, 1, 3)
    assert bigger - base > 1e-10


def test_degenerate_sigma_zero_intrinsic():
    # Sigma = 0 at T=t and at S=T: intrinsic, no divide-by-zero, parity holds
    for kw in (dict(t=0.0, T=0.0, S=3.0, K=0.9), dict(t=0.0, T=1.0, S=1.0, K=0.9)):
        assert option_Sigma(P, kw["t"], kw["T"], kw["S"]) == 0.0
        call = zcb_call(P, QUAD, **kw)
        put = zcb_put(P, QUAD, **kw)
        pS = bond_price(P, QUAD, kw["t"], kw["S"], 0.0, 0.0)
        pT = bond_price(P, QUAD, kw["t"], kw["T"], 0.0, 0.0)
        assert call >= 0.0 and put >= 0.0
        assert np.isclose(call, max(pS - kw["K"] * pT, 0.0), atol=1e-15)
        assert np.isclose(call - put, pS - kw["K"] * pT, atol=1e-15)


def test_zcb_call_equals_forward_expectation_mc():
    # zcb_call == P^M(0,T) E^{Q^T}[max(P(T,S)-K,0)] : the Black formula IS the
    # T-forward expectation (also a mu-sign witness). Honest 4-sigma band.
    from g2pp.bond import ahat
    from g2pp.factors import qt_moments
    T, S, K = 1.0, 3.0, 0.9
    mu_x, mu_y, sx, sy, rho_xy = qt_moments(P, T)
    ah = ahat(P, QUAD, T, [S])[0]
    ba, bb = B(P.a, S - T), B(P.b, S - T)
    rng = np.random.default_rng(5)
    n = 400_000
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    xT = mu_x + sx * z1
    yT = mu_y + sy * (rho_xy * z1 + math.sqrt(1 - rho_xy ** 2) * z2)
    pTS = ah * np.exp(-ba * xT - bb * yT)
    payoff = np.maximum(pTS - K, 0.0)
    est = QUAD.discount(T) * payoff.mean()
    se = QUAD.discount(T) * payoff.std(ddof=1) / math.sqrt(n)
    assert abs(est - zcb_call(P, QUAD, 0.0, T, S, K)) < 4 * se
