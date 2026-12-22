"""Link-level quantities built on the rain statistics (rain.py), the path models
(pathmodels.py) and gaseous absorption (gas.py).

Two ways of obtaining the attenuation exceeded for p % of the time are provided:
  'plugin' : A(p) = gamma(R(p)) d r(R(p))   (the R(p) method of the manuscript; any path model)
  'p530'   : A(p) = A0.01 C1 p^-(C2 + C3 log10 p)   (ITU-R P.530 Step 5, eq. 34; 0.001 <= p <= 1 %)
Because A grows monotonically with R in the R(p) method, P(A > a) = P(R > R*(a)), which is
what makes the dual-band (120 GHz primary, 26 GHz fallback) time shares exact under that model.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize

import rain
import pathmodels as pm


def A_rain(p, d, f, params, model='ITU-R P.530', pol='H', method='plugin', month=None):
    """Rain attenuation (dB) exceeded for p % of the year (month=None) or of a calendar month."""
    p = np.atleast_1d(np.asarray(p, dtype=float))
    if month is None:
        R = rain.R_annual(p, params)
        R001 = float(rain.R_annual(0.01, params)[0])
    else:
        P0, rii = params[month][:2]
        R = rain.R_month(p, P0, rii)
        R001 = float(rain.R_month(0.01, P0, rii))
    if method == 'plugin':
        return pm.attenuation(model, R, d, f, pol)
    if method == 'p530':
        if model != 'ITU-R P.530':
            raise ValueError('eq. 34 scaling belongs to the ITU-R P.530 model')
        return pm.attenuation_p530_scaled(R001, p, d, f, pol)
    raise ValueError(method)


def R_threshold(a, d, f, model='ITU-R P.530', pol='H'):
    """Rain rate (mm/h) at which the rain attenuation of the path equals a dB (R(p) method)."""
    if a <= 0:
        return 0.0
    g = lambda R: float(pm.attenuation(model, R, d, f, pol)) - a  # noqa: E731
    return optimize.brentq(g, 1e-6, 5000.0, xtol=1e-10)


def P_exceed(a, d, f, params, model='ITU-R P.530', pol='H', month=None):
    """Percentage of the year (or of a month) during which the rain attenuation exceeds a dB."""
    Rs = R_threshold(a, d, f, model, pol)
    if month is None:
        return float(rain.P_annual(Rs, params)[0])
    P0, rii = params[month][:2]
    return float(rain.P_month(Rs, P0, rii))


def max_hop(margin, p, f, params, gas_dBkm=0.0, model='ITU-R P.530', pol='H', dmax=30.0):
    """Longest path (km) whose rain attenuation exceeded for p % plus gas absorption stays within margin."""
    def g(d):
        return float(A_rain(p, d, f, params, model, pol)[0]) + gas_dBkm * d - margin
    if g(1e-3) > 0:
        return 0.0
    if g(dmax) < 0:
        return np.inf
    return optimize.brentq(g, 1e-3, dmax, xtol=1e-6)


def dual_band(M_hi, M_lo, d, params, f_hi=120.0, f_lo=26.0, gas_hi=0.0, gas_lo=0.0,
              model='ITU-R P.530', pol='H', month=None):
    """Time shares of a dual-band link that carries traffic on f_hi and falls back to f_lo.

    M_hi, M_lo : fade margins (dB) of the two bands; gas_hi, gas_lo : clear-air absorption (dB) of the path.
    Returns percentages of the year (or month): on f_hi, on fallback f_lo, total outage.
    Both bands see the same rain on the same path, so the fallback is unavailable only when
    the rain rate also exceeds the threshold of the low band."""
    P_hi = P_exceed(M_hi - gas_hi, d, f_hi, params, model, pol, month)
    P_lo = P_exceed(M_lo - gas_lo, d, f_lo, params, model, pol, month)
    P_out = min(P_hi, P_lo)
    return {'on_high_pct': 100.0 - P_hi, 'on_fallback_pct': P_hi - P_out, 'outage_pct': P_out,
            'P_high_pct': P_hi, 'P_low_pct': P_lo}
