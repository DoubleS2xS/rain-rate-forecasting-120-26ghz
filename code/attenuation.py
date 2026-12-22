"""Rain and gaseous attenuation of the 1.3-km Kuala Lumpur link at 26 and 120 GHz.

The functions are in itu_lib/ (MIT licence):
ITU-R P.838-3 specific attenuation gamma = k R^alpha (horizontal polarisation) and the
ITU-R P.530-17/-18 distance factor r evaluated with the rain rate itself (the R(p) or
'plug-in' method), A = gamma(R) d r(R).  Applied minute by minute to a rain-rate series
this gives the instantaneous rain attenuation used in this study.  Clear-air gaseous absorption
(ITU-R P.676-12 Annex 1, median water-vapour density of P.836-6, itu_lib/gas.py)
is added as a constant.

Fade margins: the 120 GHz link is sized for 99.9 % and the 26 GHz link for 99.99 %
of the average year, M_f = A_rain(R_p) + A_gas with R_p from the annual P.837-7 distribution.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'itu_lib'))

import link as linklib          # noqa: E402
import pathmodels as pm         # noqa: E402

D_KM = 1.3
POL = 'H'
FREQS = (26.0, 120.0)
# gaseous absorption over 1.3 km (dB), itu_lib/gas.py (rho exceeded 50 % of the year)
GAS_DB = {26.0: 0.419108, 120.0: 3.50203}
AVAIL = {120.0: 99.9, 26.0: 99.99}              # design availability of each band (%)


def rain_att(R, f: float) -> np.ndarray:
    """Rain attenuation (dB) for rain rate R (mm/h) on the 1.3-km path at f GHz."""
    return pm.attenuation('ITU-R P.530', np.asarray(R, dtype=float), D_KM, f, POL)


def total_att(R, f: float) -> np.ndarray:
    """Rain plus clear-air gaseous attenuation (dB)."""
    return rain_att(R, f) + GAS_DB[f]


def margins(params: dict) -> dict:
    """Fade margins (dB) {f: M_f} for the design availabilities AVAIL; params = {month: (P0 %, r_ii)}."""
    out = {}
    for f, av in AVAIL.items():
        p = 100.0 - av
        out[f] = float(linklib.A_rain(p, D_KM, f, params)[0]) + GAS_DB[f]
    return out


def rain_threshold(M: float, f: float) -> float:
    """Rain rate (mm/h) above which the total attenuation at f exceeds the margin M."""
    return float(linklib.R_threshold(M - GAS_DB[f], D_KM, f))


if __name__ == '__main__':
    import synth
    M = margins(synth.load_params('itur'))
    print({f: round(m, 2) for f, m in M.items()},
          {f: round(rain_threshold(M[f], f), 2) for f in M})
    print('A(R=35) 26/120 GHz:', float(total_att(35, 26.0)), float(total_att(35, 120.0)))
