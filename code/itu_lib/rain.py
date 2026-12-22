"""Monthly and annual rain-rate statistics for Kuala Lumpur (ITU-R P.837-7, Annex 1).

P.837-7 describes the rain rate of month ii by a lognormal law:

    P_ii(R > r) = P0_ii * Q( (ln r + 0.7938 - ln r_ii) / 1.26 )          [% of the month]

where P0_ii is the probability of rain in that month (%) and r_ii (mm/h) follows from the
monthly mean surface temperature.  The annual distribution is the day-weighted mixture

    P(R > r) = sum_ii N_ii P_ii(R > r) / 365.25 .

The parameters (P0_ii, r_ii) are computed from the P.837-7 digital maps with ITU-Rpy 0.4.0
(monthly total rainfall MT_ii and P.1510 monthly mean temperature).
"""
from __future__ import annotations

import csv
import os

import numpy as np
from scipy import optimize, stats

MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August',
          'September', 'October', 'November', 'December']
N_DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])

KL = (3.139, 101.687)            # Kuala Lumpur city centre (lat, lon in degrees)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')


# ---------------------------------------------------------------------------
# lognormal monthly law
# ---------------------------------------------------------------------------
def R_month(p, P0, rii):
    """Rain rate (mm/h) exceeded for p % of month ii; 0 where p >= P0."""
    p = np.asarray(p, dtype=float)
    x = np.clip(p / P0, 1e-300, 1.0)
    R = rii * np.exp(-0.7938 + 1.26 * stats.norm.isf(x))
    return np.where(p < P0, R, 0.0)


def P_month(R, P0, rii):
    """Percentage of month ii during which the rain rate exceeds R (mm/h)."""
    R = np.maximum(np.asarray(R, dtype=float), 1e-12)
    return P0 * stats.norm.sf((np.log(R) + 0.7938 - np.log(rii)) / 1.26)


def P_annual(R, params):
    """Percentage of the average year during which the rain rate exceeds R."""
    P0 = np.array([params[m][0] for m in MONTHS])
    rii = np.array([params[m][1] for m in MONTHS])
    R = np.atleast_1d(np.asarray(R, dtype=float))
    out = np.array([np.sum(N_DAYS * P_month(r, P0, rii)) / 365.25 for r in R])
    return out


def R_annual(p, params):
    """Annual rain rate (mm/h) exceeded for p % of the year."""
    p = np.atleast_1d(np.asarray(p, dtype=float))
    p_rain = P_annual(1e-4, params)[0]          # probability of rain in the year (%)
    out = []
    for pi in p:
        if pi >= p_rain:
            out.append(0.0)
            continue
        f = lambda R: P_annual(R, params)[0] - pi  # noqa: E731
        out.append(optimize.brentq(f, 1e-4, 5000.0, xtol=1e-9))
    return np.array(out)


# ---------------------------------------------------------------------------
# parameter sets
# ---------------------------------------------------------------------------
def load_params(which='itur'):
    """{month: (P0 %, r_ii mm/h)} from data/kl_p837_monthly_params.csv."""
    fn = os.path.join(DATA, 'kl_p837_monthly_params.csv')
    out = {}
    with open(fn) as fh:
        for row in csv.DictReader(l for l in fh if not l.startswith('#')):
            out[row['month']] = (float(row[f'P0_{which}']), float(row[f'rii_{which}']))
    return out


def itur_params(lat, lon):
    """(P0_ii, r_ii) of P.837-7 Annex 1 Steps 2-7 from the ITU digital maps (ITU-Rpy 0.4.0)."""
    import warnings
    warnings.filterwarnings('ignore')
    from itur.models.itu837 import __model as m837
    from itur.models.itu1510 import surface_month_mean_temperature
    inst = m837.instance
    la, lo = np.array([[lat]]), np.array([[lon]])
    out = {}
    for i, m in enumerate(MONTHS):
        t = float(np.ravel(surface_month_mean_temperature(lat, lon, i + 1).value)[0]) - 273.15
        MT = float(np.ravel(inst.Mt(la, lo, i + 1))[0])
        rii = 0.5874 * np.exp(0.0883 * t) if t >= 0 else 0.5874          # eq (1)
        P0 = 100.0 * MT / (24.0 * N_DAYS[i] * rii)                         # eq (2)
        if P0 > 70.0:                                                      # step 7b
            rii = 100.0 / 70.0 * MT / (24.0 * N_DAYS[i])
            P0 = 70.0
        out[m] = (P0, rii, MT, t)
    return out


def worst_month_R(p, params):
    """Worst-month statistic (ITU-R P.581): for each threshold the highest monthly
    exceedance.  Returns the rain rate exceeded for p % of the worst month."""
    p = np.atleast_1d(np.asarray(p, dtype=float))
    return np.array([max(R_month(pi, *params[m][:2]) for m in MONTHS) for pi in p])
