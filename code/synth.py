"""Synthetic 1-min rain-rate series for Kuala Lumpur built only from ITU-R Recommendations.

Marginal law (exact by construction): ITU-R P.837-7 Annex 1, month ii,
    P_ii(R > r) = P0_ii Q((ln r + 0.7938 - ln r_ii) / 1.26)
with (P0_ii, r_ii) computed from the P.837-7 digital maps of monthly total rainfall and the
ITU-R P.1510-1 monthly mean surface temperature at 3.139 N, 101.687 E (ITU-Rpy 0.4.0;
column set 'itur' of data/kl_p837_monthly_params.csv, produced by itu_lib/rain.itur_params).

Dynamics: ITU-R P.1853-2 (08/2019), Annex 1, Step SS_RA_5: two first-order low-pass filters
with beta1 = 9.0186e-4 1/s (fast component) and beta2 = 5.0990e-5 1/s (slow component),
weights g1 = 0.3746 and g2 = 0.7738, both driven by the same white Gaussian noise.  With
unit-variance filters the sum G = g1 X1 + g2 X2 is a stationary Gaussian process with
    rho(tau) = w1 exp(-beta1 tau) + w2 exp(-beta2 tau),
    w1 = g1^2 + g1 g2 c,  w2 = g2^2 + g1 g2 c,  c = 2 sqrt(beta1 beta2) / (beta1 + beta2),
i.e. w1 = 0.2708, w2 = 0.7292 (w1 + w2 = 1.00003: the weights give unit variance).  A Gaussian
process is fixed by its autocorrelation, so G is generated here, exactly at 1-min steps, as the
sum of two independent unit Ornstein-Uhlenbeck processes with variances w1 and w2 (normalised).

Options used in the sensitivity analysis (not part of P.1853-2):
    s      time-scale factor: both time constants 1/beta are multiplied by s;
    tau_s  first-order smoothing of G with time constant tau_s minutes, renormalised to unit
           variance; it makes the series smooth over a few minutes (growth and decay of rain cells)
           without changing the slow structure.

Mapping (threshold plus conditional lognormal law, the construction that P.1853-2 uses for rain
attenuation, here with the P.837-7 rain-rate parameters):
    R = 0                                                if Q(G) >= P0_ii
    R = r_ii exp(-0.7938 + 1.26 Q^-1(Q(G) / P0_ii))      otherwise,
so that each calendar month follows the P.837-7 law exactly.

Calendar: years 0..N-1, every fourth year (index 3, 7, ...) is a leap year, so a 20-year series
has a mean year of 365.25 days, the day weights used by P.837-7 for the annual distribution.
"""
from __future__ import annotations

import csv
import os

import numpy as np
from scipy import stats
from scipy.signal import lfilter

HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS_CSV = os.path.join(HERE, 'data', 'kl_p837_monthly_params.csv')

MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August',
          'September', 'October', 'November', 'December']
DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
DT = 60.0                                        # sampling period (s): 1-min rain rate

# ITU-R P.1853-2 Annex 1, Step SS_RA_5
BETA = np.array([9.0186e-4, 5.0990e-5])          # 1/s, fast and slow component
GAMMA = np.array([0.3746, 0.7738])               # weights of the fast and slow component
C12 = 2.0 * np.sqrt(BETA[0] * BETA[1]) / BETA.sum()
W_RAW = np.array([GAMMA[0] ** 2 + GAMMA.prod() * C12, GAMMA[1] ** 2 + GAMMA.prod() * C12])
W = W_RAW / W_RAW.sum()                          # variance shares of the two components


def load_params(which: str = 'itur', fn: str = PARAMS_CSV) -> dict:
    """{month: (P0 in %, r_ii in mm/h)} of ITU-R P.837-7 Annex 1 for Kuala Lumpur."""
    out = {}
    with open(fn) as fh:
        for row in csv.DictReader(line for line in fh if not line.startswith('#')):
            out[row['month']] = (float(row[f'P0_{which}']), float(row[f'rii_{which}']))
    return out


def calendar(years: int):
    """Month index (0-11) and year index of every minute of a `years`-year series."""
    months, yrs = [], []
    for y in range(years):
        for i, d in enumerate(DAYS):
            nd = d + (1 if (i == 1 and y % 4 == 3) else 0)
            months.append(np.full(nd * 1440, i, dtype=np.int8))
            yrs.append(np.full(nd * 1440, y, dtype=np.int16))
    return np.concatenate(months), np.concatenate(yrs)


def _cov_smooth(lag, a: float, b: float) -> np.ndarray:
    """Autocovariance at lag m >= 0 of y_k = b y_{k-1} + (1-b) x_k for a unit AR(1) input x with
    autocorrelation a^|m|:  (1-b)^2/(1-b^2) * sum_d b^|d| a^|m-d|, summed in closed form."""
    m = np.abs(np.asarray(lag, dtype=float))
    mid = b * (a ** m - b ** m) / (a - b) if abs(a - b) > 1e-12 else m * b * a ** (m - 1)
    S = a ** m / (1 - a * b) + mid + b ** m * a * b / (1 - a * b)
    return (1 - b) ** 2 / (1 - b * b) * S


def acf_model(lag_min, s: float = 1.0, tau_s: float = 0.0, w=None):
    """Theoretical autocorrelation of G (after the optional smoothing) at lags in minutes."""
    w = W if w is None else np.asarray(w)
    lag = np.abs(np.asarray(lag_min, dtype=float))
    a = np.exp(-BETA * DT / s)                   # 1-min AR(1) coefficients of the two components
    if tau_s <= 0:
        return w[0] * a[0] ** lag + w[1] * a[1] ** lag
    b = np.exp(-1.0 / tau_s)
    cov = sum(wi * _cov_smooth(lag, ai, b) for wi, ai in zip(w, a))
    return cov / _var_smooth(s, tau_s, w)


def _var_smooth(s: float, tau_s: float, w=None) -> float:
    """Variance of the smoothed process for a unit-variance G at the input."""
    w = W if w is None else np.asarray(w)
    if tau_s <= 0:
        return 1.0
    a = np.exp(-BETA * DT / s)
    b = np.exp(-1.0 / tau_s)
    return float(sum(wi * _cov_smooth(0.0, ai, b) for wi, ai in zip(w, a)))


def _ou(n: int, a: float, rng) -> np.ndarray:
    """Unit-variance AR(1)/OU sequence started in its stationary law."""
    x0 = rng.standard_normal()
    e = rng.standard_normal(n) * np.sqrt(1.0 - a * a)
    return lfilter([1.0], [1.0, -a], e, zi=[a * x0])[0]


def gaussian(n: int, rng, s: float = 1.0, tau_s: float = 0.0, warm: int = 2880) -> np.ndarray:
    """Unit-variance Gaussian process G at 1-min steps (P.1853-2 dynamics, options s and tau_s)."""
    a = np.exp(-BETA * DT / s)
    N = n + (warm if tau_s > 0 else 0)
    G = np.sqrt(W[0]) * _ou(N, a[0], rng) + np.sqrt(W[1]) * _ou(N, a[1], rng)
    if tau_s > 0:
        b = np.exp(-1.0 / tau_s)
        G = lfilter([1.0 - b], [1.0, -b], G)[warm:]
        G /= np.sqrt(_var_smooth(s, tau_s))
    return G


def to_rain(G: np.ndarray, month: np.ndarray, params: dict) -> np.ndarray:
    """Threshold and conditional-lognormal mapping of G to the P.837-7 monthly law (mm/h)."""
    P0 = np.array([params[m][0] for m in MONTHS]) / 100.0
    rii = np.array([params[m][1] for m in MONTHS])
    v = stats.norm.sf(G)
    p0 = P0[month]
    wet = v < p0
    R = np.zeros(G.size, dtype=np.float32)
    R[wet] = rii[month[wet]] * np.exp(-0.7938 + 1.26 * stats.norm.isf(v[wet] / p0[wet]))
    return R


def synthesize(seed: int, years: int = 20, s: float = 1.0, tau_s: float = 0.0, params=None):
    """1-min rain-rate series (mm/h, float32), month index and year index of each minute."""
    params = load_params('itur') if params is None else params
    rng = np.random.default_rng(seed)
    month, year = calendar(years)
    G = gaussian(month.size, rng, s, tau_s)
    return to_rain(G, month, params), month, year


# dynamics cases used in the study
CASES = {
    'P1853': dict(s=1.0, tau_s=0.0),      # ITU-R P.1853-2 dynamics as published
    'SMOOTH3': dict(s=1.0, tau_s=3.0),    # same, smoothed over 3 min
}


def case_seed(case: str, seed: int) -> int:
    """Synthesis seed of realisation `seed` (0-9) of a dynamics case."""
    return 20261123 + 1000 * (list(CASES).index(case) if case in CASES else 99) + seed


if __name__ == '__main__':
    # self-test: unit variance and autocorrelation of G
    rng = np.random.default_rng(0)
    for s, t in [(1.0, 0.0), (1.0, 3.0), (0.5, 2.0)]:
        G = gaussian(4_000_000, rng, s, t)
        emp = [np.corrcoef(G[:-k], G[k:])[0, 1] for k in (1, 2, 5, 30)]
        th = [float(acf_model(k, s, t)) for k in (1, 2, 5, 30)]
        print(f's={s} tau_s={t}: var={G.var():.4f}  acf emp {np.round(emp, 4)}  theory {np.round(th, 4)}')
    print('w1, w2 =', W_RAW, 'sum', W_RAW.sum())
