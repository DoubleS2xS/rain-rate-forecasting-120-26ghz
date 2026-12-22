"""Validation of the synthetic rain-rate series against ITU-R P.837-7 (10 realisations per case).

    python run_validation.py [--cases P1853,SMOOTH3] [--seeds 10]

Writes to results/validation/:
  annual_quantiles.csv   rain rate exceeded for p % of the year: P.837-7 and each realisation
  annual_ccdf.csv        P(R > r) of the year: P.837-7 and ensemble mean / min / max
  monthly.csv            P(R > r) for each calendar month: P.837-7 and ensemble mean / min / max
  events.csv             rain events and 120 GHz fade events per realisation
  acf.csv                autocorrelation of G (theory) and of R (empirical, ensemble mean)
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

import attenuation as att
import synth
from run_forecast import RESULTS

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'itu_lib'))
import rain as rainlib   # noqa: E402

P_LIST = [3.0, 1.0, 0.5, 0.3, 0.1, 0.05, 0.03, 0.01, 0.005, 0.003, 0.001]
R_GRID = np.round(np.geomspace(0.1, 300.0, 40), 4)
R_MONTH = [0.5, 1.0, 5.0, 10.0, 20.0, 50.0, 100.0]
MIT = 15            # minimum inter-event time (min) for rain events
LAGS = list(range(0, 31)) + [40, 50, 60, 90, 120, 180, 240]


def runs(mask, mit=1):
    """Start and end (exclusive) indices of True runs; runs closer than `mit` minutes are merged."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    if mit > 1 and st.size > 1:
        keep = np.r_[True, (st[1:] - en[:-1]) >= mit]
        grp = np.cumsum(keep) - 1
        en2 = np.zeros(keep.sum(), dtype=en.dtype)
        np.maximum.at(en2, grp, en)
        st, en = st[keep], en2
    return st, en


def acf(x, lags):
    x = x.astype(np.float64) - x.mean()
    v = np.mean(x * x)
    return [1.0 if k == 0 else float(np.mean(x[:-k] * x[k:]) / v) for k in lags]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', default='P1853,SMOOTH3')
    ap.add_argument('--seeds', type=int, default=10)
    args = ap.parse_args()
    out = os.path.join(RESULTS, 'validation')
    os.makedirs(out, exist_ok=True)
    par = synth.load_params('itur')
    M = att.margins(par)
    Rs120 = att.rain_threshold(M[120.0], 120.0)
    Rs26 = att.rain_threshold(M[26.0], 26.0)
    ref_q = rainlib.R_annual(P_LIST, par)
    ref_ccdf = rainlib.P_annual(R_GRID, par)
    qrows, crows, mrows, erows, arows = [], [], [], [], []
    for case in args.cases.split(','):
        dyn = synth.CASES[case]
        ccdf, mon, acfs = [], [], []
        for seed in range(args.seeds):
            R, month, year = synth.synthesize(synth.case_seed(case, seed), 20, **dyn)
            nyr = R.size / (365.25 * 1440)
            q = np.quantile(R, 1 - np.array(P_LIST) / 100.0)
            for p, r0, r1 in zip(P_LIST, ref_q, q):
                qrows.append({'case': case, 'seed': seed, 'p_percent': p, 'R_P837': round(float(r0), 3),
                              'R_synth': round(float(r1), 3)})
            Rs = np.sort(R)
            ccdf.append(100.0 * (1 - np.searchsorted(Rs, R_GRID, side='right') / R.size))
            m = []
            for i in range(12):
                Ri = R[month == i]
                m.append([100.0 * np.mean(Ri > r) for r in R_MONTH] + [100.0 * np.mean(Ri > 0)])
            mon.append(m)
            st, en = runs(R > 0, MIT)
            dur = en - st
            peak = np.maximum.reduceat(R, st) if st.size else np.array([])
            fs, fe = runs(R > Rs120, 1)
            fd = fe - fs
            fs2, fe2 = runs(R > Rs26, 1)
            erows.append({'case': case, 'seed': seed, 'rain_events_per_year': round(st.size / nyr, 2),
                          'event_median_min': float(np.median(dur)), 'event_mean_min': round(float(dur.mean()), 2),
                          'event_p90_min': float(np.quantile(dur, 0.9)),
                          'events_peak_ge_20_per_year': round(float(np.sum(peak >= 20) / nyr), 2),
                          'fade120_per_year': round(fs.size / nyr, 2),
                          'fade120_median_min': float(np.median(fd)), 'fade120_mean_min': round(float(fd.mean()), 2),
                          'fade120_p90_min': float(np.quantile(fd, 0.9)),
                          'fade26_per_year': round(fs2.size / nyr, 2),
                          'wet_percent': round(100.0 * float(np.mean(R > 0)), 4)})
            acfs.append(acf(R[: 4 * 525960], LAGS))
            print(case, seed, erows[-1], flush=True)
        ccdf, mon, acfs = np.array(ccdf), np.array(mon), np.array(acfs)
        for j, r in enumerate(R_GRID):
            crows.append({'case': case, 'R_mmh': r, 'P837_percent': float(ref_ccdf[j]),
                          'mean_percent': float(ccdf[:, j].mean()), 'min_percent': float(ccdf[:, j].min()),
                          'max_percent': float(ccdf[:, j].max())})
        for i, mname in enumerate(synth.MONTHS):
            P0, rii = par[mname]
            for k, r in enumerate(R_MONTH + [0.0]):
                ref = P0 if r == 0 else float(rainlib.P_month(r, P0, rii))
                mrows.append({'case': case, 'month': mname, 'R_mmh': r, 'P837_percent': ref,
                              'mean_percent': float(mon[:, i, k].mean()), 'min_percent': float(mon[:, i, k].min()),
                              'max_percent': float(mon[:, i, k].max())})
        th = synth.acf_model(np.array(LAGS, float), **dyn)
        for k, lag in enumerate(LAGS):
            arows.append({'case': case, 'lag_min': lag, 'acf_G_theory': float(th[k]),
                          'acf_R_mean': float(acfs[:, k].mean()), 'acf_R_min': float(acfs[:, k].min()),
                          'acf_R_max': float(acfs[:, k].max())})
    for fn, rows in [('annual_quantiles.csv', qrows), ('annual_ccdf.csv', crows), ('monthly.csv', mrows),
                     ('events.csv', erows), ('acf.csv', arows)]:
        with open(os.path.join(out, fn), 'w', newline='') as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    main()
