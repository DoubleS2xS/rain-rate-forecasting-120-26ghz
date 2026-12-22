"""Measured sites against ITU-R: rain-rate distribution (P.837-7 at each site) and 1-min dynamics.

    python check_dynamics.py      -> results/measured/ccdf.csv, results/measured/acf.csv

ccdf.csv: P(R > r) of each measured series (valid minutes, after the quality control of
run_measured.py) and of ITU-R P.837-7 at the site (ITU-Rpy 0.4.0, annual distribution), r = 1..200 mm/h.
acf.csv:  autocorrelation of the 1-min rain rate at lags 1..30 min, over valid pairs, for the measured
series, for the measured series of the disdrometers smoothed by nothing else, and for realisation 0 of
both ITU-R dynamics cases (Kuala Lumpur), exact and seen through the tipping bucket of check_gauge.py.
"""
from __future__ import annotations

import csv
import os

import numpy as np

import measured
import synth
from check_gauge import tipping_bucket
from run_measured import OUT, load_qc

R_GRID = np.array([1, 2, 5, 10, 15, 20, 30, 34.75, 40, 50, 60, 80, 99.39, 120, 150, 200], dtype=float)
LAGS = np.arange(1, 31)


def acf(R: np.ndarray, lags=LAGS) -> np.ndarray:
    ok = np.isfinite(R)
    mu = np.nanmean(R)
    out = []
    for k in lags:
        a, b = R[:-k], R[k:]
        m = ok[:-k] & ok[k:]
        x, y = a[m] - mu, b[m] - mu
        out.append(float(np.sum(x * y) / np.sqrt(np.sum(x * x) * np.sum(y * y))))
    return np.array(out)


def main():
    import itur
    os.makedirs(OUT, exist_ok=True)
    rows_c, rows_a = [], []
    for site, meta in measured.SITES.items():
        try:
            _, R = load_qc(site)
        except FileNotFoundError:
            continue
        v = R[np.isfinite(R)]
        p_itu = [float(getattr(x, 'value', x)) for x in
                 (itur.models.itu837.unavailability_from_rainfall_rate(meta['lat'], meta['lon'], r) for r in R_GRID)]
        for r, pi in zip(R_GRID, p_itu):
            rows_c.append({'site': site, 'R_mm_h': r, 'p_measured_%': 100 * float(np.mean(v > r)), 'p_p837_%': pi})
        for k, a in zip(LAGS, acf(R)):
            rows_a.append({'series': site, 'lag_min': int(k), 'acf': round(a, 5)})
        print(site, 'done', flush=True)
    for case in ('P1853', 'SMOOTH3'):
        R, _, _ = synth.synthesize(synth.case_seed(case, 0), 20, **synth.CASES[case])
        R = R.astype(np.float64)
        for tag, Rs in ((case, R), (case + '_gauge', tipping_bucket(R))):
            for k, a in zip(LAGS, acf(Rs)):
                rows_a.append({'series': tag, 'lag_min': int(k), 'acf': round(a, 5)})
        print(case, 'done', flush=True)
    for fn, rows in (('ccdf.csv', rows_c), ('acf.csv', rows_a)):
        with open(os.path.join(OUT, fn), 'w', newline='') as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    main()
