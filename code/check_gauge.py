"""ITU-R series seen through a tipping-bucket gauge, for a like-for-like comparison with ASOS data.

The ASOS gauges report the 1-min amount in steps of 0.01 in (0.254 mm), so their 1-min rain rate is
a multiple of 15.24 mm/h and light rain appears as isolated tips.  Here the synthetic series of both
dynamics cases are passed through an ideal tipping bucket of the same resolution (cumulative depth,
one tip per 0.254 mm, tips counted per minute) and persistence and AR(5) are scored on the
quantised series exactly as on the measured ones (70/15/15 chronological split, wet windows).

    python check_gauge.py [--seeds 0,1,2]      -> results/measured/synthetic_gauge.csv
"""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np

import models
import synth
from run_forecast import metrics
from run_measured import OUT, split_bounds, windows

TIP_MM = 0.254


def tipping_bucket(R: np.ndarray) -> np.ndarray:
    """1-min rain rate (mm/h) reported by an ideal tipping bucket of TIP_MM resolution."""
    tips = np.floor(np.cumsum(R / 60.0) / TIP_MM)
    return np.diff(np.r_[0.0, tips]) * TIP_MM * 60.0


def score(R, h):
    iv, it = split_bounds(R)
    X, y, t = windows(R, h)
    tr, va, te = t < iv - h, (t >= iv) & (t < it - h), t >= it
    out = {}
    for name in ('Persistence', 'AR(5)'):
        m = models.make(name).fit(X[tr], y[tr], X[va], y[va])
        out[name] = metrics(m.predict(X[te]), y[te])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='0,1,2')
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for case in ('P1853', 'SMOOTH3'):
        for seed in [int(s) for s in args.seeds.split(',')]:
            R, month, year = synth.synthesize(synth.case_seed(case, seed), 20, **synth.CASES[case])
            for series, Rs in (('exact', R), ('gauge', tipping_bucket(R))):
                for h in (2, 5):
                    sc = score(Rs.astype(np.float64), h)
                    skill = 100 * (1 - sc['AR(5)']['rmse'] / sc['Persistence']['rmse'])
                    rows.append({'case': case, 'seed': seed, 'series': series, 'h_min': h,
                                 'rmse_persistence': round(float(sc['Persistence']['rmse']), 4),
                                 'rmse_ar5': round(float(sc['AR(5)']['rmse']), 4),
                                 'skill_ar5_%': round(float(skill), 3)})
                    print(rows[-1], flush=True)
    with open(os.path.join(OUT, 'synthetic_gauge.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
