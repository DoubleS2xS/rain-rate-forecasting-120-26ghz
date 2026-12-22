"""Robustness of the measured-data results: blocked five-fold cross-validation.

Each measured series is cut into five consecutive blocks with equal numbers of valid minutes.  Each
block in turn is the test set; the rest (minus a 10-min guard on both sides of the block) is used
for fitting, its last sixth for validation.  Persistence, AR(5) and gradient boosting are scored, so
the gain of a non-linear model over AR(5) can be checked on five disjoint test periods.

    python check_folds.py      -> results/measured/folds.csv
"""
from __future__ import annotations

import csv
import os

import numpy as np

import measured
import models
from run_forecast import metrics
from run_measured import OUT, load_qc, windows

K = 5
GUARD = 10


def main():
    rows = []
    for site in measured.SITES:
        _, R = load_qc(site)
        c = np.cumsum(np.isfinite(R))
        edges = np.r_[0, np.searchsorted(c, np.arange(1, K) / K * c[-1]), R.size]
        for h in (2, 5):
            X, y, t = windows(R, h)
            for k in range(K):
                a, b = edges[k], edges[k + 1]
                te = (t >= a) & (t < b - h)
                rest = ~((t >= a - h - GUARD) & (t < b + GUARD))
                idx = np.flatnonzero(rest)
                va = np.zeros_like(rest)
                va[idx[-(len(idx) // 6):]] = True
                tr = rest & ~va
                rm = {}
                for name in ('Persistence', 'AR(5)', 'GBM'):
                    m = models.make(name).fit(X[tr], y[tr], X[va], y[va], seed=0)
                    rm[name] = float(metrics(m.predict(X[te]), y[te])['rmse'])
                rows.append({'site': site, 'h_min': h, 'fold': k, 'n_test': int(te.sum()),
                             'rmse_persistence': round(rm['Persistence'], 4), 'rmse_ar5': round(rm['AR(5)'], 4),
                             'rmse_gbm': round(rm['GBM'], 4),
                             'skill_ar5_%': round(100 * (1 - rm['AR(5)'] / rm['Persistence']), 3),
                             'skill_gbm_%': round(100 * (1 - rm['GBM'] / rm['Persistence']), 3)})
                print(rows[-1], flush=True)
    with open(os.path.join(OUT, 'folds.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
