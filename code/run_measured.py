"""Forecasting and proactive switching on measured 1-min rain rates of tropical sites (measured.py).

    python run_measured.py SITE [--seeds 0,1,2] [--models ...] [--horizons 2,5]

Same windows (five most recent 1-min rain rates, rain rate h minutes ahead, wet windows only), the
same models and the same 1.3-km link as for the ITU-R series.  Differences forced by real data:
* a window is used only when its five inputs and its target are valid records (no gaps);
* the split is chronological by valid minutes: the first 70 % train, the next 15 % validation, the
  last 15 % test;
* quality control: minutes above R_MAX are set missing (gauge glitches such as 45 000 mm/h), and
  disdrometer rain rates below R_MIN are set to zero (instrument noise of the RD-80 at 0.01 mm/h).
The link keeps the Kuala Lumpur fade margins of Table 3 of the manuscript (thresholds 34.7 mm/h at 120 GHz and 99.4 mm/h
at 26 GHz), so every site drives the same link; the ITU-R P.837-7 R0.01 of all sites lies within
79-104 mm/h, close to the 99.4 mm/h of Kuala Lumpur.  Switching runs on each gap-free stretch of the
test period; outage and fallback are per valid test year.

Writes results/measured/<SITE>_forecast.csv (one row per seed, horizon, model),
results/measured/<SITE>_switching.csv and results/measured/<SITE>_info.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import attenuation as att
import measured
import models
import switching as sw
import synth
from run_forecast import RESULTS, metrics

R_MAX = 300.0                     # mm/h; 0.2 in/min for the gauges
R_MIN = 0.1                       # mm/h; disdrometer rain rates below it are set to 0 (noise, drizzle)
SPLIT = (0.70, 0.85)
DELTAS = np.arange(0.0, 15.01, 1.0)
ETA = 3.0
MIN_SEG = 60                      # shortest gap-free test stretch used for switching (min)
OUT = os.path.join(RESULTS, 'measured')
FIELDS = ['site', 'seed', 'h_min', 'model', 'n_train', 'n_val', 'n_test', 'rmse', 'mae', 'bias', 'r2',
          'rmse_heavy', 'n_heavy', 'rmse_A26_dB', 'rmse_A120_dB', 'mae_A120_dB', 'fit_s', 'iters']
SW_FIELDS = ['site', 'seed', 'h_min', 'policy', 'delta_dB', 'outage_min_per_year', 'fallback_h_per_year',
             'switches_per_year', 'test_minutes']


def load_qc(site: str):
    t0, R = measured.load(site)
    R[R > R_MAX] = np.nan
    R[R < 0] = np.nan
    if measured.SITES[site]['kind'] == 'disdrometer':
        R[R < R_MIN] = 0.0
    return t0, R


def split_bounds(R: np.ndarray):
    """Minute indices where validation and test start (70 % and 85 % of the valid minutes)."""
    c = np.cumsum(np.isfinite(R))
    return int(np.searchsorted(c, SPLIT[0] * c[-1])), int(np.searchsorted(c, SPLIT[1] * c[-1]))


def windows(R: np.ndarray, h: int, L: int = 5):
    n = R.size
    Xall = sliding_window_view(R[:n - h], L)
    y_all = R[L - 1 + h:]
    ok = np.isfinite(Xall).all(axis=1) & np.isfinite(y_all)
    wet = ok & (np.nan_to_num(Xall).max(axis=1) > 0)
    t = np.flatnonzero(wet) + (L - 1)
    return np.ascontiguousarray(Xall[wet], dtype=np.float32), R[t + h].astype(np.float32), t


def segments(valid: np.ndarray, a: int, b: int):
    """Gap-free stretches [s, e) of valid minutes inside [a, b), at least MIN_SEG long."""
    v = np.r_[False, valid[a:b], False].astype(np.int8)
    d = np.diff(v)
    s, e = np.flatnonzero(d == 1) + a, np.flatnonzero(d == -1) + a
    keep = (e - s) >= MIN_SEG
    return list(zip(s[keep].tolist(), e[keep].tolist()))


def switching_runs(site, seed, h, R, segs, preds, M120, M26):
    """Switching over all test stretches for each policy and trigger offset."""
    rows = []
    n_tot = sum(e - s for s, e in segs)

    def add(policy, delta, res):
        r = sw.per_year(res, n_tot)
        rows.append({'site': site, 'seed': seed, 'h_min': h, 'policy': policy, 'delta_dB': delta,
                     'outage_min_per_year': round(r['outage_min_per_year'], 3),
                     'fallback_h_per_year': round(r['fallback_h_per_year'], 4),
                     'switches_per_year': round(r['switches_per_year'], 3), 'test_minutes': n_tot})

    A120s = [att.total_att(R[s:e], 120.0) for s, e in segs]
    A26s = [att.total_att(R[s:e], 26.0) for s, e in segs]
    o120 = sum(int((a > M120).sum()) for a in A120s)
    o26 = sum(int(((a1 > M120) & (a2 > M26)).sum()) for a1, a2 in zip(A120s, A26s))
    up = sum(int(np.sum((a[1:] > M120) & ~(a[:-1] > M120))) + int(a[0] > M120) for a in A120s)
    add('120 GHz only', np.nan, {'outage_min': o120, 'fallback_min': 0, 'switches': 0})
    add('Ideal dual-band', np.nan, {'outage_min': o26, 'fallback_min': o120, 'switches': 2 * up})
    policies = {}
    for name, (t, p) in preds.items():
        Rf = np.zeros(R.size)          # dry windows forecast 0, as for the ITU-R series
        Rf[t] = p
        policies[name] = Rf
    for policy in list(policies) + ['Oracle']:
        for d in DELTAS:
            tot = {'outage_min': 0, 'fallback_min': 0, 'switches': 0}
            for (s, e), A120, A26 in zip(segs, A120s, A26s):
                if policy == 'Oracle':
                    F = np.full(e - s, att.GAS_DB[120.0])
                    F[:e - s - h] = A120[h:]
                else:
                    Rf = policies[policy][s:e].copy()
                    # the first minutes of a stretch have no complete window: persistence
                    Rf[:4] = R[s:s + 4]
                    F = att.total_att(Rf, 120.0)
                r = sw.simulate_masks(F >= M120 - d, F < M120 - d - ETA, A120 > M120, A26 > M26, h)
                for k in tot:
                    tot[k] += r[k]
            add(policy, float(d), tot)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('site')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--models', default=','.join(models.MODEL_NAMES))
    ap.add_argument('--horizons', default='2,5')
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0, R = load_qc(args.site)
    valid = np.isfinite(R)
    iv, it = split_bounds(R)
    M = att.margins(synth.load_params('itur'))
    M120, M26 = M[120.0], M[26.0]
    segs = segments(valid, it, R.size)
    Rz = np.nan_to_num(R)
    info = {'site': args.site, 't0': str(t0), 'span_years': R.size / sw.MIN_PER_YEAR,
            'valid_years': float(valid.sum() / sw.MIN_PER_YEAR),
            'val_start': str(t0 + np.timedelta64(iv, 'm')), 'test_start': str(t0 + np.timedelta64(it, 'm')),
            'end': str(t0 + np.timedelta64(R.size, 'm')),
            'test_valid_years': float(sum(e - s for s, e in segs) / sw.MIN_PER_YEAR),
            'mean_mm_per_year': float(np.nansum(R) / 60 / (valid.sum() / sw.MIN_PER_YEAR)),
            'wet_fraction_%': float(100 * np.mean(R[valid] > 0)),
            'p_exceed_%': {str(r): float(100 * np.mean(R[valid] > r)) for r in (1, 5, 10, 20, 34.75, 50, 99.39, 150)},
            'R_MAX': R_MAX, 'M120': M120, 'M26': M26}
    fc_rows, sw_rows = [], []
    for seed in [int(s) for s in args.seeds.split(',')]:
        for h in [int(x) for x in args.horizons.split(',')]:
            X, y, t = windows(R, h)
            tr, va, te = t < iv - h, (t >= iv) & (t < it - h), t >= it
            preds = {}
            for name in args.models.split(','):
                if seed > 0 and name in ('Persistence', 'AR(5)'):
                    continue                    # deterministic: fitted once
                t1 = time.time()
                m = models.make(name).fit(X[tr], y[tr], X[va], y[va], seed=seed)
                p = m.predict(X[te])
                row = {'site': args.site, 'seed': seed, 'h_min': h, 'model': name, 'n_train': int(tr.sum()),
                       'n_val': int(va.sum()), 'n_test': int(te.sum()), 'fit_s': round(time.time() - t1, 1),
                       'iters': getattr(m, 'epochs_run', getattr(m, 'n_iter_', ''))}
                row.update({k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else v)
                            for k, v in metrics(p, y[te]).items()})
                fc_rows.append(row)
                preds[name] = (t[te], p)
                print(args.site, seed, h, name, row['n_train'], row['n_test'], round(row['rmse'], 4),
                      row['fit_s'], flush=True)
            if seed == 0:
                sw_rows += switching_runs(args.site, seed, h, Rz, segs, preds, M120, M26)
            else:
                sw_rows += [r for r in switching_runs(args.site, seed, h, Rz, segs, preds, M120, M26)
                            if r['policy'] not in ('120 GHz only', 'Ideal dual-band', 'Oracle')]
    with open(os.path.join(OUT, f'{args.site}_forecast.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(fc_rows)
    with open(os.path.join(OUT, f'{args.site}_switching.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, SW_FIELDS)
        w.writeheader()
        w.writerows(sw_rows)
    with open(os.path.join(OUT, f'{args.site}_info.json'), 'w') as fh:
        json.dump(info, fh, indent=1)
    print(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()
