"""Train and test the forecasting models on one 20-year realisation of a dynamics case.

    python run_forecast.py CASE SEED [--models Persistence,AR(5),GBM,MLP,LSTM,GRU] [--horizons 2,5]

Writes results/<tag>/<CASE>_s<SEED>_<MODEL>.csv (one row per horizon) and the test forecasts to
$ML_RAIN_WORK/pred_<tag>_<CASE>_s<SEED>_h<H>_<MODEL>.npz (used by run_switching.py).
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np

import attenuation as att
import data
import models
import synth

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.environ.get('ML_RAIN_RESULTS', os.path.join(HERE, '..', 'results'))
WORK = os.environ.get('ML_RAIN_WORK', os.path.join(HERE, '..', 'work'))

FIELDS = ['case', 'seed', 'h_min', 'model', 'n_train', 'n_val', 'n_test', 'rmse', 'mae', 'bias', 'r2',
          'rmse_heavy', 'n_heavy', 'rmse_A26_dB', 'rmse_A120_dB', 'mae_A120_dB', 'fit_s', 'iters']
HEAVY = 20.0          # mm/h, threshold of the 'heavy rain' error


def fname(model: str) -> str:
    return model.replace('(', '').replace(')', '')


def pred_path(tag: str, case: str, seed: int, h: int, model: str) -> str:
    return os.path.join(WORK, f'pred_{tag}_{case}_s{seed}_h{h}_{fname(model)}.npz')


def metrics(p, y):
    e = p - y
    heavy = y >= HEAVY
    a26 = att.rain_att(p, 26.0) - att.rain_att(y, 26.0)
    a120 = att.rain_att(p, 120.0) - att.rain_att(y, 120.0)
    return {'rmse': np.sqrt(np.mean(e ** 2)), 'mae': np.mean(np.abs(e)), 'bias': np.mean(e),
            'r2': 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2),
            'rmse_heavy': np.sqrt(np.mean(e[heavy] ** 2)), 'n_heavy': int(heavy.sum()),
            'rmse_A26_dB': np.sqrt(np.mean(a26 ** 2)), 'rmse_A120_dB': np.sqrt(np.mean(a120 ** 2)),
            'mae_A120_dB': np.mean(np.abs(a120))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('case')
    ap.add_argument('seed', type=int)
    ap.add_argument('--models', default=','.join(models.MODEL_NAMES))
    ap.add_argument('--horizons', default='2,5')
    ap.add_argument('--s', type=float, default=None, help='override time-scale factor')
    ap.add_argument('--tau', type=float, default=None, help='override smoothing time (min)')
    ap.add_argument('--years', type=int, default=20)
    ap.add_argument('--tag', default='forecast')
    args = ap.parse_args()
    dyn = dict(synth.CASES.get(args.case, dict(s=1.0, tau_s=0.0)))
    if args.s is not None:
        dyn['s'] = args.s
    if args.tau is not None:
        dyn['tau_s'] = args.tau
    names = args.models.split(',')
    os.makedirs(os.path.join(RESULTS, args.tag), exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    R, month, year = synth.synthesize(synth.case_seed(args.case, args.seed), args.years, **dyn)
    rows = {n: [] for n in names}
    for h in [int(x) for x in args.horizons.split(',')]:
        X, y, t, yr = data.windows(R, year, h)
        tr, va, te = (data.split_mask(yr, s) for s in ('train', 'val', 'test'))
        for name in names:
            t0 = time.time()
            m = models.make(name).fit(X[tr], y[tr], X[va], y[va], seed=args.seed)
            p = m.predict(X[te])
            fit_s = time.time() - t0
            np.savez_compressed(pred_path(args.tag, args.case, args.seed, h, name),
                                t=t[te].astype(np.int64), y=y[te], p=p.astype(np.float32))
            row = {'case': args.case, 'seed': args.seed, 'h_min': h, 'model': name,
                   'n_train': int(tr.sum()), 'n_val': int(va.sum()), 'n_test': int(te.sum()),
                   'fit_s': round(fit_s, 1),
                   'iters': getattr(m, 'epochs_run', getattr(m, 'n_iter_', ''))}
            row.update({k: (round(float(v), 5) if isinstance(v, float) or isinstance(v, np.floating) else v)
                        for k, v in metrics(p, y[te]).items()})
            rows[name].append(row)
            print(args.case, args.seed, h, name, round(row['rmse'], 4), round(row['mae'], 4), row['fit_s'],
                  flush=True)
    for name, rr in rows.items():
        with open(os.path.join(RESULTS, args.tag, f'{args.case}_s{args.seed}_{fname(name)}.csv'), 'w',
                  newline='') as fh:
            w = csv.DictWriter(fh, FIELDS)
            w.writeheader()
            w.writerows(rr)


if __name__ == '__main__':
    main()
