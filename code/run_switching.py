"""Proactive 120 -> 26 GHz switching driven by the test forecasts of run_forecast.py.

    python run_switching.py CASE SEED [--tag forecast] [--horizons 2,5]

For every horizon h the reconfiguration latency is h minutes.  Policies: each model with stored
forecasts, the oracle (perfect forecast) and two references without forecasting: the 120 GHz link
alone and an ideal dual-band link with instantaneous switching.  The trigger offset delta (dB below
the 120 GHz margin) is swept from 0 to 15 dB; delta = 0 with the persistence forecast is classical
reactive switching.  Writes results/switching_<tag>/<CASE>_s<SEED>.csv.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os

import numpy as np

import attenuation as att
import data
import switching as sw
import synth
from run_forecast import RESULTS, WORK, pred_path

DELTAS = np.arange(0.0, 15.01, 1.0)
ETA = 3.0
FIELDS = ['case', 'seed', 'h_min', 'policy', 'delta_dB', 'outage_min_per_year', 'fallback_h_per_year',
          'switches_per_year', 'test_minutes']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('case')
    ap.add_argument('seed', type=int)
    ap.add_argument('--tag', default='forecast')
    ap.add_argument('--horizons', default='2,5')
    ap.add_argument('--s', type=float, default=None)
    ap.add_argument('--tau', type=float, default=None)
    ap.add_argument('--years', type=int, default=20)
    args = ap.parse_args()
    dyn = dict(synth.CASES.get(args.case, dict(s=1.0, tau_s=0.0)))
    if args.s is not None:
        dyn['s'] = args.s
    if args.tau is not None:
        dyn['tau_s'] = args.tau
    par = synth.load_params('itur')
    M = att.margins(par)
    M120, M26 = M[120.0], M[26.0]
    R, month, year = synth.synthesize(synth.case_seed(args.case, args.seed), args.years, **dyn)
    a, b = data.test_range(year)
    n = b - a
    A120 = att.total_att(R[a:b], 120.0)
    A26 = att.total_att(R[a:b], 26.0)
    rows = []

    def add(h, policy, delta, res):
        r = sw.per_year(res, n)
        rows.append({'case': args.case, 'seed': args.seed, 'h_min': h, 'policy': policy, 'delta_dB': delta,
                     'outage_min_per_year': round(r['outage_min_per_year'], 3),
                     'fallback_h_per_year': round(r['fallback_h_per_year'], 4),
                     'switches_per_year': round(r['switches_per_year'], 3), 'test_minutes': n})

    out120, out26 = A120 > M120, A26 > M26
    for h in [int(x) for x in args.horizons.split(',')]:
        add(h, '120 GHz only', np.nan, {'outage_min': int(out120.sum()), 'fallback_min': 0, 'switches': 0})
        add(h, 'Ideal dual-band', np.nan, {'outage_min': int(out26.sum()), 'fallback_min': int(out120.sum()),
                                           'switches': int(2 * np.sum(out120[1:] & ~out120[:-1]))})
        F = {}
        pat = pred_path(args.tag, args.case, args.seed, h, 'XXX').replace('XXX', '*')
        for fn in sorted(glob.glob(pat)):
            z = np.load(fn)
            name = fn.rsplit('_', 1)[1][:-4]
            Rf = np.zeros(n)
            Rf[z['t'] - a] = z['p']
            F[{'AR5': 'AR(5)'}.get(name, name)] = att.total_att(Rf, 120.0)
        Fo = np.full(n, att.GAS_DB[120.0])
        Fo[:n - h] = A120[h:]
        F['Oracle'] = Fo
        for policy, f in F.items():
            for d in DELTAS:
                add(h, policy, float(d), sw.simulate(f, A120, A26, M120, M26, float(d), ETA, h))
    os.makedirs(os.path.join(RESULTS, f'switching_{args.tag}'), exist_ok=True)
    with open(os.path.join(RESULTS, f'switching_{args.tag}', f'{args.case}_s{args.seed}.csv'), 'w',
              newline='') as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(args.case, args.seed, 'policies', sorted({r['policy'] for r in rows}))


if __name__ == '__main__':
    main()
