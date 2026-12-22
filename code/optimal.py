"""Bayes-optimal forecast of the rain rate from the five most recent values: the ceiling of the benchmark.

When all five inputs of a window are wet, they fix five values of the Gaussian process G exactly,
because the mapping G -> R of synth.to_rain is monotone within a month.  Given G(t-4..t) = g,
G(t+h) is Gaussian with mean mu = c' S^-1 g and variance s2 = 1 - c' S^-1 c (S and c from the known
autocorrelation of G), so the minimum-mean-square-error forecast of R(t+h) is

    E[R(t+h) | inputs] = E[f(mu + s Z)],  Z ~ N(0, 1),

with f the P.837-7 mapping of the month of t+h.  No model that sees only the five rain rates can
have a lower mean-square error on these windows.  Windows with a dry input (rain onset or end) are
left out, because a zero input only bounds G from above.

    python optimal.py CASE SEED [--s S] [--tau TAU] [--tag forecast] [--horizons 2,5]

Writes results/optimal_<tag>/<CASE>_s<SEED>.csv: RMSE on the all-wet test windows of the
Bayes-optimal forecast and of every model whose test forecasts are found in $ML_RAIN_WORK, and the
share of the wet test windows (and of their persistence squared error) that the all-wet windows hold.
"""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy import stats

import data
import models
import synth
from run_forecast import RESULTS, pred_path

NODES, WEIGHTS = hermegauss(96)
WEIGHTS = WEIGHTS / WEIGHTS.sum()


def params_arrays(params):
    P0 = np.array([params[m][0] for m in synth.MONTHS]) / 100.0
    rii = np.array([params[m][1] for m in synth.MONTHS])
    return P0, rii


def rain_to_g(R, month, P0, rii):
    """Inverse of synth.to_rain for wet minutes (R > 0)."""
    u = stats.norm.sf((np.log(R / rii[month]) + 0.7938) / 1.26)
    return stats.norm.isf(P0[month] * u)


def g_to_rain(G, month, P0, rii):
    """synth.to_rain for an array of G values (month broadcast to G's shape)."""
    v = stats.norm.sf(G)
    p0 = P0[month]
    out = np.zeros_like(G)
    wet = v < p0
    out[wet] = rii[month][wet] * np.exp(-0.7938 + 1.26 * stats.norm.isf(v[wet] / p0[wet]))
    return out


def predictor(h: int, s: float, tau_s: float, L: int = data.L):
    """Weights a (for inputs ordered oldest..latest) and residual SD of the best predictor of G(t+h)."""
    rho = synth.acf_model(np.arange(0, L + h + 1, dtype=float), s, tau_s)
    i = np.arange(L)
    S = rho[np.abs(i[:, None] - i[None, :])]
    c = rho[h + i]                                   # input i is the value i minutes before t
    a = np.linalg.solve(S, c)
    var = float(1.0 - c @ a)
    return a[::-1].copy(), np.sqrt(max(var, 0.0))    # reversed: column 0 of X is the oldest input


def bayes_forecast(X, t, h, month, P0, rii, s, tau_s, chunk=20000):
    """E[R(t+h) | five wet inputs] for every row of X (all inputs > 0)."""
    a, sd = predictor(h, s, tau_s)
    L = X.shape[1]
    mon_in = month[t[:, None] + np.arange(-L + 1, 1)[None, :]]
    G = rain_to_g(X.astype(np.float64), mon_in, P0, rii)
    mu = G @ a
    m_out = month[t + h]
    out = np.empty(mu.size)
    for k in range(0, mu.size, chunk):
        sl = slice(k, k + chunk)
        Gq = mu[sl, None] + sd * NODES[None, :]
        mq = np.broadcast_to(m_out[sl, None], Gq.shape)
        out[sl] = g_to_rain(Gq, mq, P0, rii) @ WEIGHTS
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('case')
    ap.add_argument('seed', type=int)
    ap.add_argument('--s', type=float, default=None)
    ap.add_argument('--tau', type=float, default=None)
    ap.add_argument('--tag', default='forecast')
    ap.add_argument('--horizons', default='2,5')
    args = ap.parse_args()
    dyn = dict(synth.CASES.get(args.case, dict(s=1.0, tau_s=0.0)))
    if args.s is not None:
        dyn['s'] = args.s
    if args.tau is not None:
        dyn['tau_s'] = args.tau
    par = synth.load_params('itur')
    P0, rii = params_arrays(par)
    R, month, year = synth.synthesize(synth.case_seed(args.case, args.seed), 20, **dyn)
    rows = []
    for h in [int(x) for x in args.horizons.split(',')]:
        X, y, t, yr = data.windows(R, year, h)
        te = data.split_mask(yr, 'test')
        X, y, t = X[te], y[te].astype(np.float64), t[te]
        allwet = X.min(axis=1) > 0
        pers_err2 = (X[:, -1] - y) ** 2
        share_n = float(allwet.mean())
        share_mse = float(pers_err2[allwet].sum() / pers_err2.sum())
        pb = bayes_forecast(X[allwet], t[allwet], h, month, P0, rii, dyn['s'], dyn['tau_s'])
        yw = y[allwet]
        base = {'case': args.case, 'seed': args.seed, 'h_min': h, 's': dyn['s'], 'tau_s': dyn['tau_s'],
                'n_wet_test': int(t.size), 'n_allwet': int(allwet.sum()), 'share_allwet': round(share_n, 5),
                'share_pers_sqerr_allwet': round(share_mse, 5)}
        rows.append({**base, 'model': 'Bayes-optimal', 'rmse_allwet': float(np.sqrt(np.mean((pb - yw) ** 2))),
                     'mae_allwet': float(np.mean(np.abs(pb - yw)))})
        for name in models.MODEL_NAMES:
            fn = pred_path(args.tag, args.case, args.seed, h, name)
            if not os.path.exists(fn):
                continue
            z = np.load(fn)
            assert np.array_equal(z['t'], t), fn
            p = z['p'].astype(np.float64)[allwet]
            rows.append({**base, 'model': name, 'rmse_allwet': float(np.sqrt(np.mean((p - yw) ** 2))),
                         'mae_allwet': float(np.mean(np.abs(p - yw)))})
    out = os.path.join(RESULTS, f'optimal_{args.tag}')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f'{args.case}_s{args.seed}.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r['h_min'], r['model'], round(r['rmse_allwet'], 4), round(r['mae_allwet'], 4), r['n_allwet'],
              r['share_allwet'], r['share_pers_sqerr_allwet'])


if __name__ == '__main__':
    main()
