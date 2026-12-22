"""Check that the synthesizer has no systematic bias: probability of rain over 40 extra realisations.

The expected fraction of wet minutes equals the day-weighted mean of P0_ii exactly; a single
20-year realisation scatters around it (the slow component of P.1853-2 has a 5.4-h time constant).

    python check_bias.py      writes results/validation/bias_check.csv
"""
from __future__ import annotations

import csv
import os

import numpy as np

import synth
from run_forecast import RESULTS


def main(n_seeds: int = 40):
    par = synth.load_params('itur')
    month, _ = synth.calendar(20)
    P0 = np.array([par[m][0] for m in synth.MONTHS]) / 100.0
    expected = float(P0[month].mean())
    rows = []
    for k, case in enumerate(synth.CASES):
        ratio = []
        for seed in range(n_seeds):
            rng = np.random.default_rng(777000 + 500 * k + seed)
            R = synth.to_rain(synth.gaussian(month.size, rng, **synth.CASES[case]), month, par)
            ratio.append(float(np.mean(R > 0)) / expected)
        ratio = np.array(ratio)
        rows.append({'case': case, 'n_realisations': n_seeds, 'expected_wet_percent': 100 * expected,
                     'mean_ratio': ratio.mean(), 'sd_ratio': ratio.std(ddof=1),
                     'se_mean_ratio': ratio.std(ddof=1) / np.sqrt(n_seeds)})
        print(rows[-1])
    os.makedirs(os.path.join(RESULTS, 'validation'), exist_ok=True)
    with open(os.path.join(RESULTS, 'validation', 'bias_check.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
