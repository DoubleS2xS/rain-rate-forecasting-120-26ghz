"""Time with the 120 GHz link in outage, over all 20 years and over the test years, for the ten
realisations of each case: shows how far the test-year outage of Table 7 is from the 0.1% design value
because of sampling. Output: results/validation/outage120.csv.
"""
from __future__ import annotations

import csv
import os

import numpy as np

import attenuation as att
import data
import synth

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'results', 'validation', 'outage120.csv')
MIN_PER_YEAR = 365.25 * 1440


def main():
    par = synth.load_params('itur')
    M120 = att.margins(par)[120.0]
    rows = []
    for case, dyn in synth.CASES.items():
        for seed in range(10):
            R, month, year = synth.synthesize(synth.case_seed(case, seed), **dyn)
            out = att.total_att(R, 120.0) > M120
            a, b = data.test_range(year)
            rows.append({'case': case, 'seed': seed,
                         'outage_all_min_per_year': round(out.sum() / (out.size / MIN_PER_YEAR), 2),
                         'outage_test_min_per_year': round(out[a:b].sum() / ((b - a) / MIN_PER_YEAR), 2),
                         'design_min_per_year': round(0.001 * MIN_PER_YEAR, 2)})
            print(rows[-1], flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
