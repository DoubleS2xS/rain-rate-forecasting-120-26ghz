"""Recompute the ITU-R inputs of Table 1 from the digital maps and compare them with the data file.

    python check_params.py

The '_itur' columns of data/kl_p837_monthly_params.csv (used by every script of the study) are the
P.837-7 Annex 1 parameters for Kuala Lumpur from the monthly total rainfall maps of P.837-7 and the
monthly mean surface temperature of P.1510-1, read with ITU-Rpy 0.4.0. This script recomputes them
and prints the largest difference; it changes no file.
"""
from __future__ import annotations

import numpy as np

import synth
from itu_lib import rain

LAT, LON = 3.139, 101.687


def main():
    ref = synth.load_params('itur')
    new = rain.itur_params(LAT, LON)
    worst = 0.0
    print(f'{"month":<10} {"P0 file":>9} {"P0 now":>9} {"rii file":>9} {"rii now":>9}')
    for m in synth.MONTHS:
        p0f, riif = ref[m][:2]
        p0n, riin = new[m][:2]
        worst = max(worst, abs(p0f - p0n) / p0f, abs(riif - riin) / riif)
        print(f'{m:<10} {p0f:9.5f} {p0n:9.5f} {riif:9.5f} {riin:9.5f}')
    print(f'largest relative difference: {worst:.2e}')
    if worst > 1e-4:
        raise SystemExit('the data file does not match the ITU-R maps read now')


if __name__ == '__main__':
    np.seterr(all='ignore')
    main()
