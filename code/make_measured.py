"""Tables and figure of the check against open tropical measurements (results/measured/).

    python make_measured.py     -> results/tables/T10_measured_sites.csv, T11_measured_forecast.csv,
                                   T12_measured_switching.csv, figures/Fig8_measured.(png|pdf)
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

import make_figures as mf
import measured
from check_dynamics import acf
from make_tables import outage_at_budget
from run_measured import OUT as MOUT, load_qc
from run_forecast import RESULTS

plt = mf.plt
TAB = os.path.join(RESULTS, 'tables')
SITES = list(measured.SITES)
LABEL = {'ATTO_RD80': 'ATTO RD-80', 'ATTO_PARSIVEL': 'ATTO Parsivel2', 'TJSJ': 'San Juan',
         'PGUM': 'Guam', 'KMIA': 'Miami'}
INSTR = {'ATTO_RD80': 'Disdrometer RD-80', 'ATTO_PARSIVEL': 'Disdrometer Parsivel2',
         'TJSJ': 'ASOS gauge', 'PGUM': 'ASOS gauge', 'KMIA': 'ASOS gauge'}
KOPPEN = {'ATTO_RD80': 'Af', 'ATTO_PARSIVEL': 'Af', 'TJSJ': 'Am', 'PGUM': 'Af', 'KMIA': 'Am'}
SC = {'ATTO_RD80': '#2a78d6', 'ATTO_PARSIVEL': '#1baf7a', 'TJSJ': '#eb6834', 'PGUM': '#eda100',
      'KMIA': '#e87ba4'}
BUDGET = 40.0
LEARNED = ['GBM', 'MLP', 'LSTM', 'GRU']


def table_sites():
    ccdf = pd.read_csv(os.path.join(MOUT, 'ccdf.csv'))
    import itur
    rows = []
    for s in SITES:
        info = json.load(open(os.path.join(MOUT, f'{s}_info.json')))
        _, R = load_qc(s)
        v = R[np.isfinite(R)]
        m = measured.SITES[s]
        r001_itu = float(getattr(x := itur.models.itu837.rainfall_rate(m['lat'], m['lon'], 0.01), 'value', x))
        P0_itu = float(getattr(x := itur.models.itu837.rainfall_probability(m['lat'], m['lon']), 'value', x))
        c = ccdf[(ccdf.site == s) & (ccdf.R_mm_h == 34.75)].iloc[0]
        a = acf(R, [1, 5])
        rows.append({'site': s, 'label': LABEL[s], 'instrument': INSTR[s], 'koppen': KOPPEN[s],
                     'lat': m['lat'], 'lon': m['lon'],
                     'first_year': int(info['t0'][:4]), 'last_year': int(info['end'][:4]),
                     'valid_years': info['valid_years'], 'test_years': info['test_valid_years'],
                     'mm_per_year': info['mean_mm_per_year'], 'wet_%': 100 * np.mean(v > 0), 'P0_itu_%': P0_itu,
                     'R001_measured': float(np.quantile(v, 1 - 1e-4)), 'R001_itu': r001_itu,
                     'p_above_120thr_measured_%': c['p_measured_%'], 'p_above_120thr_itu_%': c['p_p837_%'],
                     'acf1': a[0], 'acf5': a[1]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(TAB, 'T10_measured_sites.csv'), index=False, float_format='%.4f')
    return df


def table_forecast():
    rows = []
    folds = pd.read_csv(os.path.join(MOUT, 'folds.csv'))
    for s in SITES:
        d = pd.read_csv(os.path.join(MOUT, f'{s}_forecast.csv'))
        for h in (2, 5):
            q = d[d.h_min == h]
            p = q[q.model == 'Persistence'].rmse.mean()
            fo = folds[(folds.site == s) & (folds.h_min == h)]
            for mname, g in q.groupby('model', sort=False):
                rows.append({'site': s, 'h_min': h, 'model': mname, 'n_seeds': len(g), 'n_train': g.n_train.iloc[0],
                             'n_test': g.n_test.iloc[0], 'rmse': g.rmse.mean(), 'rmse_sd': g.rmse.std(),
                             'skill_%': 100 * (1 - g.rmse.mean() / p), 'rmse_A120': g.rmse_A120_dB.mean(),
                             'rmse_heavy': g.rmse_heavy.mean(),
                             'fold_skill_ar5_mean': fo['skill_ar5_%'].mean(),
                             'fold_skill_gbm_mean': fo['skill_gbm_%'].mean(),
                             'fold_gain_min': (fo['skill_gbm_%'] - fo['skill_ar5_%']).min(),
                             'fold_gain_max': (fo['skill_gbm_%'] - fo['skill_ar5_%']).max()})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(TAB, 'T11_measured_forecast.csv'), index=False, float_format='%.4f')
    return df


def table_switching():
    rows = []
    for s in SITES:
        sw = pd.read_csv(os.path.join(MOUT, f'{s}_switching.csv'))
        for h in (2, 5):
            q = sw[sw.h_min == h]
            r = {'site': s, 'h_min': h, 'test_years': q.test_minutes.iloc[0] / (365.25 * 1440)}
            for pol in ('120 GHz only', 'Ideal dual-band'):
                d = q[q.policy == pol].iloc[0]
                r[f'{pol}_outage'] = d.outage_min_per_year
                r[f'{pol}_fallback'] = d.fallback_h_per_year
            for pol in ['Persistence', 'AR(5)'] + LEARNED + ['Oracle']:
                d = q[q.policy == pol].groupby('delta_dB').mean(numeric_only=True).reset_index()
                d0 = d[d.delta_dB == 0].iloc[0]
                r[f'{pol}_outage_d0'] = d0.outage_min_per_year
                r[f'{pol}_fallback_d0'] = d0.fallback_h_per_year
                r[f'{pol}_outage_B{BUDGET:g}'] = outage_at_budget(d, BUDGET)
            best = min(LEARNED + ['AR(5)'], key=lambda p: r[f'{p}_outage_B{BUDGET:g}'])
            r['best'] = best
            r['best_outage_B'] = r[f'{best}_outage_B{BUDGET:g}']
            r['gain_best_vs_pers_%'] = 100 * (1 - r['best_outage_B'] / r[f'Persistence_outage_B{BUDGET:g}'])
            r['gain_oracle_vs_pers_%'] = 100 * (1 - r[f'Oracle_outage_B{BUDGET:g}'] / r[f'Persistence_outage_B{BUDGET:g}'])
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(TAB, 'T12_measured_switching.csv'), index=False, float_format='%.3f')
    return df


def synthetic_skill():
    """AR(5) skill (%) on the ITU-R series (Table 5, mean of ten realisations) and on the same series
    seen through a tipping bucket (check_gauge.py, three realisations)."""
    t5 = pd.read_csv(os.path.join(TAB, 'T5_forecast.csv'))
    g = pd.read_csv(os.path.join(MOUT, 'synthetic_gauge.csv'))
    out = {}
    for case in ('P1853', 'SMOOTH3'):
        for h in (2, 5):
            out[(case, h)] = float(t5[(t5.case == case) & (t5.h_min == h) & (t5.model == 'AR(5)')].skill_rmse.iloc[0])
            out[(case + '_gauge', h)] = float(g[(g.case == case) & (g.h_min == h) & (g.series == 'gauge')]['skill_ar5_%'].mean())
    return out


def figure(fc):
    ccdf = pd.read_csv(os.path.join(MOUT, 'ccdf.csv'))
    ac = pd.read_csv(os.path.join(MOUT, 'acf.csv'))
    syn = synthetic_skill()
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.2))
    ax = axs[0, 0]
    for s in SITES:
        c = ccdf[ccdf.site == s]
        ax.plot(c.R_mm_h, c['p_measured_%'], color=SC[s], marker='o', ms=2.5, label=LABEL[s])
        ax.plot(c.R_mm_h, c['p_p837_%'], color=SC[s], ls=':', lw=1.1, marker='o', ms=2.5, mfc='none')
    ax.plot([], [], color=mf.INK2, ls=':', lw=1.1, marker='o', ms=2.5, mfc='none', label='ITU-R P.837-7 at the site')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(1, 200)
    ax.set_ylim(1e-3, 10)
    ax.axvline(34.75, color=mf.INK2, lw=0.8, ls='--')
    ax.text(36, 3, '120 GHz\nthreshold', fontsize=7, color=mf.INK2, va='top')
    ax.set_xlabel('Rain rate (mm/h)')
    ax.set_ylabel('Time exceeded (%)')
    ax.legend(loc='lower left', fontsize=6.5)
    mf.panel(ax, 'a')
    ax = axs[0, 1]
    for s in SITES:
        a = ac[ac.series == s]
        ax.plot(a.lag_min, a.acf, color=SC[s], marker='o', ms=2.5, markevery=3, label=LABEL[s])
    for case, ls in (('P1853', '--'), ('SMOOTH3', '-.')):
        a = ac[ac.series == case]
        ax.plot(a.lag_min, a.acf, color=mf.INK, ls=ls, lw=1.2, marker='o', ms=2.5, mfc='none', markevery=3, label={'P1853': 'ITU-R series, P.1853-2 dynamics', 'SMOOTH3': 'ITU-R series, smoothed (3 min)'}[case])
    ax.set_xlabel('Lag (min)')
    ax.set_ylabel('Autocorrelation of the rain rate')
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 1)
    hs = [l for l in ax.get_lines() if l.get_label().startswith('ITU-R')]
    ax.legend(handles=hs, loc='lower left', fontsize=6.5)
    ax.text(29, 0.97, 'Measured: colours as in (a)', ha='right', va='top', fontsize=7, color=mf.INK2)
    mf.panel(ax, 'b')
    for ax, h, letter in ((axs[1, 0], 2, 'c'), (axs[1, 1], 5, 'd')):
        x = np.arange(len(SITES))
        for j, m in enumerate(['AR(5)'] + LEARNED):
            y = [fc[(fc.site == s) & (fc.h_min == h) & (fc.model == m)]['skill_%'].iloc[0] for s in SITES]
            ax.plot(x + (j - 2) * 0.09, y, ls='none', marker=mf.MK[m], color=mf.C[m], ms=4.5, label=m)
        for key, ls, lab in (('P1853', '--', 'ITU-R, P.1853-2'), ('SMOOTH3', '-.', 'ITU-R, smoothed'),
                             ('P1853_gauge', ':', 'ITU-R, P.1853-2 via gauge')):
            ax.axhline(syn[(key, h)], color=mf.INK2, ls=ls, lw=1.0, label=f'AR(5), {lab}')
        ax.axvline(1.5, color=mf.GRID, lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([LABEL[s].replace(' ', '\n', 1) for s in SITES])
        ax.set_ylabel('RMSE reduction vs persistence (%)')
        ax.set_ylim(0, 32)
        ax.grid(axis='x', visible=False)
        ax.text(0.5, 31, 'Disdrometers', ha='center', fontsize=7, color=mf.INK2, va='top')
        ax.text(3, 31, 'Rain gauges (0.254 mm)', ha='center', fontsize=7, color=mf.INK2, va='top')
        mf.panel(ax, letter)
    hs, ls_ = axs[1, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(hs, ls_, loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.0))
    mf.save(fig, 'Fig8_measured')


def main():
    os.makedirs(TAB, exist_ok=True)
    print(table_sites().round(3).to_string())
    fc = table_forecast()
    print(fc[['site', 'h_min', 'model', 'rmse', 'skill_%']].round(3).to_string())
    print(table_switching().round(1).T.to_string())
    figure(fc)


if __name__ == '__main__':
    main()
