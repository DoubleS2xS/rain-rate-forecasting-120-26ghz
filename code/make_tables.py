"""Aggregate the results into the tables of the manuscript (CSV, results/tables/).

    python make_tables.py
"""
from __future__ import annotations

import glob
import os
import re
import sys

import numpy as np
import pandas as pd

import attenuation as att
import synth
from run_forecast import RESULTS

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'itu_lib'))
import rain as rainlib      # noqa: E402
import itu_models as itu    # noqa: E402

OUT = os.path.join(RESULTS, 'tables')
MODELS = ['Persistence', 'AR(5)', 'GBM', 'MLP', 'LSTM', 'GRU']
CASE_LABEL = {'P1853': 'ITU-R P.1853-2 dynamics', 'SMOOTH3': 'Smoothed (tau_s = 3 min)'}
BUDGETS = (20.0, 40.0)        # fallback time budgets (h per year) for the switching comparison


def table_inputs():
    """Table 1: ITU-R inputs for Kuala Lumpur (P.837-7 Annex 1 monthly parameters)."""
    fn = synth.PARAMS_CSV
    df = pd.read_csv(fn, comment='#')
    t = df[['month', 'MT_mm', 't_C', 'P0_itur', 'rii_itur']].copy()
    t.columns = ['Month', 'MT (mm)', 'T (degC)', 'P0 (%)', 'r_ii (mm/h)']
    par = synth.load_params('itur')
    R = rainlib.R_annual([1.0, 0.1, 0.01], par)
    t.to_csv(os.path.join(OUT, 'T1_itur_inputs.csv'), index=False, float_format='%.3f')
    return {'R1': float(R[0]), 'R01': float(R[1]), 'R001': float(R[2]),
            'P_rain_year': float(rainlib.P_annual(1e-6, par)[0])}


def table_link():
    """Table 3: link parameters, margins and rain-rate thresholds."""
    par = synth.load_params('itur')
    M = att.margins(par)
    rows = []
    for f in (26.0, 120.0):
        k, a = itu.p838_coeffs(f, 'H')
        rows.append({'f (GHz)': f, 'k': k, 'alpha': a, 'A_gas (dB)': att.GAS_DB[f],
                     'design availability (%)': att.AVAIL[f], 'margin M (dB)': M[f],
                     'rain-rate threshold R* (mm/h)': att.rain_threshold(M[f], f)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'T2_link.csv'), index=False, float_format='%.4f')
    return df


def table_validation():
    """Table 4: synthetic series against P.837-7 (ensemble of 10 realisations of 20 years)."""
    q = pd.read_csv(os.path.join(RESULTS, 'validation', 'annual_quantiles.csv'))
    e = pd.read_csv(os.path.join(RESULTS, 'validation', 'events.csv'))
    a = pd.read_csv(os.path.join(RESULTS, 'validation', 'acf.csv'))
    rows = []
    for case in synth.CASES:
        r = {'case': case}
        for p in (1.0, 0.1, 0.01):
            s = q[(q.case == case) & np.isclose(q.p_percent, p)]
            r[f'R{p:g} P837'] = s.R_P837.iloc[0]
            r[f'R{p:g} mean'] = s.R_synth.mean()
            r[f'R{p:g} min'] = s.R_synth.min()
            r[f'R{p:g} max'] = s.R_synth.max()
        ee = e[e.case == case]
        for c in ('wet_percent', 'rain_events_per_year', 'event_median_min', 'event_p90_min',
                  'fade120_per_year', 'fade120_median_min', 'fade120_p90_min', 'fade26_per_year'):
            r[c] = ee[c].mean()
        aa = a[a.case == case].set_index('lag_min')
        for lag in (1, 5, 30):
            r[f'acf_R lag {lag}'] = aa.loc[lag, 'acf_R_mean']
            r[f'acf_G lag {lag}'] = aa.loc[lag, 'acf_G_theory']
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'T3_validation.csv'), index=False, float_format='%.4f')
    return df


def load_forecast(tag='forecast'):
    """All per-model result files of one run (CASE_sSEED_MODEL.csv); other CSVs in the folder are skipped."""
    files = [f for f in glob.glob(os.path.join(RESULTS, tag, '*.csv'))
             if re.search(r'_s\d+_[^_]+\.csv$', os.path.basename(f))]
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def table_forecast():
    """Table 5: forecast accuracy on the test years, mean and SD over the realisations."""
    f = load_forecast()
    pers = f[f.model == 'Persistence'][['case', 'seed', 'h_min', 'rmse', 'mae']].rename(
        columns={'rmse': 'rmse_p', 'mae': 'mae_p'})
    f = f.merge(pers, on=['case', 'seed', 'h_min'])
    f['skill_rmse_%'] = 100 * (1 - f.rmse / f.rmse_p)
    f['skill_mae_%'] = 100 * (1 - f.mae / f.mae_p)
    g = f.groupby(['case', 'h_min', 'model'])
    df = g.agg(n=('seed', 'count'), rmse=('rmse', 'mean'), rmse_sd=('rmse', 'std'), mae=('mae', 'mean'),
               mae_sd=('mae', 'std'), skill_rmse=('skill_rmse_%', 'mean'), skill_rmse_sd=('skill_rmse_%', 'std'),
               skill_mae=('skill_mae_%', 'mean'), skill_mae_sd=('skill_mae_%', 'std'),
               rmse_heavy=('rmse_heavy', 'mean'), rmse_A26=('rmse_A26_dB', 'mean'),
               rmse_A120=('rmse_A120_dB', 'mean'), rmse_A120_sd=('rmse_A120_dB', 'std'),
               bias=('bias', 'mean'), n_test=('n_test', 'mean'), fit_s=('fit_s', 'mean'),
               iters=('iters', 'mean')).reset_index()
    df['model'] = pd.Categorical(df.model, MODELS, ordered=True)
    df = df.sort_values(['case', 'h_min', 'model'])
    df.to_csv(os.path.join(OUT, 'T5_forecast.csv'), index=False, float_format='%.4f')
    return df


def outage_at_budget(d: pd.DataFrame, B: float) -> float:
    """Outage (min/yr) of one policy curve (over delta) at fallback time B (h/yr), linear interpolation.
    Returns NaN when the curve does not reach B."""
    d = d.sort_values('fallback_h_per_year')
    x, y = d.fallback_h_per_year.to_numpy(), d.outage_min_per_year.to_numpy()
    if B < x.min() or B > x.max():
        return np.nan
    return float(np.interp(B, x, y))


def table_switching(tag='forecast'):
    """Switching outcomes (mean and SD over the realisations)."""
    files = glob.glob(os.path.join(RESULTS, f'switching_{tag}', '*.csv'))
    s = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    rows = []
    for (case, seed, h, pol), d in s.groupby(['case', 'seed', 'h_min', 'policy']):
        r = {'case': case, 'seed': seed, 'h_min': h, 'policy': pol}
        if pol in ('120 GHz only', 'Ideal dual-band'):
            r['outage_delta0'] = d.outage_min_per_year.iloc[0]
            r['fallback_delta0'] = d.fallback_h_per_year.iloc[0]
            r['switches_delta0'] = d.switches_per_year.iloc[0]
            for B in BUDGETS:
                r[f'outage_at_{B:g}h'] = np.nan
        else:
            d0 = d[d.delta_dB == 0]
            r['outage_delta0'] = d0.outage_min_per_year.iloc[0]
            r['fallback_delta0'] = d0.fallback_h_per_year.iloc[0]
            r['switches_delta0'] = d0.switches_per_year.iloc[0]
            for B in BUDGETS:
                r[f'outage_at_{B:g}h'] = outage_at_budget(d, B)
            best = d.loc[d.outage_min_per_year.idxmin()]
            r['min_outage'] = best.outage_min_per_year
            r['fallback_at_min_outage'] = best.fallback_h_per_year
        rows.append(r)
    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(OUT, f'switching_{tag}_per_seed.csv'), index=False, float_format='%.3f')
    agg = per.groupby(['case', 'h_min', 'policy']).agg(['mean', 'std', 'count'])
    agg.columns = ['_'.join(c) for c in agg.columns]
    agg = agg.drop(columns=[c for c in agg.columns if c.startswith('seed_')]).reset_index()
    agg.to_csv(os.path.join(OUT, f'T8_switching_{tag}.csv'), index=False, float_format='%.3f')
    return agg


def load_optimal(tag='forecast'):
    files = glob.glob(os.path.join(RESULTS, f'optimal_{tag}', '*.csv'))
    if not files:
        return None
    o = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    key = ['case', 'seed', 'h_min']
    pers = o[o.model == 'Persistence'][key + ['rmse_allwet']].rename(columns={'rmse_allwet': 'rmse_p'})
    bay = o[o.model == 'Bayes-optimal'][key + ['rmse_allwet']].rename(columns={'rmse_allwet': 'rmse_b'})
    o = o.merge(pers, on=key).merge(bay, on=key)
    o['skill_allwet_%'] = 100 * (1 - o.rmse_allwet / o.rmse_p)
    o['attainable_%'] = 100 * (1 - o.rmse_b / o.rmse_p)
    o['realised_%'] = 100 * (o.rmse_p - o.rmse_allwet) / (o.rmse_p - o.rmse_b)
    return o


def table_optimal():
    """Table 6: all-wet test windows, models against the Bayes-optimal forecast (mean and SD over seeds)."""
    o = load_optimal('forecast')
    if o is None:
        return None
    g = o.groupby(['case', 'h_min', 'model'])
    df = g.agg(n=('seed', 'count'), rmse_allwet=('rmse_allwet', 'mean'), rmse_allwet_sd=('rmse_allwet', 'std'),
               mae_allwet=('mae_allwet', 'mean'), skill=('skill_allwet_%', 'mean'),
               skill_sd=('skill_allwet_%', 'std'), attainable=('attainable_%', 'mean'),
               attainable_sd=('attainable_%', 'std'), realised=('realised_%', 'mean'),
               realised_sd=('realised_%', 'std'), share_allwet=('share_allwet', 'mean'),
               share_pers_sqerr=('share_pers_sqerr_allwet', 'mean')).reset_index()
    df['model'] = pd.Categorical(df.model, ['Bayes-optimal'] + MODELS, ordered=True)
    df = df.sort_values(['case', 'h_min', 'model'])
    df.to_csv(os.path.join(OUT, 'T6_optimal.csv'), index=False, float_format='%.4f')
    return df


def table_sensitivity():
    """Sensitivity grid: skill of AR(5) and GBM over persistence and switching outage at the budgets."""
    f = load_forecast('sensitivity')
    f['s'] = f.case.str.extract(r'S([0-9.]+)_')[0].astype(float)
    f['tau_s'] = f.case.str.extract(r'_T([0-9.]+)')[0].astype(float)
    pers = f[f.model == 'Persistence'][['case', 'seed', 'h_min', 'rmse']].rename(columns={'rmse': 'rmse_p'})
    f = f.merge(pers, on=['case', 'seed', 'h_min'])
    f['skill_rmse_%'] = 100 * (1 - f.rmse / f.rmse_p)
    sk = f.groupby(['s', 'tau_s', 'h_min', 'model']).agg(rmse=('rmse', 'mean'),
                                                         skill=('skill_rmse_%', 'mean'),
                                                         skill_sd=('skill_rmse_%', 'std'),
                                                         n=('seed', 'count')).reset_index()
    o = load_optimal('sensitivity')
    if o is not None:
        o['s'] = o.case.str.extract(r'S([0-9.]+)_')[0].astype(float)
        o['tau_s'] = o.case.str.extract(r'_T([0-9.]+)')[0].astype(float)
        oo = o.groupby(['s', 'tau_s', 'h_min', 'model']).agg(
            skill_allwet=('skill_allwet_%', 'mean'), attainable=('attainable_%', 'mean'),
            realised=('realised_%', 'mean'), share_pers_sqerr=('share_pers_sqerr_allwet', 'mean')).reset_index()
        sk = sk.merge(oo, on=['s', 'tau_s', 'h_min', 'model'], how='left')
    sk.to_csv(os.path.join(OUT, 'T7_sensitivity_skill.csv'), index=False, float_format='%.4f')
    files = glob.glob(os.path.join(RESULTS, 'switching_sensitivity', '*.csv'))
    if files:
        s = pd.concat([pd.read_csv(x) for x in files], ignore_index=True)
        rows = []
        for (case, seed, h, pol), d in s.groupby(['case', 'seed', 'h_min', 'policy']):
            if pol in ('120 GHz only', 'Ideal dual-band'):
                rows.append({'case': case, 'seed': seed, 'h_min': h, 'policy': pol,
                             'outage_delta0': d.outage_min_per_year.iloc[0],
                             **{f'outage_at_{B:g}h': np.nan for B in BUDGETS}})
                continue
            rows.append({'case': case, 'seed': seed, 'h_min': h, 'policy': pol,
                         'outage_delta0': d[d.delta_dB == 0].outage_min_per_year.iloc[0],
                         **{f'outage_at_{B:g}h': outage_at_budget(d, B) for B in BUDGETS}})
        per = pd.DataFrame(rows)
        per['s'] = per.case.str.extract(r'S([0-9.]+)_')[0].astype(float)
        per['tau_s'] = per.case.str.extract(r'_T([0-9.]+)')[0].astype(float)
        sw = per.groupby(['s', 'tau_s', 'h_min', 'policy']).mean(numeric_only=True).reset_index()
        sw.drop(columns=['seed']).to_csv(os.path.join(OUT, 'T9_sensitivity_switching.csv'), index=False,
                                         float_format='%.3f')
    return sk


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    pd.set_option('display.width', 200)
    print(table_inputs())
    print(table_link().round(3).to_string(index=False))
    print(table_validation().round(2).T.to_string())
    print(table_forecast()[['case', 'h_min', 'model', 'n', 'rmse', 'mae', 'skill_rmse', 'skill_mae',
                            'rmse_A120']].round(3).to_string(index=False))
    op = table_optimal()
    if op is not None:
        print(op[['case', 'h_min', 'model', 'n', 'rmse_allwet', 'skill', 'attainable', 'realised',
                  'share_allwet', 'share_pers_sqerr']].round(3).to_string(index=False))
    sw = table_switching()
    cols = ['case', 'h_min', 'policy', 'outage_delta0_mean', 'fallback_delta0_mean',
            'outage_at_20h_mean', 'outage_at_40h_mean', 'outage_delta0_count']
    print(sw[[c for c in cols if c in sw.columns]].round(1).to_string(index=False))
    if glob.glob(os.path.join(RESULTS, 'sensitivity', '*.csv')) and \
            glob.glob(os.path.join(RESULTS, 'sensitivity', 'S*.csv')):
        print(table_sensitivity().round(2).to_string(index=False))
