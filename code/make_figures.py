"""Figures of the manuscript (PNG 300 dpi and PDF) from the result files.

    python make_figures.py [--only 1,2,...]

Needs results/ (run_validation.py, run_jobs.sh, run_switching.py, run_sensitivity.sh, run_optimal.sh, make_tables.py)
and, for Figs 2, 4 and 7 of the manuscript, the test forecasts in $ML_RAIN_WORK.
The numbers in the file names are not the figure numbers of the manuscript; ../README.md gives both.
"""
from __future__ import annotations

import argparse
import glob
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
from matplotlib.patches import FancyBboxPatch         # noqa: E402
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullFormatter  # noqa: E402
from scipy.signal import lfilter                      # noqa: E402

import attenuation as att                             # noqa: E402
import data                                           # noqa: E402
import synth                                          # noqa: E402
from run_forecast import RESULTS, WORK, pred_path     # noqa: E402

FIG = os.environ.get('ML_RAIN_FIGURES', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures'))

# colours (validated categorical order; neutral references for persistence and oracle)
C = {'AR(5)': '#2a78d6', 'GBM': '#eb6834', 'MLP': '#1baf7a', 'LSTM': '#eda100', 'GRU': '#e87ba4',
     'Persistence': '#6f6e69', 'Oracle': '#0b0b0b'}
MK = {'AR(5)': 's', 'GBM': 'D', 'MLP': '^', 'LSTM': 'v', 'GRU': 'o', 'Persistence': 'x', 'Oracle': None}
CASE_C = {'P1853': '#2a78d6', 'SMOOTH3': '#eb6834'}
CASE_LABEL = {'P1853': 'ITU-R P.1853-2 dynamics', 'SMOOTH3': 'Smoothed, $\\tau_s$ = 3 min'}
SEQ = ['#9ec5f4', '#2a78d6', '#104281']
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7, 'axes.edgecolor': INK2,
    'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True,
    'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
    'lines.linewidth': 1.4, 'legend.frameon': False, 'savefig.dpi': 300, 'figure.dpi': 110})


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + '.png'), bbox_inches='tight')
    fig.savefig(os.path.join(FIG, name + '.pdf'), bbox_inches='tight')
    plt.close(fig)
    print('saved', name)


def panel(ax, letter):
    ax.text(-0.13, 1.04, f'({letter})', transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom')


# --------------------------------------------------------------------------- Fig1 method
def fig1():
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    W, H = 21.5, 12.0
    X = [1.0, 26.0, 51.0, 76.5]
    Y = [48.0, 27.0, 4.0]

    def box(c, r, text, fc, ec):
        x, y = X[c], Y[r]
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle='round,pad=0.3,rounding_size=1.5', fc=fc, ec=ec,
                                    lw=0.9))
        ax.text(x + W / 2, y + H / 2, text, ha='center', va='center', fontsize=6.4, color=INK, linespacing=1.3)

    def arrow(x0, y0, x1, y1):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle='-|>', color=INK2, lw=0.9, shrinkA=0, shrinkB=0))

    itu, itu_e = '#f3f6fb', '#2a78d6'
    syn, syn_e = '#fbf1ec', '#eb6834'
    ml, ml_e = '#eef8f3', '#1baf7a'
    box(0, 0, 'ITU-R P.837-7 maps\n(monthly rainfall) and\nP.1510-1 (temperature)', itu, itu_e)
    box(1, 0, 'Monthly lognormal law\n$P_{0,ii}$ and $r_{ii}$\nfor Kuala Lumpur', itu, itu_e)
    box(2, 0, 'Threshold and\nconditional lognormal\nmapping', syn, syn_e)
    box(3, 0, '1-min rain rate\n10 series of 20 years', syn, syn_e)
    box(0, 1, 'ITU-R P.1853-2\ntwo-filter dynamics\n$\\beta_1$, $\\beta_2$ and weights', itu, itu_e)
    box(1, 1, 'Gaussian process $G(t)$\nat 1-min steps\n(options $s$, $\\tau_s$)', syn, syn_e)
    box(3, 1, 'Chronological split\ntraining: years 0-13\nvalidation: years 14-16\ntest: years 17-19', ml, ml_e)
    box(3, 2, 'Forecast $\\hat R(t+h)$\nfrom five latest rates\nh = 2, 5 min; six models', ml, ml_e)
    box(2, 2, 'ITU-R P.838-3, P.530\nand P.676 (1.3 km)\n$\\hat A(t+h)$ at 26, 120 GHz', itu, itu_e)
    box(1, 2, 'Switching controller\ntrigger $M_{120}-\\delta$\nhysteresis $\\eta$, latency h', syn, syn_e)
    box(0, 2, 'Outage, time on\n26 GHz fallback\nand switches', itu, itu_e)
    ym = [y + H / 2 for y in Y]
    arrow(X[0] + W + 0.6, ym[0], X[1] - 0.6, ym[0])
    arrow(X[1] + W + 0.6, ym[0], X[2] - 0.6, ym[0])
    arrow(X[2] + W + 0.6, ym[0], X[3] - 0.6, ym[0])
    arrow(X[0] + W + 0.6, ym[1], X[1] - 0.6, ym[1])
    arrow(X[1] + W + 0.6, ym[1] + 2, X[2] + 4, Y[0] - 0.6)
    arrow(X[3] + W / 2, Y[0] - 0.6, X[3] + W / 2, Y[1] + H + 0.6)
    arrow(X[3] + W / 2, Y[1] - 0.6, X[3] + W / 2, Y[2] + H + 0.6)
    arrow(X[3] - 0.6, ym[2], X[2] + W + 0.6, ym[2])
    arrow(X[2] - 0.6, ym[2], X[1] + W + 0.6, ym[2])
    arrow(X[1] - 0.6, ym[2], X[0] + W + 0.6, ym[2])
    save(fig, 'Fig1_method')


# --------------------------------------------------------------------------- Fig2 example series
def fig2():
    par = synth.load_params('itur')
    M = att.margins(par)
    seed = synth.case_seed('P1853', 0)
    rng = np.random.default_rng(seed)
    month, year = synth.calendar(20)
    G = synth.gaussian(month.size, rng, 1.0, 0.0)
    R0 = synth.to_rain(G, month, par)
    b = np.exp(-1.0 / 3.0)
    Gs = lfilter([1 - b], [1, -b], G) / np.sqrt(synth._var_smooth(1.0, 3.0))
    R3 = synth.to_rain(Gs, month, par)
    a0, a1 = data.test_range(year)
    Rs = att.rain_threshold(M[120.0], 120.0)
    over = (R0[a0:a1] > Rs).astype(float)
    win = 360
    cnt = np.convolve(over, np.ones(win), 'valid')
    j = int(np.argmax(cnt))
    centre = j + int(np.median(np.flatnonzero(over[j:j + win])))
    i0 = a0 + centre - win // 2
    sl = slice(i0, i0 + win)
    t = np.arange(win) / 60.0
    fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.0), sharex=True)
    ax = axs[0]
    ax.plot(t, R0[sl], color=CASE_C['P1853'], lw=1.0, label=CASE_LABEL['P1853'])
    ax.plot(t, R3[sl], color=CASE_C['SMOOTH3'], lw=1.0, label=CASE_LABEL['SMOOTH3'] + ' (same noise)')
    ax.axhline(Rs, color=INK2, lw=0.8, ls='--', label=f'120 GHz outage threshold ({Rs:.1f} mm/h)')
    ax.set_ylabel('Rain rate (mm/h)')
    ax.legend(loc='upper left', bbox_to_anchor=(0.0, 0.93))
    panel(ax, 'a')
    ax = axs[1]
    A120 = att.total_att(R0[sl], 120.0)
    A26 = att.total_att(R0[sl], 26.0)
    ax.plot(t, A120, color=INK, lw=1.0, label='120 GHz')
    ax.plot(t, A26, color='#1baf7a', lw=1.0, label='26 GHz')
    ax.axhline(M[120.0], color=INK, lw=0.8, ls='--', label=f'120 GHz fade margin ({M[120.0]:.1f} dB)')
    ax.axhline(M[26.0], color='#1baf7a', lw=0.8, ls='--', label=f'26 GHz fade margin ({M[26.0]:.1f} dB)')
    ax.set_ylabel('Attenuation (dB)')
    ax.set_xlabel('Time (h)')
    ax.legend(loc='upper left', bbox_to_anchor=(0.0, 1.0), ncol=2)
    panel(ax, 'b')
    save(fig, 'Fig2_example')


# --------------------------------------------------------------------------- Fig3 validation
def fig3():
    v = os.path.join(RESULTS, 'validation')
    cc = pd.read_csv(os.path.join(v, 'annual_ccdf.csv'))
    mo = pd.read_csv(os.path.join(v, 'monthly.csv'))
    ac = pd.read_csv(os.path.join(v, 'acf.csv'))
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    ax = axs[0]
    ref = cc[cc.case == 'P1853']
    ax.plot(ref.R_mmh, ref.P837_percent, color=INK, lw=1.6, marker='o', ms=2.5, markevery=0.08, label='ITU-R P.837-7')
    for case in synth.CASES:
        d = cc[cc.case == case]
        ax.fill_between(d.R_mmh, d.min_percent.clip(lower=1e-5), d.max_percent, color=CASE_C[case], alpha=0.15,
                        lw=0)
        ax.plot(d.R_mmh, d.mean_percent, color=CASE_C[case], lw=1.0, ls='--', marker='o', ms=2.5, mfc='none',
                markevery=(0.04, 0.08), label=CASE_LABEL[case])
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(0.5, 300)
    ax.set_ylim(1e-4, 10)
    ax.set_xlabel('Rain rate (mm/h)')
    ax.set_ylabel('Time exceeded (% of year)')
    ax.legend(loc='lower left')
    panel(ax, 'a')
    ax = axs[1]
    mnames = [m[:3] for m in synth.MONTHS]
    x = np.arange(12)
    r = 10.0
    ref = mo[(mo.case == 'P1853') & (mo.R_mmh == r)]
    ax.plot(x, ref.P837_percent, color=INK, lw=1.4, marker='o', ms=3, label='ITU-R P.837-7')
    for k, case in enumerate(synth.CASES):
        d = mo[(mo.case == case) & (mo.R_mmh == r)]
        off = -0.15 + 0.3 * k
        ax.errorbar(x + off, d.mean_percent, yerr=[d.mean_percent - d.min_percent, d.max_percent - d.mean_percent],
                    fmt='none', ecolor=CASE_C[case], elinewidth=0.9, capsize=1.5)
        ax.plot(x + off, d.mean_percent, ls='none', marker='s', ms=3, color=CASE_C[case])
    ax.set_xticks(x, mnames, rotation=90)
    ax.set_ylabel('Time with R > 10 mm/h (% of month)')
    ax.set_ylim(0, None)
    panel(ax, 'b')
    ax = axs[2]
    for case in synth.CASES:
        d = ac[(ac.case == case) & (ac.lag_min <= 120)]
        ax.plot(d.lag_min, d.acf_G_theory, color=CASE_C[case], lw=1.0, ls='--', marker='o', ms=2.5, mfc='none',
                markevery=0.1)
        ax.plot(d.lag_min, d.acf_R_mean, color=CASE_C[case], lw=1.4, marker='o', ms=2.5, markevery=0.1)
    ax.plot([], [], color=INK2, ls='--', lw=1.0, marker='o', ms=2.5, mfc='none', label='Gaussian process (theory)')
    ax.plot([], [], color=INK2, lw=1.4, marker='o', ms=2.5, label='Rain rate (synthetic)')
    ax.set_xlabel('Lag (min)')
    ax.set_ylabel('Autocorrelation')
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 1.02)
    ax.legend(loc='upper right')
    panel(ax, 'c')
    fig.tight_layout(w_pad=1.6)
    save(fig, 'Fig3_validation')


# --------------------------------------------------------------------------- Fig4 forecast skill
def fig4():
    """RMSE reduction against persistence on the all-wet test windows, with the Bayes-optimal ceiling."""
    t6 = pd.read_csv(os.path.join(RESULTS, 'tables', 'T6_optimal.csv'))
    models = ['AR(5)', 'GBM', 'MLP', 'LSTM', 'GRU']
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for k, case in enumerate(synth.CASES):
        ax = axs[k]
        x = np.arange(len(models))
        for j, h in enumerate((2, 5)):
            d = t6[(t6.case == case) & (t6.h_min == h)].set_index('model')
            dm = d.reindex(models)
            xx = x - 0.19 + 0.38 * j
            ax.bar(xx, dm.skill, width=0.36, color=SEQ[1 + j], label=f'{h}-min horizon',
                   yerr=dm.skill_sd, error_kw=dict(elinewidth=0.8, capsize=2, ecolor=INK2))
            att_ = d.loc['Bayes-optimal', 'attainable']
            ax.hlines(att_, xx[0] - 0.22, xx[-1] + 0.22, color=SEQ[1 + j], lw=1.1, ls='--',
                      label=f'Bayes-optimal ceiling, {h} min')
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(x, models)
        ax.set_xlim(-0.6, len(models) - 0.4)
        ax.grid(axis='x', visible=False)
        panel(ax, 'ab'[k])
    axs[0].set_ylabel('RMSE reduction vs persistence (%)')
    hd, lb = axs[0].get_legend_handles_labels()
    order = [lb.index(x) for x in ('2-min horizon', '5-min horizon', 'Bayes-optimal ceiling, 2 min',
                                   'Bayes-optimal ceiling, 5 min')]
    axs[0].legend([hd[i] for i in order], [lb[i] for i in order], loc='upper left')
    fig.tight_layout(w_pad=1.5)
    save(fig, 'Fig4_skill')


# --------------------------------------------------------------------------- Fig5 errors by rain class
BINS = [0, 2, 5, 10, 20, 35, 60, 1000]
BIN_LAB = ['0-2', '2-5', '5-10', '10-20', '20-35', '35-60', '>60']


def class_errors(case, h, model, f):
    num = np.zeros(len(BINS) - 1)
    cnt = np.zeros(len(BINS) - 1)
    for fn in sorted(glob.glob(pred_path('forecast', case, 99999, h, model).replace('s99999', 's*'))):
        z = np.load(fn)
        y, p = z['y'].astype(float), z['p'].astype(float)
        e = att.rain_att(p, f) - att.rain_att(y, f)
        k = np.digitize(y, BINS) - 1
        num += np.bincount(k, e * e, len(BINS) - 1)[:len(BINS) - 1]
        cnt += np.bincount(k, None, len(BINS) - 1)[:len(BINS) - 1]
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(cnt > 0, np.sqrt(num / np.maximum(cnt, 1)), np.nan), cnt


def fig5(h=5):
    models = ['Persistence', 'AR(5)', 'GBM', 'GRU']
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex=True)
    for i, case in enumerate(synth.CASES):
        for j, f in enumerate((26.0, 120.0)):
            ax = axs[i, j]
            x = np.arange(len(BIN_LAB))
            for m in models:
                r, cnt = class_errors(case, h, m, f)
                if not cnt.any():
                    raise SystemExit(f'Fig5_errors_by_class: no test forecasts of {m} for {case} in {WORK}')
                ax.plot(x, r, color=C[m], marker=MK[m], ms=4, lw=1.2, label=m)
            ax.set_xticks(x, BIN_LAB)
            if j == 0:
                ax.set_ylabel(f'RMSE of attenuation forecast (dB)')
            if i == 1:
                ax.set_xlabel(f'Actual rain rate {h} min ahead (mm/h)')
            panel(ax, 'abcd'[2 * i + j])
    axs[0, 0].legend(loc='upper left')
    fig.tight_layout(h_pad=1.2, w_pad=1.5)
    save(fig, 'Fig5_errors_by_class')


# --------------------------------------------------------------------------- Fig6 switching trade-off
def fig6():
    files = glob.glob(os.path.join(RESULTS, 'switching_forecast', '*.csv'))
    s = pd.concat([pd.read_csv(x) for x in files], ignore_index=True)
    pols = ['Persistence', 'AR(5)', 'GBM', 'GRU', 'Oracle']
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6), sharey=True)
    for i, case in enumerate(synth.CASES):
        for j, h in enumerate((2, 5)):
            ax = axs[i, j]
            d = s[(s.case == case) & (s.h_min == h)]
            only = d[d.policy == '120 GHz only'].outage_min_per_year.mean()
            ideal = d[d.policy == 'Ideal dual-band'].outage_min_per_year.mean()
            ax.axhline(only, color=INK2, lw=0.8, ls=':')
            ax.text(1, only * 1.06, f'120 GHz alone: {only:.0f} min', fontsize=7, color=INK2)
            ax.axhline(ideal, color=INK2, lw=0.8, ls=':')
            ax.text(1, ideal * 0.80, f'ideal switching: {ideal:.0f} min', fontsize=7, color=INK2)
            for p in pols:
                dp = d[d.policy == p]
                if dp.empty:
                    continue
                g = dp.groupby('delta_dB')[['fallback_h_per_year', 'outage_min_per_year']].mean().reset_index()
                g = g[g.delta_dB <= 12]
                ls = '--' if p == 'Oracle' else '-'
                ax.plot(g.fallback_h_per_year, g.outage_min_per_year, color=C[p], ls=ls, lw=1.2,
                        marker=MK[p], ms=3.2, label=p if p != 'Persistence' else 'Persistence (reactive at 0 dB)')
                g0 = g[g.delta_dB == 0]
                ax.plot(g0.fallback_h_per_year, g0.outage_min_per_year, ls='none', marker='o', ms=6, mfc='none',
                        mec=C[p], mew=1.0)
            ax.set_yscale('log')
            ax.set_xlim(0, 75)
            ax.set_ylim(30, 800)
            ax.yaxis.set_major_locator(FixedLocator([30, 50, 100, 200, 500]))
            ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
            ax.yaxis.set_minor_formatter(NullFormatter())
            if j == 0:
                ax.set_ylabel('Outage (min per year)')
            if i == 1:
                ax.set_xlabel('Time on 26 GHz fallback (h per year)')
            panel(ax, 'abcd'[2 * i + j])
    axs[0, 1].legend(loc='upper right')
    fig.tight_layout(h_pad=1.2, w_pad=1.2)
    save(fig, 'Fig6_switching')


# --------------------------------------------------------------------------- Fig7 sensitivity
def fig7():
    sk = pd.read_csv(os.path.join(RESULTS, 'tables', 'T7_sensitivity_skill.csv'))
    swf = os.path.join(RESULTS, 'tables', 'T9_sensitivity_switching.csv')
    sw = pd.read_csv(swf) if os.path.exists(swf) else None
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    ax = axs[0]
    for j, h in enumerate((2, 5)):
        for k, sv in enumerate((0.5, 1.0, 2.0)):
            d = sk[(sk.model == 'Persistence') & (sk.h_min == h) & (sk.s == sv)].sort_values('tau_s')
            ax.plot(d.tau_s, d.attainable, color=SEQ[k], ls='-' if h == 2 else '--', lw=1.2, marker='o', ms=2.5)
    from matplotlib.lines import Line2D
    hd = [Line2D([], [], color=SEQ[k], lw=1.4) for k in range(3)] + \
         [Line2D([], [], color=INK2, lw=1.2, ls='-'), Line2D([], [], color=INK2, lw=1.2, ls='--')]
    ax.legend(hd, ['s = 0.5', 's = 1', 's = 2', '2 min ahead', '5 min ahead'], loc='upper left')
    ax.set_xlabel('Smoothing time $\\tau_s$ (min)')
    ax.set_ylabel('Attainable RMSE reduction (%)')
    panel(ax, 'a')
    ax = axs[1]
    for m, mk in (('AR(5)', 's'), ('GBM', 'D')):
        for h, fc in ((2, 'full'), (5, 'none')):
            d = sk[(sk.model == m) & (sk.h_min == h)]
            ax.plot(d.attainable, d.skill_allwet, ls='none', marker=mk, ms=4, color=C[m],
                    mfc=C[m] if fc == 'full' else 'none', label=f'{m}, {h} min')
    lim = [0, max(sk.attainable.max(), sk.skill_allwet.max()) * 1.08]
    ax.plot(lim, lim, color=INK2, lw=0.8, ls=':')
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel('Attainable reduction (%)')
    ax.set_ylabel('Achieved reduction (%)')
    ax.legend(loc='upper left')
    panel(ax, 'b')
    ax = axs[2]
    if sw is not None:
        for p in ('Persistence', 'AR(5)', 'GBM', 'Oracle'):
            d = sw[(sw.policy == p) & (sw.s == 1.0) & (sw.h_min == 5)].sort_values('tau_s')
            ax.plot(d.tau_s, d['outage_at_20h'], color=C[p], marker=MK[p] or 'o', ms=4,
                    ls='--' if p == 'Oracle' else '-', label=p)
        ax.set_xlabel('Smoothing time $\\tau_s$ (min)')
        ax.set_ylabel('Outage at 20 h/yr of fallback (min/yr)')
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(FixedLocator([50, 100, 200, 300]))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.legend(loc='center left', bbox_to_anchor=(0.0, 0.45))
    panel(ax, 'c')
    fig.tight_layout(w_pad=1.4)
    save(fig, 'Fig7_sensitivity')


# --------------------------------------------------------------------------- Related-work concept figures
def band_trace(F, A120, A26, M120, M26, lat, eta=3.0):
    """Band in use (0 = 120 GHz, 1 = 26 GHz) and outage flag per minute for the controller of
    switching.simulate_masks, driven by the forecast F of the 120 GHz attenuation."""
    use, req, pend = 0, 0, -1
    band, out = np.zeros(F.size, int), np.zeros(F.size, bool)
    for t in range(F.size):
        if F[t] >= M120:
            req = 1
        elif F[t] < M120 - eta:
            req = 0
        if pend >= 0 and t >= pend:
            use, pend = 1 - use, -1
        if pend < 0 and req != use:
            pend = t + lat
        band[t] = use
        out[t] = A120[t] > M120 if use == 0 else A26[t] > M26
    return band, out


def figD(h=5, win=60):
    """A fade of the 120 GHz link handled by reactive switching and by a perfect 5-min forecast: the
    60-min window of the test years (P.1853-2 dynamics, realisation 0) where the perfect forecast saves
    the most outage minutes and the 26 GHz fallback is never faded."""
    par = synth.load_params('itur')
    M = att.margins(par)
    seed = synth.case_seed('P1853', 0)
    rng = np.random.default_rng(seed)
    month, year = synth.calendar(20)
    G = synth.gaussian(month.size, rng, 1.0, 0.0)
    R0 = synth.to_rain(G, month, par)
    a0, a1 = data.test_range(year)
    A120 = att.total_att(R0[a0:a1], 120.0)
    A26 = att.total_att(R0[a0:a1], 26.0)
    Fo = np.r_[A120[h:], np.full(h, A120[-1])]
    br, orr = band_trace(A120, A120, A26, M[120.0], M[26.0], h)
    bo, oo = band_trace(Fo, A120, A26, M[120.0], M[26.0], h)
    k = np.ones(win)
    saved = np.convolve(orr.astype(float) - oo, k, 'valid')
    bad26 = np.convolve((A26 > M[26.0]).astype(float), k, 'valid') > 0
    saved[bad26] = -1
    j = int(np.argmax(saved))
    sl = slice(j, j + win)
    t = np.arange(win)
    fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True)
    for ax, (name, band, out), letter in zip(
            axs, (('Reactive switching (persistence), 5-min delay', br[sl], orr[sl]),
                  ('Proactive switching (perfect 5-min forecast), 5-min delay', bo[sl], oo[sl])), 'ab'):
        A = A120[sl]
        on26 = band == 1
        ax.fill_between(t, 0, 1, where=on26, transform=ax.get_xaxis_transform(), color='#1baf7a', alpha=0.15,
                        lw=0, step='mid', label='On 26 GHz fallback')
        ax.plot(t, A, color=INK, lw=1.1, marker='o', ms=2.5, label='120 GHz attenuation')
        ax.axhline(M[120.0], color=INK2, lw=0.8, ls='--', label=f'120 GHz fade margin ({M[120.0]:.1f} dB)')
        ax.plot(t[out], A[out], ls='none', marker='o', ms=5, mfc='none', mec='#d03b3b', mew=1.2,
                label='Outage minute')
        ax.set_ylabel('Attenuation (dB)')
        ax.set_xlim(-0.5, win - 0.5)
        ax.set_ylim(0, max(A.max() * 1.15, M[120.0] * 1.3))
        ax.text(0.01, 0.96, f'{name}: {int(out.sum())} min outage, {int(on26.sum())} min on fallback',
                transform=ax.transAxes, va='top', fontsize=7, color=INK2)
        panel(ax, letter)
    axs[0].legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=4)
    axs[1].set_xlabel('Time (min)')
    fig.tight_layout(h_pad=1.0)
    save(fig, 'FigD_delay')


def figT():
    """Taxonomy of short-term rain-fade prediction by input, model and use, with the place of this study."""
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    cols = [(1.5, 'Input'), (35.0, 'Forecasting model'), (68.5, 'Use of the forecast')]
    W, H = 30.0, 10.5
    rows = [45.0, 31.0, 17.0]
    boxes = [
        ['Past attenuation or rain rate\nat the link (beacons,\nmicrowave links)',
         'Spatial fields (radar and\nsatellite images, rain-gauge\nand link networks)',
         'Synthetic series from\nITU-R models\n(P.837, P.1853)'],
        ['Stochastic models\n(Markov, ARIMA and GARCH)',
         'Machine learning\n(ANN, MLP, CNN, LSTM, GRU)',
         'Persistence and the\nBayes-optimal limit\n(this study)'],
        ['Statistics of fades\n(durations, slopes)',
         'Forecast scoring\n(RMSE, threshold exceedance)',
         'Fade mitigation and control\n(switching, gateway diversity,\nslice admission, ACM)'],
    ]
    focus = {(0, 0), (0, 2), (1, 0), (1, 1), (1, 2), (2, 1), (2, 2)}
    for c, (x, title) in enumerate(cols):
        ax.text(x + W / 2, 61.5, title, ha='center', va='top', fontsize=8, fontweight='bold', color=INK)
        for r, y in enumerate(rows):
            on = (c, r) in focus
            ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle='round,pad=0.3,rounding_size=1.5',
                                        fc='#f3f6fb' if on else '#f6f5f2', ec='#2a78d6' if on else INK2,
                                        lw=1.1 if on else 0.7))
            ax.text(x + W / 2, y + H / 2, boxes[c][r], ha='center', va='center', fontsize=6.8, color=INK,
                    linespacing=1.3)
    for c in range(2):
        x0, x1 = cols[c][0] + W + 0.8, cols[c + 1][0] - 0.8
        for y in rows:
            ax.annotate('', xy=(x1, y + H / 2), xytext=(x0, y + H / 2),
                        arrowprops=dict(arrowstyle='-|>', color=INK2, lw=0.8))
    ax.add_patch(FancyBboxPatch((1.5, 1.0), 97.0, 11.0, boxstyle='round,pad=0.3,rounding_size=1.5', fc='white',
                                ec='#2a78d6', lw=1.0, ls='--'))
    ax.text(50, 6.5, 'This study: point history (five most recent 1-min rain rates) from ITU-R series and open '
            'measurements;\nlearned models scored against persistence and the Bayes-optimal limit;\n'
            'forecasts used for 120/26 GHz switching with a reaction delay',
            ha='center', va='center', fontsize=6.8, color=INK, linespacing=1.35)
    save(fig, 'FigT_taxonomy')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='D,T,1,2,3,4,5,6,7')
    a = ap.parse_args()
    for k in a.only.split(','):
        globals()[f'fig{k}']()
