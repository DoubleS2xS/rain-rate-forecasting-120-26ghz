# Code and data: short-term rain-rate forecasting for 120/26 GHz link switching

This repository reproduces every number, table and figure of the manuscript
"Short-term rain-rate forecasting with machine learning for proactive 120/26 GHz link switching:
benchmarking against the Bayes-optimal limit".

The main analysis uses no measured rain data. Its only inputs are ITU-R Recommendations:

* ITU-R P.837-7 (monthly rain-rate law and digital maps of monthly total rainfall) and
  ITU-R P.1510-1 (monthly mean surface temperature), read with ITU-Rpy 0.4.0, for Kuala Lumpur
  (3.139 N, 101.687 E). The resulting monthly parameters are in `code/data/kl_p837_monthly_params.csv`
  (columns `P0_itur`, `rii_itur`; `code/check_params.py` recomputes them from the maps).
* ITU-R P.1853-2 (dynamics of the Gaussian process behind the rain rate).
* ITU-R P.838-3, P.530-17, P.676-12 and P.836-6 for the attenuation of the 1.3-km link
  (functions in `code/itu_lib/`).

## Contents

| Folder | What it holds |
|---|---|
| `code/` | scripts, ITU-R functions (`itu_lib/`) and input data (`data/`) |
| `results/` | the result files and tables behind the manuscript (CSV and JSON) |
| `figures/` | the figures of the manuscript (PDF and PNG) |

## Install

    python3 -m pip install -r code/requirements.txt

Python 3.13 was used. The networks run on the CPU with the JAX backend of Keras
(`KERAS_BACKEND=jax`, set by the scripts).

## Run everything

From `code/`, on a computer with 4 CPU cores (about 2 hours in total; the LSTM and GRU
networks take most of it). Test forecasts are stored as `.npz` files in `$ML_RAIN_WORK`
(default `work/` in this repository, about 0.4 GB); they are needed by the switching runs, `optimal.py` and Figs 2, 4 and 7.

    cd code
    export ML_RAIN_WORK=$PWD/../work
    python3 check_params.py          # optional: ITU-R inputs of Table 1 against the digital maps
    python3 synth.py                 # optional: self-test of the synthesizer
    python3 run_validation.py        # Table 4, Fig. 5: ten 20-year realisations per case against P.837-7
    python3 check_bias.py            # 40 extra realisations: no bias in the time with rain
    python3 check_outage.py          # 120 GHz outage over all years and over the test years
    bash run_jobs.sh                 # all models, both cases, ten realisations (Table 5)
    bash run_switching.sh            # proactive switching (Table 7, Fig. 8)
    bash run_sensitivity.sh          # grid of rain dynamics: forecasts and switching (Fig. 9)
    bash run_optimal.sh              # Bayes-optimal ceiling (Table 6, Figs 6 and 9)
    python3 make_tables.py           # results/tables/*.csv
    python3 make_figures.py          # ../figures/*.png and *.pdf

`P=<n>` before a `bash` script sets the number of parallel jobs (default 4). Each job uses one thread.

## Files

All scripts are in `code/`.

| File | What it does |
|---|---|
| `synth.py` | 1-min rain-rate series: P.1853-2 Gaussian process (two first-order components), optional time scale `s` and smoothing `tau_s`, monthly P.837-7 mapping |
| `data.py` | forecasting windows (five most recent 1-min rain rates, rain rate h min ahead), chronological split: years 0-13 train, 14-16 validation, 17-19 test |
| `models.py` | persistence, AR(5), gradient boosting, MLP, LSTM, GRU |
| `run_forecast.py` | trains and tests the models on one realisation; writes `results/forecast/` and the test forecasts |
| `optimal.py` | Bayes-optimal forecast from the known generating process, and the models on the same windows |
| `attenuation.py` | rain and gaseous attenuation of the link at 26 and 120 GHz, fade margins |
| `switching.py`, `run_switching.py` | switching controller (trigger offset, hysteresis, reaction delay) and its outage and fallback time |
| `run_validation.py`, `check_bias.py`, `check_outage.py`, `check_params.py` | checks of the synthetic series and of the inputs |
| `make_tables.py`, `make_figures.py` | tables and figures of the manuscript |
| `run_*.sh` | batch runs used for the manuscript |

## Figure files

| File in `figures/` | Figure in the manuscript |
|---|---|
| `FigT_taxonomy` | 1 |
| `FigD_delay` | 2 |
| `Fig1_method` | 3 |
| `Fig2_example` | 4 |
| `Fig3_validation` | 5 |
| `Fig4_skill` | 6 |
| `Fig5_errors_by_class` | 7 |
| `Fig6_switching` | 8 |
| `Fig7_sensitivity` | 9 |
| `Fig8_measured` | 10 |

## Seeds

Realisation `k` (0-9) of a case uses the synthesis seed `20261123 + 1000 i + k`, with `i = 0` for the
P.1853-2 case, `1` for the smoothed case and `99` for the points of the sensitivity grid
(`synth.case_seed`). The models are fitted with seed `k`. Gradient boosting and the networks may differ
in the last digit between computers and library versions; the conclusions do not depend on it.

## Check against open tropical measurements (Sections 4.8 and 5.7 of the manuscript)

Open 1-min rain data from five tropical records, used only as an independent check:

* ATTO Campina, Amazonas, Brazil: RD-80 and Parsivel2 disdrometers, processed 1-min files of INPE/CPTEC,
  CC BY 4.0 (https://ftp.cptec.inpe.br/rainfall/disdrometers/processed/), found via DISDRODB-METADATA v1.0.0
  (doi:10.5281/zenodo.21389510);
* NOAA ASOS 1-min page-2 observations (DSI 6406, public domain) at San Juan (TJSJ), Guam (PGUM) and Miami (KMIA)
  (https://www.ncei.noaa.gov/data/automated-surface-observing-system-one-minute-pg2/).

The parsed 1-min series are in `code/data/measured/*.npz` (`measured.load`). To download and parse the raw files
again (about 0.5 GB): `bash download_measured.sh`. Then

    bash run_measured.sh             # forecasts and switching per record, checks, tables T10-T12, Fig. 10

| File | What it does |
|---|---|
| `measured.py` | parsers of the raw files, regular 1-min series with gaps as NaN |
| `run_measured.py` | quality control, 70/15/15 chronological split, the six models (three seeds), switching on the test period |
| `check_folds.py` | blocked five-fold cross-validation of persistence, AR(5) and gradient boosting |
| `check_gauge.py` | the ITU-R series seen through an ideal 0.254-mm tipping bucket |
| `check_dynamics.py` | measured distributions against P.837-7 at each site, autocorrelations |
| `make_measured.py` | tables T10-T12 and Fig. 10 |

## Authors

Sawsan Ali Saad, Ibraheem Shayea, Aibek B. Zhenissov (corresponding author), Alaa Dafhalla, Nada Sid Ahmed

## Licence

The code is under the MIT licence (`LICENSE`). The parsed disdrometer series of the ATTO Campina site
(`code/data/measured/ATTO_*.npz`) come from INPE/CPTEC files under CC BY 4.0; the ASOS series are derived from
public-domain NOAA data.
