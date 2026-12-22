"""Open 1-min rain-rate measurements at tropical sites (independent check of the ITU-R results).

Two kinds of open data are read:

* Disdrometers at the Amazon Tall Tower Observatory (ATTO, Campina site, 2.18 S, 59.02 W, Koppen Af),
  processed 1-min files of INPE/CPTEC, CC BY 4.0, listed in the DISDRODB metadata archive:
    https://ftp.cptec.inpe.br/rainfall/disdrometers/processed/rd80_atto_amazon_campina/
    https://ftp.cptec.inpe.br/rainfall/disdrometers/processed/parsivel_atto_amazon_campina/
  RD-80 (Joss-Waldvogel) column 'RI [mm/h]'; OTT Parsivel2 telegram field 01 (rain intensity, mm/h).
* NOAA ASOS 1-min page-2 surface observations (DSI 6406, NCEI, public domain) at three tropical
  airports: San Juan, Puerto Rico (TJSJ), Guam (PGUM) and Miami, Florida (KMIA):
    https://www.ncei.noaa.gov/data/automated-surface-observing-system-one-minute-pg2/access/
  The precipitation field is the 1-min amount in 0.01 in, so the rain rate is quantised in steps of
  0.254 mm/min = 15.24 mm/h.

Each site becomes one regular 1-min series R (mm/h, NaN where no valid record) starting at t0.
`prepare` writes data/measured/<SITE>.npz; `load` reads it.

    python measured.py RAW_ASOS_DIR RAW_INPE_DIR      # parse the downloaded raw files
"""
from __future__ import annotations

import glob
import gzip
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'data', 'measured')

SITES = {
    'ATTO_RD80': dict(name='ATTO, Amazonas (RD-80)', lat=-2.18, lon=-59.02, kind='disdrometer'),
    'ATTO_PARSIVEL': dict(name='ATTO, Amazonas (Parsivel2)', lat=-2.18, lon=-59.02, kind='disdrometer'),
    'TJSJ': dict(name='San Juan, Puerto Rico', lat=18.43, lon=-66.00, kind='gauge'),
    'PGUM': dict(name='Guam', lat=13.48, lon=144.80, kind='gauge'),
    'KMIA': dict(name='Miami, Florida', lat=25.79, lon=-80.32, kind='gauge'),
}
MIN = np.timedelta64(1, 'm')


def _to_series(times: np.ndarray, vals: np.ndarray):
    """Regular 1-min series from (datetime64[m], value) records; duplicates keep the first record."""
    order = np.argsort(times, kind='stable')
    times, vals = times[order], vals[order]
    keep = np.r_[True, times[1:] != times[:-1]]
    times, vals = times[keep], vals[keep]
    t0 = times[0]
    idx = ((times - t0) // MIN).astype(np.int64)
    R = np.full(idx[-1] + 1, np.nan, dtype=np.float32)
    R[idx] = vals
    return t0, R


_AMT = re.compile(r'^\d{1,2}\.\d\d$')


def parse_asos(raw_dir: str, station: str):
    """ASOS 1-min page 2: token 2 = call sign + YYYYMMDDHHMM (local standard time) + HHMM (UTC);
    the precipitation amount is the first token of the form d.dd after the precipitation type (some
    years carry an extra '[ M ]' block in between; pressures have three decimals and do not match).
    Minutes with 'M' (missing) or without an amount are left missing."""
    ts, vs = [], []
    for fn in sorted(glob.glob(os.path.join(raw_dir, f'asos-1min-pg2-{station}-*.dat.gz'))):
        with gzip.open(fn, 'rt', errors='replace') as fh:
            for line in fh:
                tok = line.split()
                if len(tok) < 4 or len(tok[1]) < 19:
                    continue
                dt = tok[1][3:15]
                if not dt.isdigit():
                    continue
                amt = None
                for x in tok[2:9]:
                    if _AMT.match(x):
                        amt = float(x)
                        break
                if amt is None:
                    continue
                ts.append(f'{dt[:4]}-{dt[4:6]}-{dt[6:8]}T{dt[8:10]}:{dt[10:12]}')
                vs.append(amt * 25.4 * 60.0)
    return _to_series(np.array(ts, dtype='datetime64[m]'), np.array(vs, dtype=np.float32))


def parse_rd80(raw_dir: str):
    """INPE processed RD-80 files: tab-separated, 'YYYY-MM-DD', 'hh:mm:ss', status, interval, n1..n20,
    RI [mm/h], RA, RAT.  Records with a non-empty status or an interval other than 60 s are dropped."""
    ts, vs = [], []
    for fn in sorted(glob.glob(os.path.join(raw_dir, 'rd80_atto_amazon_campina', '*.txt.gz'))):
        with gzip.open(fn, 'rt', errors='replace') as fh:
            head = fh.readline().rstrip('\n').split('\t')
            try:
                iri = head.index('RI [mm/h]')
            except ValueError:
                continue
            for line in fh:
                c = line.rstrip('\n').split('\t')
                if len(c) <= iri or c[2].strip() or c[3].strip() != '60':
                    continue
                try:
                    v = float(c[iri])
                except ValueError:
                    continue
                ts.append(f'{c[0]}T{c[1][:5]}')
                vs.append(v)
    return _to_series(np.array(ts, dtype='datetime64[m]'), np.array(vs, dtype=np.float32))


def parse_parsivel(raw_dir: str):
    """INPE processed Parsivel2 files: one telegram field per line ('NN:value'); 01 = rain intensity
    (mm/h), 18 = sensor status (0 = OK), 20 = time hh:mm:ss, 21 = date dd.mm.yyyy."""
    ts, vs = [], []
    for fn in sorted(glob.glob(os.path.join(raw_dir, 'parsivel_atto_amazon_campina', '*.txt.gz'))):
        rec = {}
        with gzip.open(fn, 'rt', errors='replace') as fh:
            for line in fh:
                if len(line) < 3 or line[2] != ':':
                    continue
                k = line[:2]
                if k == '01' and rec:
                    _flush_parsivel(rec, ts, vs)
                    rec = {}
                rec[k] = line[3:].strip()
            if rec:
                _flush_parsivel(rec, ts, vs)
    return _to_series(np.array(ts, dtype='datetime64[m]'), np.array(vs, dtype=np.float32))


def _flush_parsivel(rec, ts, vs):
    try:
        v = float(rec['01'])
        d, t = rec['21'], rec['20']
        if rec.get('18', '0').strip() not in ('0', '00', ''):
            return
        ts.append(f'{d[6:10]}-{d[3:5]}-{d[0:2]}T{t[:5]}')
        vs.append(v)
    except (KeyError, ValueError):
        return


def prepare(raw_asos: str, raw_inpe: str):
    os.makedirs(OUT, exist_ok=True)
    jobs = {'ATTO_RD80': lambda: parse_rd80(raw_inpe), 'ATTO_PARSIVEL': lambda: parse_parsivel(raw_inpe)}
    for st in ('TJSJ', 'PGUM', 'KMIA'):
        jobs[st] = (lambda s=st: parse_asos(raw_asos, s))
    for site, fn in jobs.items():
        t0, R = fn()
        np.savez_compressed(os.path.join(OUT, f'{site}.npz'), t0=str(t0), R=R)
        ok = np.isfinite(R)
        print(site, t0, f'{R.size / 525960:.2f} yr span, {ok.sum() / 525960:.2f} yr valid,',
              f'rain {np.nansum(R) / 60 / max(ok.sum() / 525960, 1e-9):.0f} mm/yr (valid time)', flush=True)


def load(site: str):
    """t0 (datetime64[m]) and R (mm/h, NaN = missing) of a prepared site."""
    z = np.load(os.path.join(OUT, f'{site}.npz'))
    return np.datetime64(str(z['t0']), 'm'), z['R'].astype(np.float64)


if __name__ == '__main__':
    prepare(sys.argv[1], sys.argv[2])
