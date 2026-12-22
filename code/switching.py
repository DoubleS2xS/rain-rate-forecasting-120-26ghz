"""Proactive band switching of the dual-band link (120 GHz primary, 26 GHz fallback).

Both bands share the 1.3-km path, so they see the same rain.  Each minute t the controller reads
a forecast F(t) of the 120 GHz attenuation at t+h and requests a band:
    26 GHz  if F(t) >= M120 - delta
    120 GHz if F(t) <  M120 - delta - eta       (eta = hysteresis)
    otherwise it keeps the previous request.
A change of band takes `lat` minutes (reconfiguration latency, here lat = h): traffic stays on the
old band until the change is complete.  A minute is an outage minute when the band that carries
the traffic is faded beyond its margin (A120 > M120 on 120 GHz, A26 > M26 on 26 GHz).

Policies differ only in F: persistence F(t) = A120(t) (reactive switching), a model forecast
F(t) = A120(R^(t+h)), or the oracle F(t) = A120(t+h) (perfect forecast).
"""
from __future__ import annotations

import numpy as np

MIN_PER_YEAR = 365.25 * 1440


def simulate(F, A120, A26, M120, M26, delta, eta=3.0, lat=2):
    """Return dict with outage minutes, fallback (26 GHz) minutes and switches over the series."""
    F = np.asarray(F)
    return simulate_masks(F >= M120 - delta, F < M120 - delta - eta, A120 > M120, A26 > M26, lat)


def simulate_masks(hi, lo, out120, out26, lat):
    """Same state machine driven directly by the request masks hi (ask for 26 GHz) and lo (ask for
    120 GHz); used for probabilistic forecasts, where the request depends on a probability."""
    hi, lo = np.asarray(hi, bool), np.asarray(lo, bool)
    n = hi.size
    act = hi | ~lo | out120
    # minutes that can change the state, extended so that every segment ends in the default state
    idx = np.flatnonzero(act)
    if idx.size == 0:
        return {'outage_min': 0, 'fallback_min': 0, 'switches': 0}
    ext = 2 * lat + 3
    # segments of active minutes separated by more than `ext` quiet minutes
    brk = np.flatnonzero(np.diff(idx) > ext)
    starts = np.r_[idx[0], idx[brk + 1]]
    ends = np.minimum(np.r_[idx[brk], idx[-1]] + ext + 1, n)
    outage = fallback = switches = 0
    hi_l, lo_l, o120_l, o26_l = hi.tolist(), lo.tolist(), out120.tolist(), out26.tolist()
    for s0, e0 in zip(starts.tolist(), ends.tolist()):
        use, req, pend = 0, 0, -1            # 0 = 120 GHz, 1 = 26 GHz; pend = completion minute
        for t in range(s0, e0):
            if hi_l[t]:
                req = 1
            elif lo_l[t]:
                req = 0
            if pend >= 0 and t >= pend:
                use, pend = 1 - use, -1
            if pend < 0 and req != use:
                pend = t + lat
                switches += 1
            if use == 0:
                if o120_l[t]:
                    outage += 1
            else:
                fallback += 1
                if o26_l[t]:
                    outage += 1
        if (use != 0 or pend >= 0) and e0 < n:      # a segment cut by the end of the series may not settle
            raise RuntimeError('segment did not end in the default state')
    return {'outage_min': outage, 'fallback_min': fallback, 'switches': switches}


def per_year(res: dict, n_minutes: int) -> dict:
    yrs = n_minutes / MIN_PER_YEAR
    return {'outage_min_per_year': res['outage_min'] / yrs,
            'fallback_h_per_year': res['fallback_min'] / 60.0 / yrs,
            'switches_per_year': res['switches'] / yrs}
