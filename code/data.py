"""Forecasting samples: the five most recent 1-min rain rates and the rain rate h minutes ahead.

A sample is kept when at least one of its five inputs is non-zero ('wet window').  Windows with
five zero inputs are dry: every model forecasts 0 there (a rain onset cannot be seen in five
zeros), and the switching simulation uses that forecast.  The split is chronological by year:
years 0-13 train, 14-16 validation (early stopping, model selection), 17-19 test.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

L = 5
SPLIT_YEARS = {'train': (0, 14), 'val': (14, 17), 'test': (17, 20)}


def windows(R: np.ndarray, year: np.ndarray, h: int, L: int = L):
    """X (n, L) inputs R[t-L+1..t], y = R[t+h], t = index of the latest input, yr = year of t."""
    n = R.size
    Xall = sliding_window_view(R[:n - h], L)
    wet = Xall.max(axis=1) > 0
    t = np.flatnonzero(wet) + (L - 1)
    X = np.ascontiguousarray(Xall[wet], dtype=np.float32)
    y = R[t + h].astype(np.float32)
    return X, y, t, year[t]


def split_mask(yr: np.ndarray, name: str) -> np.ndarray:
    lo, hi = SPLIT_YEARS[name]
    return (yr >= lo) & (yr < hi)


def test_range(year: np.ndarray):
    """First and last+1 minute index of the test years."""
    lo, hi = SPLIT_YEARS['test']
    idx = np.flatnonzero((year >= lo) & (year < hi))
    return int(idx[0]), int(idx[-1]) + 1
