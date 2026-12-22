"""Rain attenuation of a terrestrial link with four path-reduction models.

All models use the ITU-R P.838-3 specific attenuation gamma = k R^alpha (itu_models.py).

ITU-R P.530-17/-18, section 2.4.1 (eq. 32-33)
    r = 1 / (0.477 d^0.633 R^(0.073 alpha) f^0.123 - 10.579 (1 - exp(-0.024 d))),  r <= 2.5
Lin (1977), Bell Syst. Tech. J. 56(9):1581-1604
    r = 1 / (1 + d / L(R)),  L(R) = 2636 / (R - 6.2) km
da Silva Mello et al. (2007), Electron. Lett. 43(25):1442-1443
    A = k R_eff^alpha d / (1 + d / d0),  R_eff = 1.763 R^(0.753 + 0.197/d),  d0 = 119 R^-0.244
Abdulrahman et al. (2011), J. Electromagn. Waves Appl. 25(1):23-37  (15 GHz, Peninsular Malaysia)
    r = 1 / (1 + d / (2.6379 R^0.21))

With R = R(p) these give A(p) directly (the R(p) method of the manuscript);
with R = R0.01 they give A0.01.
"""
from __future__ import annotations

import numpy as np

from itu_models import p838_coeffs, p530_r, p530_scale

MODELS = ('ITU-R P.530', 'Lin', 'da Silva Mello', 'Abdulrahman')


def gamma(R, f, pol='H'):
    k, a = p838_coeffs(f, pol)
    return k * np.asarray(R, dtype=float) ** a


def r_factor(model, R, d, f, pol='H'):
    """Distance factor r (equivalent factor A / (gamma d) for da Silva Mello)."""
    R = np.maximum(np.asarray(R, dtype=float), 1e-9)
    d = np.asarray(d, dtype=float)
    k, a = p838_coeffs(f, pol)
    if model == 'ITU-R P.530':
        return p530_r(d, R, f, a)
    if model == 'Lin':
        L = 2636.0 / np.maximum(R - 6.2, 1e-9)
        return np.where(R > 6.2, 1.0 / (1.0 + d / L), 1.0)
    if model == 'Abdulrahman':
        return 1.0 / (1.0 + d / (2.6379 * R ** 0.21))
    if model == 'da Silva Mello':
        Reff = 1.763 * R ** (0.753 + 0.197 / d)
        d0 = 119.0 * R ** -0.244
        A = k * Reff ** a * d / (1.0 + d / d0)
        return A / (k * R ** a * d)
    raise ValueError(model)


def attenuation(model, R, d, f, pol='H'):
    """Rain attenuation (dB) for rain rate R (mm/h) on a d-km path at f GHz."""
    R = np.asarray(R, dtype=float)
    A = gamma(R, f, pol) * np.asarray(d, float) * r_factor(model, R, d, f, pol)
    return np.where(R > 0, A, 0.0)


def attenuation_p530_scaled(R001, p, d, f, pol='H'):
    """ITU-R P.530 Step 5: A_p = A0.01 C1 p^-(C2 + C3 log10 p), 0.001 <= p <= 1 %."""
    A001 = attenuation('ITU-R P.530', R001, d, f, pol)
    return p530_scale(np.clip(p, 0.001, 1.0), A001, f)
