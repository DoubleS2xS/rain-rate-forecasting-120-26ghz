"""Gaseous absorption on a horizontal terrestrial path, ITU-R P.676-12 Annex 1
(line-by-line), with surface conditions from ITU-R P.1510-1 (temperature),
P.836-6 (water-vapor density) and P.1511 (altitude), all via ITU-Rpy 0.4.0."""
from __future__ import annotations

import warnings

import numpy as np

warnings.filterwarnings('ignore')


def surface_conditions(lat, lon, p_rho=50.0):
    """Annual mean temperature (K), water-vapor density exceeded for p_rho % of the
    year (g/m3), altitude (km), total and dry-air pressure (hPa, P.835 standard profile)."""
    from itur.models import itu1510, itu836, itu1511
    T = float(np.ravel(itu1510.surface_mean_temperature(lat, lon).value)[0])
    h = float(np.ravel(itu1511.topographic_altitude(lat, lon).value)[0])
    rho = float(np.ravel(itu836.surface_water_vapour_density(lat, lon, p_rho, h).value)[0])
    P = 1013.25 * (1.0 - 6.5 * h / 288.15) ** 5.25588         # P.835-6 standard atmosphere, h in km (6.5 K/km lapse rate)
    e = rho * T / 216.7                                         # water-vapor pressure (hPa)
    return {'T_K': T, 'rho_gm3': rho, 'h_km': h, 'P_hPa': P, 'e_hPa': e, 'p_dry_hPa': P - e}


def specific_attenuation(f, cond):
    """(gamma_oxygen, gamma_water) in dB/km at f GHz for the given surface conditions."""
    from itur.models import itu676
    g0 = float(np.ravel(itu676.gamma0_exact(f, cond['p_dry_hPa'], cond['rho_gm3'], cond['T_K']).value)[0])
    gw = float(np.ravel(itu676.gammaw_exact(f, cond['p_dry_hPa'], cond['rho_gm3'], cond['T_K']).value)[0])
    return g0, gw
