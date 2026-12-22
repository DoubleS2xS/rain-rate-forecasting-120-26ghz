#!/usr/bin/env python3
"""ITU-R rain-attenuation equations used in this study (pure NumPy).

  * ITU-R P.838-3 (03/2005)  specific attenuation  gamma_R = k R^alpha, Tables 1-4, eqs (2)-(5)
  * ITU-R P.530-17 (12/2017) section 2.4.1, terrestrial rain attenuation
      - distance factor r (eq. 32, with the cap r <= 2.5) and A0.01 (eq. 33)
      - scaling of A0.01 to other time percentages (eqs. 34-36, C0..C3)
      - the latitude-dependent scaling of P.530-13 (10/2009), kept only for comparison
  * A_plugin: the R(p) method of the manuscript, A(p) = k R(p)^alpha d r(R(p))

Sources:
  P.838-3 : https://www.itu.int/rec/R-REC-P.838-3-200503-I/en (Table 5 is used as a numeric check);
            the same coefficients are in ITU-Rpy 0.4.0, itur/models/itu838.py.
  P.530-17: https://www.itu.int/rec/R-REC-P.530-17-201712-S/en, section 2.4.1, eqs (32)-(36);
            the same equations are in ITU-Rpy 0.4.0, itur/models/itu530.py.
  P.530-13: https://www.itu.int/rec/R-REC-P.530-13-200910-S/en (superseded; comparison only).

Run  `python3 itu_models.py`  for a self-test against P.838-3 Table 5 and ITU-Rpy.
"""
from __future__ import annotations

import os
import numpy as np

# ---------------------------------------------------------------------------
# ITU-R P.838-3 Tables 1-4 (coefficients for eqs (2) and (3)).
# Verified identical in (a) itur 0.4.0 itur/models/itu838.py and
# (b) the ITU PDF text (Tables 1-4) retrieved 2026-10-04.
# ---------------------------------------------------------------------------
P838_3 = {
    "kH": {  # Table 1
        "a": [-5.33980, -0.35351, -0.23789, -0.94158],
        "b": [-0.10008, 1.26970, 0.86036, 0.64552],
        "c": [1.13098, 0.45400, 0.15354, 0.16817],
        "m": -0.18961, "C": 0.71147,
    },
    "kV": {  # Table 2
        "a": [-3.80595, -3.44965, -0.39902, 0.50167],
        "b": [0.56934, -0.22911, 0.73042, 1.07319],
        "c": [0.81061, 0.51059, 0.11899, 0.27195],
        "m": -0.16398, "C": 0.63297,
    },
    "aH": {  # Table 3
        "a": [-0.14318, 0.29591, 0.32177, -5.37610, 16.1721],
        "b": [1.82442, 0.77564, 0.63773, -0.96230, -3.29980],
        "c": [-0.55187, 0.19822, 0.13164, 1.47828, 3.43990],
        "m": 0.67849, "C": -1.95537,
    },
    "aV": {  # Table 4
        "a": [-0.07771, 0.56727, -0.20238, -48.2991, 48.5833],
        "b": [2.33840, 0.95545, 1.14520, 0.791669, 0.791459],
        "c": [-0.76284, 0.54039, 0.26809, 0.116226, 0.116479],
        "m": -0.053739, "C": 0.83433,
    },
}

# P.838-3 Table 5 (printed values) at selected frequencies, used only as a check.
# Columns: kH, alphaH, kV, alphaV.  Retrieved from the ITU PDF (2026-10-04).
P838_3_TABLE5 = {
    10: (0.01217, 1.2571, 0.01129, 1.2156),
    20: (0.09164, 1.0568, 0.09611, 0.9847),
    24: (0.1425, 1.0101, 0.1404, 0.9561),
    25: (0.1571, 0.9991, 0.1533, 0.9491),
    26: (0.1724, 0.9884, 0.1669, 0.9421),
    27: (0.1884, 0.9780, 0.1813, 0.9349),
    28: (0.2051, 0.9679, 0.1964, 0.9277),
    30: (0.2403, 0.9485, 0.2291, 0.9129),
    38: (0.4001, 0.8816, 0.3844, 0.8552),
    40: (0.4431, 0.8673, 0.4274, 0.8421),
}


def _gauss_sum(f, tab):
    """sum_j a_j exp(-((log10 f - b_j)/c_j)^2) + m log10 f + C   (P.838-3 eqs (2),(3))."""
    lf = np.log10(np.asarray(f, dtype=float))
    s = np.zeros_like(lf)
    for a, b, c in zip(tab["a"], tab["b"], tab["c"]):
        s = s + a * np.exp(-((lf - b) / c) ** 2)
    return s + tab["m"] * lf + tab["C"]


def p838_HV(f_GHz):
    """Return (kH, alphaH, kV, alphaV) of ITU-R P.838-3 at f_GHz (1-1000 GHz)."""
    kH = 10.0 ** _gauss_sum(f_GHz, P838_3["kH"])   # eq (2): log10 k = ...
    kV = 10.0 ** _gauss_sum(f_GHz, P838_3["kV"])
    aH = _gauss_sum(f_GHz, P838_3["aH"])           # eq (3): alpha = ...
    aV = _gauss_sum(f_GHz, P838_3["aV"])
    return kH, aH, kV, aV


def p838_coeffs(f_GHz, pol="H", el_deg=0.0):
    """ITU-R P.838-3 (k, alpha).

    pol : 'H' (tau = 0 deg), 'V' (tau = 90 deg), 'C' (circular, tau = 45 deg)
          or a numeric polarization tilt angle tau in degrees.
    el_deg : path elevation angle theta (0 for a terrestrial horizontal link).
    For pure H or V on a horizontal path eqs (4),(5) reduce to (kH, alphaH) / (kV, alphaV).
    eq (4): k     = [kH + kV + (kH - kV) cos^2(theta) cos(2 tau)] / 2
    eq (5): alpha = [kH aH + kV aV + (kH aH - kV aV) cos^2(theta) cos(2 tau)] / (2 k)
    """
    kH, aH, kV, aV = p838_HV(f_GHz)
    if isinstance(pol, str):
        tau = {"H": 0.0, "V": 90.0, "C": 45.0}[pol.upper()]
    else:
        tau = float(pol)
    w = np.cos(np.deg2rad(el_deg)) ** 2 * np.cos(np.deg2rad(2.0 * tau))
    k = (kH + kV + (kH - kV) * w) / 2.0
    alpha = (kH * aH + kV * aV + (kH * aH - kV * aV) * w) / (2.0 * k)
    return k, alpha


def gamma_R(R, f, pol="H", el_deg=0.0):
    """Specific attenuation gamma_R = k R^alpha  [dB/km]  (P.838-3 eq (1))."""
    k, a = p838_coeffs(f, pol, el_deg)
    return k * np.asarray(R, dtype=float) ** a


# ---------------------------------------------------------------------------
# ITU-R P.530-17 section 2.4.1
# ---------------------------------------------------------------------------
def p530_r_denominator(d, R001, f, alpha):
    """Denominator of P.530-17 eq (32):
    0.477 d^0.633 R001^(0.073 alpha) f^0.123 - 10.579 (1 - exp(-0.024 d))."""
    d = np.asarray(d, dtype=float)
    R001 = np.asarray(R001, dtype=float)
    return (0.477 * d ** 0.633 * R001 ** (0.073 * alpha) * np.asarray(f, float) ** 0.123
            - 10.579 * (1.0 - np.exp(-0.024 * d)))


def p530_r(d, R001, f, alpha, cap=True):
    """Distance factor r, P.530-17 eq (32).

    cap=True  : P.530-17 rule "Maximum recommended r is 2.5, so if the denominator of
                equation (32) is less than 0.4, use r = 2.5".
    cap=False : no cap (the cap sentence is not found in the P.530-18 (09/2021) text);
                a non-positive denominator then returns NaN.
    For d = 1.3 km at 26 GHz (H) the cap only binds for R < ~0.13 mm/h.
    """
    den = p530_r_denominator(d, R001, f, alpha)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = 1.0 / den
    if cap:
        r = np.where(den < 0.4, 2.5, r)
    else:
        r = np.where(den > 0, r, np.nan)
    return r


def p530_A001(R001, f, d, pol="H", el_deg=0.0, cap=True, full=False):
    """A0.01 = gamma_R d_eff = gamma_R d r   [dB]   (P.530-17 eq (33)).

    full=True returns a dict with k, alpha, gamma, r, d_eff, A001.
    """
    k, a = p838_coeffs(f, pol, el_deg)
    g = k * np.asarray(R001, dtype=float) ** a
    r = p530_r(d, R001, f, a, cap=cap)
    A = g * np.asarray(d, float) * r
    if full:
        return {"k": k, "alpha": a, "gamma": g, "r": r, "d_eff": r * np.asarray(d, float), "A001": A}
    return A


def p530_C(f, c0_form="bracket"):
    """C0, C1, C2, C3 of P.530-17 eqs (35a)-(35c), (36).

    eq (36) is printed as  C0 = 0.12 + 0.4 [log10 (f/10)^0.8]  for f >= 10 GHz, 0.12 for f < 10 GHz.
    c0_form='bracket' : C0 = 0.12 + 0.4 [log10(f/10)]^0.8   (reading used by itur 0.4.0; default)
    c0_form='inner'   : C0 = 0.12 + 0.4 log10((f/10)^0.8)   (literal alternative reading)
    At 26 GHz: 0.3179 vs 0.2528; A0.1/A0.01 = 0.3763 vs 0.3774 (0.3 % apart).
    """
    f = np.asarray(f, dtype=float)
    lg = np.log10(np.maximum(f, 10.0) / 10.0)
    if c0_form == "bracket":
        c0 = 0.12 + 0.4 * lg ** 0.8
    elif c0_form == "inner":
        c0 = 0.12 + 0.4 * 0.8 * lg
    else:
        raise ValueError(c0_form)
    C0 = np.where(f >= 10.0, c0, 0.12)
    C1 = 0.07 ** C0 * 0.12 ** (1.0 - C0)          # (35a)
    C2 = 0.855 * C0 + 0.546 * (1.0 - C0)          # (35b)
    C3 = 0.139 * C0 + 0.043 * (1.0 - C0)          # (35c)
    return C0, C1, C2, C3


def p530_scale(p, A001, f, lat=None, version="P.530-17", c0_form="bracket"):
    """Attenuation exceeded for p % of the time (0.001 <= p <= 1), from A0.01.

    version='P.530-17' (also valid for P.530-16 and P.530-18, same eqs (34)-(36)):
        A_p / A0.01 = C1 p^-(C2 + C3 log10 p), C0 frequency dependent, NO latitude split.
        NB: at p = 0.01 this power law gives C1*100^(C2-2C3) = 0.998 (26 GHz), not exactly 1.
    version='P.530-13' (superseded, 10/2009; latitude split, comparison only):
        |lat| >= 30 deg : A_p/A0.01 = 0.12 p^-(0.546 + 0.043 log10 p)   (= C0 = 0 above)
        |lat| <  30 deg : A_p/A0.01 = 0.07 p^-(0.855 + 0.139 log10 p)   (= C0 = 1 above)
    """
    p = np.asarray(p, dtype=float)
    if version in ("P.530-17", "P.530-16", "P.530-18"):
        _, C1, C2, C3 = p530_C(f, c0_form)
    elif version == "P.530-13":
        if lat is None:
            raise ValueError("P.530-13 scaling needs the latitude")
        hi = np.abs(np.asarray(lat, float)) >= 30.0
        C1 = np.where(hi, 0.12, 0.07)
        C2 = np.where(hi, 0.546, 0.855)
        C3 = np.where(hi, 0.043, 0.139)
    else:
        raise ValueError(version)
    return np.asarray(A001, float) * C1 * p ** (-(C2 + C3 * np.log10(p)))


def A_plugin(R_p, f, d, pol="H", el_deg=0.0, cap=True):
    """R(p) method of the manuscript:
    A(p) = k R(p)^alpha * d * r(d, R(p), f, alpha), i.e. eqs (32)-(33) with R0.01 replaced
    by the rain rate R(p) of the same exceedance level.  Identical to P.530 at p = 0.01 %;
    for other p it differs from the P.530 Step-5 scaling (p530_scale)."""
    k, a = p838_coeffs(f, pol, el_deg)
    R_p = np.asarray(R_p, dtype=float)
    Rs = np.maximum(R_p, 1e-12)
    return np.where(R_p > 0, k * Rs ** a * np.asarray(d, float) * p530_r(d, Rs, f, a, cap=cap), 0.0)


# ---------------------------------------------------------------------------
# self-test / reproduction
# ---------------------------------------------------------------------------
def _sig4(x):
    return f"{float(x):#.4g}"


def _selftest():
    print("=" * 78)
    print("1) ITU-R P.838-3 coefficients (4 significant digits)")
    print(f"{'f GHz':>7} {'kH':>8} {'alphaH':>8} {'kV':>8} {'alphaV':>8}   Table5 kH aH kV aV  max rel.dev")
    for f in [24.0, 24.25, 26.0, 27.5, 28.0, 38.0]:
        kH, aH, kV, aV = p838_HV(f)
        line = f"{f:7.2f} {_sig4(kH):>8} {_sig4(aH):>8} {_sig4(kV):>8} {_sig4(aV):>8}"
        if int(f) == f and int(f) in P838_3_TABLE5:
            t = P838_3_TABLE5[int(f)]
            dev = max(abs(x / y - 1) for x, y in zip((kH, aH, kV, aV), t))
            line += f"   {t}  {dev:.1e}"
        print(line)
    devs = []
    for fi, t in P838_3_TABLE5.items():
        devs.append(max(abs(x / y - 1) for x, y in zip(p838_HV(float(fi)), t)))
    print(f"   all {len(P838_3_TABLE5)} checked Table-5 rows reproduced within {max(devs):.1e} relative (print rounding)")

    try:  # optional cross-check with itur (not needed by the module)
        import warnings
        warnings.filterwarnings("ignore")
        from itur.models.itu838 import rain_specific_attenuation_coefficients as rsac
        md = 0.0
        for f in [24.0, 24.25, 26.0, 27.5, 28.0, 38.0]:
            kH, aH, kV, aV = p838_HV(f)
            k1, a1 = rsac(f, 0.0, 0.0)
            k2, a2 = rsac(f, 0.0, 90.0)
            md = max(md, abs(k1 / kH - 1), abs(a1 / aH - 1), abs(k2 / kV - 1), abs(a2 / aV - 1))
        print(f"   itur 0.4.0 itu838 agrees to max rel. dev {md:.1e}")
    except Exception as e:  # pragma: no cover
        print("   (itur cross-check skipped:", e, ")")

    f, d = 26.0, 1.3
    print("=" * 78)
    print(f"2) P.530-17 at f = {f} GHz, H-pol, d = {d} km")
    C0, C1, C2, C3 = p530_C(f)
    C0i, C1i, C2i, C3i = p530_C(f, "inner")
    print(f"   C0={C0:.4f} C1={C1:.4f} C2={C2:.4f} C3={C3:.4f}  ([log10(f/10)]^0.8 reading)")
    print(f"   C0={C0i:.4f} C1={C1i:.4f} C2={C2i:.4f} C3={C3i:.4f}  (log10((f/10)^0.8) reading)")
    for p in (1.0, 0.1, 0.01, 0.001):
        print(f"   A_p/A0.01 at p={p:<6}: P530-17 {float(p530_scale(p, 1, f)):.4f} | inner {float(p530_scale(p, 1, f, c0_form='inner')):.4f}"
              f" | P530-13 lat<30 {float(p530_scale(p, 1, f, lat=0, version='P.530-13')):.4f}"
              f" | P530-13 lat>=30 {float(p530_scale(p, 1, f, lat=45, version='P.530-13')):.4f}")
    k, a = p838_coeffs(f, "H")
    Rcap = np.exp(np.log((0.4 + 10.579 * (1 - np.exp(-0.024 * d))) / (0.477 * d ** 0.633 * f ** 0.123)) / (0.073 * a))
    print(f"   r-cap (den<0.4) binds only for R < {Rcap:.3f} mm/h at this d, f")

    print("=" * 78)
    for f in (26.0, 120.0):
        kH, aH, kV, aV = p838_HV(f)
        print(f"   {f:5.0f} GHz: kH={kH:.4f} aH={aH:.4f} kV={kV:.4f} aV={aV:.4f}")

if __name__ == "__main__":
    _selftest()
