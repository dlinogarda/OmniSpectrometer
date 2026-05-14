"""Cloudiness Index (CI) — port of src/ci.m."""

import math
import numpy as np


def cloudiness_index(doy, tau, p_a, sza_deg, par_clear, s_t_clear, par):
    """Cloudiness Index per the same formula as ci.m.

    Args:
        doy: day of year (1-366)
        tau: atmospheric transmittance (e.g. 0.75)
        p_a: atmospheric pressure (hPa)
        sza_deg: solar zenith angle (degrees)
        par_clear: PAR under clear sky (reference)
        s_t_clear: total potential shortwave under clear sky (reference)
        par: measured PAR

    Returns:
        CI = PAR / PAR_0 (potential PAR derived from SZA & tau)
    """
    e_sc = 1367.0  # solar constant W/m^2
    b = 2.0 * math.pi * doy / 365.0
    r = (1.00011
         + 0.034221 * math.cos(b)
         + 0.00128 * math.sin(b)
         + 0.000719 * math.cos(2 * b)
         + 0.000077 * math.sin(2 * b))
    e_a = e_sc * r

    s_po = e_a
    sza_rad = math.radians(sza_deg)
    cos_sza = math.cos(sza_rad)
    if abs(cos_sza) < 1e-9:
        return float("nan")

    m = p_a / 10.0 / 101.3 / cos_sza
    s_p = s_po * tau ** m

    s_b = s_p * cos_sza
    s_d = 0.3 * (1.0 - tau ** m) * s_po * cos_sza
    s_t = s_b + s_d

    cf = float(np.mean(par_clear / s_t_clear))
    par_0 = cf * s_t

    if par_0 == 0:
        return float("nan")
    return par / par_0
