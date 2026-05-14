"""PAR computation — port of src/par.m."""

import numpy as np
from scipy.interpolate import CubicSpline

_trapz = getattr(np, "trapezoid", None) or np.trapz


def par(wavelength, absolute_spectrum, integration_time,
        wavelength_range=(680.0, 698.0)):
    """Photosynthetically Active Radiation in mol photons per m^2 per s.

    Same numerical procedure as par.m:
      - clip to wavelength_range (default 680..698 nm, "red PAR")
      - convert W/m^2 -> uW/cm^2 (factor 100)
      - integrate spectrum / (E_photon * N_A) over wavelength
      - divide by area & integration time
    """
    wl = np.asarray(wavelength, dtype=float)
    sp = np.asarray(absolute_spectrum, dtype=float)

    lo, hi = wavelength_range
    mask = (wl >= lo) & (wl <= hi)
    sub_wl = wl[mask]
    sub_sp = sp[mask]
    if sub_wl.size < 4:
        return float("nan")

    # MATLAB par.m multiplies by 100 ("W/m^2 -> uW/cm^2")
    sub_sp = sub_sp * 100.0

    h = 6.626e-34
    c = 299792458.0
    rng = hi - lo
    lam = np.linspace(lo, hi, int(rng * 5))
    e_photon = h * c / (lam * 1e-9)

    a_cm2 = 8.66e-5            # fibre collection area (cm^2)
    a_m2 = a_cm2 * 1e-4        # m^2
    n_a = 6.022e23

    cs = CubicSpline(sub_wl, sub_sp)
    sub_spline = cs(lam)

    integrand = (sub_spline * a_cm2 * integration_time) / (e_photon * n_a)
    integral = _trapz(integrand, lam)

    return integral / (a_m2 * integration_time)
