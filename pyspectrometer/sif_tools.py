"""SIF (Solar-Induced Fluorescence) retrieval methods — port of src/sifTools.m.

Implements the four FLD-family algorithms used by the GUI:
    sFLD   - standard Fraunhofer Line Discrimination (Plascyk 1975)
    3FLD   - three-band FLD (Maier et al. 2003)
    iFLD   - improved FLD (Alonso et al. 2008)

The two oxygen absorption bands are:
    O2-A  ~760 nm  (NIR spectrometer pair)
    O2-B  ~687 nm  (R   spectrometer pair)

`L` is the radiance/upwelling spectrum (canopy), `E` the downwelling
irradiance.  Both are Nx2 arrays: column 0 = wavelength, column 1 = value.
"""

import os
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator, interp1d

from .read_txt import (
    read_oceanview_spectrum,
    read_calibration_file,
    read_lamp_file,
)


# ---------------------------------------------------------------------------
# Spectrometer ↔ grating mapping (from the MATLAB GUI)
# ---------------------------------------------------------------------------

# Reference channels (downwelling irradiance, "E")
E_CHANNELS_O2A = {"QEP03935", "QEP06601"}
E_CHANNELS_O2B = {"QEP03916", "QEP06602"}
# Sample channels (upwelling radiance, "L")
L_CHANNELS_O2A = {"QEP03375"}
L_CHANNELS_O2B = {"QEP03410"}


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _spline(x_src, y_src, x_dst):
    """MATLAB interp1(..., 'spline') equivalent."""
    cs = CubicSpline(np.asarray(x_src), np.asarray(y_src), extrapolate=True)
    return cs(np.asarray(x_dst))


def _linear(x_src, y_src, x_dst):
    f = interp1d(x_src, y_src, kind="linear", fill_value="extrapolate")
    return f(x_dst)


def _pchip(x_src, y_src, x_dst):
    return PchipInterpolator(x_src, y_src, extrapolate=True)(np.asarray(x_dst))


def _arrify(spectrum):
    """Ensure spectrum is an Nx2 numpy array."""
    a = np.asarray(spectrum, dtype=float)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError("spectrum must be Nx2 array (wavelength, intensity)")
    return a


# ---------------------------------------------------------------------------
# Point determination (one set per oxygen band; signature matches MATLAB)
# ---------------------------------------------------------------------------

def determine_points_sfld(E, sleft, sright):
    """sFLD: shoulder = max(E[sleft]); bottom = min(E[sleft.end:sright.start])."""
    E = _arrify(E)
    left = E[sleft, :]
    idx_left = np.argmax(left[:, 1])
    pup = E[sleft[0] + idx_left, :]

    idx_bottom = int(np.argmin(E[sleft[-1]:sright[0] + 1, 1])) + sleft[-1]
    pbtm = E[idx_bottom, :]

    return np.vstack([pup, pbtm])


def determine_points_3fld(E, sleft, sright, interp="linear"):
    """3FLD: linear shoulder interpolant between best left & right peaks."""
    E = _arrify(E)
    left = E[sleft, :]
    pupl = E[sleft[0] + np.argmax(left[:, 1]), :]
    right = E[sright, :]
    pupr = E[sright[0] + np.argmax(right[:, 1]), :]

    dat = np.vstack([pupl, pupr])
    if interp == "linear":
        interp_y = _linear(dat[:, 0], dat[:, 1], E[:, 0])
    else:
        interp_y = _spline(dat[:, 0], dat[:, 1], E[:, 0])
    h = np.column_stack([E[:, 0], interp_y])

    idx_bottom = int(np.argmin(E[sleft[-1]:sright[0] + 1, 1])) + sleft[-1]
    pbtm = E[idx_bottom, :]
    pup = h[idx_bottom, :]
    return np.vstack([pup, pbtm]), h


def determine_points_3fld_o2b(E, sleft, sright):
    """3FLD-O2B uses *all* boundary points (sleft U sright), as in MATLAB."""
    E = _arrify(E)
    dat = np.vstack([E[sleft, :], E[sright, :]])
    interp_y = _linear(dat[:, 0], dat[:, 1], E[:, 0])
    h = np.column_stack([E[:, 0], interp_y])
    idx_bottom = int(np.argmin(E[sleft[-1]:sright[0] + 1, 1])) + sleft[-1]
    pbtm = E[idx_bottom, :]
    pup = h[idx_bottom, :]
    return np.vstack([pup, pbtm]), h


def determine_points_ifld(E, sleft, sright):
    """iFLD shoulder estimation (same as 3FLD_O2A linear fit)."""
    return determine_points_3fld(E, sleft, sright, interp="linear")


def determine_points_ifld_o2b(E, sleft, sright):
    """iFLD_O2B shoulder estimation."""
    return determine_points_3fld_o2b(E, sleft, sright)


# ---------------------------------------------------------------------------
# Retrieval formulas
# ---------------------------------------------------------------------------

def sfld(E_points, L_points):
    """Standard FLD.

    E_points / L_points are 2x2: row0 = shoulder, row1 = bottom.
    Returns [F, R].
    """
    Eo, Ei = E_points[0, 1], E_points[1, 1]   # out-of-band / in-band E
    Lo, Li = L_points[0, 1], L_points[1, 1]
    F = (Eo * Li - Lo * Ei) / (Eo - Ei)
    R = np.pi * (Lo - Li) / (Eo - Ei)
    return np.array([F, R])


def ifld_calc(pointE, pointL, alphaR, alphaF):
    Eo, Ei = pointE[0, 1], pointE[1, 1]
    Lo, Li = pointL[0, 1], pointL[1, 1]
    F = (alphaR * Eo * Li - Lo * Ei) / (alphaR * Eo - Ei * alphaF)
    R = np.pi * (Li - F) / Ei
    return np.array([F, R])


def apparent_reflectance(L, E):
    """Pi*L/E (column 0 = wavelength)."""
    L = _arrify(L)
    E = _arrify(E)
    rap = np.column_stack([L[:, 0], L[:, 1] / E[:, 1]])
    return rap, rap.copy()


# ---------------------------------------------------------------------------
# High-level API used by GUI  (signatures mirror sifTools.methods*_O2A/_O2B)
# ---------------------------------------------------------------------------

def methods_sfld(L, E, sleft, sright):
    L, E = _arrify(L), _arrify(E)
    pE = np.vstack([E[sleft, :], E[sright, :]])
    pL = np.vstack([L[sleft, :], L[sright, :]])
    PIE = determine_points_sfld(E, sleft, sright)
    PIL = determine_points_sfld(L, sleft, sright)
    PointsFLD = sfld(PIE, PIL)
    return {"L": L, "E": E, "pL": pL, "pE": pE,
            "PIL": PIL, "PIE": PIE, "PointsFLD": PointsFLD}


def methods_3fld(L, E, sleft, sright, band="O2A"):
    L, E = _arrify(L), _arrify(E)
    pE = np.vstack([E[sleft, :], E[sright, :]])
    pL = np.vstack([L[sleft, :], L[sright, :]])
    if band == "O2A":
        PIE, LE = determine_points_3fld(E, sleft, sright)
        PIL, LL = determine_points_3fld(L, sleft, sright)
    else:
        PIE, LE = determine_points_3fld_o2b(E, sleft, sright)
        PIL, LL = determine_points_3fld_o2b(L, sleft, sright)
    PointsFLD = sfld(PIE, PIL)
    return {"L": L, "E": E, "pL": pL, "pE": pE,
            "PIL": PIL, "PIE": PIE, "LE": LE, "LL": LL,
            "Point3FLD": PointsFLD}


def methods_ifld(L, E, sleft, sright, band="O2A"):
    L, E = _arrify(L), _arrify(E)
    pE = np.vstack([E[sleft, :], E[sright, :]])
    pL = np.vstack([L[sleft, :], L[sright, :]])

    if band == "O2A":
        PIE, LE = determine_points_ifld(E, sleft, sright)
    else:
        PIE, LE = determine_points_ifld_o2b(E, sleft, sright)
    PIL = determine_points_sfld(L, sleft, sright)
    ppe = determine_points_sfld(E, sleft, sright)
    oRap, sRap = apparent_reflectance(L, E)
    rap_choice = oRap if band == "O2A" else sRap   # matches MATLAB

    # iFLD core (mirrors sifTools.iFLD)
    rap = np.vstack([rap_choice[sleft, :], rap_choice[sright, :]])
    h = np.column_stack([E[:, 0],
                         _pchip(rap[:, 0], rap[:, 1], E[:, 0])])

    rappout = int(np.argmin(np.abs(L[:, 1] - PIL[0, 1])))
    rappin = int(np.argmin(np.abs(L[:, 1] - PIL[1, 1])))
    Sh = determine_points_sfld(E, sleft, sright)
    ein = int(np.argmin(np.abs(E[:, 1] - PIE[1, 1])))

    AlfaR = rap_choice[rappout, 1] / h[rappin, 1]
    AlfaF = AlfaR * (Sh[0, 1] / LE[ein, 1])

    subtractedRap = np.column_stack([rap_choice[:, 0],
                                     rap_choice[:, 1] - h[:, 1]])
    pointE = determine_points_sfld(E, sleft, sright)
    pointL = determine_points_sfld(L, sleft, sright)
    PointiFLD = ifld_calc(pointE, pointL, AlfaR, AlfaF)

    return {"L": L, "E": E, "pL": pL, "pE": pE,
            "PIL": PIL, "PIE": PIE, "LE": LE, "ppe": ppe,
            "oRap": oRap, "sRap": sRap,
            "PointiFLD": (PointiFLD, subtractedRap)}


# Band-specific entry points (mirror MATLAB names)

def methodsfld_O2A(L, E, sleft, sright):  return methods_sfld(L, E, sleft, sright)
def methodsfld_O2B(L, E, sleft, sright):  return methods_sfld(L, E, sleft, sright)
def methods3fld_O2A(L, E, sleft, sright): return methods_3fld(L, E, sleft, sright, "O2A")
def methods3fld_O2B(L, E, sleft, sright): return methods_3fld(L, E, sleft, sright, "O2B")
def methodsifld_O2A(L, E, sleft, sright): return methods_ifld(L, E, sleft, sright, "O2A")
def methodsifld_O2B(L, E, sleft, sright): return methods_ifld(L, E, sleft, sright, "O2B")


# Default O2A / O2B index windows (1-based indices in MATLAB → 0-based slices)
DEFAULT_O2A_SLEFT = np.arange(400, 460)
DEFAULT_O2A_SRIGHT = np.arange(592, 690)
DEFAULT_O2B_SLEFT = np.arange(319, 377)
DEFAULT_O2B_SRIGHT = np.arange(499, 600)


# ---------------------------------------------------------------------------
# File-based calibration helpers (port of sifTools static methods)
# ---------------------------------------------------------------------------

def resample_to_reference(loaded_data_wl, loaded_data_int, raw_wl):
    """Spline-resample (wl_src, int_src) onto raw_wl."""
    return _spline(loaded_data_wl, loaded_data_int, raw_wl)


def export_raw(data_dict, base_filename, out_dir="."):
    """Mirror sifTools.exportRaw: write each field as columns."""
    path = os.path.join(out_dir, f"{base_filename}RawData.txt")
    with open(path, "w", encoding="utf-8") as fh:
        for name, value in data_dict.items():
            fh.write(f"Field: {name}\n")
            if isinstance(value, np.ndarray) and value.dtype.kind in "fiu":
                for row in value:
                    fh.write("\t".join(f"{x:.6f}" for x in np.atleast_1d(row)) + "\n")
            elif isinstance(value, (list, tuple)):
                for row in value:
                    fh.write("\t".join(str(x) for x in np.atleast_1d(row)) + "\n")
            else:
                fh.write(f"{value}\n")
            fh.write("\n")
    return f"Raw exported to {path}"


def export_calibrated(data_dict, base_filename, out_dir="."):
    """Mirror sifTools.exportCalibrated."""
    path = os.path.join(out_dir, f"{base_filename}_CalibratedData.txt")
    with open(path, "w", encoding="utf-8") as fh:
        for name, value in data_dict.items():
            fh.write(f"Field: {name}\n")
            if isinstance(value, np.ndarray) and value.dtype.kind in "fiu":
                for row in value:
                    fh.write("\t".join(f"{x:.6f}" for x in np.atleast_1d(row)) + "\n")
            elif isinstance(value, (list, tuple)):
                for row in value:
                    fh.write("\t".join(str(x) for x in np.atleast_1d(row)) + "\n")
            else:
                fh.write(f"{value}\n")
            fh.write("\n")
    return f"Calibrated exported to {path}"
