"""OceanView text-file reader — port of src/ReadTxtFiles.m.

Also handles the wider OceanView export that includes a metadata header
before ">>>>>Begin Spectral Data<<<<<" (used by sifTools).
"""

import os
import re
import numpy as np


def read_txt_files(file_dir, filename, wavelength_range=None):
    """Read a 2-column (wavelength, intensity) text file.

    Args:
        file_dir: directory
        filename: filename (with or without .txt suffix)
        wavelength_range: optional (lo, hi) tuple to crop to

    Returns:
        (sub_wavelength, sub_intensity) numpy arrays
    """
    if not filename.lower().endswith(".txt") and "." not in os.path.basename(filename)[-5:]:
        path = os.path.join(file_dir, filename + ".txt")
    else:
        path = os.path.join(file_dir, filename)

    wavelength = []
    intensity = []
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            tokens = line.strip().split()
            if len(tokens) < 2:
                continue
            try:
                w = float(tokens[0])
                i = float(tokens[1])
            except ValueError:
                continue
            wavelength.append(w)
            intensity.append(i)

    wl = np.asarray(wavelength)
    it = np.asarray(intensity)
    if wavelength_range is not None:
        lo, hi = wavelength_range
        mask = (wl >= lo) & (wl <= hi)
        wl = wl[mask]
        it = it[mask]
    return wl, it


HEADER_FIELDS = {
    "Date:":                                "dateInfo",
    "User:":                                "userInfo",
    "Spectrometer:":                        "spectrometerInfo",
    "Trigger mode:":                        "triggerMode",
    "Integration Time (sec):":              "integrationTime",
    "Scans to average:":                    "scansToAverage",
    "Electric dark correction enabled:":    "darkCorrectionEnabled",
    "Nonlinearity correction enabled:":     "nonlinearityCorrectionEnabled",
    "Boxcar width:":                        "boxcarWidth",
    "XAxis mode:":                          "xAxisMode",
    "Number of Pixels in Spectrum:":        "numPixels",
}


def read_oceanview_spectrum(path, data_marker=">>>>>Begin Spectral Data<<<<<"):
    """Read an OceanView spectrum export with a metadata header.

    Returns:
        dict with header fields + 'Raw' = Nx2 numpy array (wavelength, intensity)
    """
    info = {"filename": os.path.basename(path)}
    rows = []
    in_data = False
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not in_data:
                if data_marker in line:
                    in_data = True
                    continue
                for key, field in HEADER_FIELDS.items():
                    if key in line:
                        value = line.split(key, 1)[1].strip()
                        if field == "integrationTime":
                            try:
                                info[field] = float(value)
                            except ValueError:
                                info[field] = value
                        else:
                            info[field] = value
                        break
            else:
                tokens = line.strip().split()
                if len(tokens) < 2:
                    continue
                try:
                    rows.append((float(tokens[0]), float(tokens[1])))
                except ValueError:
                    continue
    info["Raw"] = np.asarray(rows, dtype=float)
    return info


def read_calibration_file(path):
    """Read .cal file (terminates at the '[uJoule/count]' line)."""
    return read_oceanview_spectrum(path, data_marker="[uJoule/count]")


def read_lamp_file(path):
    """Read a 2-column lamp calibration .lmp file (no header)."""
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            tokens = line.strip().split()
            if len(tokens) < 2:
                continue
            try:
                rows.append((float(tokens[0]), float(tokens[1])))
            except ValueError:
                continue
    return {"filename": os.path.basename(path),
            "Raw": np.asarray(rows, dtype=float)}
