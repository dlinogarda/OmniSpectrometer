"""Ocean Optics spectrometer driver wrapper.

Two backends are supported, in order of preference:

  1. **OmniDriver** (via JPype1) — Ocean Optics' official Java driver.
     The same OmniDriver.jar shipped with the original MATLAB project is
     re-used; identical Java calls go in, so behavior matches MATLAB
     exactly (calibration coefficients, TEC controller, electrical-dark
     and nonlinearity correction, getMaximumIntensity, …).

  2. **python-seabreeze** — pure-Python USB driver (no Java required).
     Use this if Java / OmniDriver is not available on the host.

Pick a backend with the OMNISPEC_BACKEND environment variable
("omnidriver" or "seabreeze") or with `connect(backend="…")`.

Either way, the same `Spectrometer` and `SpectrometerManager` API is
exposed to the rest of the application.
"""

from __future__ import annotations

import os
import sys
import time
import threading
from pathlib import Path
from typing import List, Optional

import numpy as np

OMNIDRIVER_JAR = str(Path(__file__).resolve().parent.parent / "src" / "OmniDriver.jar")


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------

_BACKENDS = ("omnidriver", "seabreeze")


def _try_import_jpype():
    try:
        import jpype  # noqa: F401
        import jpype.imports  # noqa: F401
        return True
    except Exception:
        return False


def _try_import_seabreeze():
    try:
        import seabreeze  # noqa: F401
        import seabreeze.spectrometers  # noqa: F401
        return True
    except Exception:
        return False


def auto_backend() -> str:
    forced = os.environ.get("OMNISPEC_BACKEND", "").lower().strip()
    if forced in _BACKENDS:
        return forced
    if _try_import_jpype() and Path(OMNIDRIVER_JAR).exists():
        return "omnidriver"
    if _try_import_seabreeze():
        return "seabreeze"
    raise RuntimeError(
        "No spectrometer backend available. Install jpype1 (and provide "
        "OmniDriver.jar) or python-seabreeze."
    )


# ---------------------------------------------------------------------------
# Common Spectrometer interface
# ---------------------------------------------------------------------------

class Spectrometer:
    """Single-device handle. Subclassed by each backend."""

    serial: str = ""
    name: str = ""
    index: int = 0

    # --- spectra ---
    def get_wavelengths(self) -> np.ndarray:        raise NotImplementedError
    def get_spectrum(self) -> np.ndarray:           raise NotImplementedError
    def get_maximum_intensity(self) -> float:       raise NotImplementedError

    # --- acquisition ---
    def set_integration_time_micros(self, micros: int) -> None: raise NotImplementedError
    def set_correct_for_detector_nonlinearity(self, enable: bool) -> None: raise NotImplementedError
    def set_correct_for_electrical_dark(self, enable: bool) -> None: raise NotImplementedError
    def set_scans_to_average(self, n: int) -> None: raise NotImplementedError
    def set_boxcar_width(self, w: int) -> None:     raise NotImplementedError

    # --- temperature (TEC) ---
    def supports_board_temperature(self) -> bool:   return False
    def get_board_temperature_celsius(self) -> float: return float("nan")
    def supports_tec(self) -> bool:                 return False
    def get_detector_temperature_celsius(self) -> float: return float("nan")
    def set_tec_enable(self, enable: bool) -> None: pass
    def set_detector_setpoint_celsius(self, c: float) -> None: pass
    def set_fan_enable(self, enable: bool) -> None: pass

    # --- close ---
    def close(self) -> None:                        pass


# ---------------------------------------------------------------------------
# OmniDriver backend (JPype)
# ---------------------------------------------------------------------------

class _OmniDriverSpectrometer(Spectrometer):
    def __init__(self, wrapper, index):
        self._w = wrapper
        self.index = int(index)
        self.serial = str(self._w.getSerialNumber(self.index))
        self.name = str(self._w.getName(self.index))

    def get_wavelengths(self):
        arr = self._w.getWavelengths(self.index)
        return np.asarray(list(arr), dtype=float)

    def get_spectrum(self):
        arr = self._w.getSpectrum(self.index)
        return np.asarray(list(arr), dtype=float)

    def get_maximum_intensity(self):
        return float(self._w.getMaximumIntensity(self.index))

    def set_integration_time_micros(self, micros):
        self._w.setIntegrationTime(self.index, int(micros))

    def set_correct_for_detector_nonlinearity(self, enable):
        self._w.setCorrectForDetectorNonlinearity(self.index, bool(enable))

    def set_correct_for_electrical_dark(self, enable):
        self._w.setCorrectForElectricalDark(self.index, bool(enable))

    def set_scans_to_average(self, n):
        self._w.setScansToAverage(self.index, int(n))

    def set_boxcar_width(self, w):
        self._w.setBoxcarWidth(self.index, int(w))

    def supports_board_temperature(self):
        return bool(self._w.isFeatureSupportedBoardTemperature(self.index))

    def get_board_temperature_celsius(self):
        if not self.supports_board_temperature():
            return float("nan")
        bt = self._w.getFeatureControllerBoardTemperature(self.index)
        return float(bt.getBoardTemperatureCelsius())

    def supports_tec(self):
        return bool(self._w.isFeatureSupportedThermoElectric(self.index))

    def _tec(self):
        return self._w.getFeatureControllerThermoElectric(self.index)

    def get_detector_temperature_celsius(self):
        if not self.supports_tec():
            return float("nan")
        return float(self._tec().getDetectorTemperatureCelsius())

    def set_tec_enable(self, enable):
        if self.supports_tec():
            self._tec().setTECEnable(bool(enable))

    def set_detector_setpoint_celsius(self, c):
        if self.supports_tec():
            self._tec().setDetectorSetPointCelsius(float(c))

    def set_fan_enable(self, enable):
        if self.supports_tec():
            self._tec().setFanEnable(bool(enable))


class _OmniDriverManager:
    """Holds the global Wrapper instance for OmniDriver."""

    def __init__(self, jar_path: str = OMNIDRIVER_JAR):
        import jpype
        if not jpype.isJVMStarted():
            jpype.startJVM(classpath=[jar_path])
        Wrapper = jpype.JClass("com.oceanoptics.omnidriver.api.wrapper.Wrapper")
        self._wrapper = Wrapper()
        self._n = int(self._wrapper.openAllSpectrometers())
        self.spectrometers: List[_OmniDriverSpectrometer] = [
            _OmniDriverSpectrometer(self._wrapper, i) for i in range(self._n)
        ]

    def close_all(self):
        try:
            self._wrapper.closeAllSpectrometers()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# python-seabreeze backend
# ---------------------------------------------------------------------------

class _SeabreezeSpectrometer(Spectrometer):
    def __init__(self, device, index):
        import seabreeze.spectrometers as sb
        self._dev: sb.Spectrometer = sb.Spectrometer(device)
        self.index = int(index)
        self.serial = str(self._dev.serial_number)
        self.name = str(self._dev.model)
        self._int_micros = 100_000

    def get_wavelengths(self):
        return np.asarray(self._dev.wavelengths(), dtype=float)

    def get_spectrum(self):
        return np.asarray(self._dev.intensities(), dtype=float)

    def get_maximum_intensity(self):
        try:
            return float(self._dev.max_intensity)
        except Exception:
            return 65535.0

    def set_integration_time_micros(self, micros):
        self._int_micros = int(micros)
        self._dev.integration_time_micros(self._int_micros)

    def set_correct_for_detector_nonlinearity(self, enable):
        try:
            self._dev.features['nonlinearity_coefficients']  # check exists
            # python-seabreeze applies coefficients automatically when present.
        except Exception:
            pass

    def set_correct_for_electrical_dark(self, enable):
        try:
            if enable:
                self._dev.dark_pixel_indices  # touching this enables in some APIs
        except Exception:
            pass

    def set_scans_to_average(self, n):
        pass  # not exposed by seabreeze; average in software

    def set_boxcar_width(self, w):
        pass  # apply in software if needed

    def supports_board_temperature(self):
        try:
            return 'temperature' in self._dev.features
        except Exception:
            return False

    def get_board_temperature_celsius(self):
        try:
            return float(self._dev.f.temperature.temperature_get(0))
        except Exception:
            return float("nan")

    def supports_tec(self):
        try:
            return 'thermo_electric' in self._dev.features
        except Exception:
            return False

    def get_detector_temperature_celsius(self):
        try:
            return float(self._dev.f.thermo_electric.read_temperature_degrees_celsius())
        except Exception:
            return float("nan")

    def set_tec_enable(self, enable):
        try:
            self._dev.f.thermo_electric.enable_tec(bool(enable))
        except Exception:
            pass

    def set_detector_setpoint_celsius(self, c):
        try:
            self._dev.f.thermo_electric.set_temperature_setpoint_degrees_celsius(float(c))
        except Exception:
            pass

    def close(self):
        try:
            self._dev.close()
        except Exception:
            pass


class _SeabreezeManager:
    def __init__(self):
        import seabreeze.spectrometers as sb
        devs = sb.list_devices()
        self.spectrometers: List[_SeabreezeSpectrometer] = [
            _SeabreezeSpectrometer(d, i) for i, d in enumerate(devs)
        ]

    def close_all(self):
        for sp in self.spectrometers:
            sp.close()


# ---------------------------------------------------------------------------
# Public manager
# ---------------------------------------------------------------------------

class SpectrometerManager:
    """Opens all Ocean Optics spectrometers found on the system."""

    def __init__(self, backend: Optional[str] = None):
        self.backend = backend or auto_backend()
        if self.backend == "omnidriver":
            self._impl = _OmniDriverManager()
        elif self.backend == "seabreeze":
            self._impl = _SeabreezeManager()
        else:
            raise ValueError(f"unknown backend: {self.backend}")

    @property
    def spectrometers(self) -> List[Spectrometer]:
        return self._impl.spectrometers

    def __len__(self):
        return len(self.spectrometers)

    def __getitem__(self, i) -> Spectrometer:
        return self.spectrometers[i]

    def __iter__(self):
        return iter(self.spectrometers)

    def close_all(self):
        self._impl.close_all()


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------

def connect(backend: Optional[str] = None) -> SpectrometerManager:
    """Open all spectrometers. Returns a SpectrometerManager."""
    return SpectrometerManager(backend=backend)
