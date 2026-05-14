# OmniSpectrometer (Python)

Python implementation of the QE Pro spectrum viewer originally written as
a MATLAB App Designer project.  The MATLAB sources have been removed;
all measurement data, calibration files, the lamp reference spectrum and
the Ocean Optics `OmniDriver.jar` remain in place so the Python program
is a drop-in replacement.

The program preserves the MATLAB workflow exactly:

* Connect → Live View → Set BG / Save / Auto-IT
* Geographic tab → SPA solar position (zenith, sunrise/sunset, day/night)
* Calibration tab → New / From-File irradiance calibration with lamp spectrum
* Advance tab → scan-to-average, max IT, auto-IT peak, autosave interval, etc.
* Tool tab → open `.mat` raw data, add calibration / background / diffuser /
  grating / QE files, re-calibrate, run sFLD / 3FLD / iFLD on a chosen O₂ band.
* PAR (W/m² and µW/cm²), Cloudiness Index (CI), coefficient of variation
  (CV), Sky condition (Clear / Hazy / Variable / Heavy / Unknown).

---

## 1.  Spectrometer hardware

The MATLAB app talks to Ocean Optics QE Pro (and similar) spectrometers
through `src/OmniDriver.jar`.  The Python port supports **two backends**.

### Backend A — OmniDriver via JPype (recommended for parity)

Uses the *same* `OmniDriver.jar` that the MATLAB code uses.  The Java
calls are identical, so behavior (calibration coefficients, TEC controller,
`getMaximumIntensity`, dark/nonlinearity correction, …) is bit-for-bit
identical.

Requirements:

```bash
# 1. Install a JRE/JDK (Linux):
sudo apt install default-jre

# 2. Install Python deps:
pip install -r requirements.txt
```

The wrapper looks for the jar at `src/OmniDriver.jar` (already shipped
with this project).  Set `OMNISPEC_BACKEND=omnidriver` to force it.

### Backend B — python-seabreeze (no Java)

The open-source USB driver.  Works on Linux, Windows and macOS.

```bash
pip install seabreeze
seabreeze_os_setup        # installs udev rules on Linux
```

Set `OMNISPEC_BACKEND=seabreeze` to force it.

> If both backends are present, OmniDriver is chosen by default so the
> results match the MATLAB run.

---

## 2.  Running

```bash
cd /home/lgd/SpectroMeter
pip install -r requirements.txt
python app.py
```

---

## 3.  File layout

```
SpectroMeter/
├── app.py                       Python entry point (launches GUI)
├── requirements.txt
├── README.md                    (this file)
├── pyspectrometer/              Python package
│   ├── __init__.py
│   ├── ci.py                    Cloudiness Index
│   ├── par.py                   PAR computation
│   ├── spa.py                   NREL SPA wrapper (via pvlib)
│   ├── read_txt.py              OceanView text / lmp / cal reader
│   ├── sif_tools.py             sFLD / 3FLD / iFLD retrievals
│   ├── tec_control.py           TEC (thermo-electric cooler) control
│   ├── omni_driver.py           Hardware backend (JPype / seabreeze)
│   └── gui.py                   PySide6 main window
├── src/                         Driver + lamp calibration assets
│   ├── OmniDriver.jar           Ocean Optics Java driver
│   ├── 7003P1192_HL-3 ...*.lmp  Lamp reference spectrum
│   ├── folder_icon.png
│   ├── CalibratedData.txt       (example output)
│   └── RawData.txt              (example output)
├── ObservationData/             Measurement data (kept)
│   ├── RawData/   *.mat
│   ├── CalFile/   *.mat / *.txt
│   └── efficiency/ *.txt
└── Save/                        Autosaved & user-saved spectra
```

---

## 4.  Hardware-feature mapping (MATLAB ↔ Python)

| MATLAB (`com.oceanoptics.omnidriver.api.wrapper.Wrapper`) | Python (`pyspectrometer.omni_driver.Spectrometer`) |
|-----------------------------------------------------------|----------------------------------------------------|
| `openAllSpectrometers()`                                  | `connect()` (returns `SpectrometerManager`)        |
| `getWavelengths(i)`                                       | `sp.get_wavelengths()`                             |
| `getSpectrum(i)`                                          | `sp.get_spectrum()`                                |
| `getMaximumIntensity(i)`                                  | `sp.get_maximum_intensity()`                       |
| `setIntegrationTime(i, micros)`                           | `sp.set_integration_time_micros(micros)`           |
| `setCorrectForDetectorNonlinearity(i, true)`              | `sp.set_correct_for_detector_nonlinearity(True)`   |
| `setCorrectForElectricalDark(i, true)`                    | `sp.set_correct_for_electrical_dark(True)`         |
| `isFeatureSupportedBoardTemperature(i)`                   | `sp.supports_board_temperature()`                  |
| `getFeatureControllerBoardTemperature(i).getBoardTemperatureCelsius()` | `sp.get_board_temperature_celsius()` |
| `isFeatureSupportedThermoElectric(i)`                     | `sp.supports_tec()`                                |
| `getFeatureControllerThermoElectric(i).getDetectorTemperatureCelsius()` | `sp.get_detector_temperature_celsius()` |
| `tec.setTECEnable(true)`                                  | `sp.set_tec_enable(True)`                          |
| `tec.setDetectorSetPointCelsius(c)`                       | `sp.set_detector_setpoint_celsius(c)`              |
| `closeAllSpectrometers()`                                 | `manager.close_all()`                              |

---

## 5.  Algorithm parity notes

| MATLAB file       | Python module / function                                     | Notes |
|-------------------|--------------------------------------------------------------|-------|
| `ci.m`            | `ci.cloudiness_index`                                        | Same formula |
| `par.m`           | `par.par`                                                    | Same formula (cubic spline interp) |
| `spa.m` + `spa_const.m` | `spa.solar_position` (uses `pvlib.spa.solar_position_numpy`) | Identical NREL SPA. pvlib's implementation is validated against the reference C code. |
| `ReadTxtFiles.m`  | `read_txt.read_txt_files`                                    | Same skip-non-numeric behavior |
| `sifTools.m`      | `sif_tools.*`                                                | sFLD, 3FLD (linear interp shoulder), iFLD (PCHIP), apparent reflectance — same formulas |
| `TEC_control.m`   | `tec_control.tec_control`                                    | Same Java calls via JPype |
| `OmniSpectrometer_wrapper.mlapp` | `gui.OmniSpectrometerWindow`                     | All tabs, callbacks, autosave (06:00–18:00), auto-IT, live SIF overlay |

---

## 6.  Troubleshooting

* **"No spectrometer backend available"** — install `JPype1` (and a JRE)
  or `seabreeze`.
* **JVM startup error** — set `JAVA_HOME` to a JRE 1.8+ install.
* **`seabreeze` doesn't see the device on Linux** — run
  `sudo seabreeze_os_setup` (writes udev rules), then unplug/replug.
* **Wrong device role detected** — the serial-to-role table is in
  `pyspectrometer/gui.py::CHANNEL_ROLE`; add your serial if needed.

---

## 7.  Quick API examples

```python
# Read the spectrum once from the command line
from pyspectrometer.omni_driver import connect
mgr = connect()
for sp in mgr:
    print(sp.serial, sp.get_wavelengths()[:5], sp.get_spectrum()[:5])
mgr.close_all()

# Compute solar position
from pyspectrometer.spa import solar_position
print(solar_position(2026, 5, 14, 12, 0, 0, +8,
                     120.81, 23.51, 2413, 1014, 25, 0, 0))

# Run sFLD on two arrays
from pyspectrometer.sif_tools import methods_sfld, DEFAULT_O2A_SLEFT, DEFAULT_O2A_SRIGHT
res = methods_sfld(L_array, E_array, DEFAULT_O2A_SLEFT, DEFAULT_O2A_SRIGHT)
print("F, R =", res["PointsFLD"])
```
# OmniSpectrometer_python
# OmniSpectrometer_python
