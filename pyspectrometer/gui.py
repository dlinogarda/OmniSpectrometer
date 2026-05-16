"""PySide6 port of OmniSpectrometer_wrapper.mlapp.

Layout mirrors the MATLAB app: three panels (LEFT controls, CENTER plot,
RIGHT tabs) with the same buttons, fields and live-acquisition timer
behavior. Hardware access goes through `omni_driver.SpectrometerManager`.
"""

from __future__ import annotations

import os
import sys
import time
import json
import math
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional, Dict, List

import numpy as np
import scipy.io as sio
from scipy.interpolate import CubicSpline

from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

if __package__ in (None, ""):
    # Allows running this file directly (e.g. Spyder's %runfile) by making
    # the parent directory importable as the `pyspectrometer` package.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from pyspectrometer import sif_tools as sif
    from pyspectrometer.ci import cloudiness_index
    from pyspectrometer.par import par as compute_par
    from pyspectrometer.spa import solar_position, is_daytime
    from pyspectrometer.read_txt import read_lamp_file, read_txt_files
    from pyspectrometer.omni_driver import SpectrometerManager, connect
else:
    from . import sif_tools as sif
    from .ci import cloudiness_index
    from .par import par as compute_par
    from .spa import solar_position, is_daytime
    from .read_txt import read_lamp_file, read_txt_files
    from .omni_driver import SpectrometerManager, connect


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
SAVE_DIR = ROOT_DIR / "Save"
SAVE_DIR.mkdir(parents=True, exist_ok=True)


# Spectrometer-serial → role mapping (matches the MATLAB code)
CHANNEL_ROLE = {
    "QEP03916": "Reference-R",     # O2-B reference (downwelling)
    "QEP03935": "Reference-NIR",   # O2-A reference (downwelling)
    "QEP03410": "Sample-R",        # O2-B sample (upwelling)
    "QEP03375": "Sample-NIR",      # O2-A sample (upwelling)
    "QEP06601": "Sample-NIR",
    "QEP06602": "Sample-R",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _spline(x_src, y_src, x_dst):
    return CubicSpline(np.asarray(x_src), np.asarray(y_src), extrapolate=True)(x_dst)


def _serial_to_role(serial: str) -> str:
    return CHANNEL_ROLE.get(serial, "Unknown")


def _now_local(tz_str: str) -> datetime:
    """Parse '+8' / '8' / '-5' / 'UTC+08:00' into a tz-aware datetime."""
    sign = 1
    s = tz_str.strip()
    if s.startswith(("+", "-")):
        sign = -1 if s.startswith("-") else 1
        s = s[1:]
    try:
        hours = float(s)
    except ValueError:
        hours = 0.0
    return datetime.now(tz=timezone(timedelta(hours=sign * hours)))


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class OmniSpectrometerWindow(QtWidgets.QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("OmniSpectrometer (Python port)")
        self.resize(1280, 760)

        # ---------------- runtime state (matches mlapp properties) -------
        self.manager: Optional[SpectrometerManager] = None
        self.num_spec: int = 0
        self.active_index: List[int] = []
        self.spectrometer_index: int = 0
        self.is_connected = False
        self.is_running = False
        self.is_calibrating = False
        self.init_flag = True
        self.run_time = 0
        self.legend_label: List[str] = []
        self.spectrometers_meta: List[dict] = []  # per device: {serial, role, label}

        self.integration_time_us: List[int] = [100_000] * 4
        self.integration_time_old: List[float] = [0.1] * 4
        self.is_auto: List[bool] = [False] * 4

        self.wavelengths: List[np.ndarray] = [np.array([])] * 4
        self.spectra: List[np.ndarray] = [np.array([])] * 4
        self.bg_spectra: List[np.ndarray] = [np.array([])] * 4

        self.cal_wavelengths: List[np.ndarray] = []
        self.cal_spectra: List[np.ndarray] = []
        self.fld_value = float("nan")

        self.par_subsequent: List[float] = []
        self.calc_par_index: Optional[int] = None  # set when reference-R detected

        self.zenith = float("nan")
        self.doy = 0
        self.sunrise_hms = "--:--:--"
        self.sunset_hms = "--:--:--"

        self.live_raw: Dict[str, np.ndarray] = {}
        self.bg_live_raw: Dict[str, np.ndarray] = {}
        self.calibrated: Dict[str, np.ndarray] = {}
        self.raw_data_from_file: Dict[str, np.ndarray] = {}
        self.calibrated_from_file: Dict[str, np.ndarray] = {}

        self.calibrate_attribute: Dict[str, dict] = {}  # QE, Diffuser, Grating, Background, CalibrationFile
        self.absolute_irradiance: Dict[str, np.ndarray] = {
            "lambda": np.array([]),
            "reference": np.array([]),
            "background": np.array([]),
            "calFile": np.array([]),
            "fiberDiameter": 355.0,
            "calibrationMode": "New Calibration",
            "T": 0.1,
            "dLp": 0.0,
        }
        self.finished_cal_spec = [False, False, False, False]
        self.finished_cal_file: List[Optional[np.ndarray]] = [None, None, None, None]
        self.lamp_file_name = "7003P1192_HL-3 plus-CAL_bfw_20230720_VIS.lmp"

        self.advance_settings = {
            "scanToAvg": 4,
            "maxIT": 8.0,
            "autoITpeak": 0.85,
            "prefix": "",
            "autoSaveInterval": 300,
            "rimShadingAngle": 75.0,
        }
        self.scan_index = 0
        self.scan_max_values = np.zeros(self.advance_settings["scanToAvg"])

        self._build_ui()
        self._wire_timers()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        hl = QtWidgets.QHBoxLayout(central)
        hl.setContentsMargins(4, 4, 4, 4)
        hl.setSpacing(4)
        hl.addWidget(self._build_left_panel(),   stretch=0)
        hl.addWidget(self._build_center_panel(), stretch=1)
        hl.addWidget(self._build_right_panel(),  stretch=0)

        sb = self.statusBar()
        self.lbl_status_bar = QtWidgets.QLabel("Ready")
        sb.addWidget(self.lbl_status_bar)

    # --- LEFT panel ----------------------------------------------------

    def _build_left_panel(self):
        panel = QtWidgets.QFrame()
        panel.setFrameShape(QtWidgets.QFrame.StyledPanel)
        panel.setFixedWidth(260)
        v = QtWidgets.QVBoxLayout(panel)
        v.setSpacing(4)

        self.btn_connect = QtWidgets.QPushButton("Connect Spectrometer")
        self.btn_connect.clicked.connect(self.on_connect)
        v.addWidget(self.btn_connect)

        self.lbl_num_spec = QtWidgets.QLabel("")
        self.lbl_num_spec.setAlignment(QtCore.Qt.AlignCenter)
        v.addWidget(self.lbl_num_spec)

        # Run time
        v.addWidget(QtWidgets.QLabel("Run Time"))
        self.lbl_run_time = QtWidgets.QLabel("00:00:00")
        f = QtGui.QFont(); f.setPointSize(14); f.setBold(True)
        self.lbl_run_time.setFont(f)
        v.addWidget(self.lbl_run_time)

        self.btn_start = QtWidgets.QPushButton("Start Live View")
        self.btn_start.clicked.connect(self.on_start)
        self.btn_start.setEnabled(False)
        v.addWidget(self.btn_start)

        self.btn_stop = QtWidgets.QPushButton("Stop")
        self.btn_stop.clicked.connect(self.on_stop)
        self.btn_stop.setEnabled(False)
        v.addWidget(self.btn_stop)

        self.btn_temp = QtWidgets.QPushButton("Monitor Temperatures")
        self.btn_temp.clicked.connect(self.on_monitor_temps)
        self.btn_temp.setEnabled(False)
        v.addWidget(self.btn_temp)

        # SZA / Sky / CI-CV / SIF labels
        for caption, attr in (
            ("SZA / Diurnal", "lbl_sza"),
            ("CI / CV", "lbl_cicv"),
            ("Sky Condition", "lbl_sky"),
            ("SIF (F)", "lbl_sif"),
            ("R", "lbl_r"),
        ):
            v.addWidget(QtWidgets.QLabel(caption))
            lbl = QtWidgets.QLabel("--")
            lbl.setFrameShape(QtWidgets.QFrame.Panel)
            lbl.setFrameShadow(QtWidgets.QFrame.Sunken)
            v.addWidget(lbl)
            setattr(self, attr, lbl)

        self.btn_exit = QtWidgets.QPushButton("Exit")
        self.btn_exit.clicked.connect(self.close)
        v.addWidget(self.btn_exit)
        v.addStretch()
        return panel

    # --- CENTER panel --------------------------------------------------

    def _build_center_panel(self):
        panel = QtWidgets.QFrame()
        panel.setFrameShape(QtWidgets.QFrame.StyledPanel)
        v = QtWidgets.QVBoxLayout(panel)
        v.setSpacing(2)

        # Spectrometer checkboxes
        row = QtWidgets.QHBoxLayout()
        self.chk_spec: List[QtWidgets.QCheckBox] = []
        for i in range(4):
            cb = QtWidgets.QCheckBox(f"Spec {i+1}")
            cb.setEnabled(False)
            cb.stateChanged.connect(lambda _state, idx=i: self.on_spec_toggled(idx))
            self.chk_spec.append(cb)
            row.addWidget(cb)
        v.addLayout(row)

        # Temperature gauges (visible only when MonitorTemperatures pressed)
        self.temp_panel = QtWidgets.QFrame()
        tr = QtWidgets.QHBoxLayout(self.temp_panel)
        self.lbl_temp: List[QtWidgets.QLabel] = []
        for i in range(4):
            cell = QtWidgets.QFrame()
            cv = QtWidgets.QVBoxLayout(cell)
            cv.addWidget(QtWidgets.QLabel(f"Spec {i+1}"))
            l = QtWidgets.QLabel("--.--°C")
            f = QtGui.QFont(); f.setBold(True); f.setPointSize(12)
            l.setFont(f)
            cv.addWidget(l)
            self.lbl_temp.append(l)
            tr.addWidget(cell)
        self.temp_panel.setVisible(False)
        v.addWidget(self.temp_panel)

        # Plot
        pg.setConfigOption("background", "w")
        pg.setConfigOption("foreground", "k")
        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "Wavelength (nm)")
        self.plot.setLabel("left", "Intensity (counts)")
        self.plot.addLegend()
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot_curves: List[pg.PlotDataItem] = []
        v.addWidget(self.plot, stretch=1)
        return panel

    # --- RIGHT panel: tab group ---------------------------------------

    def _build_right_panel(self):
        panel = QtWidgets.QFrame()
        panel.setFrameShape(QtWidgets.QFrame.StyledPanel)
        panel.setFixedWidth(320)
        v = QtWidgets.QVBoxLayout(panel)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._build_main_tab(),        "Main Controls")
        self.tabs.addTab(self._build_geo_tab(),         "Geographic")
        self.tabs.addTab(self._build_calibration_tab(), "Calibration")
        self.tabs.addTab(self._build_advance_tab(),     "Advance")
        self.tabs.addTab(self._build_tool_tab(),        "Tool")
        self.tabs.currentChanged.connect(self.on_tab_changed)
        v.addWidget(self.tabs)
        return panel

    def _build_main_tab(self):
        w = QtWidgets.QWidget()
        g = QtWidgets.QGridLayout(w)
        r = 0
        g.addWidget(QtWidgets.QLabel("Select Spectrometer"), r, 0)
        self.dd_select_spec = QtWidgets.QComboBox()
        self.dd_select_spec.currentIndexChanged.connect(self.on_select_spec_changed)
        g.addWidget(self.dd_select_spec, r, 1); r += 1

        g.addWidget(QtWidgets.QLabel("Integration Time (s)"), r, 0)
        self.sb_integration = QtWidgets.QDoubleSpinBox()
        self.sb_integration.setRange(0.001, 60.0)
        self.sb_integration.setSingleStep(0.05)
        self.sb_integration.setValue(0.1)
        self.sb_integration.setDecimals(3)
        self.sb_integration.valueChanged.connect(self.on_integration_changed)
        g.addWidget(self.sb_integration, r, 1); r += 1

        self.btn_auto = QtWidgets.QPushButton("Automatic IT")
        self.btn_auto.setCheckable(True)
        self.btn_auto.toggled.connect(self.on_auto_toggled)
        g.addWidget(self.btn_auto, r, 0, 1, 2); r += 1

        self.btn_set_bg = QtWidgets.QPushButton("Set BG")
        self.btn_set_bg.clicked.connect(self.on_set_bg)
        g.addWidget(self.btn_set_bg, r, 0)
        self.btn_no_bg = QtWidgets.QPushButton("No BG")
        self.btn_no_bg.clicked.connect(self.on_no_bg)
        g.addWidget(self.btn_no_bg, r, 1); r += 1

        self.btn_save_spec = QtWidgets.QPushButton("Save Spectrum")
        self.btn_save_spec.clicked.connect(self.on_save_spectrum)
        g.addWidget(self.btn_save_spec, r, 0)
        self.btn_save_raw_bg = QtWidgets.QPushButton("Save Raw+BG")
        self.btn_save_raw_bg.clicked.connect(self.on_save_raw_bg)
        g.addWidget(self.btn_save_raw_bg, r, 1); r += 1

        self.btn_save_folder = QtWidgets.QPushButton("Open Save Folder")
        self.btn_save_folder.clicked.connect(self.on_open_save_folder)
        g.addWidget(self.btn_save_folder, r, 0, 1, 2); r += 1

        g.addWidget(QtWidgets.QLabel("State Calibrate"), r, 0)
        self.dd_state_cal = QtWidgets.QComboBox()
        self.dd_state_cal.addItems(["Select", "sFLD", "iFLD", "3FLD"])
        g.addWidget(self.dd_state_cal, r, 1); r += 1

        self.btn_state_calibrate = QtWidgets.QPushButton("Calibrate live ON/OFF")
        self.btn_state_calibrate.setCheckable(True)
        g.addWidget(self.btn_state_calibrate, r, 0, 1, 2); r += 1

        g.addWidget(QtWidgets.QLabel("Screen Y-scale ratio"), r, 0)
        self.ed_screen_scale = QtWidgets.QLineEdit("0.5")
        g.addWidget(self.ed_screen_scale, r, 1); r += 1

        self.btn_show_apparent = QtWidgets.QPushButton("Show Apparent Reflectance")
        g.addWidget(self.btn_show_apparent, r, 0, 1, 2); r += 1

        self.lbl_main_status = QtWidgets.QLabel("Idle")
        g.addWidget(self.lbl_main_status, r, 0, 1, 2); r += 1
        return w

    def _build_geo_tab(self):
        w = QtWidgets.QWidget()
        g = QtWidgets.QGridLayout(w)
        self.ed_lat = QtWidgets.QDoubleSpinBox(); self.ed_lat.setRange(-90, 90);  self.ed_lat.setDecimals(4); self.ed_lat.setValue(23.5084)
        self.ed_lon = QtWidgets.QDoubleSpinBox(); self.ed_lon.setRange(-180, 180); self.ed_lon.setDecimals(4); self.ed_lon.setValue(120.8108)
        self.ed_elev = QtWidgets.QDoubleSpinBox(); self.ed_elev.setRange(-1000, 10000); self.ed_elev.setValue(2413.4)
        self.ed_press = QtWidgets.QDoubleSpinBox(); self.ed_press.setRange(0, 1500); self.ed_press.setValue(1014.0)
        self.ed_temp = QtWidgets.QDoubleSpinBox(); self.ed_temp.setRange(-50, 80); self.ed_temp.setValue(25.0)
        self.ed_slope = QtWidgets.QDoubleSpinBox(); self.ed_slope.setRange(-360, 360); self.ed_slope.setValue(0.0)
        self.ed_azm = QtWidgets.QDoubleSpinBox(); self.ed_azm.setRange(-360, 360); self.ed_azm.setValue(0.0)
        self.ed_tz = QtWidgets.QLineEdit("+8")

        for r, (label, w_) in enumerate((
            ("Latitude",     self.ed_lat),
            ("Longitude",    self.ed_lon),
            ("Elevation",    self.ed_elev),
            ("Pressure",     self.ed_press),
            ("Temperature",  self.ed_temp),
            ("Slope",        self.ed_slope),
            ("AZM Rotation", self.ed_azm),
            ("Time Zone",    self.ed_tz),
        )):
            g.addWidget(QtWidgets.QLabel(label), r, 0)
            g.addWidget(w_, r, 1)

        self.btn_geo_confirm = QtWidgets.QPushButton("Confirm")
        self.btn_geo_confirm.clicked.connect(self.on_geo_confirm)
        self.btn_geo_export = QtWidgets.QPushButton("Export")
        self.btn_geo_export.clicked.connect(self.on_geo_export)
        self.btn_geo_import = QtWidgets.QPushButton("Import")
        self.btn_geo_import.clicked.connect(self.on_geo_import)
        g.addWidget(self.btn_geo_confirm, 8, 0)
        g.addWidget(self.btn_geo_export,  8, 1)
        g.addWidget(self.btn_geo_import,  9, 0, 1, 2)
        return w

    def _build_calibration_tab(self):
        w = QtWidgets.QWidget()
        g = QtWidgets.QGridLayout(w)
        self.rb_new_cal = QtWidgets.QRadioButton("New Calibration")
        self.rb_new_cal.setChecked(True)
        self.rb_from_file = QtWidgets.QRadioButton("Get Irradiance Calibration from File")
        bg = QtWidgets.QButtonGroup(w); bg.addButton(self.rb_new_cal); bg.addButton(self.rb_from_file)
        bg.buttonClicked.connect(self.on_source_changed)
        g.addWidget(self.rb_new_cal, 0, 0, 1, 2)
        g.addWidget(self.rb_from_file, 1, 0, 1, 2)

        self.btn_store_ref = QtWidgets.QPushButton("Store Reference")
        self.btn_store_ref.setCheckable(True)
        self.btn_store_ref.toggled.connect(self.on_store_ref)
        g.addWidget(self.btn_store_ref, 2, 0, 1, 2)

        self.btn_store_bg = QtWidgets.QPushButton("Store Background")
        self.btn_store_bg.setCheckable(True)
        self.btn_store_bg.toggled.connect(self.on_store_bg)
        g.addWidget(self.btn_store_bg, 3, 0, 1, 2)

        g.addWidget(QtWidgets.QLabel("Lamp File:"), 4, 0)
        self.lbl_lamp = QtWidgets.QLabel(self.lamp_file_name)
        g.addWidget(self.lbl_lamp, 4, 1)
        self.btn_lamp_browse = QtWidgets.QPushButton("Browse Lamp .lmp")
        self.btn_lamp_browse.clicked.connect(self.on_browse_lamp)
        g.addWidget(self.btn_lamp_browse, 5, 0, 1, 2)

        g.addWidget(QtWidgets.QLabel("Fiber Diameter (µm)"), 6, 0)
        self.sb_fiber = QtWidgets.QDoubleSpinBox()
        self.sb_fiber.setRange(1, 5000); self.sb_fiber.setValue(355)
        self.sb_fiber.valueChanged.connect(self.on_fiber_changed)
        g.addWidget(self.sb_fiber, 6, 1)

        self.btn_save_to_file = QtWidgets.QPushButton("Save Calibration to File")
        self.btn_save_to_file.clicked.connect(self.on_save_calibration)
        g.addWidget(self.btn_save_to_file, 7, 0, 1, 2)
        self.btn_load_from_file = QtWidgets.QPushButton("Load Calibration from File")
        self.btn_load_from_file.clicked.connect(self.on_load_calibration)
        g.addWidget(self.btn_load_from_file, 8, 0, 1, 2)
        self.btn_finish_cal = QtWidgets.QPushButton("Finish")
        self.btn_finish_cal.clicked.connect(self.on_finish_calibration)
        g.addWidget(self.btn_finish_cal, 9, 0)
        self.btn_clear_cal = QtWidgets.QPushButton("Clear")
        self.btn_clear_cal.clicked.connect(self.on_clear_calibration)
        g.addWidget(self.btn_clear_cal, 9, 1)

        return w

    def _build_advance_tab(self):
        w = QtWidgets.QWidget()
        g = QtWidgets.QGridLayout(w)
        self.sb_scan_avg = QtWidgets.QSpinBox(); self.sb_scan_avg.setRange(1, 100); self.sb_scan_avg.setValue(4)
        self.sb_max_it = QtWidgets.QDoubleSpinBox(); self.sb_max_it.setRange(0.001, 60); self.sb_max_it.setValue(8)
        self.sb_peak = QtWidgets.QDoubleSpinBox(); self.sb_peak.setRange(0, 1); self.sb_peak.setSingleStep(0.05); self.sb_peak.setValue(0.85)
        self.ed_prefix = QtWidgets.QLineEdit("")
        self.sb_autosave = QtWidgets.QSpinBox(); self.sb_autosave.setRange(0, 86400); self.sb_autosave.setValue(300)
        self.sb_rim = QtWidgets.QDoubleSpinBox(); self.sb_rim.setRange(0, 180); self.sb_rim.setValue(75.0)

        for r, (label, wid) in enumerate((
            ("Scans to Average",       self.sb_scan_avg),
            ("Max Integration (s)",    self.sb_max_it),
            ("Auto-Int Peak Ratio",    self.sb_peak),
            ("Auto-save Prefix",       self.ed_prefix),
            ("Auto-save Interval (s)", self.sb_autosave),
            ("Rim Shading Angle (°)",  self.sb_rim),
        )):
            g.addWidget(QtWidgets.QLabel(label), r, 0); g.addWidget(wid, r, 1)

        self.btn_advance_default = QtWidgets.QPushButton("Set To Default")
        self.btn_advance_default.clicked.connect(self.on_advance_defaults)
        g.addWidget(self.btn_advance_default, 6, 0, 1, 2)

        for w_ in (self.sb_scan_avg, self.sb_max_it, self.sb_peak,
                   self.sb_autosave, self.sb_rim):
            w_.valueChanged.connect(self.on_advance_changed)
        self.ed_prefix.textChanged.connect(self.on_advance_changed)
        return w

    def _build_tool_tab(self):
        w = QtWidgets.QWidget()
        g = QtWidgets.QGridLayout(w)
        # Open raw + view switch
        self.btn_open_raw = QtWidgets.QPushButton("Open Raw .mat")
        self.btn_open_raw.clicked.connect(self.on_open_raw_file)
        g.addWidget(self.btn_open_raw, 0, 0, 1, 2)
        self.lbl_raw_file = QtWidgets.QLabel("(no file)")
        g.addWidget(self.lbl_raw_file, 1, 0, 1, 2)

        self.dd_raw_view = QtWidgets.QComboBox()
        self.dd_raw_view.addItems(["Raw", "Apparent"])
        self.dd_raw_view.currentIndexChanged.connect(self.on_raw_view_changed)
        g.addWidget(QtWidgets.QLabel("View:"), 2, 0)
        g.addWidget(self.dd_raw_view, 2, 1)

        # Calibration components
        self.btn_cal_file = QtWidgets.QPushButton("Add Calibration File")
        self.btn_cal_file.clicked.connect(self.on_add_cal_file)
        g.addWidget(self.btn_cal_file, 3, 0, 1, 2)
        self.btn_bg_file = QtWidgets.QPushButton("Add Background File")
        self.btn_bg_file.clicked.connect(self.on_add_bg_file)
        g.addWidget(self.btn_bg_file, 4, 0, 1, 2)
        self.btn_diffuser = QtWidgets.QPushButton("Add Diffuser File")
        self.btn_diffuser.clicked.connect(self.on_add_diffuser_file)
        g.addWidget(self.btn_diffuser, 5, 0, 1, 2)
        self.btn_grating = QtWidgets.QPushButton("Add Grating File")
        self.btn_grating.clicked.connect(self.on_add_grating_file)
        g.addWidget(self.btn_grating, 6, 0, 1, 2)
        self.btn_qe = QtWidgets.QPushButton("Add Quantum-Eff File")
        self.btn_qe.clicked.connect(self.on_add_qe_file)
        g.addWidget(self.btn_qe, 7, 0, 1, 2)

        self.btn_calibrate_file = QtWidgets.QPushButton("Calibrate (file workflow)")
        self.btn_calibrate_file.clicked.connect(self.on_calibrate_file)
        g.addWidget(self.btn_calibrate_file, 8, 0, 1, 2)

        # SIF on file data
        g.addWidget(QtWidgets.QLabel("SIF method:"), 9, 0)
        self.dd_sif_method = QtWidgets.QComboBox()
        self.dd_sif_method.addItems(["sFLD", "iFLD", "3FLD"])
        self.dd_sif_method.currentIndexChanged.connect(self.on_sif_method_changed)
        g.addWidget(self.dd_sif_method, 9, 1)
        self.lbl_f_value = QtWidgets.QLabel("F: -")
        self.lbl_r_value = QtWidgets.QLabel("R: -")
        g.addWidget(self.lbl_f_value, 10, 0); g.addWidget(self.lbl_r_value, 10, 1)
        return w

    # ------------------------------------------------------------------
    # Timers
    # ------------------------------------------------------------------

    def _wire_timers(self):
        self.timer_spec = QtCore.QTimer(self)
        self.timer_spec.setInterval(100)
        self.timer_spec.timeout.connect(self._live_spectrum)
        self.timer_run = QtCore.QTimer(self)
        self.timer_run.setInterval(1000)
        self.timer_run.timeout.connect(self._live_time)

    # ------------------------------------------------------------------
    # Connect / Start / Stop
    # ------------------------------------------------------------------

    def on_connect(self):
        if self.manager is not None:
            try: self.manager.close_all()
            except Exception: pass
            self.manager = None

        try:
            self.manager = connect()
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Driver", str(e))
            return

        self.num_spec = len(self.manager)
        if self.num_spec == 0:
            self.lbl_num_spec.setText("No Devices Found")
            return

        self.spectrometers_meta = []
        self.legend_label = []
        self.active_index = []
        self.dd_select_spec.clear()
        self.calc_par_index = None

        for i, sp in enumerate(self.manager.spectrometers):
            serial = sp.serial.strip()
            role = _serial_to_role(serial)
            label = f"{role} ({serial[-4:]})" if serial else role
            self.spectrometers_meta.append({"serial": serial, "role": role, "label": label})
            self.legend_label.append(role)
            self.chk_spec[i].setText(label)
            self.chk_spec[i].setEnabled(True)
            self.chk_spec[i].blockSignals(True)
            self.chk_spec[i].setChecked(True)
            self.chk_spec[i].blockSignals(False)
            self.active_index.append(i)
            self.dd_select_spec.addItem(role, userData=i)

            # PAR is computed on the wide-range reference-R channel
            if serial == "QEP03916":
                self.calc_par_index = i

            # Detector nonlinearity & electrical-dark corrections (mlapp default ON)
            try:
                sp.set_correct_for_detector_nonlinearity(True)
                sp.set_correct_for_electrical_dark(True)
            except Exception:
                pass

        self.lbl_num_spec.setText(
            f"{self.num_spec} {self.spectrometers_meta[0]['role']} Connected"
        )
        self.is_connected = True
        self.btn_start.setEnabled(True)
        self.btn_temp.setEnabled(True)
        self.spectrometer_index = self.active_index[0]
        self.on_geo_confirm()

    def on_start(self):
        if not self.is_connected:
            return
        self.is_running = True
        self.init_flag = True
        self.timer_spec.start()
        self.timer_run.start()
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.on_integration_changed()

    def on_stop(self):
        self.is_running = False
        self.timer_spec.stop()
        self.timer_run.stop()
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)

    # ------------------------------------------------------------------
    # Live acquisition
    # ------------------------------------------------------------------

    def _live_spectrum(self):
        if self.manager is None:
            return
        try:
            for i in self.active_index:
                sp = self.manager[i]
                wl = sp.get_wavelengths()
                spc = sp.get_spectrum()
                # Drop first & last 4 outlier pixels, as MATLAB code does
                wl = wl[5:-4]
                spc = spc[5:-4]
                self.wavelengths[i] = wl
                self.spectra[i] = spc
                if self.finished_cal_spec[i] and self.is_calibrating:
                    cal = self.finished_cal_file[i]
                    if cal is not None and cal.shape == spc.shape:
                        self.spectra[i] = spc * cal
        except Exception as e:
            self.lbl_main_status.setText(f"acq error: {e}")
            return

        if self.init_flag:
            self.on_no_bg()
            self.on_integration_changed()
            self.on_advance_defaults()
            self.init_flag = False

        self._redraw_plot()

    def _redraw_plot(self):
        self.plot.clear()
        for k, i in enumerate(self.active_index):
            wl = self.wavelengths[i]
            sp = self.spectra[i]
            bg = self.bg_spectra[i] if self.bg_spectra[i].shape == sp.shape else np.zeros_like(sp)
            if wl.size == 0:
                continue
            curve = self.plot.plot(wl, sp - bg, pen=pg.intColor(k, hues=8),
                                   name=self.spectrometers_meta[i]["label"])
        if self.btn_state_calibrate.isChecked():
            self._maybe_sif_overlay()

    def _maybe_sif_overlay(self):
        """When live-calibration is on and StateCal dropdown is sFLD/iFLD/3FLD,
        compute SIF retrieval from the live calibrated spectra and overlay."""
        method = self.dd_state_cal.currentText()
        if method == "Select":
            return

        # Map active spectrometers by serial → calibrated (wl,int) array
        spectra_by_serial: Dict[str, np.ndarray] = {}
        for i in self.active_index:
            serial = self.spectrometers_meta[i]["serial"]
            wl = self.wavelengths[i]; sp = self.spectra[i]
            bg = self.bg_spectra[i] if self.bg_spectra[i].shape == sp.shape else np.zeros_like(sp)
            if wl.size == 0: continue
            spectra_by_serial[serial] = np.column_stack([wl, sp - bg])

        def pick(*serials):
            for s in serials:
                if s in spectra_by_serial: return spectra_by_serial[s]
            return None

        f_vals = []; r_vals = []

        # O2-A
        L = pick("QEP03375"); E = pick("QEP03935", "QEP06601")
        if L is not None and E is not None:
            try:
                f, r = self._run_sif(method, L, E, "O2A")
                f_vals.append(f); r_vals.append(r)
            except Exception as e:
                self.lbl_main_status.setText(f"SIF O2A err: {e}")

        # O2-B
        L = pick("QEP03410"); E = pick("QEP03916", "QEP06602")
        if L is not None and E is not None:
            try:
                f, r = self._run_sif(method, L, E, "O2B")
                f_vals.append(f); r_vals.append(r)
            except Exception as e:
                self.lbl_main_status.setText(f"SIF O2B err: {e}")

        if f_vals:
            self.lbl_sif.setText("F: " + ", ".join(f"{v:.3g}" for v in f_vals))
            self.lbl_r.setText("R: " + ", ".join(f"{v:.3g}" for v in r_vals))
            self.fld_value = f_vals[0]

    def _run_sif(self, method, L, E, band):
        sleft  = sif.DEFAULT_O2A_SLEFT if band == "O2A" else sif.DEFAULT_O2B_SLEFT
        sright = sif.DEFAULT_O2A_SRIGHT if band == "O2A" else sif.DEFAULT_O2B_SRIGHT
        L = np.asarray(L); E = np.asarray(E)
        # Both arrays must share the same wavelength grid; resample L onto E
        if L.shape[0] != E.shape[0] or not np.allclose(L[:, 0], E[:, 0]):
            L = np.column_stack([E[:, 0], _spline(L[:, 0], L[:, 1], E[:, 0])])
        # Clip indices to length
        n = E.shape[0]
        sleft = sleft[sleft < n]; sright = sright[sright < n]
        if sleft.size < 2 or sright.size < 2:
            raise ValueError("not enough samples in O2 window")
        if method == "sFLD":
            res = sif.methods_sfld(L, E, sleft, sright)
            return float(res["PointsFLD"][0]), float(res["PointsFLD"][1])
        if method == "iFLD":
            res = sif.methods_ifld(L, E, sleft, sright, band=band)
            point = res["PointiFLD"][0]
            return float(point[0]), float(point[1])
        if method == "3FLD":
            res = sif.methods_3fld(L, E, sleft, sright, band=band)
            return float(res["Point3FLD"][0]), float(res["Point3FLD"][1])
        raise ValueError(method)

    def _live_time(self):
        self.run_time += 1
        h, rem = divmod(self.run_time, 3600)
        m, s = divmod(rem, 60)
        self.lbl_run_time.setText(f"{h:02d}:{m:02d}:{s:02d}")

        if self.run_time % 60 == 0:
            self.on_geo_confirm()

        # PAR / CV / CI / sky condition
        if self.calc_par_index is not None and self.wavelengths[self.calc_par_index].size:
            try:
                p = compute_par(
                    self.wavelengths[self.calc_par_index],
                    self.spectra[self.calc_par_index],
                    self.integration_time_us[self.calc_par_index] / 1e6,
                )
                self.par_subsequent.append(float(p))
                if len(self.par_subsequent) > 3:
                    self.par_subsequent = self.par_subsequent[-3:]
                par_mean = float(np.mean(self.par_subsequent))
                par_std  = float(np.std(self.par_subsequent))
                par_cv   = par_std / par_mean if par_mean > 0 else float("nan")

                par_ci = cloudiness_index(self.doy, 0.75,
                                          self.ed_press.value(),
                                          self.zenith,
                                          1800.0, 1150.0, 1000.0)
                self.lbl_cicv.setText(f"{par_ci:.2f} / {par_cv:.2f}")

                if 0.9 <= par_ci <= 1 and par_cv <= 0.05:
                    sky = "Clear Sky"
                elif 0.65 <= par_ci < 0.9 and par_cv <= 0.05:
                    sky = "Hazy Sky"
                elif par_ci is not None and par_ci >= 0.65 and par_cv > 0.05:
                    sky = "Variable Clouds"
                elif par_ci is not None and par_ci <= 0.65:
                    sky = "Heavy Clouds"
                else:
                    sky = "Unknown"
                self.lbl_sky.setText(sky)
            except Exception as e:
                self.lbl_main_status.setText(f"PAR err: {e}")

        # Auto-save
        interval = int(self.advance_settings["autoSaveInterval"])
        if interval > 0 and self.run_time % interval == 0 and self.active_index:
            self._auto_save_spectrum()

        # Auto integration
        i = self.spectrometer_index
        if 0 <= i < 4 and self.is_auto[i] and self.wavelengths[i].size:
            self.scan_max_values[self.scan_index] = float(np.max(self.spectra[i]))
            self.scan_index += 1
            if self.scan_index >= self.advance_settings["scanToAvg"]:
                self.scan_index = 0
                mean_max = float(np.mean(self.scan_max_values))
                self._adjust_integration(i, mean_max)
                self.scan_max_values = np.zeros(self.advance_settings["scanToAvg"])

    def _adjust_integration(self, i, max_values_mean):
        sp = self.manager[i]
        max_int = sp.get_maximum_intensity()
        safe = max_int * self.advance_settings["autoITpeak"]
        cur = self.sb_integration.value()
        if max_values_mean > max_int:
            new_it = cur / 2.0
        else:
            ratio = max_values_mean / safe if safe > 0 else 1.0
            new_it = cur / ratio if ratio > 0 else cur
        new_it = min(new_it, self.advance_settings["maxIT"])
        new_it = round(new_it, 3)
        self.sb_integration.setValue(new_it)
        self.on_integration_changed()

    def _auto_save_spectrum(self):
        tag = datetime.now().strftime("%y%m%d")
        out_dir = SAVE_DIR / f"AutoSave_{tag}"
        out_dir.mkdir(exist_ok=True)

        now = datetime.now()
        if not (6 <= now.hour < 18):
            self.lbl_main_status.setText(f"[06:00-18:00] Not Recording at {now.strftime('%H:%M:%S')}")
            return

        prefix = self.advance_settings["prefix"]
        stamp = now.strftime("%H%M%S")
        fname = f"{prefix}_{stamp}.mat" if prefix else f"{stamp}.mat"
        path = out_dir / fname

        info = self._get_info(False)
        wl = np.column_stack([self.wavelengths[i] for i in self.active_index]) if self.active_index else np.array([])
        raw = np.column_stack([self.spectra[i] for i in self.active_index]) if self.active_index else np.array([])
        bg  = np.column_stack([self.bg_spectra[i] if self.bg_spectra[i].shape == self.spectra[i].shape else np.zeros_like(self.spectra[i]) for i in self.active_index]) if self.active_index else np.array([])
        cal_wl  = np.column_stack(self.cal_wavelengths) if self.cal_wavelengths else np.array([])
        cal_raw = np.column_stack(self.cal_spectra) if self.cal_spectra else np.array([])

        sio.savemat(str(path), {
            "infoData":           np.array(info, dtype=object),
            "wavelengthData":     wl.astype(np.float32),
            "rawSpectralData":    raw.astype(np.float32),
            "bg":                 bg.astype(np.float32),
            "CALwavelengthData":  cal_wl.astype(np.float32),
            "CALrawSpectralData": cal_raw.astype(np.float32),
            "FLDvalue":           np.float32(self.fld_value if math.isfinite(self.fld_value) else 0.0),
        })
        self.cal_wavelengths.clear(); self.cal_spectra.clear()
        self.fld_value = float("nan")
        self.lbl_main_status.setText(f"[06:00-18:00] Recording at {now.strftime('%H:%M:%S')}")

    # ------------------------------------------------------------------
    # Background / integration / spectrometer selection
    # ------------------------------------------------------------------

    def on_set_bg(self):
        for i in range(4):
            self.bg_spectra[i] = self.spectra[i].copy() if self.spectra[i].size else np.array([])

    def on_no_bg(self):
        for i in range(4):
            self.bg_spectra[i] = np.zeros_like(self.spectra[i]) if self.spectra[i].size else np.array([])

    def on_integration_changed(self):
        val_s = float(self.sb_integration.value())
        micros = int(val_s * 1_000_000)
        if self.manager is None:
            return
        try:
            if self.init_flag:
                for i, sp in enumerate(self.manager.spectrometers):
                    sp.set_integration_time_micros(micros)
                    self.integration_time_us[i] = micros
                    self.is_auto[i] = False
            else:
                i = self.spectrometer_index
                self.integration_time_us[i] = micros
                self.manager[i].set_integration_time_micros(micros)
        except Exception as e:
            self.lbl_main_status.setText(f"set IT err: {e}")

    def on_select_spec_changed(self, idx):
        if idx < 0 or self.manager is None or idx >= self.dd_select_spec.count():
            return
        data = self.dd_select_spec.itemData(idx)
        if data is None:
            return
        self.spectrometer_index = int(data)
        i = self.spectrometer_index
        self.sb_integration.blockSignals(True)
        self.sb_integration.setValue(self.integration_time_us[i] / 1e6)
        self.sb_integration.blockSignals(False)
        try:
            self.manager[i].set_integration_time_micros(self.integration_time_us[i])
        except Exception:
            pass
        self.btn_auto.setChecked(self.is_auto[i])

    def on_auto_toggled(self, on):
        i = self.spectrometer_index
        self.is_auto[i] = bool(on)
        self.scan_index = 0
        self.scan_max_values = np.zeros(self.advance_settings["scanToAvg"])
        if on:
            self.integration_time_old[i] = self.sb_integration.value()
        else:
            self.sb_integration.setValue(self.integration_time_old[i])
            self.on_integration_changed()

    def on_spec_toggled(self, idx):
        showing = self.chk_spec[idx].isChecked()
        if self.is_running:
            if showing and idx not in self.active_index:
                self.active_index.append(idx)
                try:
                    self.manager[idx].set_integration_time_micros(self.integration_time_us[idx])
                    self.manager[idx].set_correct_for_detector_nonlinearity(True)
                    self.manager[idx].set_correct_for_electrical_dark(True)
                except Exception:
                    pass
            elif not showing and idx in self.active_index:
                self.active_index.remove(idx)
            self.active_index = sorted(self.active_index)
        else:
            # Offline mode: plot from file if loaded
            if self.raw_data_from_file:
                serials = [self.raw_data_from_file["infoData"][1, k+1] for k in range(self.raw_data_from_file["infoData"].shape[1] - 1)]
                if idx < len(serials):
                    serial = serials[idx]
                    arr = self.raw_data_from_file.get(serial)
                    if arr is not None:
                        self.plot.clear()
                        self.plot.plot(arr[:, 0], arr[:, 1], pen="b")

    def on_monitor_temps(self):
        self.temp_panel.setVisible(not self.temp_panel.isVisible())
        if self.temp_panel.isVisible() and self.manager is not None:
            for i, sp in enumerate(self.manager.spectrometers):
                try:
                    t = sp.get_board_temperature_celsius()
                except Exception:
                    t = float("nan")
                self.lbl_temp[i].setText(f"{t:.2f}°C" if math.isfinite(t) else "n/a")

    # ------------------------------------------------------------------
    # Geographic / SPA
    # ------------------------------------------------------------------

    def on_geo_confirm(self):
        tz = self.ed_tz.text().strip()
        try:
            tz_val = float(tz.replace("+", ""))
            if tz_val > 0 and not tz.startswith("+"):
                tz = "+" + tz
                self.ed_tz.setText(tz)
        except Exception:
            tz_val = 0.0
        now_dt = _now_local(tz)
        self.doy = now_dt.timetuple().tm_yday
        try:
            res = solar_position(
                now_dt.year, now_dt.month, now_dt.day,
                now_dt.hour, now_dt.minute, now_dt.second,
                tz_val,
                self.ed_lon.value(), self.ed_lat.value(), self.ed_elev.value(),
                self.ed_press.value(), self.ed_temp.value(),
                self.ed_slope.value(), self.ed_azm.value(),
            )
            self.zenith = res["zenith"]
            self.sunrise_hms = res["sunrise"]
            self.sunset_hms = res["sunset"]
            now_hms = now_dt.strftime("%H:%M:%S")
            day = is_daytime(now_hms, self.sunrise_hms, self.sunset_hms)
            self.lbl_sza.setText(f"{self.zenith:.1f}° / {'Daytime' if day else 'Nighttime'}")
        except Exception as e:
            self.lbl_sza.setText(f"SPA error: {e}")

    def on_geo_export(self):
        geo = {
            "latitude":     self.ed_lat.value(),
            "longitude":    self.ed_lon.value(),
            "elevation":    self.ed_elev.value(),
            "pressure":     self.ed_press.value(),
            "temperature":  self.ed_temp.value(),
            "slope":        self.ed_slope.value(),
            "azm_rotation": self.ed_azm.value(),
            "timezone":     self.ed_tz.text(),
        }
        out = SAVE_DIR / "Geographic"
        out.mkdir(exist_ok=True)
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save geographic", str(out / "geo.mat"), "MAT (*.mat)")
        if not path: return
        sio.savemat(path, {"geoData": {"data": geo}})

    def on_geo_import(self):
        out = SAVE_DIR / "Geographic"
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load geographic", str(out), "MAT (*.mat)")
        if not path: return
        d = sio.loadmat(path, simplify_cells=True)
        try:
            data = d["geoData"]["data"]
            self.ed_lat.setValue(float(data["latitude"]))
            self.ed_lon.setValue(float(data["longitude"]))
            self.ed_elev.setValue(float(data["elevation"]))
            self.ed_press.setValue(float(data["pressure"]))
            self.ed_temp.setValue(float(data["temperature"]))
            self.ed_slope.setValue(float(data["slope"]))
            self.ed_azm.setValue(float(data["azm_rotation"]))
            self.ed_tz.setText(str(data["timezone"]))
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Import", f"Bad file: {e}")
        self.on_geo_confirm()

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def _get_info(self, is_calibrating: bool):
        header = (["Date", "Spectrometer", "Integration Time (s)", "Fiber (μm)"]
                  if is_calibrating else
                  ["Channel", "Spectrometer", "Integration Time (s)", "SZA"])
        info = [header]
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for i in self.active_index:
            serial = self.spectrometers_meta[i]["serial"]
            role = self.spectrometers_meta[i]["role"]
            it_s = self.integration_time_us[i] / 1e6
            if is_calibrating:
                info.append([now, serial, f"{it_s:.2E}",
                             f"{self.absolute_irradiance['fiberDiameter']:.2f}"])
            else:
                info.append([role, serial, f"{it_s:.2E}", f"{self.zenith:.2f}"])
        return np.array(info, dtype=object).T  # shape (4, n+1) like MATLAB

    def on_save_spectrum(self):
        prefix = datetime.now().strftime("%y%m%d_%H%M%S")
        path, sel = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Spectrum", str(SAVE_DIR / prefix),
            "MAT (*.mat);;Text (*.txt)")
        if not path: return
        wl = np.column_stack([self.wavelengths[i] for i in self.active_index]) if self.active_index else np.array([])
        raw = np.column_stack([self.spectra[i] for i in self.active_index]) if self.active_index else np.array([])
        bg  = np.column_stack([self.bg_spectra[i] if self.bg_spectra[i].shape == self.spectra[i].shape else np.zeros_like(self.spectra[i]) for i in self.active_index]) if self.active_index else np.array([])
        info = self._get_info(False)
        if path.endswith(".mat") or "MAT" in sel:
            sio.savemat(path, {
                "infoData":          info,
                "wavelengthData":    wl.astype(np.float32),
                "spectralData":      (raw - bg).astype(np.float32),
                "CALwavelengthData": (np.column_stack(self.cal_wavelengths).astype(np.float32) if self.cal_wavelengths else np.array([], dtype=np.float32)),
                "CALrawSpectralData":(np.column_stack(self.cal_spectra).astype(np.float32)     if self.cal_spectra     else np.array([], dtype=np.float32)),
                "FLDvalue": np.float32(self.fld_value if math.isfinite(self.fld_value) else 0.0),
            })
        else:
            cols = []
            for i in self.active_index:
                cols.append(np.column_stack([self.wavelengths[i], self.spectra[i] - self.bg_spectra[i]]))
            np.savetxt(path, np.column_stack(cols), delimiter="\t")
            info_path = path.replace(".txt", "_info.txt")
            with open(info_path, "w") as fh:
                for col in info.T:
                    fh.write("\t".join(str(x) for x in col) + "\n")

    def on_save_raw_bg(self):
        prefix = datetime.now().strftime("%y%m%d_%H%M_raw")
        path, sel = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Raw+BG", str(SAVE_DIR / prefix),
            "MAT (*.mat);;Text (*.txt)")
        if not path: return
        wl = np.column_stack([self.wavelengths[i] for i in self.active_index]) if self.active_index else np.array([])
        raw = np.column_stack([self.spectra[i] for i in self.active_index]) if self.active_index else np.array([])
        bg  = np.column_stack([self.bg_spectra[i] if self.bg_spectra[i].shape == self.spectra[i].shape else np.zeros_like(self.spectra[i]) for i in self.active_index]) if self.active_index else np.array([])
        info = self._get_info(False)
        if path.endswith(".mat") or "MAT" in sel:
            sio.savemat(path, {
                "infoData": info,
                "wavelengthData": wl.astype(np.float32),
                "rawSpectralData": raw.astype(np.float32),
                "bg": bg.astype(np.float32),
            })
        else:
            cols = [np.column_stack([self.wavelengths[i], self.spectra[i], self.bg_spectra[i]])
                    for i in self.active_index]
            np.savetxt(path, np.column_stack(cols), delimiter="\t")

    def on_open_save_folder(self):
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(SAVE_DIR)))

    # ------------------------------------------------------------------
    # Calibration tab (build per-device irradiance calibration)
    # ------------------------------------------------------------------

    def on_source_changed(self, btn=None):
        self.absolute_irradiance["calibrationMode"] = (
            "New Calibration" if self.rb_new_cal.isChecked() else "Get From File")

    def on_store_ref(self, on):
        if on:
            ref = self._first_nonempty(self.spectra)
            if ref is not None:
                wl = self._first_nonempty(self.wavelengths)
                self.absolute_irradiance["lambda"]   = wl
                self.absolute_irradiance["reference"] = ref
        else:
            self.absolute_irradiance["reference"] = np.array([])

    def on_store_bg(self, on):
        if on:
            bg = self._first_nonempty(self.spectra)
            if bg is not None:
                self.absolute_irradiance["background"] = bg
        else:
            self.absolute_irradiance["background"] = np.array([])

    def _first_nonempty(self, list_):
        for a in list_:
            if a is not None and len(a) > 0: return a
        return None

    def on_browse_lamp(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Lamp File", str(SRC_DIR), "LMP (*.lmp);;All (*)")
        if not path: return
        self.lamp_file_name = Path(path).name
        self.lbl_lamp.setText(self.lamp_file_name)
        self.absolute_irradiance["_lamp_path"] = path

    def on_fiber_changed(self):
        self.absolute_irradiance["fiberDiameter"] = float(self.sb_fiber.value())

    def on_save_calibration(self):
        ref = self.absolute_irradiance["reference"]
        bg = self.absolute_irradiance["background"]
        if ref.size == 0 or bg.size == 0:
            QtWidgets.QMessageBox.warning(self, "Calibration", "Store reference & background first.")
            return
        IpRaw = ref - bg
        T = float(self.sb_integration.value())
        d = float(self.absolute_irradiance["fiberDiameter"])
        A = math.pi * (d * 0.0001 / 2) ** 2
        lam = self.absolute_irradiance["lambda"]
        dLp = (lam[-1] - lam[0]) / len(lam)
        self.absolute_irradiance["dLp"] = dLp
        self.absolute_irradiance["T"] = T

        lamp_path = self.absolute_irradiance.get("_lamp_path") or str(SRC_DIR / self.lamp_file_name)
        wl_bfw, int_bfw = read_txt_files(str(Path(lamp_path).parent), Path(lamp_path).name, (600, 900))
        int_bfw_interp = _spline(wl_bfw, int_bfw, lam)

        cal_file = int_bfw_interp / IpRaw * (T * A * dLp)
        self.absolute_irradiance["calFile"] = cal_file

        out = SAVE_DIR / "Calibration"
        out.mkdir(exist_ok=True)
        serial = self.spectrometers_meta[self.spectrometer_index]["serial"]
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Calibration", str(out / f"HLVISCAL_{serial}.mat"), "MAT (*.mat)")
        if not path: return
        sio.savemat(path, {
            "infoData":       self._get_info(True),
            "wavelengthData": lam.astype(np.float32),
            "IpCalData":      cal_file.astype(np.float32),
        })
        self.btn_finish_cal.setEnabled(True)

    def on_load_calibration(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load Calibration", str(SAVE_DIR / "Calibration"), "MAT (*.mat)")
        if not path: return
        d = sio.loadmat(path, simplify_cells=True)
        cal = np.asarray(d["IpCalData"]).reshape(-1)
        wl  = np.asarray(d["wavelengthData"]).reshape(-1)
        # Adjust integration time per advance settings
        i = self.spectrometer_index
        max_int = self.manager[i].get_maximum_intensity() if self.manager else 65535
        safe = max_int * self.advance_settings["autoITpeak"]
        cur_max = float(np.max(self.spectra[i])) if self.spectra[i].size else 1.0
        ratio = cur_max / safe if safe > 0 else 1.0
        T = self.sb_integration.value() / ratio if ratio > 0 else self.sb_integration.value()
        T = min(T, self.advance_settings["maxIT"])
        self.sb_integration.setValue(round(T, 3))
        self.on_integration_changed()

        self.absolute_irradiance["T"] = T
        self.absolute_irradiance["dLp"] = (wl[-1] - wl[0]) / len(wl)
        self.absolute_irradiance["calFile"] = cal
        try:
            self.sb_fiber.setValue(float(d["infoData"][3, 1]))
        except Exception:
            pass
        self.btn_finish_cal.setEnabled(True)

    def on_finish_calibration(self):
        d = float(self.absolute_irradiance["fiberDiameter"])
        A = math.pi * (d * 0.0001 / 2) ** 2
        i = self.spectrometer_index
        T = self.absolute_irradiance["T"]
        dLp = self.absolute_irradiance["dLp"]
        cal = self.absolute_irradiance["calFile"]
        self.finished_cal_spec[i] = True
        self.finished_cal_file[i] = cal / (T * A * dLp) if (T and dLp) else cal

        self.btn_store_ref.setChecked(False)
        self.btn_store_bg.setChecked(False)
        self.plot.setLabel("left", "Absolute Irradiance (µW/cm^2/nm)")

    def on_clear_calibration(self):
        i = self.spectrometer_index
        self.finished_cal_spec[i] = False
        self.finished_cal_file[i] = None
        self.btn_store_ref.setChecked(False)
        self.btn_store_bg.setChecked(False)
        self.sb_integration.setValue(0.1)
        self.on_integration_changed()
        self.plot.setLabel("left", "Intensity (counts)")

    # ------------------------------------------------------------------
    # Advance tab
    # ------------------------------------------------------------------

    def on_advance_defaults(self):
        self.advance_settings = {
            "scanToAvg": 4, "maxIT": 8.0, "autoITpeak": 0.85,
            "prefix": "", "autoSaveInterval": 300, "rimShadingAngle": 75.0,
        }
        self.sb_scan_avg.setValue(4)
        self.sb_max_it.setValue(8.0)
        self.sb_peak.setValue(0.85)
        self.ed_prefix.setText("")
        self.sb_autosave.setValue(300)
        self.sb_rim.setValue(75.0)
        self.sb_integration.setMaximum(self.advance_settings["maxIT"])

    def on_advance_changed(self):
        self.advance_settings["scanToAvg"] = int(self.sb_scan_avg.value())
        self.advance_settings["maxIT"] = float(self.sb_max_it.value())
        self.advance_settings["autoITpeak"] = float(self.sb_peak.value())
        self.advance_settings["prefix"] = str(self.ed_prefix.text())
        self.advance_settings["autoSaveInterval"] = int(self.sb_autosave.value())
        self.advance_settings["rimShadingAngle"] = float(self.sb_rim.value())
        self.sb_integration.setMaximum(self.advance_settings["maxIT"])
        self.scan_max_values = np.zeros(self.advance_settings["scanToAvg"])

    # ------------------------------------------------------------------
    # Tab change
    # ------------------------------------------------------------------

    def on_tab_changed(self, idx):
        text = self.tabs.tabText(idx)
        self.is_calibrating = (text == "Calibration")
        if self.is_calibrating:
            self.plot.setLabel("left", "Intensity (counts)")
        else:
            self.plot.setLabel("left", "Intensity (counts)")

    # ------------------------------------------------------------------
    # Tool tab — file-based workflow
    # ------------------------------------------------------------------

    def on_open_raw_file(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open Raw .mat", str(SAVE_DIR), "MAT (*.mat)")
        if not path: return
        d = sio.loadmat(path, simplify_cells=True)
        info = d.get("infoData")
        if info is None:
            QtWidgets.QMessageBox.warning(self, "Open", "No infoData field")
            return
        wl  = np.asarray(d["wavelengthData"])
        spc = np.asarray(d["spectralData"])
        n_dev = wl.shape[1] if wl.ndim > 1 else 1
        info = np.asarray(info, dtype=object)
        self.raw_data_from_file = {"infoData": info}
        for k in range(n_dev):
            serial = str(info[1, k+1])
            self.raw_data_from_file[serial] = np.column_stack([
                wl[:, k] if wl.ndim > 1 else wl,
                spc[:, k] if spc.ndim > 1 else spc,
            ])
        self.lbl_raw_file.setText(Path(path).name)
        self.on_raw_view_changed(0)

    def on_raw_view_changed(self, idx):
        if not self.raw_data_from_file: return
        info = self.raw_data_from_file["infoData"]
        view = self.dd_raw_view.currentText()
        self.plot.clear()
        if view == "Raw":
            for k in range(info.shape[1] - 1):
                serial = str(info[1, k+1])
                arr = self.raw_data_from_file.get(serial)
                if arr is None: continue
                scale = 1.0 / 0.3 if serial in ("QEP03935", "QEP03916") else 1.0
                self.plot.plot(arr[:, 0], arr[:, 1] * scale,
                               pen=pg.intColor(k, hues=8), name=serial)
        else:  # Apparent
            if "QEP03375" in self.raw_data_from_file and "QEP03935" in self.raw_data_from_file:
                L = self.raw_data_from_file["QEP03375"]
                E = self.raw_data_from_file["QEP03935"]
                self.plot.plot(L[:, 0], L[:, 1] / (E[:, 1] / 0.3), pen="r", name="O2-A Apparent")
            if "QEP03410" in self.raw_data_from_file and "QEP03916" in self.raw_data_from_file:
                L = self.raw_data_from_file["QEP03410"]
                E = self.raw_data_from_file["QEP03916"]
                self.plot.plot(L[:, 0], L[:, 1] / (E[:, 1] / 0.3), pen="b", name="O2-B Apparent")

    def on_add_cal_file(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Calibration .mat", str(SAVE_DIR / "Calibration"), "MAT (*.mat)")
        if not paths: return
        cal = {}
        for p in paths:
            d = sio.loadmat(p, simplify_cells=True)
            name = Path(p).stem.split("_")[-1]  # serial like QEP03935
            wl = np.asarray(d["wavelengthData"]).reshape(-1)
            ip = np.asarray(d["IpCalData"]).reshape(-1)
            cal[name] = np.column_stack([wl, ip])
        self.calibrate_attribute["CalibrationFile"] = self._resample_to_raw(cal)
        self.lbl_main_status.setText(f"Calibration file added ({len(cal)} files)")

    def on_add_bg_file(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Background .mat", str(SAVE_DIR), "MAT (*.mat)")
        if not path: return
        d = sio.loadmat(path, simplify_cells=True)
        info = np.asarray(d["infoData"], dtype=object)
        wl = np.asarray(d["wavelengthData"]); spc = np.asarray(d["spectralData"])
        out = {}
        for k in range(info.shape[1] - 1):
            serial = str(info[1, k+1])
            out[serial] = np.column_stack([wl[:, k] if wl.ndim > 1 else wl,
                                           spc[:, k] if spc.ndim > 1 else spc])
        self.calibrate_attribute["Background"] = self._resample_to_raw(out)
        self.lbl_main_status.setText("Background file added")

    def on_add_diffuser_file(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Diffuser data", str(SRC_DIR))
        if not path: return
        loaded = np.loadtxt(path)
        out = {}
        for serial, arr in self.raw_data_from_file.items():
            if serial == "infoData": continue
            r = _spline(loaded[:, 0], loaded[:, 1], arr[:, 0]) * 0.01
            out[serial] = np.column_stack([arr[:, 0], r])
        self.calibrate_attribute["Diffuser"] = out
        self.lbl_main_status.setText("Diffuser added")

    def on_add_grating_file(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Grating files", str(SRC_DIR))
        if not paths: return
        data: Dict[str, np.ndarray] = {}
        for p in paths:
            arr = np.loadtxt(p)
            name = Path(p).name
            if "H6" in name:
                for s in ("QEP03935", "QEP03916", "QEP06601", "QEP06602"):
                    data[s] = arr
            elif "H11" in name:
                for s in ("QEP03410", "QEP03375"):
                    data[s] = arr
        # resample to raw wavelengths
        out = {}
        for serial, arr_raw in self.raw_data_from_file.items():
            if serial == "infoData" or serial not in data:
                continue
            d = data[serial]
            out[serial] = np.column_stack([arr_raw[:, 0],
                                           _spline(d[:, 0], d[:, 1], arr_raw[:, 0])])
        self.calibrate_attribute["Grating"] = out
        self.lbl_main_status.setText("Grating added")

    def on_add_qe_file(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "QE data", str(SRC_DIR))
        if not path: return
        loaded = np.loadtxt(path)
        out = {}
        for serial, arr in self.raw_data_from_file.items():
            if serial == "infoData": continue
            out[serial] = np.column_stack([arr[:, 0],
                                           _spline(loaded[:, 0], loaded[:, 1], arr[:, 0])])
        self.calibrate_attribute["QE"] = out
        self.lbl_main_status.setText("QE added")

    def _resample_to_raw(self, attr_map):
        """Resample each (wavelength,value) array in attr_map to the raw_data_from_file grid."""
        if not self.raw_data_from_file:
            return attr_map
        out = {}
        for serial, arr_raw in self.raw_data_from_file.items():
            if serial == "infoData": continue
            if serial not in attr_map: continue
            src = attr_map[serial]
            out[serial] = np.column_stack([arr_raw[:, 0],
                                           _spline(src[:, 0], src[:, 1], arr_raw[:, 0])])
        return out

    def on_calibrate_file(self):
        if not self.raw_data_from_file:
            return
        zenith = self.zenith if math.isfinite(self.zenith) else 30.0
        info = self.raw_data_from_file["infoData"]
        calibrated = {}
        for k in range(info.shape[1] - 1):
            serial = str(info[1, k+1])
            raw = self.raw_data_from_file.get(serial)
            if raw is None: continue
            bg = self.calibrate_attribute.get("Background", {}).get(serial)
            qe = self.calibrate_attribute.get("QE", {}).get(serial)
            diff = self.calibrate_attribute.get("Diffuser", {}).get(serial)
            grat = self.calibrate_attribute.get("Grating", {}).get(serial)
            cal = self.calibrate_attribute.get("CalibrationFile", {}).get(serial)
            if any(x is None for x in (bg, qe, diff, grat, cal)):
                continue
            try:
                T = float(info[2, k+1])
            except Exception:
                T = 0.1
            d = 355.0
            A = math.pi * (d * 1e-4 / 2) ** 2
            dLp = (raw[-1, 0] - raw[0, 0]) / raw.shape[0]
            calibrated[serial] = np.column_stack([
                raw[:, 0],
                (raw[:, 1] - bg[:, 1]) * cal[:, 1] / (T * A * dLp),
            ])
        self.calibrated_from_file = calibrated
        self.plot.clear()
        for k, (serial, arr) in enumerate(calibrated.items()):
            self.plot.plot(arr[:, 0], arr[:, 1], pen=pg.intColor(k, hues=8), name=serial)
        self.plot.setLabel("left", "Absolute Irradiance")

    def on_sif_method_changed(self, idx):
        if not self.calibrated_from_file: return
        method = self.dd_sif_method.currentText()
        L = self.calibrated_from_file.get("QEP03375")
        E = self.calibrated_from_file.get("QEP03935")
        f_text, r_text = "F: -", "R: -"
        if L is not None and E is not None:
            try:
                f, r = self._run_sif(method, L, E, "O2A")
                f_text, r_text = f"F: {f:.4g}", f"R: {r:.4g}"
            except Exception as e:
                f_text = f"err: {e}"
        else:
            L = self.calibrated_from_file.get("QEP03410")
            E = self.calibrated_from_file.get("QEP03916")
            if L is not None and E is not None:
                try:
                    f, r = self._run_sif(method, L, E, "O2B")
                    f_text, r_text = f"F: {f:.4g}", f"R: {r:.4g}"
                except Exception as e:
                    f_text = f"err: {e}"
        self.lbl_f_value.setText(f_text)
        self.lbl_r_value.setText(r_text)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def closeEvent(self, ev):
        try:
            self.timer_spec.stop()
            self.timer_run.stop()
        except Exception:
            pass
        if self.manager is not None:
            try: self.manager.close_all()
            except Exception: pass
        super().closeEvent(ev)


def run():
    pg.setConfigOptions(antialias=True)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    win = OmniSpectrometerWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(run())
