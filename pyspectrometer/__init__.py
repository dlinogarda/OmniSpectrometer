"""Python port of the MATLAB OmniSpectrometer App.

Modules:
    ci            - Cloudiness Index calculation
    par           - PAR (Photosynthetically Active Radiation) calculation
    spa           - Solar Position Algorithm wrapper (NREL SPA via pvlib)
    read_txt      - OceanView .txt / .lmp file reader
    sif_tools     - sFLD / 3FLD / iFLD SIF retrieval methods
    omni_driver   - Ocean Optics spectrometer interface (OmniDriver via JPype,
                    or python-seabreeze fallback)
    tec_control   - TEC (Thermo-Electric Cooler) control for QE Pro detectors
    gui           - PySide6 main application window
"""

__version__ = "1.0.0"
