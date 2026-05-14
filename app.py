"""Launcher for the Python port of OmniSpectrometer.

Usage:
    python app.py                 # auto-detect driver
    OMNISPEC_BACKEND=seabreeze python app.py
    OMNISPEC_BACKEND=omnidriver python app.py
"""

import sys

from pyspectrometer.gui import run


if __name__ == "__main__":
    sys.exit(run())
