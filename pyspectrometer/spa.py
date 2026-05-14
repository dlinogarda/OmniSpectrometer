"""Solar Position Algorithm wrapper.

The MATLAB project ships the NREL SPA (~1400 lines including 4000+
polynomial table entries). pvlib's `pvlib.spa.solar_position_numpy`
is the exact same NREL algorithm, validated against the reference C
implementation.  We use it directly here.
"""

from datetime import datetime, timezone, timedelta
import math
import numpy as np

try:
    from pvlib import spa as _pvlib_spa
    _HAS_PVLIB = True
except ImportError:
    _HAS_PVLIB = False


def _unixtime(year, month, day, hour, minute, second, tz_offset_hours):
    dt = datetime(int(year), int(month), int(day),
                  int(hour), int(minute), int(second),
                  tzinfo=timezone(timedelta(hours=tz_offset_hours)))
    return dt.timestamp()


def solar_position(year, month, day, hour, minute, second, timezone_hours,
                   longitude, latitude, elevation,
                   pressure=1014.0, temperature=25.0,
                   slope=0.0, azm_rotation=0.0,
                   delta_t=69.22, atmos_refract=0.5667):
    """Replicates spa.m return values.

    Returns:
        dict with: zenith, azimuth, sunrise, sunset (HH:MM:SS local strings)
    """
    if not _HAS_PVLIB:
        raise RuntimeError(
            "pvlib is required for solar position calculation. "
            "Install with: pip install pvlib"
        )

    unixtime = np.array([_unixtime(year, month, day, hour, minute, second,
                                   timezone_hours)])

    # solar_position_numpy returns:
    # (theta, theta0, e, e0, phi, eot)
    # theta = apparent zenith (corrected for refraction)
    # phi   = azimuth (south=0 convention or north=0 — pvlib uses north=0, CW)
    spa_result = _pvlib_spa.solar_position_numpy(
        unixtime=unixtime,
        lat=latitude,
        lon=longitude,
        elev=elevation,
        pressure=pressure,
        temp=temperature,
        delta_t=delta_t,
        atmos_refract=atmos_refract,
        numthreads=1,
        sst=False,
        esd=False,
    )
    apparent_zenith, zenith, apparent_elev, elev, azimuth, eot = spa_result
    zenith_val = float(apparent_zenith[0])
    azimuth_val = float(azimuth[0])  # north=0, clockwise (same as NREL SPA)

    # Sunrise/sunset/transit (separate call in pvlib)
    # pvlib requires the date timestamp to be 00:00 UTC
    midnight_utc = datetime(int(year), int(month), int(day),
                            tzinfo=timezone.utc).timestamp()
    times_unix = np.array([midnight_utc])
    transit, sunrise_unix, sunset_unix = _pvlib_spa.transit_sunrise_sunset(
        dates=times_unix,
        lat=latitude,
        lon=longitude,
        delta_t=delta_t,
        numthreads=1,
    )

    def _local_hms(ux):
        if ux is None or math.isnan(ux):
            return "--:--:--"
        dt = datetime.fromtimestamp(float(ux),
                                    tz=timezone(timedelta(hours=timezone_hours)))
        return dt.strftime("%H:%M:%S")

    return {
        "zenith": zenith_val,
        "azimuth": azimuth_val,
        "sunrise": _local_hms(sunrise_unix[0]),
        "sunset": _local_hms(sunset_unix[0]),
        "transit": _local_hms(transit[0]),
    }


def is_daytime(now_hms, sunrise_hms, sunset_hms):
    """Compare HH:MM:SS strings."""
    def _sec(s):
        try:
            h, m, x = s.split(":")
            return int(h) * 3600 + int(m) * 60 + int(x)
        except Exception:
            return -1
    n, r, s = _sec(now_hms), _sec(sunrise_hms), _sec(sunset_hms)
    if r < 0 or s < 0 or n < 0:
        return False
    return r < n < s
