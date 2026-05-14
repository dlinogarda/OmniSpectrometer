"""TEC (thermoelectric cooler) control — port of src/TEC_control.m."""

from .omni_driver import connect


def tec_control(spectrometer_index: int = 0,
                set_temperature_celsius: float | None = None,
                enable_tec: bool | None = None,
                enable_fan: bool | None = None,
                backend: str | None = None):
    """Read board / detector temperatures and optionally configure the TEC.

    Mirrors src/TEC_control.m but adds optional set_temperature / enable_*
    parameters so the routine is useful directly from the GUI.
    """
    mgr = connect(backend=backend)
    try:
        if spectrometer_index >= len(mgr):
            print("No such spectrometer index:", spectrometer_index)
            return
        sp = mgr[spectrometer_index]

        if sp.supports_board_temperature():
            print(f"board temperature = {sp.get_board_temperature_celsius():.2f}")

        if sp.supports_tec():
            print(f"detector temperature = {sp.get_detector_temperature_celsius():.2f}")
            if enable_tec is not None:
                sp.set_tec_enable(enable_tec)
            if enable_fan is not None:
                sp.set_fan_enable(enable_fan)
            if set_temperature_celsius is not None:
                sp.set_detector_setpoint_celsius(set_temperature_celsius)
    finally:
        mgr.close_all()


if __name__ == "__main__":
    tec_control(0)
