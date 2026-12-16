"""Thorlabs PM100D power meter over VISA (SCPI).

Opening configures only measurement settings (wavelength, unit W, auto range,
averaging); it never zeroes the sensor or changes anything persistent. Zero the
thermal head from the meter's front panel, beam blocked, before measuring.

Close Thorlabs Optical Power Monitor (OPM) first: it polls the same instrument,
and interleaved queries from two programs can return each other's replies.
"""

from __future__ import annotations

from math import isfinite
from statistics import fmean, pstdev
from time import monotonic, sleep
from typing import Any

THORLABS_USB_FILTER = "USB?*::0x1313::?*::INSTR"


def find_meters(rm: Any) -> list[str]:
    """VISA resource names of connected Thorlabs USB instruments (no I/O to them)."""
    return list(rm.list_resources(THORLABS_USB_FILTER))


class PM100D:
    def __init__(
        self,
        resource: str | None = None,
        *,
        wavelength_nm: float = 532.0,
        average_count: int = 100,
        timeout_ms: int = 5000,
        rm: Any | None = None,
    ) -> None:
        if rm is None:
            import pyvisa

            rm = pyvisa.ResourceManager()
        if resource is None:
            found = find_meters(rm)
            if len(found) != 1:
                raise RuntimeError(
                    f"expected exactly one Thorlabs USB meter, found {found or 'none'}. "
                    "Pass the resource explicitly. If none is listed, close OPM and check "
                    "that Thorlabs' Power Meter Driver Switcher has the PM100D on the "
                    "NI-VISA driver (not TLPM)."
                )
            resource = found[0]
        self.resource = resource
        self._inst = rm.open_resource(
            resource, timeout=timeout_ms, read_termination="\n", write_termination="\n"
        )
        try:
            self.idn = self.query("*IDN?")
            try:
                self.sensor = self.query("SYST:SENS:IDN?")
            except Exception:
                self.sensor = "unknown"
            self._inst.write(f"SENS:CORR:WAV {float(wavelength_nm)}")
            self._inst.write("SENS:POW:UNIT W")
            self._inst.write("SENS:POW:RANG:AUTO ON")
            self._inst.write(f"SENS:AVER:COUN {int(average_count)}")
            self._inst.write("CONF:POW")
            self.wavelength_nm = float(self.query("SENS:CORR:WAV?"))
            error = self.query("SYST:ERR?")
            if not error.startswith(("0", "+0")):
                raise RuntimeError(f"PM100D reported a configuration error: {error}")
            # Front-panel settings that scale or shape readings; read for the record,
            # never changed. None when this firmware doesn't support the query.
            self.attenuation_db = self._optional_query("SENS:CORR:LOSS:INP:MAGN?", float)
            self.accelerator = self._optional_query(
                "INP:THER:ACC:STAT?", lambda reply: "ON" if int(float(reply)) else "OFF"
            )
        except Exception:
            self.close()
            raise

    def query(self, command: str) -> str:
        return str(self._inst.query(command)).strip()

    def _optional_query(self, command: str, parse: Any) -> Any:
        timeout = self._inst.timeout
        self._inst.timeout = 1000  # an unsupported query gets no reply; don't wait 5 s
        try:
            return parse(self.query(command))
        except Exception:
            return None
        finally:
            self._inst.timeout = timeout
            try:
                self.query("SYST:ERR?")  # drop any "undefined header" it left queued
            except Exception:
                pass

    def zero(self, timeout_s: float = 60.0, poll_s: float = 0.5) -> float:
        """Run the meter's zero adjustment; return the stored offset (W).

        Unlike the front-panel delta (relative) mode, which only changes the
        display, this offset is subtracted from every remote reading. Block the
        beam first; a thermal head should also have cooled after high power.
        """
        self._inst.write("SENS:CORR:COLL:ZERO:INIT")
        deadline = monotonic() + timeout_s
        while int(float(self.query("SENS:CORR:COLL:ZERO:STAT?"))):
            if monotonic() > deadline:
                raise TimeoutError(f"PM100D zero did not finish within {timeout_s:.0f} s")
            sleep(poll_s)
        error = self.query("SYST:ERR?")
        if not error.startswith(("0", "+0")):
            raise RuntimeError(f"PM100D zero failed: {error}")
        return float(self.query("SENS:CORR:COLL:ZERO:MAGN?"))

    def read_power_w(self) -> float:
        value = float(self.query("MEAS:POW?"))
        if not isfinite(value):
            raise RuntimeError(f"PM100D returned a non-finite power: {value}")
        return value

    def read_settled(
        self,
        *,
        min_wait_s: float = 2.0,
        interval_s: float = 0.25,
        window: int = 4,
        rel_tol: float = 0.005,
        abs_tol_w: float = 0.001,
        timeout_s: float = 20.0,
    ) -> dict[str, Any]:
        """Wait for a thermal head to settle; return the mean of the last `window` reads.

        Settled when the spread (max - min) of the last `window` readings is
        within max(rel_tol * |mean|, abs_tol_w). On timeout the latest window is
        returned with stable=False rather than raising, so a sweep keeps going.
        """
        sleep(min_wait_s)
        readings: list[float] = []
        started = monotonic()
        while True:
            readings.append(self.read_power_w())
            recent = readings[-window:]
            if len(recent) == window:
                mean = fmean(recent)
                stable = max(recent) - min(recent) <= max(rel_tol * abs(mean), abs_tol_w)
                if stable or monotonic() - started > timeout_s:
                    return {
                        "power_w": mean,
                        "std_w": pstdev(recent),
                        "samples": len(readings),
                        "stable": stable,
                    }
            sleep(interval_s)

    def close(self) -> None:
        inst, self._inst = getattr(self, "_inst", None), None
        if inst is not None:
            inst.close()
