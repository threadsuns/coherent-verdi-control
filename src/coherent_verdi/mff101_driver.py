"""
Driver for a Thorlabs MFF101 motorized flip mount using the Kinesis FilterFlipper DLL.

thorlabs_kinesis has no FilterFlipper bindings, so this binds the DLL directly
with ctypes. Close the Kinesis app first: only one process can open the device.
"""

from ctypes import CDLL, c_bool, c_char_p, c_int, c_short, c_uint, c_ulong, create_string_buffer
import importlib.util
import logging
import os
from pathlib import Path
import time

logger = logging.getLogger(__name__)

DLL_NAME = "Thorlabs.MotionControl.FilterFlipper.dll"
KINESIS_DIR = Path(r"C:\Program Files\Thorlabs\Kinesis")

_dll = None
_dll_dir_handle = None  # keeps the DLL search directory registered for dependencies


def _candidate_dirs():
    # Prefer thorlabs_kinesis's own folder (the K10CR2 driver loads DeviceManager.dll
    # from there) when it also holds the FilterFlipper DLL; else the Kinesis install.
    spec = importlib.util.find_spec("thorlabs_kinesis")
    if spec is not None and spec.origin:
        yield Path(spec.origin).parent
    yield KINESIS_DIR


def _load_dll():
    global _dll, _dll_dir_handle
    if _dll is not None:
        return _dll
    folder = next((d for d in _candidate_dirs() if (d / DLL_NAME).is_file()), None)
    if folder is None:
        raise FileNotFoundError(f"{DLL_NAME} not found; install Thorlabs Kinesis.")
    _dll_dir_handle = os.add_dll_directory(str(folder))
    lib = CDLL(str(folder / DLL_NAME))

    # Signatures from ThorLabs.MotionControl.FilterFlipper.h (Kinesis 1.14.50).
    for name, argtypes, restype in [
        ("TLI_BuildDeviceList", [], c_short),
        ("TLI_GetDeviceListByTypeExt", [c_char_p, c_ulong, c_int], c_short),
        ("FF_Open", [c_char_p], c_short),
        ("FF_Close", [c_char_p], None),
        ("FF_Identify", [c_char_p], None),
        ("FF_LoadSettings", [c_char_p], c_bool),
        ("FF_StartPolling", [c_char_p, c_int], c_bool),
        ("FF_StopPolling", [c_char_p], None),
        ("FF_GetPosition", [c_char_p], c_int),
        ("FF_MoveToPosition", [c_char_p, c_int], c_short),
        ("FF_GetTransitTime", [c_char_p], c_uint),
        ("FF_GetStatusBits", [c_char_p], c_ulong),
    ]:
        func = getattr(lib, name)
        func.argtypes = argtypes
        func.restype = restype
    _dll = lib
    return lib


class MFF101:
    """NanoNMR driver wrapper for a Thorlabs MFF101 flip mount (positions 1 and 2)."""

    TYPE_ID = 37  # Kinesis device type for filter flippers (serials start with 37)
    POSITIONS = (1, 2)
    POSITION_UNKNOWN = 0  # FF_PositionError: in transit or not yet reported

    def __init__(self, serial_id, poll_interval_ms=100):
        self.serial_id = str(serial_id)
        self.serial_no = c_char_p(self.serial_id.encode("utf-8"))
        self.poll_interval_ms = poll_interval_ms
        self._is_open = False
        self._dll = _load_dll()

        self._check_error("TLI_BuildDeviceList", self._dll.TLI_BuildDeviceList())
        error = self._dll.FF_Open(self.serial_no)
        if error != 0:
            found = ", ".join(self.list_devices()) or "none"
            raise RuntimeError(
                f"FF_Open failed for MFF101 {self.serial_id} with error code {error} "
                f"(flip mounts found: {found}). Close Kinesis and check USB/power."
            )
        self._is_open = True

        try:
            if not self._dll.FF_LoadSettings(self.serial_no):
                logger.warning(f"MFF101 {self.serial_id}: FF_LoadSettings failed; using defaults.")
            if not self._dll.FF_StartPolling(self.serial_no, self.poll_interval_ms):
                raise RuntimeError("FF_StartPolling failed")
            time.sleep(max(0.5, 3 * self.poll_interval_ms / 1000))  # first status message
            logger.debug(
                f"Initialized MFF101 {self.serial_id} at position {self.get_position()}."
            )
        except Exception:
            self.close()
            raise

    @staticmethod
    def _check_error(label, error_code):
        if error_code != 0:
            raise RuntimeError(f"{label} failed with error code {error_code}")

    def list_devices(self):
        """Serial numbers of all flip mounts in the Kinesis device list."""
        buffer = create_string_buffer(512)
        self._dll.TLI_GetDeviceListByTypeExt(buffer, len(buffer), self.TYPE_ID)
        return [s for s in buffer.value.decode("ascii", "replace").split(",") if s]

    def get_position(self):
        """1 or 2, or POSITION_UNKNOWN while in transit. Read from the polled status."""
        return int(self._dll.FF_GetPosition(self.serial_no))

    def get_status_bits(self):
        return int(self._dll.FF_GetStatusBits(self.serial_no))

    def get_transit_time_ms(self):
        return int(self._dll.FF_GetTransitTime(self.serial_no))

    def identify(self):
        """Flash the front-panel LED."""
        self._dll.FF_Identify(self.serial_no)

    def move_to_position(self, position, wait=True, timeout_s=None):
        if position not in self.POSITIONS:
            raise ValueError(f"MFF101 position must be 1 or 2, not {position!r}")
        logger.info(f"Moving MFF101 {self.serial_id} to position {position}.")
        self._check_error(
            "FF_MoveToPosition", self._dll.FF_MoveToPosition(self.serial_no, position)
        )
        if wait:
            if timeout_s is None:
                timeout_s = max(3.0, 4 * self.get_transit_time_ms() / 1000)
            self._wait_for_position(position, timeout_s)
        return self.get_position()

    def _wait_for_position(self, position, timeout_s):
        start = time.monotonic()
        while time.monotonic() - start < timeout_s:
            if self.get_position() == position:
                return position
            time.sleep(0.05)
        raise TimeoutError(
            f"Timed out waiting for MFF101 {self.serial_id} to reach position {position} "
            f"(reports {self.get_position()})."
        )

    def close(self):
        if self._is_open:
            self._dll.FF_StopPolling(self.serial_no)
            self._dll.FF_Close(self.serial_no)
            self._is_open = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


if __name__ == "__main__":
    # Read-only check: connects, reports position, flashes the LED. Does not flip.
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s.%(msecs)03d [%(levelname)8s] %(message)s",
        datefmt="%m-%d-%Y %H:%M:%S",
    )

    with MFF101("37008463") as flipper:
        print(f"Flip mounts found: {flipper.list_devices()}")
        print(f"Position: {flipper.get_position()} (1 = Epifluorescence, 2 = TIR)")
        print(f"Transit time: {flipper.get_transit_time_ms()} ms")
        flipper.identify()
