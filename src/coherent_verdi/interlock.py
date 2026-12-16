"""Beam-path selection (MFF101 flip mirror) and the Epifluorescence power cap.

Enclosure power = HWP+PBS transmission at the waveplate angle x laser-head power
(HwpCalibration is referenced to the head setpoint). On the limited path it must
not exceed `limit_w`. No hardware imports: the caller opens the devices.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from math import ceil, floor
from threading import Lock
from typing import Any

from .controller import finite_range


def _latest_status(monitor: Any, *, fresh: bool) -> dict[str, Any] | None:
    """Most recent laser status; with fresh=True, None if stale (same rule as the GUI)."""
    snapshot = monitor.snapshot()
    samples = snapshot["history"]
    status = samples[-1]["status"] if samples else None
    if status is None or not fresh:
        return status
    age = snapshot["age_s"]
    if age is None or age > max(5.0, 3 * snapshot["interval_s"] + 2 * status["duration_s"]):
        return None
    return status


def _mw(watts: float) -> str:
    return f"{watts * 1000:.0f} mW"


class BeamPath:
    """Serializes MFF101 flip-mirror access between the poller and GUI clicks.

    `flipper` is an already-open MFF101 (or None when it failed to connect);
    `positions` maps each path name to its flipper position (1 or 2). A failed
    read reports the path as unknown rather than keeping a stale one.
    """

    IO_TIMEOUT_S = 5.0

    def __init__(
        self,
        flipper: Any | None,
        positions: dict[str, int],
        *,
        connect_error: str | None = None,
    ) -> None:
        if sorted(positions.values()) != [1, 2]:
            raise ValueError("positions must map two path names to flipper positions 1 and 2")
        self.positions = dict(positions)
        self._names = {position: name for name, position in positions.items()}
        self._flipper = flipper
        self._io = Lock()  # held for every flipper transaction
        self._lock = Lock()  # guards the cached state below
        self._state: dict[str, Any] = {
            "connected": flipper is not None,
            "path": None,
            "position": None,
            "busy": None,
            "error": None if flipper is not None else (connect_error or "No flip mirror configured"),
        }

    def _update(self, **fields: Any) -> None:
        with self._lock:
            self._state.update(fields)

    def _read(self) -> None:
        """Caller holds self._io. Records read failures instead of raising."""
        assert self._flipper is not None
        try:
            position = self._flipper.get_position()
            self._update(position=position, path=self._names.get(position), error=None)
        except Exception as exc:
            self._update(path=None, position=None, error=f"{type(exc).__name__}: {exc}".rstrip())

    def poll_once(self) -> None:
        if self._flipper is None or not self._io.acquire(blocking=False):
            return  # not connected, or a switch owns the flipper
        try:
            self._read()
        finally:
            self._io.release()

    def switch(self, path: str, precheck: Callable[[], None] | None = None) -> None:
        """Flip to `path`. `precheck` runs after the mirror is marked busy (so the
        power cap already applies) and before it moves; it raises to refuse."""
        if path not in self.positions:
            raise ValueError(f"unknown beam path {path!r}; expected one of {list(self.positions)}")
        if self._flipper is None:
            raise RuntimeError("flip mirror is not connected")
        with self._lock:
            if self._state["busy"]:
                raise RuntimeError(f"flip mirror busy ({self._state['busy']}); wait for it")
            self._state["busy"] = f"switching to {path}"
        try:
            if not self._io.acquire(timeout=self.IO_TIMEOUT_S):
                raise RuntimeError("flip mirror I/O is unavailable; try again")
            try:
                if precheck is not None:
                    precheck()
                self._flipper.move_to_position(self.positions[path])
            finally:
                self._read()
                self._io.release()
        finally:
            self._update(busy=None)
        reported = self.snapshot()["path"]
        if reported != path:
            raise RuntimeError(
                f"flip mirror reports {reported or 'an unknown position'} after switching to {path}"
            )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def close(self, timeout_s: float = 10.0) -> None:
        """Wait (bounded) for any in-flight switch, then release the flipper."""
        if self._flipper is None:
            return
        acquired = self._io.acquire(timeout=timeout_s)
        try:
            self._flipper.close()
        finally:
            self._flipper = None
            self._update(connected=False, path=None, error="Flip mirror closed")
            if acquired:
                self._io.release()


class EpiPowerInterlock:
    """Caps enclosure power at `limit_w` on `limited_path`.

    Setpoint changes, waveplate moves/homing, path switches and shutter opening
    made through this object run one at a time and are checked against the cap
    at the current head power (higher of setpoint and measured):

    - Waveplate move: refused if the target angle, or any angle the direct move
      sweeps, exceeds the cap -- unless it only lowers power from where it is.
      Homing sweeps the full circle, so it is refused whenever that would exceed it.
    - Setpoint: refused if the new setpoint at the current angle exceeds the cap;
      lowering the setpoint is always allowed.
    - Switching to the limited path: refused unless the current angle is within it.

    Motion rules (every path): homing needs the laser OFF and the shutter CLOSED;
    any mirror switch needs the shutter CLOSED (laser may be on). While either is
    in progress, setpoint changes, laser start and shutter opening are refused.
    Stop and shutter close are never blocked. On the limited path, starting the
    laser is also refused unless the current angle is within the cap.

    The cap applies unless the mirror is confirmed on another path, so a moving,
    unreadable or disconnected mirror counts as limited. Limited operation needs
    a measured HWP calibration and a homed waveplate.

    enforce() is the backstop for changes made elsewhere (the flipper's button,
    Kinesis, the laser front panel): with the mirror confirmed on the limited path
    and the cap not verifiably met, it closes the Verdi shutter, and
    open_shutter() refuses until the condition clears.

    Assumes the K10CR2 takes the direct path between angles in [0, 360] (it
    does not wrap through 0/360); enforce() covers any deviation within a poll.
    """

    GATE_TIMEOUT_S = 0.5

    def __init__(
        self,
        monitor: Any,
        waveplate: Any,
        beam_path: BeamPath,
        *,
        limited_path: str = "Epifluorescence",
        limit_w: float = 0.2,
    ) -> None:
        if limited_path not in beam_path.positions:
            raise ValueError(f"limited_path {limited_path!r} is not one of {list(beam_path.positions)}")
        self.limit_w = finite_range(limit_w, 0.0, float("inf"), "limit_w")
        self.limited_path = limited_path
        self.monitor = monitor
        self.laser = monitor._controller
        self.waveplate = waveplate
        self.beam_path = beam_path
        self._gate = Lock()  # one checked operation at a time
        self._lock = Lock()
        self._alarm: str | None = None
        self._auto_closed = False
        self._dark = False  # True only inside home_waveplate() after its laser-off check
        waveplate.guard = self._check_motion

    # --- state -------------------------------------------------------------

    @property
    def calibration(self) -> Any:
        return self.waveplate.calibration

    def limited(self) -> bool:
        """True unless the mirror is confirmed (idle, read OK) on an unlimited path."""
        p = self.beam_path.snapshot()
        return not (p["connected"] and not p["busy"] and p["path"] not in (None, self.limited_path))

    def head_power_w(self) -> float:
        """Higher of the latest head setpoint and measured power, or the laser's
        power ceiling when there is no fresh reading."""
        status = _latest_status(self.monitor, fresh=True)
        if status is None:
            return self.laser.power_limit_w
        return max(status["set_power_w"], status["power_w"], 0.0)

    def allowed_windows(self, head_w: float) -> list[tuple[float, float]]:
        if head_w <= 0:
            return [(0.0, 360.0)]
        return self.calibration.allowed_windows(self.limit_w / head_w)

    def windows_text(self, head_w: float) -> str:
        windows = self.allowed_windows(head_w)
        if not windows:
            return "none at this head power"
        # Rounded inward so every displayed angle is allowed.
        return ", ".join(f"{ceil(a * 10) / 10:.1f}–{floor(b * 10) / 10:.1f}°" for a, b in windows)

    def _where(self) -> str:
        if self.beam_path.snapshot()["path"] == self.limited_path:
            return f"on the {self.limited_path} path"
        return "while the flip-mirror position is unconfirmed"

    def violation(self) -> str | None:
        """Why the cap is not verifiably met with the mirror confirmed on the limited
        path, or None."""
        if self.beam_path.snapshot()["path"] != self.limited_path:
            return None
        where = f"{self.limited_path} path selected"
        if not self.calibration.is_measured:
            return f"{where} without a measured HWP calibration"
        w = self.waveplate.snapshot()
        if not w["connected"] or w["angle_deg"] is None or (w["error"] and not w["busy"]):
            return f"{where} with the waveplate angle unknown"
        if not w["homed"]:
            return f"{where} with the waveplate not homed"
        head = self.head_power_w()
        out_w = self.calibration.transmission(w["angle_deg"]) * head
        if out_w > self.limit_w:
            return (
                f"{where} with the waveplate at {w['angle_deg']:.2f}° sending {_mw(out_w)} "
                f"out of the enclosure at {head:.3f} W head power (cap {_mw(self.limit_w)})"
            )
        return None

    def state(self) -> dict[str, Any]:
        head = self.head_power_w()
        angle = self.waveplate.snapshot()["angle_deg"]
        with self._lock:
            alarm = self._alarm
        return {
            "beam_path": self.beam_path.snapshot(),
            "limited": self.limited(),
            "calibrated": self.calibration.is_measured,
            "head_w": head,
            "enclosure_w": None if angle is None else self.calibration.transmission(angle) * head,
            "windows": self.windows_text(head),
            "alarm": alarm,
        }

    # --- backstop ----------------------------------------------------------

    def enforce(self) -> str | None:
        """Call from the poll loop after polling the laser, waveplate and mirror."""
        reason = self.violation()
        if reason is None:
            with self._lock:
                self._alarm, self._auto_closed = None, False
            return None
        status = _latest_status(self.monitor, fresh=False)
        action = "Verdi shutter is closed."
        if status is None or status["shutter_open"]:
            try:
                self.laser.set_shutter(open=False)
                self.monitor.poll_once()
                with self._lock:
                    self._auto_closed = True
            except Exception as exc:
                action = (
                    f"AUTO-CLOSE FAILED ({type(exc).__name__}: {exc}); "
                    "close the shutter manually."
                )
        with self._lock:
            if self._auto_closed and not action.startswith("AUTO-CLOSE FAILED"):
                action = "Verdi shutter closed automatically."
            self._alarm = f"INTERLOCK: {reason}. {action} Opening it is refused until this clears."
            return self._alarm

    # --- checked operations ------------------------------------------------

    @contextmanager
    def _exclusive(self) -> Iterator[None]:
        if not self._gate.acquire(timeout=self.GATE_TIMEOUT_S):
            raise RuntimeError(
                "another waveplate / setpoint / beam-path operation is in progress; try again"
            )
        try:
            yield
        finally:
            self._gate.release()

    def _require_calibrated(self) -> None:
        if not self.calibration.is_measured:
            raise RuntimeError(
                f"Refused: the {_mw(self.limit_w)} cap {self._where()} needs a measured HWP "
                "calibration (HWP_CALIBRATION is the ideal model). Switch to TIR, or load "
                "hwp_calibration.json."
            )

    def _current_angle(self) -> float:
        """Fresh, homed waveplate angle for a limited-mode check."""
        try:
            w = self.waveplate.refresh()
        except RuntimeError as exc:
            raise RuntimeError(f"Refused: can't verify the waveplate angle ({exc}).") from exc
        if not w["homed"]:
            raise RuntimeError(
                f"Refused: the waveplate is not homed, so its angle can't be trusted "
                f"{self._where()}. Switch to TIR and home it first."
            )
        return w["angle_deg"]

    def _check_motion(self, start_deg: float, target_deg: float | None, homed: bool) -> None:
        """Waveplate.guard: runs under the stage I/O lock just before any motion."""
        if target_deg is None and self._dark:
            return  # home_waveplate() verified laser off + shutter closed: no light to cap
        if not self.limited():
            return
        self._require_calibrated()
        cal, head, limit, where = self.calibration, self.head_power_w(), self.limit_w, self._where()
        if target_deg is None:
            peak_w = cal.max_transmission * head
            if peak_w > limit:
                raise RuntimeError(
                    f"Refused: homing sweeps the waveplate through up to {_mw(peak_w)} at "
                    f"{head:.3f} W head power, above the {_mw(limit)} cap {where}. "
                    "Switch to TIR to home."
                )
            return
        if not homed:
            raise RuntimeError(
                f"Refused: the waveplate is not homed, so its angle can't be trusted {where}. "
                "Switch to TIR and home it first."
            )
        target_w = cal.transmission(target_deg) * head
        if target_w > limit:
            raise RuntimeError(
                f"Refused: {target_deg:.2f}° would send {_mw(target_w)} out of the enclosure at "
                f"{head:.3f} W head power; the cap {where} is {_mw(limit)}. "
                f"Allowed angles: {self.windows_text(head)}."
            )
        start_w = cal.transmission(start_deg) * head
        peak_w = cal.max_transmission_between(start_deg, target_deg) * head
        if peak_w > max(limit, start_w):  # a move that only lowers power is allowed
            raise RuntimeError(
                f"Refused: moving {start_deg:.2f}° → {target_deg:.2f}° sweeps through angles "
                f"sending up to {_mw(peak_w)}; the cap {where} is {_mw(limit)}. Move within "
                f"one allowed window: {self.windows_text(head)}."
            )

    def _check_entering_limited(self) -> None:
        self._require_calibrated()
        angle = self._current_angle()
        head = self.head_power_w()
        out_w = self.calibration.transmission(angle) * head
        if out_w > self.limit_w:
            raise RuntimeError(
                f"Refused: the waveplate at {angle:.2f}° sends {_mw(out_w)} out of the enclosure "
                f"at {head:.3f} W head power, above the {_mw(self.limit_w)} "
                f"{self.limited_path} cap. Move it into an allowed window first: "
                f"{self.windows_text(head)}."
            )

    # --- motion rules: homing and mirror moves vs laser actions --------------

    def motion_in_progress(self) -> str | None:
        """Why setpoint / start / shutter-open are blocked right now, or None."""
        if self.waveplate.snapshot()["busy"] == "homing":
            return "the waveplate is homing"
        if self.beam_path.snapshot()["busy"]:
            return "the flip mirror is moving"
        return None

    def _require_no_motion(self, action: str) -> None:
        reason = self.motion_in_progress()
        if reason is not None:
            raise RuntimeError(f"Refused: can't {action} while {reason}.")

    def _laser_now(self) -> tuple[int, bool]:
        """Fresh (laser_state, shutter_open) from the laser itself, not the cached sample."""
        try:
            return int(self.laser.read_laser_state()), bool(self.laser.read("?S"))
        except Exception as exc:
            raise RuntimeError(
                f"Refused: can't verify the laser and shutter state ({type(exc).__name__}: "
                f"{exc})."
            ) from exc

    def set_path(self, path: str) -> None:
        """Flip the mirror. Requires the shutter closed (the laser may be on)."""
        with self._exclusive():
            if self._laser_now()[1]:
                raise RuntimeError("Refused: close the shutter before moving the flip mirror.")
            precheck = self._check_entering_limited if path == self.limited_path else None
            self.beam_path.switch(path, precheck)

    def move_waveplate(self, angle_deg: object) -> float:
        with self._exclusive():
            return self.waveplate.move_to(angle_deg)

    def home_waveplate(self) -> None:
        """Home only with the laser OFF and the shutter CLOSED (fresh reads). The gate
        is held for the whole homing, so nothing else checked here can run meanwhile."""
        with self._exclusive():
            state, shutter_open = self._laser_now()
            if state == 1 or shutter_open:
                now = (
                    f"laser {('STANDBY', 'ON', 'FAULT')[state] if state in (0, 1, 2) else state}, "
                    f"shutter {'OPEN' if shutter_open else 'CLOSED'}"
                )
                raise RuntimeError(
                    f"Refused: homing needs the laser OFF and the shutter CLOSED (now {now}). "
                    "Stop the laser and close the shutter first."
                )
            self._dark = True  # verified no emission: the homing sweep can't exceed any cap
            try:
                self.waveplate.home()
            finally:
                self._dark = False

    def _check_start(self) -> None:
        """On the limited path, the laser may only be turned on with the waveplate
        already at an angle within the cap at the current head power (e.g. not left
        at the home position after homing at a high setpoint)."""
        if not self.limited():
            return
        self._require_calibrated()
        angle = self._current_angle()
        head = self.head_power_w()
        out_w = self.calibration.transmission(angle) * head
        if out_w > self.limit_w:
            raise RuntimeError(
                f"Refused: can't start the laser {self._where()}: the waveplate at "
                f"{angle:.2f}° would send {_mw(out_w)} out of the enclosure at {head:.3f} W "
                f"head power, above the {_mw(self.limit_w)} cap. Move it into an allowed "
                f"window first: {self.windows_text(head)}."
            )

    def start_laser(self, start: Callable[[], None]) -> None:
        """Run `start` (the caller's checked laser start) unless a homing or mirror move
        is in progress, or (limited path) the waveplate angle exceeds the cap."""
        self._require_no_motion("start the laser")
        with self._exclusive():
            self._require_no_motion("start the laser")
            self._check_start()
            start()

    def set_power_w(self, power_w: object) -> None:
        self._require_no_motion("change the setpoint")
        with self._exclusive():
            self._require_no_motion("change the setpoint")
            if self.limited():
                power = finite_range(power_w, 0, float("inf"), "power_w")  # type: ignore[arg-type]
                current = _latest_status(self.monitor, fresh=True)
                if current is None or power > current["set_power_w"]:  # lowering is always OK
                    self._require_calibrated()
                    angle = self._current_angle()
                    t = self.calibration.transmission(angle)
                    if power * t > self.limit_w:
                        raise RuntimeError(
                            f"Refused: {power:.3f} W at the current waveplate angle "
                            f"{angle:.2f}° (T = {t:.2%}) would send {_mw(power * t)} out of "
                            f"the enclosure; the cap {self._where()} is {_mw(self.limit_w)}. "
                            f"Highest setpoint at this angle: {self.limit_w / t:.3f} W."
                        )
            self.laser.set_power_w(power_w)
            self.monitor.poll_once()

    def open_shutter(self) -> None:
        self._require_no_motion("open the shutter")
        with self._exclusive():
            self._require_no_motion("open the shutter")
            reason = self.violation()
            if reason is not None:
                raise RuntimeError(
                    f"Refused: {reason}. Fix the waveplate angle or switch to TIR first."
                )
            self.laser.set_shutter(open=True)
            self.monitor.poll_once()
