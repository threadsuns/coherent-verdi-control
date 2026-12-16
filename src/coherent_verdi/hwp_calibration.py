"""Half-waveplate + PBS transmission model. Pure math; no hardware imports.

Transmission is measured relative to the laser-head output, so A and B absorb
every loss between the head and the enclosure (upstream optics, PBS):

    T(theta) = P_enclosure / P_head = A * sin^2(2 * (theta - theta0)) + B

    A       amplitude: max transmission minus leakage (A + B ~ 0.90 expected)
    B       leakage: minimum transmission (PBS extinction)
    theta0  stage angle of minimum transmission (mounting/axis offset), deg

The defaults (A=1, B=0, theta0=0) are the ideal, uncalibrated model.

HwpPowerCalibration holds one (A, B) per calibrated laser setpoint with a shared
theta0, referenced to the setpoint; EnclosurePowerModel adds the AOM and spatial
filter transmissions to give power out of the enclosure.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from math import asin, atan2, ceil, degrees, hypot, isfinite, radians, sin, sqrt
from pathlib import Path
from typing import Any

STAGE_RANGE_DEG = (0.0, 360.0)


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


@dataclass(frozen=True)
class HwpCalibration:
    amplitude: float = 1.0
    leakage: float = 0.0
    offset_deg: float = 0.0
    source: str = "ideal model (uncalibrated)"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if _finite(self.amplitude, "amplitude") <= 0:
            raise ValueError("amplitude must be above zero")
        if _finite(self.leakage, "leakage") < 0:
            raise ValueError("leakage must not be negative")
        _finite(self.offset_deg, "offset_deg")

    @property
    def min_transmission(self) -> float:
        return self.leakage

    @property
    def max_transmission(self) -> float:
        return self.amplitude + self.leakage

    @property
    def is_measured(self) -> bool:
        """True for a fit() result (it records its point count), False for the ideal default."""
        return "points" in self.metadata

    def transmission(self, angle_deg: float) -> float:
        """Fraction of head power reaching the enclosure at this stage angle."""
        angle = _finite(angle_deg, "angle")
        return self.amplitude * sin(2 * radians(angle - self.offset_deg)) ** 2 + self.leakage

    def max_transmission_between(self, start_deg: float, end_deg: float) -> float:
        """Peak transmission swept by a direct (non-wrapping) move from start to end.

        T is monotonic between its extrema, so the peak is at an endpoint unless the
        move crosses a maximum (offset + 45 + 90k).
        """
        lo, hi = sorted((_finite(start_deg, "start angle"), _finite(end_deg, "end angle")))
        first_max = self.offset_deg + 45 + 90 * ceil((lo - self.offset_deg - 45) / 90)
        if first_max <= hi:
            return self.max_transmission
        return max(self.transmission(lo), self.transmission(hi))

    def allowed_windows(self, max_transmission: float) -> list[tuple[float, float]]:
        """Stage-angle intervals within [0, 360] where T <= max_transmission."""
        t = _finite(max_transmission, "max transmission")
        if t < self.min_transmission:
            return []
        if t >= self.max_transmission:
            return [STAGE_RANGE_DEG]
        phi = degrees(asin(sqrt((t - self.leakage) / self.amplitude))) / 2  # in [0, 45)
        lo, hi = STAGE_RANGE_DEG
        windows = []
        for k in range(-5, 6):
            center = self.offset_deg + 90 * k
            start, end = max(center - phi, lo), min(center + phi, hi)
            if start <= end:
                windows.append((start, end))
        return sorted(windows)

    def angle_for_transmission(self, transmission: float, near_deg: float | None = None) -> float:
        """Stage angle in [0, 360] giving `transmission`.

        Each transmission is reached at four angles per turn. Returns the one
        closest to `near_deg` (shortest move from the current position), or the
        smallest angle when `near_deg` is None.
        """
        t = _finite(transmission, "transmission")
        low, high = self.min_transmission, self.max_transmission
        if not low <= t <= high:
            raise ValueError(
                f"transmission {t:.2%} is outside the achievable range [{low:.2%}, {high:.2%}]"
            )
        phi = degrees(asin(sqrt((t - low) / self.amplitude))) / 2  # in [0, 45]
        lo, hi = STAGE_RANGE_DEG
        candidates = sorted(
            {
                round(self.offset_deg + 90 * k + sign * phi, 9)
                for k in range(-5, 6)
                for sign in (-1, 1)
            }
        )
        candidates = [c for c in candidates if lo <= c <= hi]
        if near_deg is None:
            return candidates[0]
        near = _finite(near_deg, "near_deg")
        return min(candidates, key=lambda c: (abs(c - near), c))

    def power_at(self, angle_deg: float, head_power_w: float) -> float:
        """Enclosure power (W) predicted for this angle and head power."""
        return self.transmission(angle_deg) * self._head(head_power_w)

    def angle_for_power(
        self, target_w: float, head_power_w: float, near_deg: float | None = None
    ) -> float:
        """Stage angle that sends `target_w` to the enclosure from `head_power_w`."""
        head = self._head(head_power_w)
        target = _finite(target_w, "enclosure power")
        low, high = self.min_transmission * head, self.max_transmission * head
        if not low <= target <= high:
            raise ValueError(
                f"enclosure power must be in [{low:.4f}, {high:.4f}] W at "
                f"{head:.4f} W head power ({self.min_transmission:.1%}–"
                f"{self.max_transmission:.1%} transmission)"
            )
        return self.angle_for_transmission(target / head, near_deg)

    @staticmethod
    def _head(head_power_w: float) -> float:
        head = _finite(head_power_w, "head power")
        if head <= 0:
            raise ValueError("head power must be above zero")
        return head

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> HwpCalibration:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


def fit(
    angles_deg: Sequence[float],
    transmissions: Sequence[float],
    *,
    source: str = "fit",
    metadata: dict[str, Any] | None = None,
) -> HwpCalibration:
    """Least-squares fit of T(theta) to measured (angle, transmission) pairs.

    Uses the linear form T = c0 + c1*cos(4 theta) + c2*sin(4 theta), so no
    starting guess is needed and the solution is unique:
        A/2 = hypot(c1, c2),  4*theta0 = atan2(-c2, -c1),  B = c0 - A/2
    """
    import numpy as np  # only needed for fitting

    theta = np.radians(np.asarray(angles_deg, dtype=float))
    t = np.asarray(transmissions, dtype=float)
    if theta.shape != t.shape or theta.ndim != 1:
        raise ValueError("angles and transmissions must be equal-length 1-D sequences")
    if len(t) < 4 or not (np.isfinite(theta).all() and np.isfinite(t).all()):
        raise ValueError("need at least 4 finite (angle, transmission) points")
    design = np.column_stack([np.ones_like(theta), np.cos(4 * theta), np.sin(4 * theta)])
    (c0, c1, c2), *_ = np.linalg.lstsq(design, t, rcond=None)
    half_amplitude = hypot(c1, c2)
    offset = (degrees(atan2(-c2, -c1)) / 4) % 90
    residuals = t - design @ np.array([c0, c1, c2])
    leakage = float(c0 - half_amplitude)
    info = {
        "points": int(len(t)),
        "rms_residual": float(np.sqrt(np.mean(residuals**2))),
        "max_abs_residual": float(np.max(np.abs(residuals))),
        # Meter noise near extinction can push the fitted minimum slightly below 0.
        "fitted_leakage": leakage,
    }
    return HwpCalibration(
        amplitude=float(2 * half_amplitude),
        leakage=max(0.0, leakage),
        offset_deg=float(offset),
        source=source,
        metadata=info | (metadata or {}),
    )


def fit_fixed_offset(
    angles_deg: Sequence[float],
    transmissions: Sequence[float],
    offset_deg: float,
    *,
    source: str = "fit (fixed offset)",
    metadata: dict[str, Any] | None = None,
) -> HwpCalibration:
    """Least-squares A and B with theta0 held at `offset_deg` (linear in A, B)."""
    import numpy as np

    offset = _finite(offset_deg, "offset_deg")
    theta = np.radians(np.asarray(angles_deg, dtype=float))
    t = np.asarray(transmissions, dtype=float)
    if theta.shape != t.shape or theta.ndim != 1:
        raise ValueError("angles and transmissions must be equal-length 1-D sequences")
    if len(t) < 3 or not (np.isfinite(theta).all() and np.isfinite(t).all()):
        raise ValueError("need at least 3 finite (angle, transmission) points")
    shape = np.sin(2 * (theta - np.radians(offset))) ** 2
    design = np.column_stack([np.ones_like(theta), shape])
    (leakage, amplitude), *_ = np.linalg.lstsq(design, t, rcond=None)
    residuals = t - design @ np.array([leakage, amplitude])
    info = {
        "points": int(len(t)),
        "rms_residual": float(np.sqrt(np.mean(residuals**2))),
        "max_abs_residual": float(np.max(np.abs(residuals))),
        "fitted_leakage": float(leakage),
    }
    return HwpCalibration(
        amplitude=float(amplitude),
        leakage=max(0.0, float(leakage)),
        offset_deg=offset,
        source=source,
        metadata=info | (metadata or {}),
    )


@dataclass(frozen=True)
class SetpointFit:
    """A and B measured at one laser setpoint (transmission referenced to the setpoint)."""

    setpoint_w: float
    amplitude: float
    leakage: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HwpPowerCalibration:
    """HWP+PBS transmission per laser setpoint, sharing one theta0.

    T is referenced to the laser SETPOINT (enclosure-side power / setpoint), so it
    includes everything between the head and the PBS output. Between calibrated
    setpoints A and B are interpolated linearly; outside the calibrated range the
    nearest calibrated setpoint is used (no extrapolation).
    """

    FORMAT = "hwp-per-setpoint-v1"

    offset_deg: float
    setpoints: tuple[SetpointFit, ...]
    source: str = "fit_hwp_calibration.py"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _finite(self.offset_deg, "offset_deg")
        fits = tuple(sorted(self.setpoints, key=lambda s: s.setpoint_w))
        if not fits:
            raise ValueError("need at least one calibrated setpoint")
        for s in fits:
            if _finite(s.setpoint_w, "setpoint_w") <= 0:
                raise ValueError("calibrated setpoints must be above zero")
            HwpCalibration(s.amplitude, s.leakage, self.offset_deg)  # validates A and B
        if len({s.setpoint_w for s in fits}) != len(fits):
            raise ValueError("calibrated setpoints must be unique")
        object.__setattr__(self, "setpoints", fits)

    @property
    def calibrated_setpoints_w(self) -> list[float]:
        return [s.setpoint_w for s in self.setpoints]

    def basis(self, setpoint_w: float) -> str:
        """How at_setpoint() obtains A and B for this setpoint, in words."""
        sp = _finite(setpoint_w, "setpoint")
        points = self.calibrated_setpoints_w
        for p in points:
            if abs(sp - p) <= 1e-6:
                return f"calibrated at {p:g} W"
        if sp < points[0]:
            return f"below the calibrated {points[0]:g}–{points[-1]:g} W; using {points[0]:g} W"
        if sp > points[-1]:
            return f"above the calibrated {points[0]:g}–{points[-1]:g} W; using {points[-1]:g} W"
        upper = next(p for p in points if p > sp)
        lower = max(p for p in points if p < sp)
        return f"interpolated between {lower:g} W and {upper:g} W"

    def at_setpoint(self, setpoint_w: float) -> HwpCalibration:
        """Single-curve calibration for this setpoint (interpolated / clamped)."""
        sp = _finite(setpoint_w, "setpoint")
        fits = self.setpoints
        if sp <= fits[0].setpoint_w:
            amplitude, leakage = fits[0].amplitude, fits[0].leakage
        elif sp >= fits[-1].setpoint_w:
            amplitude, leakage = fits[-1].amplitude, fits[-1].leakage
        else:
            hi = next(i for i, s in enumerate(fits) if s.setpoint_w >= sp)
            a, b = fits[hi - 1], fits[hi]
            w = (sp - a.setpoint_w) / (b.setpoint_w - a.setpoint_w)
            amplitude = a.amplitude + w * (b.amplitude - a.amplitude)
            leakage = a.leakage + w * (b.leakage - a.leakage)
        return HwpCalibration(
            amplitude,
            leakage,
            self.offset_deg,
            source=f"{self.source} ({self.basis(sp)})",
            metadata={"points": sum(s.metadata.get("points", 0) for s in fits)},
        )

    def envelope(self) -> HwpCalibration:
        """Conservative single curve: the largest A and B of any calibrated setpoint,
        so it never under-predicts transmission at any angle or setpoint. For the
        power interlock, which must not rely on interpolation being right."""
        return HwpCalibration(
            max(s.amplitude for s in self.setpoints),
            max(s.leakage for s in self.setpoints),
            self.offset_deg,
            source=f"{self.source} (envelope of {len(self.setpoints)} setpoints)",
            metadata={"points": sum(s.metadata.get("points", 0) for s in self.setpoints)},
        )

    def save(self, path: str | Path) -> None:
        data = {"format": self.FORMAT} | asdict(self)
        Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> HwpPowerCalibration:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.pop("format", None) != cls.FORMAT:
            raise ValueError(
                f"{path} is not a per-setpoint HWP calibration; re-run fit_hwp_calibration.py"
            )
        data["setpoints"] = tuple(SetpointFit(**s) for s in data["setpoints"])
        return cls(**data)


@dataclass(frozen=True)
class EnclosurePowerModel:
    """Power out of the enclosure:

        P_out = setpoint x T_HWP+PBS(theta; setpoint) x AOM transmission x spatial-filter
                transmission
    """

    calibration: HwpPowerCalibration
    aom_transmission: float = 1.0
    spatial_filter_transmission: float = 1.0

    def __post_init__(self) -> None:
        for name in ("aom_transmission", "spatial_filter_transmission"):
            value = _finite(getattr(self, name), name)
            if not 0 < value <= 1:
                raise ValueError(f"{name} must be in (0, 1]")

    @property
    def downstream_transmission(self) -> float:
        return self.aom_transmission * self.spatial_filter_transmission

    def _setpoint(self, setpoint_w: float) -> float:
        sp = _finite(setpoint_w, "laser setpoint")
        if sp <= 0:
            raise ValueError("laser setpoint must be above zero")
        return sp

    def max_fraction(self, setpoint_w: float) -> float:
        """Largest fraction of the setpoint that can leave the enclosure."""
        sp = self._setpoint(setpoint_w)
        return self.calibration.at_setpoint(sp).max_transmission * self.downstream_transmission

    def output_range_w(self, setpoint_w: float) -> tuple[float, float]:
        sp = self._setpoint(setpoint_w)
        cal = self.calibration.at_setpoint(sp)
        chain = sp * self.downstream_transmission
        return cal.min_transmission * chain, cal.max_transmission * chain

    def output_w(self, angle_deg: float, setpoint_w: float) -> float:
        sp = self._setpoint(setpoint_w)
        return sp * self.calibration.at_setpoint(sp).transmission(angle_deg) * (
            self.downstream_transmission
        )

    def angle_for_output(
        self, target_w: float, setpoint_w: float, near_deg: float | None = None
    ) -> float:
        """Stage angle for `target_w` out of the enclosure at this setpoint; the
        solution nearest `near_deg` (shortest move) when given."""
        sp = self._setpoint(setpoint_w)
        target = _finite(target_w, "enclosure power")
        low, high = self.output_range_w(sp)
        slack = 1e-9 * high  # floating-point rounding only: requesting exactly max/min works
        if not low - slack <= target <= high + slack:
            raise ValueError(
                f"{target:.4f} W is outside the achievable {low:.4f}–{high:.4f} W at "
                f"{sp:.3f} W setpoint (max {self.max_fraction(sp):.2%} of setpoint)"
            )
        cal = self.calibration.at_setpoint(sp)
        hwp_t = target / (sp * self.downstream_transmission)
        hwp_t = min(max(hwp_t, cal.min_transmission), cal.max_transmission)
        return cal.angle_for_transmission(hwp_t, near_deg)
