"""Vertical (PBS-reflected) port model, from the horizontal calibration's angles plus
measured vertical-port maximum and minimum.

hwp_calibration.json was measured on the PBS *transmitted* (horizontal) port:

    T_H(theta; sp) = P_H / setpoint = A * sin^2(2(theta - theta0)) + B

The beam to the AOM now comes from the PBS *reflected* (vertical) port. The
vertical curve has the same sin^2 form, shifted 45 deg (V minimum = H maximum):

    T_V(theta) = A_V * sin^2(2(theta - theta0_V)) + B_V

    theta0_V = (theta0 + 45) mod 90                  (from hwp_calibration.json)
    B_V      = VERTICAL_LEAKAGE_FRACTION   = 0.30%   (measured V minimum)
    A_V      = VERTICAL_MAX_FRACTION - B_V            (V maximum measured at 95.5%)

Both constants are fractions of the laser setpoint, from S415C spot checks at
1-5 W (calibration_data/hwp_vertical_spot_checks.csv). Fits to those checks with
theta0_V fixed gave V minima 0.25-0.36% and V maxima 95.2-95.6% of setpoint with no
trend in setpoint, so the vertical curve is the same at every setpoint.

History: the first version used V = eta - T_H (eta = input fraction, approximate).
Its minimum, eta - (A + B), was ~6x too high because the light missing from the H
port at its maximum is mostly lost in the PBS transmitted path, not reflected; and
its maximum, eta - B, rose to 98% at 5 W while the measured maximum stays ~95.5%.

Below the calibrated 1-5 W the laser's actual output is lower than its setpoint
(~15% at 0.01 W), so the model over-predicts there.

The result is an ordinary HwpPowerCalibration, so EnclosurePowerModel, the GUI
calculator, the Epi interlock and the K10CR2 driver use it unchanged.
"""

from __future__ import annotations

from dataclasses import replace
from math import isfinite
from pathlib import Path

from .hwp_calibration import HwpPowerCalibration, SetpointFit

# Measured with the S415C on 2026-12-15; fractions of the laser setpoint.
# V minimum (at theta0_V): 0.25% (1 W), 0.32% (2 W), 0.33% (3 W), 0.30% (5 W).
VERTICAL_LEAKAGE_FRACTION = 0.003
# V maximum (fit, theta0_V fixed): 95.6% (1 W), 95.5% (2 W, 1.91 W measured at
# 116.3 deg), 95.5% (3 W), 95.2% (5 W).
VERTICAL_MAX_FRACTION = 0.955


def vertical_from_horizontal(
    horizontal: HwpPowerCalibration,
    leakage_fraction: float = VERTICAL_LEAKAGE_FRACTION,
    max_fraction: float = VERTICAL_MAX_FRACTION,
) -> HwpPowerCalibration:
    """Reflected (vertical) port calibration: theta0_V = theta0 + 45 (mod 90) from the
    horizontal fit, B_V = leakage_fraction, A_V = max_fraction - leakage_fraction at
    every calibrated setpoint."""
    leakage_v, max_v = float(leakage_fraction), float(max_fraction)
    if not (isfinite(leakage_v) and isfinite(max_v) and 0 <= leakage_v < max_v <= 1):
        raise ValueError("need 0 <= vertical leakage < vertical max <= 1")
    fits = tuple(
        SetpointFit(
            setpoint_w=s.setpoint_w,
            amplitude=max_v - leakage_v,
            leakage=leakage_v,
            metadata=s.metadata
            | {
                "port": "vertical (PBS reflected), measured max/min",
                "horizontal_amplitude": s.amplitude,
                "horizontal_leakage": s.leakage,
            },
        )
        for s in horizontal.setpoints
    )
    return replace(
        horizontal,
        offset_deg=(horizontal.offset_deg + 45.0) % 90.0,
        setpoints=fits,
        source=(
            f"{horizontal.source} -> vertical port "
            f"(measured {leakage_v:.2%}-{max_v:.1%} of setpoint)"
        ),
        metadata=horizontal.metadata
        | {
            "port": "vertical (PBS reflected): theta0 + 45, measured max and leakage",
            "vertical_leakage_fraction": leakage_v,
            "vertical_max_fraction": max_v,
            "horizontal_offset_deg": horizontal.offset_deg,
        },
    )


def load_vertical(
    path: str | Path,
    leakage_fraction: float = VERTICAL_LEAKAGE_FRACTION,
    max_fraction: float = VERTICAL_MAX_FRACTION,
) -> HwpPowerCalibration:
    """Read the horizontal hwp_calibration.json (read only) and return the V-port model."""
    return vertical_from_horizontal(
        HwpPowerCalibration.load(path), leakage_fraction, max_fraction
    )
