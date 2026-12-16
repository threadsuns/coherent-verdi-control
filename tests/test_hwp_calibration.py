"""TEST-012: HWP + PBS transmission model, inversion, fitting and persistence."""

import subprocess
import sys
from math import asin, degrees, sqrt

import numpy as np
import pytest

from coherent_verdi.hwp_calibration import HwpCalibration, fit


def old_gui_formula(head_power_w, target_w):
    """The GUI's previous _enclosure_angle_deg, kept here as the reference."""
    return degrees(asin(sqrt(target_w / head_power_w))) / 2


@pytest.mark.parametrize("ratio", [0.0, 0.01, 0.25, 0.5, 0.9, 1.0])
def test_ideal_default_matches_previous_gui_formula(ratio):
    cal = HwpCalibration()
    assert cal.angle_for_power(ratio * 2.0, 2.0) == pytest.approx(old_gui_formula(2.0, ratio * 2.0))


CAL = HwpCalibration(amplitude=0.905, leakage=0.002, offset_deg=17.3)


@pytest.mark.parametrize("t", [0.002, 0.05, 0.3, 0.6, 0.907])
@pytest.mark.parametrize("near", [None, 0.0, 50.0, 120.0, 359.0])
def test_angle_round_trips_through_transmission(t, near):
    angle = CAL.angle_for_transmission(t, near)
    assert 0 <= angle <= 360
    assert CAL.transmission(angle) == pytest.approx(t, abs=1e-9)


def test_offset_moves_the_minimum_and_maximum():
    assert CAL.transmission(17.3) == pytest.approx(0.002)
    assert CAL.transmission(17.3 + 45) == pytest.approx(0.907)
    assert CAL.transmission(17.3 + 90) == pytest.approx(0.002)


def test_nearest_solution_is_chosen():
    # 50% of the span is reached 22.5 deg either side of each minimum (17.3 + 90k).
    t = CAL.transmission(17.3 + 22.5)
    # Solutions: -5.2 (outside 0-360), 39.8, 84.8, 129.8, 174.8, 219.8, ...
    assert CAL.angle_for_transmission(t) == pytest.approx(39.8)  # smallest in range
    assert CAL.angle_for_transmission(t, near_deg=100) == pytest.approx(107.3 - 22.5)
    assert CAL.angle_for_transmission(t, near_deg=200) == pytest.approx(197.3 + 22.5)


def test_power_limits_reflect_losses():
    assert CAL.power_at(17.3 + 45, 2.0) == pytest.approx(1.814)
    with pytest.raises(ValueError, match="enclosure power must be in"):
        CAL.angle_for_power(1.9, 2.0)  # above 90.7% of 2 W
    with pytest.raises(ValueError, match="enclosure power must be in"):
        CAL.angle_for_power(0.001, 2.0)  # below leakage floor of 4 mW


@pytest.mark.parametrize("head", [0, -1, float("nan"), None, True])
def test_bad_head_power_rejected(head):
    with pytest.raises(ValueError):
        CAL.angle_for_power(0.1, head)


@pytest.mark.parametrize(
    "params",
    [{"amplitude": 0}, {"amplitude": -0.5}, {"leakage": -0.01}, {"offset_deg": float("inf")}],
)
def test_invalid_calibration_rejected(params):
    with pytest.raises(ValueError):
        HwpCalibration(**params)


def test_fit_recovers_parameters_from_noisy_sweep():
    rng = np.random.default_rng(0)
    angles = np.arange(0, 180.25, 0.5)
    truth = HwpCalibration(amplitude=0.903, leakage=0.0015, offset_deg=63.8)
    measured = [truth.transmission(a) + rng.normal(0, 0.002) for a in angles]
    cal = fit(angles, measured, source="synthetic")
    assert cal.amplitude == pytest.approx(0.903, abs=0.002)
    assert cal.leakage == pytest.approx(0.0015, abs=0.001)
    assert cal.offset_deg == pytest.approx(63.8, abs=0.1)
    assert cal.metadata["points"] == len(angles)
    assert cal.metadata["rms_residual"] == pytest.approx(0.002, rel=0.2)


def test_fit_clamps_slightly_negative_leakage():
    angles = np.arange(0, 180, 1.0)
    measured = [0.9 * np.sin(np.radians(2 * a)) ** 2 - 0.001 for a in angles]
    cal = fit(angles, measured)
    assert cal.leakage == 0.0 and cal.metadata["fitted_leakage"] == pytest.approx(-0.001)


def test_fit_rejects_bad_input():
    with pytest.raises(ValueError):
        fit([0, 1, 2], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        fit([0, 1, 2, 3], [0.1, 0.2, float("nan"), 0.3])


def test_save_load_round_trip(tmp_path):
    cal = HwpCalibration(0.9, 0.001, 12.0, source="test", metadata={"setpoints_w": [1.0, 2.0]})
    path = tmp_path / "hwp_calibration.json"
    cal.save(path)
    assert HwpCalibration.load(path) == cal


def test_module_import_is_pure_math():
    code = """
import sys
import coherent_verdi.hwp_calibration
for name in ('numpy', 'thorlabs_kinesis', 'dash', 'serial'):
    assert name not in sys.modules, name
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=15)


# --- per-setpoint calibration and enclosure power model ----------------------

from coherent_verdi.hwp_calibration import (  # noqa: E402
    EnclosurePowerModel,
    HwpPowerCalibration,
    SetpointFit,
    fit_fixed_offset,
)

PER_SETPOINT = HwpPowerCalibration(
    offset_deg=26.28,
    setpoints=(  # deliberately unsorted: the class sorts them
        SetpointFit(5.0, 0.954, 0.0001, {"points": 361}),
        SetpointFit(1.0, 0.937, 0.0010, {"points": 361}),
        SetpointFit(3.0, 0.947, 0.0005, {"points": 361}),
    ),
)


def test_fit_fixed_offset_recovers_amplitude_and_leakage():
    truth = HwpCalibration(0.95, 0.0006, 26.28)
    angles = np.arange(0, 180.25, 0.5)
    cal = fit_fixed_offset(angles, [truth.transmission(a) for a in angles], 26.28)
    assert cal.amplitude == pytest.approx(0.95, abs=1e-9)
    assert cal.leakage == pytest.approx(0.0006, abs=1e-9)
    assert cal.offset_deg == 26.28 and cal.is_measured


def test_calibrated_setpoints_are_used_exactly():
    assert PER_SETPOINT.calibrated_setpoints_w == [1.0, 3.0, 5.0]
    cal = PER_SETPOINT.at_setpoint(3.0)
    assert (cal.amplitude, cal.leakage, cal.offset_deg) == (0.947, 0.0005, 26.28)
    assert PER_SETPOINT.basis(3.0) == "calibrated at 3 W"


def test_between_setpoints_is_linear_interpolation():
    cal = PER_SETPOINT.at_setpoint(2.5)  # 3/4 of the way from 1 to 3 W
    assert cal.amplitude == pytest.approx(0.937 + 0.75 * 0.010)
    assert cal.leakage == pytest.approx(0.0010 - 0.75 * 0.0005)
    assert PER_SETPOINT.basis(2.5) == "interpolated between 1 W and 3 W"


@pytest.mark.parametrize("setpoint, nearest", [(0.5, 1.0), (6.0, 5.0)])
def test_outside_calibrated_range_uses_nearest_setpoint(setpoint, nearest):
    cal, ref = PER_SETPOINT.at_setpoint(setpoint), PER_SETPOINT.at_setpoint(nearest)
    assert (cal.amplitude, cal.leakage) == (ref.amplitude, ref.leakage)
    assert f"using {nearest:g} W" in PER_SETPOINT.basis(setpoint)


def test_envelope_never_under_predicts_any_setpoint():
    env = PER_SETPOINT.envelope()
    assert env.is_measured and env.offset_deg == 26.28
    for sp in np.linspace(0.5, 6, 23):
        cal = PER_SETPOINT.at_setpoint(sp)
        for angle in np.arange(0, 360, 2.5):
            assert env.transmission(angle) >= cal.transmission(angle) - 1e-12


def test_per_setpoint_save_load_round_trip_and_old_format_rejected(tmp_path):
    path = tmp_path / "cal.json"
    PER_SETPOINT.save(path)
    assert HwpPowerCalibration.load(path) == PER_SETPOINT
    HwpCalibration(0.9, 0.001, 26.0).save(tmp_path / "old.json")
    with pytest.raises(ValueError, match="re-run fit_hwp_calibration.py"):
        HwpPowerCalibration.load(tmp_path / "old.json")


@pytest.mark.parametrize(
    "setpoints",
    [(), (SetpointFit(1.0, 0.9, 0.0), SetpointFit(1.0, 0.95, 0.0)), (SetpointFit(0, 0.9, 0),)],
)
def test_invalid_per_setpoint_calibration_rejected(setpoints):
    with pytest.raises(ValueError):
        HwpPowerCalibration(offset_deg=0.0, setpoints=setpoints)


MODEL = EnclosurePowerModel(PER_SETPOINT, aom_transmission=0.8, spatial_filter_transmission=0.9)


@pytest.mark.parametrize("setpoint", [1.0, 2.0, 3.0, 4.2, 5.0])
@pytest.mark.parametrize("fraction_of_max", [0.01, 0.3, 0.75, 1.0])
def test_angle_for_output_round_trips(setpoint, fraction_of_max):
    target = MODEL.max_fraction(setpoint) * setpoint * fraction_of_max
    angle = MODEL.angle_for_output(target, setpoint, near_deg=100.0)
    assert MODEL.output_w(angle, setpoint) == pytest.approx(target, rel=1e-9)


def test_max_fraction_includes_downstream_losses():
    assert MODEL.max_fraction(3.0) == pytest.approx(0.9475 * 0.72)
    assert MODEL.output_range_w(3.0)[1] == pytest.approx(3.0 * 0.9475 * 0.72)


def test_output_outside_range_rejected_with_limits():
    with pytest.raises(ValueError, match="max 68.22% of setpoint"):
        MODEL.angle_for_output(2.5, 3.0)
    with pytest.raises(ValueError, match="setpoint must be above zero"):
        MODEL.angle_for_output(0.1, 0.0)


@pytest.mark.parametrize("factor", [0, -0.1, 1.2, float("nan")])
def test_downstream_factors_must_be_fractions(factor):
    with pytest.raises(ValueError):
        EnclosurePowerModel(PER_SETPOINT, aom_transmission=factor)
