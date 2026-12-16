"""Beam-path flip mirror and Epifluorescence 200 mW enclosure cap, against fakes."""

from threading import Event, Thread
from types import SimpleNamespace

import pytest
from test_waveplate import FakeStage, _payload

from coherent_verdi import SimulatedVerdi
from coherent_verdi.gui import Monitor, Waveplate, create_app
from coherent_verdi.hwp_calibration import HwpCalibration
from coherent_verdi.interlock import BeamPath, EpiPowerInterlock

POSITIONS = {"Epifluorescence": 1, "TIR": 2}
# T(theta) = 0.9 sin^2(2(theta - 10)) + 0.002. At 5 W head the 200 mW cap is T <= 4%,
# i.e. within 5.93° of a minimum: 4.07–15.93°, 94.07–105.93°, ...
CAL = HwpCalibration(amplitude=0.9, leakage=0.002, offset_deg=10.0, metadata={"points": 20})
EPI, TIR = 1, 2


class FakeFlipper:
    def __init__(self, position=TIR):
        self.position = position
        self.moves = []
        self.closed = False

    def get_position(self):
        return self.position

    def move_to_position(self, position):
        self.moves.append(position)
        self.position = position
        return position

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def fast_progress(monkeypatch):
    monkeypatch.setattr(Waveplate, "PROGRESS_POLL_S", 0.0)


def rig(path=TIR, angle=12.5, setpoint=5.0, calibration=CAL, homed=True, flipper=True):
    laser = SimulatedVerdi(model="V5")
    laser.connect()
    laser.set_key(True)
    laser.start()  # the simulated shutter only opens with the laser on
    laser.set_power_w(setpoint)
    monitor = Monitor(laser)
    monitor.poll_once()
    stage = FakeStage(homed=homed, step_deg=360.0)
    stage.position_du = round(angle * stage.DU_PER_DEG)
    hwp = Waveplate(stage, calibration=calibration)
    hwp.poll_once()
    fake = FakeFlipper(path) if flipper else None
    beam = BeamPath(fake, POSITIONS, connect_error=None if flipper else "FF_Open failed")
    beam.poll_once()
    lock = EpiPowerInterlock(monitor, hwp, beam, limit_w=0.2)
    return SimpleNamespace(
        laser=laser, monitor=monitor, stage=stage, hwp=hwp, flipper=fake, beam=beam, lock=lock
    )


def moved(stage):
    return [c for c in stage.calls if isinstance(c, tuple) and c[0] == "move_to_position"]


# --- calibration math --------------------------------------------------------


def test_peak_transmission_over_a_move():
    assert CAL.max_transmission_between(12.5, 14) == pytest.approx(CAL.transmission(14))
    assert CAL.max_transmission_between(30, 12) == pytest.approx(CAL.transmission(30))
    assert CAL.max_transmission_between(12.5, 98) == pytest.approx(CAL.max_transmission)
    assert CAL.max_transmission_between(98, 12.5) == pytest.approx(CAL.max_transmission)
    assert CAL.max_transmission_between(0, 360) == pytest.approx(CAL.max_transmission)


def test_allowed_windows():
    windows = CAL.allowed_windows(0.04)
    assert [round(a, 2) for w in windows for a in w] == [
        4.07, 15.93, 94.07, 105.93, 184.07, 195.93, 274.07, 285.93,
    ]
    for a, b in windows:
        assert CAL.transmission(a) == pytest.approx(0.04)
        assert CAL.transmission(b) == pytest.approx(0.04)
    assert CAL.allowed_windows(0.001) == []  # below leakage
    assert CAL.allowed_windows(1.0) == [(0.0, 360.0)]
    assert HwpCalibration(offset_deg=3).allowed_windows(0.05)[0][0] == 0.0  # clipped at 0


def test_only_fitted_calibrations_count_as_measured():
    assert not HwpCalibration().is_measured
    assert CAL.is_measured


# --- waveplate ---------------------------------------------------------------


def test_tir_is_uncapped():
    r = rig(TIR)
    assert not r.lock.limited()
    assert r.lock.move_waveplate(45) == 45
    r.laser.stop()
    r.monitor.poll_once()
    r.lock.home_waveplate()


def test_epi_refuses_target_over_cap_without_moving():
    r = rig(EPI)
    with pytest.raises(RuntimeError, match=r"18.00° would send 352 mW.*cap on the Epi.*4.1–15.9°"):
        r.lock.move_waveplate(18)
    assert moved(r.stage) == []


def test_epi_allows_target_within_cap():
    r = rig(EPI)
    assert r.lock.move_waveplate(14) == 14
    assert moved(r.stage) == [("move_to_position", 14.0)]


def test_epi_refuses_move_that_sweeps_through_a_maximum():
    r = rig(EPI)
    with pytest.raises(RuntimeError, match="sweeps through angles sending up to 4510 mW"):
        r.lock.move_waveplate(98)  # 98° is allowed, but 55° on the way is not
    assert moved(r.stage) == []


def test_epi_allows_move_that_only_lowers_power():
    r = rig(EPI, angle=30)  # 1.87 W: e.g. after the mirror was flipped by hand
    assert r.lock.move_waveplate(12) == 12


def test_cap_tracks_head_power():
    r = rig(EPI, setpoint=2.5)
    assert r.lock.move_waveplate(18) == 18  # 176 mW at 2.5 W
    r = rig(EPI, setpoint=0.2)
    assert r.lock.move_waveplate(45) == 45  # max 180 mW at 0.2 W: any angle


def test_home_requires_laser_off_and_shutter_closed():
    r = rig(TIR)  # laser ON, shutter closed
    with pytest.raises(RuntimeError, match=r"laser OFF and the shutter CLOSED \(now laser ON"):
        r.lock.home_waveplate()
    r.lock.open_shutter()
    with pytest.raises(RuntimeError, match="shutter OPEN"):
        r.lock.home_waveplate()
    assert "home" not in r.stage.calls
    r.laser.stop()  # also closes the shutter
    r.monitor.poll_once()
    r.lock.home_waveplate()
    assert "home" in r.stage.calls


def test_home_with_laser_off_is_allowed_even_on_epi_at_full_power():
    r = rig(EPI)  # 5 W setpoint: the sweep would exceed the cap if there were light
    r.laser.stop()
    r.monitor.poll_once()
    r.lock.home_waveplate()
    assert "home" in r.stage.calls


def test_home_uses_fresh_laser_reads_not_the_cached_sample():
    r = rig(TIR)
    r.laser.stop()
    r.monitor.poll_once()  # cache: laser off
    r.laser.start()  # turned on again since the last poll
    with pytest.raises(RuntimeError, match="now laser ON"):
        r.lock.home_waveplate()


def test_direct_home_bypassing_interlock_is_still_cap_guarded():
    r = rig(EPI)
    with pytest.raises(RuntimeError, match="homing sweeps"):
        r.hwp.home()
    assert "home" not in r.stage.calls


def test_epi_requires_homed_waveplate():
    r = rig(EPI, homed=False)
    with pytest.raises(RuntimeError, match="not homed"):
        r.lock.move_waveplate(12)


def test_unknown_or_disconnected_mirror_counts_as_epi():
    r = rig(flipper=False)
    assert r.lock.limited()
    with pytest.raises(RuntimeError, match="unconfirmed"):
        r.lock.move_waveplate(45)
    r = rig(TIR)
    r.flipper.position = 0  # in transit / unreadable
    r.beam.poll_once()
    assert r.lock.limited()


def test_stale_laser_reading_assumes_power_ceiling(monkeypatch):
    r = rig(EPI, setpoint=0.2)
    monkeypatch.setattr(r.monitor, "snapshot", lambda: {"history": [], "age_s": None,
                                                        "interval_s": 1.0})
    assert r.lock.head_power_w() == 5.0
    with pytest.raises(RuntimeError, match="would send"):
        r.lock.move_waveplate(45)


def test_uncalibrated_blocks_epi():
    r = rig(EPI, calibration=HwpCalibration())
    with pytest.raises(RuntimeError, match="measured HWP calibration"):
        r.lock.move_waveplate(12)
    r = rig(TIR, calibration=HwpCalibration())
    r.lock.move_waveplate(45)  # TIR unaffected
    with pytest.raises(RuntimeError, match="measured HWP calibration"):
        r.lock.set_path("Epifluorescence")
    assert r.flipper.moves == []


# --- beam path ---------------------------------------------------------------


def test_switch_to_epi_refused_over_cap_and_mirror_stays():
    r = rig(TIR, angle=45)
    with pytest.raises(RuntimeError, match=r"45.00° sends 3984 mW.*Move it into an allowed"):
        r.lock.set_path("Epifluorescence")
    assert r.flipper.moves == [] and r.beam.snapshot()["path"] == "TIR"
    assert r.beam.snapshot()["busy"] is None


def test_switch_to_epi_within_cap_and_back_to_tir():
    r = rig(TIR, angle=12.5)
    r.lock.set_path("Epifluorescence")
    assert r.flipper.moves == [EPI] and r.lock.limited()
    r.stage.position_du = 45000  # TIR is always allowed, whatever the angle
    r.lock.set_path("TIR")
    assert r.flipper.moves == [EPI, TIR] and not r.lock.limited()


def test_switch_reports_mirror_that_did_not_arrive():
    r = rig(TIR)
    r.flipper.move_to_position = lambda position: None
    with pytest.raises(RuntimeError, match="reports TIR after switching"):
        r.lock.set_path("Epifluorescence")


def test_invalid_positions_and_paths():
    with pytest.raises(ValueError):
        BeamPath(None, {"A": 1, "B": 1})
    r = rig(TIR)
    with pytest.raises(ValueError, match="unknown beam path"):
        r.lock.set_path("Brightfield")


def test_mirror_switch_requires_shutter_closed_but_laser_may_be_on():
    r = rig(TIR, angle=12.5)
    r.lock.open_shutter()
    with pytest.raises(RuntimeError, match="close the shutter before moving the flip mirror"):
        r.lock.set_path("Epifluorescence")
    assert r.flipper.moves == []
    r.laser.set_shutter(open=False)
    assert r.laser.status()["laser_state"] == 1  # still on
    r.lock.set_path("Epifluorescence")
    assert r.flipper.moves == [EPI]


def test_disconnected_mirror_cannot_switch():
    r = rig(flipper=False)
    with pytest.raises(RuntimeError, match="not connected"):
        r.lock.set_path("TIR")


# --- setpoint ----------------------------------------------------------------


def test_epi_setpoint_checked_against_current_angle():
    r = rig(TIR, angle=18, setpoint=1.0)  # 70 mW
    r.lock.set_path("Epifluorescence")
    with pytest.raises(RuntimeError, match=r"5.000 W .* 352 mW.*Highest setpoint at this angle: 2.84"):
        r.lock.set_power_w(5.0)
    assert r.laser.status()["set_power_w"] == 1.0
    r.lock.set_power_w(2.5)  # 176 mW
    assert r.laser.status()["set_power_w"] == 2.5
    r.lock.set_power_w(0.5)  # lowering is always allowed
    assert r.monitor.snapshot()["history"][-1]["status"]["set_power_w"] == 0.5


def test_lowering_setpoint_allowed_even_uncalibrated():
    r = rig(EPI, calibration=HwpCalibration())
    r.lock.set_power_w(1.0)
    with pytest.raises(RuntimeError, match="measured HWP calibration"):
        r.lock.set_power_w(2.0)


def test_tir_setpoint_uncapped():
    r = rig(TIR, angle=45, setpoint=1.0)
    r.lock.set_power_w(5.0)
    assert r.laser.status()["set_power_w"] == 5.0


# --- backstop ----------------------------------------------------------------


def test_mirror_flipped_by_hand_closes_shutter_and_blocks_reopen():
    r = rig(TIR, angle=45)
    r.lock.open_shutter()
    assert r.laser.status()["shutter_open"]
    assert r.lock.enforce() is None

    r.flipper.position = EPI  # someone pressed the flipper's button
    r.beam.poll_once()
    alarm = r.lock.enforce()
    assert "45.00° sending 3984 mW" in alarm and "closed automatically" in alarm
    assert not r.laser.status()["shutter_open"]
    with pytest.raises(RuntimeError, match="Refused"):
        r.lock.open_shutter()
    assert "closed automatically" in r.lock.enforce()  # alarm persists, no reopen

    r.lock.move_waveplate(12)  # lowering move is allowed
    r.hwp.poll_once()
    assert r.lock.enforce() is None and r.lock.state()["alarm"] is None
    r.lock.open_shutter()
    assert r.laser.status()["shutter_open"]


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        ({"calibration": HwpCalibration()}, "without a measured HWP calibration"),
        ({"homed": False}, "not homed"),
    ],
)
def test_backstop_when_cap_unverifiable(kwargs, reason):
    r = rig(EPI, **kwargs)
    assert reason in r.lock.enforce()


def test_backstop_ignores_unconfirmed_mirror():
    r = rig(flipper=False, angle=45)
    assert r.lock.enforce() is None


def test_backstop_reports_failed_close(monkeypatch):
    r = rig(EPI, angle=45)
    r.laser.set_shutter(open=True)
    r.monitor.poll_once()

    def fail(*, open):
        raise OSError("port closed")

    monkeypatch.setattr(r.laser, "set_shutter", fail)
    assert "AUTO-CLOSE FAILED (OSError: port closed)" in r.lock.enforce()


def test_beam_path_close_releases_flipper():
    r = rig(TIR)
    r.beam.close()
    assert r.flipper.closed and not r.beam.snapshot()["connected"]


# --- GUI ---------------------------------------------------------------------


def _gui(r):
    app = create_app(r.monitor, r.hwp, r.lock)
    return app, app.server.test_client()


def _refresh(client, app, shown=None):
    payload = _payload(
        app,
        "beam-path-tile",
        [{"id": "refresh", "property": "n_intervals", "value": 1}],
        "refresh.n_intervals",
        [{"id": "beam-path", "property": "value", "value": shown}],
    )
    response = client.post("/_dash-update-component", json=payload)
    assert response.status_code == 200
    return response.json["response"]


def _click(client, app, path):
    payload = _payload(
        app,
        "beam-path-result",
        [{"id": "beam-path", "property": "value", "value": path}],
        "beam-path.value",
    )
    response = client.post("/_dash-update-component", json=payload)
    if response.status_code == 204 or "beam-path-result" not in response.json["response"]:
        return None  # no_update
    return response.json["response"]["beam-path-result"]["children"]


def test_gui_shows_path_and_windows_and_syncs_radio():
    r = rig(EPI)
    app, client = _gui(r)
    assert client.get("/").status_code == 200
    data = _refresh(client, app)
    assert data["beam-path"]["value"] == "Epifluorescence"
    assert all(not o["disabled"] for o in data["beam-path"]["options"])
    assert data["beam-path-tile"]["children"]["props"]["children"] == "EPI"
    assert "4.1–15.9°" in data["beam-path-limit"]["children"]
    assert "Now ≈ 44 mW" in data["beam-path-limit"]["children"]
    assert "value" not in _refresh(client, app, shown="Epifluorescence")["beam-path"]


def test_gui_radio_switches_and_shows_refusal():
    r = rig(TIR, angle=45)
    app, client = _gui(r)
    result = _click(client, app, "Epifluorescence")
    assert "Refused" in result["props"]["children"]
    assert r.flipper.moves == []
    assert _refresh(client, app, shown="Epifluorescence")["beam-path"]["value"] == "TIR"
    assert _click(client, app, "TIR") is None  # radio re-synced to the mirror: no-op
    r.stage.position_du = 12500
    r.hwp.poll_once()
    assert _click(client, app, "Epifluorescence") == "Switched to Epifluorescence."
    assert r.flipper.moves == [EPI]


def test_gui_alarm_banner_and_locked_radio_when_disconnected():
    r = rig(EPI, angle=45)
    r.lock.enforce()
    app, client = _gui(r)
    data = _refresh(client, app)
    assert "INTERLOCK" in data["interlock-alarm"]["children"]
    assert data["interlock-alarm"]["style"]["border"] == "2px solid #ef4444"
    r = rig(flipper=False)
    app, client = _gui(r)
    data = _refresh(client, app)
    assert all(o["disabled"] for o in data["beam-path"]["options"])
    assert data["beam-path-tile"]["children"]["props"]["children"] == "NOT CONNECTED"


def test_gui_routes_hwp_setpoint_and_shutter_through_interlock():
    r = rig(EPI)
    app, client = _gui(r)

    def post(output, inputs, changed, state=()):
        payload = _payload(app, output, inputs, changed, list(state))
        return client.post("/_dash-update-component", json=payload).json["response"]

    hwp = post(
        "hwp-result",
        [{"id": "hwp-move", "property": "n_clicks", "value": 1},
         {"id": "hwp-home-confirm", "property": "submit_n_clicks", "value": 0}],
        "hwp-move.n_clicks",
        [{"id": "hwp-angle-input", "property": "value", "value": 45}],
    )
    assert "Refused" in hwp["hwp-result"]["children"] and moved(r.stage) == []

    r.stage.position_du = 18000
    r.hwp.poll_once()
    r.laser.set_power_w(1.0)
    r.monitor.poll_once()
    setpoint = post(
        "power-setpoint-result",
        [{"id": "apply-power-setpoint", "property": "n_clicks", "value": 1}],
        "apply-power-setpoint.n_clicks",
        [{"id": "power-setpoint-input", "property": "value", "value": 5.0}],
    )
    assert "Refused" in setpoint["power-setpoint-result"]["children"]

    r.stage.position_du = 45000
    r.hwp.poll_once()
    shutter = post(
        "control-result",
        [{"id": "laser-start-confirm", "property": "submit_n_clicks", "value": 0},
         {"id": "shutter-open", "property": "n_clicks", "value": 1},
         {"id": "shutter-close", "property": "n_clicks", "value": 0},
         {"id": "laser-stop-confirm", "property": "submit_n_clicks", "value": 0}],
        "shutter-open.n_clicks",
    )
    assert "Refused" in shutter["control-result"]["children"]
    assert not r.laser.status()["shutter_open"]


def test_interlock_must_share_the_gui_waveplate():
    r = rig(TIR)
    with pytest.raises(ValueError, match="same Waveplate"):
        create_app(r.monitor, Waveplate(None), r.lock)


# --- laser actions blocked during homing / mirror moves ----------------------


def _blocked_actions(r):
    """Every laser action the motion rules must refuse, as (name, call)."""
    return [
        ("setpoint", lambda: r.lock.set_power_w(1.0)),
        ("start", lambda: r.lock.start_laser(r.laser.start)),
        ("shutter", r.lock.open_shutter),
    ]


def test_setpoint_start_and_shutter_refused_while_homing():
    r = rig(TIR, setpoint=2.0)
    r.laser.stop()
    r.monitor.poll_once()
    r.stage.step_du = 1000  # 1 deg per read, so homing takes several reads
    r.stage.gate = Event()  # hold the homing mid-way
    homer = Thread(target=r.lock.home_waveplate)
    homer.start()
    try:
        assert r.stage.entered.wait(2)
        assert r.lock.motion_in_progress() == "the waveplate is homing"
        for name, action in _blocked_actions(r):
            with pytest.raises(RuntimeError, match="while the waveplate is homing"):
                action()
        r.laser.stop()  # stop / shutter close are never blocked (not gated)
        r.laser.set_shutter(open=False)
    finally:
        r.stage.gate.set()
        homer.join(5)
    assert r.lock.motion_in_progress() is None
    assert r.laser.status()["set_power_w"] == 2.0  # setpoint untouched
    r.lock.set_power_w(1.0)  # allowed again afterwards


def test_setpoint_start_and_shutter_refused_while_mirror_moves():
    r = rig(TIR, angle=12.5, setpoint=2.0)
    entered, release = Event(), Event()
    original = r.flipper.move_to_position

    def slow_move(position):
        entered.set()
        assert release.wait(5)
        return original(position)

    r.flipper.move_to_position = slow_move
    flipper = Thread(target=r.lock.set_path, args=("Epifluorescence",))
    flipper.start()
    try:
        assert entered.wait(2)
        assert r.lock.motion_in_progress() == "the flip mirror is moving"
        for name, action in _blocked_actions(r):
            with pytest.raises(RuntimeError, match="while the flip mirror is moving"):
                action()
    finally:
        release.set()
        flipper.join(5)
    assert r.flipper.moves == [EPI] and r.lock.motion_in_progress() is None


def test_gui_locks_laser_controls_during_motion_and_home_when_lit():
    r = rig(TIR, setpoint=2.0)  # laser ON, shutter closed
    app, client = _gui(r)

    def refresh(output):
        inputs = [{"id": "refresh", "property": "n_intervals", "value": 1}]
        payload = _payload(app, output, inputs, "refresh.n_intervals")
        return client.post("/_dash-update-component", json=payload).json["response"]

    data = refresh("motion-lock-note")
    assert data["laser-start"]["disabled"] is False and data["motion-lock-note"]["children"] == ""
    assert refresh("hwp-angle-detail")["hwp-home"]["disabled"] is True  # laser is on

    r.laser.stop()
    r.monitor.poll_once()
    assert refresh("hwp-angle-detail")["hwp-home"]["disabled"] is False

    r.stage.step_du, r.stage.gate = 1000, Event()
    homer = Thread(target=r.lock.home_waveplate)
    homer.start()
    try:
        assert r.stage.entered.wait(2)
        data = refresh("motion-lock-note")
        assert data["laser-start"]["disabled"] and data["shutter-open"]["disabled"]
        assert data["apply-power-setpoint"]["disabled"]
        assert "waveplate is homing" in data["motion-lock-note"]["children"]
    finally:
        r.stage.gate.set()
        homer.join(5)


def test_gui_locks_path_radio_while_shutter_open():
    r = rig(TIR, angle=12.5)
    r.lock.open_shutter()
    app, client = _gui(r)
    data = _refresh(client, app)
    assert all(o["disabled"] for o in data["beam-path"]["options"])
    assert "Close the shutter to switch paths" in data["beam-path-limit"]["children"]


# --- starting the laser on the limited path ----------------------------------


def test_start_on_epi_refused_after_homing_until_angle_is_within_cap():
    r = rig(EPI, setpoint=5.0)
    r.laser.stop()
    r.monitor.poll_once()
    r.lock.home_waveplate()  # allowed: laser off + shutter closed
    r.hwp.poll_once()
    assert r.hwp.snapshot()["angle_deg"] == 0.0  # T(0) = 0.9 sin^2(-20°) + 0.002 = 10.73%
    with pytest.raises(RuntimeError, match=r"can't start the laser on the Epi.*0.00°.*536 mW"):
        r.lock.start_laser(r.laser.start)
    assert r.laser.status()["laser_state"] == 0  # still off
    r.lock.move_waveplate(12)  # into the 4.1–15.9° window
    r.lock.start_laser(r.laser.start)
    assert r.laser.status()["laser_state"] == 1


def test_start_on_epi_allowed_at_low_setpoint_from_home():
    r = rig(EPI, setpoint=1.0)  # T(0) x 1 W = 107 mW, under the cap
    r.laser.stop()
    r.monitor.poll_once()
    r.lock.home_waveplate()
    r.lock.start_laser(r.laser.start)
    assert r.laser.status()["laser_state"] == 1


def test_start_on_tir_not_capped():
    r = rig(TIR, angle=45, setpoint=5.0)
    r.laser.stop()
    r.monitor.poll_once()
    r.lock.start_laser(r.laser.start)
    assert r.laser.status()["laser_state"] == 1


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"calibration": HwpCalibration()}, "needs a measured HWP calibration"),
        ({"homed": False}, "not homed"),
        ({"flipper": False, "angle": 45}, "unconfirmed.*can't start|can't start.*unconfirmed"),
    ],
)
def test_start_refused_when_epi_cap_cannot_be_verified(kwargs, match):
    r = rig(EPI if kwargs.get("flipper", True) else TIR, **kwargs)
    r.laser.stop()
    r.monitor.poll_once()
    with pytest.raises(RuntimeError, match=match):
        r.lock.start_laser(r.laser.start)
    assert r.laser.status()["laser_state"] == 0


def test_gui_start_refused_with_reason_on_epi_over_cap():
    r = rig(EPI, angle=45, setpoint=5.0)
    r.laser.stop()
    r.monitor.poll_once()
    app, client = _gui(r)
    payload = _payload(
        app,
        "control-result",
        [{"id": "laser-start-confirm", "property": "submit_n_clicks", "value": 1},
         {"id": "shutter-open", "property": "n_clicks", "value": 0},
         {"id": "shutter-close", "property": "n_clicks", "value": 0},
         {"id": "laser-stop-confirm", "property": "submit_n_clicks", "value": 0}],
        "laser-start-confirm.submit_n_clicks",
    )
    text = client.post("/_dash-update-component", json=payload).json["response"][
        "control-result"
    ]["children"]
    assert text.startswith("Refused: can't start the laser") and "allowed window" in text
    assert r.laser.status()["laser_state"] == 0
