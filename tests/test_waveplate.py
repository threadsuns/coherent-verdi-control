"""TEST-011: half-waveplate (K10CR2) GUI integration against a fake stage."""

from threading import Event, Thread

import pytest

from coherent_verdi import SimulatedVerdi
from coherent_verdi.gui import Monitor, Waveplate, create_app
from coherent_verdi.hwp_calibration import (
    EnclosurePowerModel,
    HwpCalibration,
    HwpPowerCalibration,
    SetpointFit,
)


class FakeStage:
    """Mimics the K10CR2 methods the GUI uses; never loads thorlabs_kinesis.

    Motion advances `step_deg` per position read, so tests can observe progress.
    With `gate` set, the `hold_at_read`-th motion read blocks until the gate opens.
    """

    HOMING_STATUS_BIT = 0x00000200
    HOMED_STATUS_BIT = 0x00000400
    DU_PER_DEG = 1000

    def __init__(self, homed=True, step_deg=30.0, hold_at_read=2):
        self.position_du = 12500
        self.target_du = None
        self.step_du = int(step_deg * self.DU_PER_DEG)
        self.status_bits = self.HOMED_STATUS_BIT if homed else 0
        self.calls = []
        self.gate = None
        self.hold_at_read = hold_at_read
        self.motion_reads = 0
        self.entered = Event()
        self.closed = False

    def deg_to_device_units(self, angle_deg):
        return round(angle_deg * self.DU_PER_DEG)

    def device_units_to_deg(self, device_units):
        return device_units / self.DU_PER_DEG

    def get_position(self):
        self.calls.append("get_position")
        return self.device_units_to_deg(self.position_du)

    def get_position_device_units(self):
        self.calls.append("get_position_device_units")
        if self.target_du is not None:
            self.motion_reads += 1
            if self.gate is not None and self.motion_reads == self.hold_at_read:
                self.entered.set()
                assert self.gate.wait(5)
            delta = self.target_du - self.position_du
            self.position_du += max(-self.step_du, min(self.step_du, delta))
            if self.position_du == self.target_du:
                self.target_du = None
                if self.status_bits & self.HOMING_STATUS_BIT:
                    self.status_bits = self.HOMED_STATUS_BIT
        return self.position_du

    def get_status_bits(self):
        self.calls.append("get_status_bits")
        return self.status_bits

    def move_to_position(self, angle_deg, wait=True):
        assert wait is False, "GUI must not block inside the driver's wait loop"
        self.calls.append(("move_to_position", angle_deg))
        self.target_du = self.deg_to_device_units(angle_deg)
        return self.get_position()

    def home(self, wait=True):
        assert wait is False, "GUI must not block inside the driver's wait loop"
        self.calls.append("home")
        self.status_bits = self.HOMING_STATUS_BIT
        self.target_du = 0
        return 0

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def fast_progress(monkeypatch):
    monkeypatch.setattr(Waveplate, "PROGRESS_POLL_S", 0.0)


def _payload(app, output_id, inputs, changed, state=()):
    key = next(k for k in app.callback_map if output_id in k)
    return {
        "output": key,
        "outputs": [
            {"id": o.component_id, "property": o.component_property}
            for o in app.callback_map[key]["output"]
        ]
        if key.startswith("..")
        else {
            "id": app.callback_map[key]["output"].component_id,
            "property": app.callback_map[key]["output"].component_property,
        },
        "inputs": list(inputs),
        "changedPropIds": [changed],
        "state": list(state),
    }


def _app(waveplate):
    sim = SimulatedVerdi(model="V5")
    sim.connect()
    service = Monitor(sim)
    service.poll_once()
    return create_app(service, waveplate)


def _refresh(client, app):
    inputs = [{"id": "refresh", "property": "n_intervals", "value": 1}]
    payload = _payload(app, "hwp-angle-detail", inputs, "refresh.n_intervals")
    response = client.post("/_dash-update-component", json=payload)
    assert response.status_code == 200
    return response.json["response"]


def _action(client, app, trigger, angle=None):
    inputs = [
        {"id": "hwp-move", "property": "n_clicks", "value": 1 if trigger == "move" else 0},
        {
            "id": "hwp-home-confirm",
            "property": "submit_n_clicks",
            "value": 1 if trigger == "home" else 0,
        },
    ]
    payload = _payload(
        app,
        "hwp-result",
        inputs,
        "hwp-move.n_clicks" if trigger == "move" else "hwp-home-confirm.submit_n_clicks",
        [{"id": "hwp-angle-input", "property": "value", "value": angle}],
    )
    response = client.post("/_dash-update-component", json=payload)
    assert response.status_code == 200
    return response.json["response"]["hwp-result"]["children"]


def test_not_connected_is_visible_and_locks_controls_without_failing_gui():
    app = _app(Waveplate(None, connect_error="ISC_Open failed with error code 2"))
    client = app.server.test_client()
    assert client.get("/").status_code == 200
    data = _refresh(client, app)
    assert data["hwp-angle"]["children"]["props"]["children"] == "NOT CONNECTED"
    assert "ISC_Open failed" in data["hwp-angle-detail"]["children"]
    assert data["hwp-move"]["disabled"] is True
    assert data["hwp-home"]["disabled"] is True
    assert "not connected" in _action(client, app, "move", 45)


def test_app_without_waveplate_defaults_to_not_connected():
    app = _app(None)
    data = _refresh(app.server.test_client(), app)
    assert data["hwp-angle"]["children"]["props"]["children"] == "NOT CONNECTED"


def test_poll_reads_angle_and_homed_state():
    stage = FakeStage(homed=False)
    hwp = Waveplate(stage)
    assert hwp.snapshot()["angle_deg"] is None  # no I/O until the caller polls
    assert stage.calls == []
    hwp.poll_once()
    snap = hwp.snapshot()
    assert snap["angle_deg"] == 12.5 and snap["homed"] is False and snap["error"] is None
    app = _app(hwp)
    data = _refresh(app.server.test_client(), app)
    assert data["hwp-angle"]["children"][0] == "12.50"
    assert "NOT HOMED" in data["hwp-angle-detail"]["children"]["props"]["children"]
    assert data["hwp-move"]["disabled"] is False


def test_read_error_is_reported_not_raised():
    stage = FakeStage()

    def fail():
        raise RuntimeError("ISC_RequestPosition failed with error code 4")

    stage.get_position = fail
    hwp = Waveplate(stage)
    hwp.poll_once()
    assert "error code 4" in hwp.snapshot()["error"]


@pytest.mark.parametrize("angle", [None, "45", True, -0.01, 360.01, float("nan"), float("inf")])
def test_invalid_angles_rejected_before_any_stage_command(angle):
    stage = FakeStage()
    hwp = Waveplate(stage)
    with pytest.raises(ValueError):
        hwp.move_to(angle)
    assert stage.calls == []


@pytest.mark.parametrize("angle", [0, 45, 359.5, 360])
def test_move_calls_driver_and_updates_angle(angle):
    stage = FakeStage()
    app = _app(Waveplate(stage))
    client = app.server.test_client()
    assert "completed" in _action(client, app, "move", angle)
    assert ("move_to_position", float(angle)) in stage.calls
    assert _refresh(client, app)["hwp-angle"]["children"][0] == f"{angle:.2f}"


def test_out_of_range_click_reports_rejection():
    stage = FakeStage()
    app = _app(Waveplate(stage))
    result = _action(app.server.test_client(), app, "move", 400)
    assert result.startswith("Rejected") and "[0, 360" in result
    assert stage.calls == []


def test_home_calls_driver_home():
    stage = FakeStage(homed=False)
    app = _app(Waveplate(stage))
    client = app.server.test_client()
    assert _action(client, app, "home") == "Homing completed."
    assert "home" in stage.calls
    assert _refresh(client, app)["hwp-angle-detail"]["children"] == "Homed · K10CR2 rotator"


def test_driver_failure_is_reported_and_unlocks():
    stage = FakeStage()

    def refuse(angle_deg, wait=True):
        raise RuntimeError("K10CR2 reports that it must be homed before motion.")

    stage.move_to_position = refuse
    hwp = Waveplate(stage)
    app = _app(hwp)
    client = app.server.test_client()
    assert "must be homed" in _action(client, app, "move", 10)
    assert hwp.snapshot()["busy"] is None
    assert _refresh(client, app)["hwp-move"]["disabled"] is False


def test_controls_locked_and_live_angle_shown_while_moving():
    stage = FakeStage(step_deg=30.0, hold_at_read=3)
    stage.gate = Event()
    hwp = Waveplate(stage)
    app = _app(hwp)
    client = app.server.test_client()
    results = []
    mover = Thread(target=lambda: results.append(hwp.move_to(90)))
    mover.start()
    try:
        assert stage.entered.wait(2)
        data = _refresh(client, app)
        # Two progress reads published (12.5 -> 42.5 -> 72.5) before the held third read.
        moving = data["hwp-angle"]["children"]["props"]
        assert moving["style"] == {"color": "#facc15"}  # yellow while in motion
        assert moving["children"][0] == "72.50"
        assert data["hwp-move"]["disabled"] is True
        assert data["hwp-home"]["disabled"] is True
        assert "moving to 90.00°" in data["hwp-angle-detail"]["children"]["props"]["children"]
        assert "busy" in _action(client, app, "move", 10)
        assert "busy" in _action(client, app, "home")
        reads = stage.calls.count("get_position")
        hwp.poll_once()  # poller must not touch the stage mid-move
        assert stage.calls.count("get_position") == reads
    finally:
        stage.gate.set()
        mover.join(5)
    assert results == [90.0]
    assert ("move_to_position", 10.0) not in stage.calls and "home" not in stage.calls
    data = _refresh(client, app)
    assert data["hwp-angle"]["children"][0] == "90.00"  # plain (default white) when idle
    assert data["hwp-move"]["disabled"] is False


def test_live_angle_and_homed_state_while_homing():
    stage = FakeStage(homed=False, step_deg=5.0, hold_at_read=2)
    stage.gate = Event()
    hwp = Waveplate(stage)
    mover = Thread(target=hwp.home)
    mover.start()
    try:
        assert stage.entered.wait(2)
        snap = hwp.snapshot()
        assert snap["busy"] == "homing" and snap["angle_deg"] == 7.5  # 12.5 -> 7.5
    finally:
        stage.gate.set()
        mover.join(5)
    snap = hwp.snapshot()
    assert snap["busy"] is None and snap["angle_deg"] == 0.0 and snap["homed"] is True


def test_motion_timeout_is_reported_and_unlocks(monkeypatch):
    monkeypatch.setattr(Waveplate, "MOVE_TIMEOUT_S", 0.05)
    stage = FakeStage(step_deg=0.0)  # commanded but never arrives
    hwp = Waveplate(stage)
    app = _app(hwp)
    client = app.server.test_client()
    result = _action(client, app, "move", 45)
    assert result.startswith("Rejected") and "did not finish moving within" in result
    assert hwp.snapshot()["busy"] is None
    assert _refresh(client, app)["hwp-move"]["disabled"] is False


MODEL = EnclosurePowerModel(
    HwpPowerCalibration(
        offset_deg=10.0,
        setpoints=(
            SetpointFit(1.0, 0.93, 0.001, {"points": 361}),
            SetpointFit(3.0, 0.95, 0.0005, {"points": 361}),
        ),
    ),
    aom_transmission=0.8,
    spatial_filter_transmission=0.9,
)


def _enclosure_app(monkeypatch, setpoint_w, model=MODEL, stage=None):
    sim = SimulatedVerdi(model="V5")
    sim.connect()
    status = sim.status()
    # Measured power deliberately different: the calculator must use the setpoint.
    monkeypatch.setattr(sim, "status", lambda: status | {"set_power_w": setpoint_w,
                                                         "power_w": 99.0})
    service = Monitor(sim)
    service.poll_once()
    hwp = Waveplate(stage)
    if stage is not None:
        hwp.poll_once()
    return create_app(service, hwp, power_model=model)


def _calculate(app, value):
    payload = _payload(
        app,
        "enclosure-power-result",
        [{"id": "apply-enclosure-power", "property": "n_clicks", "value": 1}],
        "apply-enclosure-power.n_clicks",
        [{"id": "enclosure-power-input", "property": "value", "value": value}],
    )
    response = app.server.test_client().post("/_dash-update-component", json=payload)
    data = response.json.get("response", {}) if response.status_code == 200 else {}
    return (
        data.get("enclosure-power-result", {}).get("children"),
        data.get("hwp-angle-input", {}).get("value"),
    )


def _enclosure_max(app):
    inputs = [{"id": "refresh", "property": "n_intervals", "value": 1}]
    payload = _payload(app, "enclosure-max", inputs, "refresh.n_intervals")
    return app.server.test_client().post("/_dash-update-component", json=payload).json[
        "response"
    ]["enclosure-max"]["children"]


def test_enclosure_calculator_uses_setpoint_model_and_fills_target_box(monkeypatch):
    stage = FakeStage()  # at 12.5 deg
    app = _enclosure_app(monkeypatch, 3.0, stage=stage)
    text, angle = _calculate(app, 1.2)
    expected = MODEL.angle_for_output(1.2, 3.0, near_deg=12.5)
    assert angle == round(expected, 3)
    assert MODEL.output_w(expected, 3.0) == pytest.approx(1.2)
    assert f"HWP angle {expected:.2f}°" in text and "calibrated at 3 W" in text
    assert "AOM 80%" in text and "spatial filter 90%" in text and "click Move" in text
    assert not any(isinstance(c, tuple) for c in stage.calls)  # calculation only, no move


def test_enclosure_max_shows_percent_and_watts_for_setpoint(monkeypatch):
    app = _enclosure_app(monkeypatch, 3.0)
    text = _enclosure_max(app)
    fraction = 0.9505 * 0.8 * 0.9
    assert f"max {fraction:.2%} = {3 * fraction:.3f} W" in text
    assert "calibrated at 3 W" in text
    app = _enclosure_app(monkeypatch, 2.0)
    assert "interpolated between 1 W and 3 W" in _enclosure_max(app)


def test_enclosure_request_above_max_is_rejected_with_the_limit(monkeypatch):
    app = _enclosure_app(monkeypatch, 3.0)
    text, angle = _calculate(app, 2.5)  # max is 3 x 0.9505 x 0.72 = 2.053 W
    assert text.startswith("Rejected") and "max 68.44% of setpoint" in text
    assert angle is None  # box left unchanged


def test_enclosure_calculator_without_calibration(monkeypatch):
    app = _enclosure_app(monkeypatch, 3.0, model=None)
    assert "No HWP calibration loaded" in _enclosure_max(app)
    text, angle = _calculate(app, 1.0)
    assert "No HWP calibration loaded" in text and angle is None


def test_close_waits_for_motion_then_releases_stage():
    stage = FakeStage(step_deg=5.0)
    stage.gate = Event()
    hwp = Waveplate(stage)
    mover = Thread(target=hwp.home)
    mover.start()
    assert stage.entered.wait(2)
    closer = Thread(target=hwp.close)
    closer.start()
    closer.join(0.3)
    assert closer.is_alive() and not stage.closed  # still waiting on the home
    stage.gate.set()
    mover.join(5)
    closer.join(5)
    assert stage.closed
    snap = hwp.snapshot()
    assert snap["connected"] is False
    with pytest.raises(RuntimeError, match="not connected"):
        hwp.move_to(10)
