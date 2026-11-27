"""The app's controller plans in its worker from the session's shadow learners."""
import json
import random
import time

import pytest

from temporal.app import web
from temporal.planning import AppController

from test_shadows import Req, play


@pytest.fixture
def session(monkeypatch, tmp_path):
    monkeypatch.setattr(web, "LOCAL_ADMIN", "tester")
    monkeypatch.setattr(web, "DATA_DIR", tmp_path)
    data = web.open_session(web.Open(researcher=True), Req())
    _, app = web._sessions[data["token"]]
    yield data["token"], app, tmp_path / "tester" / "decisions.jsonl"
    if not app.closed:
        app.on_close()


def test_a_plan_runs_and_reports_the_six_parameters(session):
    token, app, path = session
    web.settings(web.Settings(token=token, settings={"controller": True}))
    rng = random.Random(2)
    deadline = time.time() + 240
    while time.time() < deadline:
        with open(path) as fh:
            plans = [e for e in map(json.loads, fh) if e.get("node") == "controller"]
        if plans:
            break
        with app.root.lock:
            play(token, app, 3, rng)
        time.sleep(0.05)
    assert plans, "no plan was logged"
    e = plans[-1]
    assert isinstance(app.controller, AppController)
    for name in ("f", "k", "g", "bound", "t0", "lam"):
        assert e[name] is not None, name
    assert len(e["sds"]) == 6
    assert "6 parameters" in e["reason"]
