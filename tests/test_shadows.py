"""The app's shadow learners: the one at the app's γ is the session's own learner."""
import random

import numpy as np
import pytest

from temporal.app import web
from temporal.app.shadows import Shadows, parts_by_g
from temporal.model.accumulator import snap_value
from temporal.planning import G_FINE

G = 0.9  # the session's own γ (UserParams' default)


class Client:
    host = "127.0.0.1"


class Req:
    headers, cookies, client = {}, {}, Client()


def play(token, app, steps, rng):
    for _ in range(steps):
        if app.closed:
            return
        v = app.view
        if v["screen"] == "question":
            r = rng.random()
            if r < 0.15:
                web.skip(web.Timed(token=token, seq=app.seq, rt=rng.uniform(1, 9)))
            else:
                raw = str(app.answer) if r < 0.65 else "0"
                web.answer(web.Answer(token=token, seq=app.seq, raw=raw, rt=rng.uniform(1, 9)))
        elif v["screen"] == "decision":
            go = 1 if v.get("node") == "start" else rng.choice([0, 1])
            web.decide(web.Decide(token=token, seq=app.seq, go=go, rt=rng.uniform(0.3, 4)))
        elif v["screen"] == "summary":
            web.continue_(web.Timed(token=token, seq=app.seq, rt=1.0))


@pytest.fixture
def session(monkeypatch, tmp_path):
    monkeypatch.setattr(web, "LOCAL_ADMIN", "tester")
    monkeypatch.setattr(web, "DATA_DIR", tmp_path)
    data = web.open_session(web.Open(researcher=True), Req())
    _, app = web._sessions[data["token"]]
    yield data["token"], app
    if not app.closed:
        app.on_close()


def check_matches(app):
    own = app.shadows.learners[G]
    assert np.array_equal(own["theta"], app.state.theta)
    assert own["slot"] == pytest.approx(app.state.slot_delta, abs=1e-12)
    assert own["set"] == pytest.approx(app.state.last_set_delta, abs=1e-12)
    i = G_FINE.index(G)
    recs = app.state.initiation_passages + app.state.first_passage
    assert recs
    for r in recs:
        assert snap_value(sum(r["parts_by_g"][i])) == pytest.approx(r["value"]), r["node"]


def test_the_shadow_at_the_apps_gamma_is_the_session(session):
    token, app = session
    rng = random.Random(4)
    # Feedback shown, redo prompts mid-set; then hidden, with redos offered after the score.
    play(token, app, 120, rng)
    web.settings(web.Settings(token=token, settings={"feedback": False, "end_redos": True,
                                                       "show_choice": True}))
    play(token, app, 160, rng)
    starts = [r for r in app.state.initiation_passages]
    redos = [r for r in app.state.first_passage]
    assert len(starts) >= 5 and len(redos) >= 5 and any(r.get("end") for r in redos)
    check_matches(app)


def test_other_gammas_differ_and_survive_a_restart(session):
    token, app = session
    play(token, app, 150, random.Random(9))
    saved = app.shadows.to_dict()
    back = Shadows.from_dict(saved, app.state.theta)
    for g in (0.5, 0.75, 0.99):
        assert np.array_equal(back.learners[g]["theta"], app.shadows.learners[g]["theta"])
    assert not np.array_equal(app.shadows.learners[0.5]["theta"], app.state.theta)


def test_records_without_parts_are_flat_in_gamma():
    flat = parts_by_g({"value": 1.25})
    assert set(flat) == set(G_FINE) and all(v == (1.25, 0.0) for v in flat.values())
