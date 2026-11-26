"""The quit button: on a start prompt it is "I'm done"; anywhere else it is leaving the page."""
import json

import pytest

from temporal.app import web


class Client:
    host = "127.0.0.1"


class Req:
    headers, cookies, client = {}, {}, Client()


@pytest.fixture
def player(monkeypatch, tmp_path):
    monkeypatch.setattr(web, "LOCAL_ADMIN", "tester")
    monkeypatch.setattr(web, "DATA_DIR", tmp_path)
    data = web.open_session(web.Open(researcher=True), Req())
    _, app = web._sessions[data["token"]]
    yield data["token"], app, tmp_path / "tester" / "decisions.jsonl"
    if not app.closed:
        app.on_close()


def events(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def to_start_prompt(token, app):
    for _ in range(40):
        if app.view["screen"] == "decision" and app.view.get("node") == "start":
            return
        assert app.view["screen"] == "question", app.view
        web.answer(web.Answer(token=token, seq=app.seq, raw=str(app.answer), rt=2.0))
    raise AssertionError("never reached a start prompt")


def test_quit_on_a_start_prompt_is_im_done(player):
    token, app, path = player
    to_start_prompt(token, app)
    out = web.quit_session(web.Timed(token=token, seq=app.seq, rt=1.25))
    assert out["view"]["screen"] == "closed" and not out["view"].get("abandoned")
    last = [e for e in events(path) if e["node"] == "start"][-1]
    assert last["GO"] == 0 and last["RT"] == pytest.approx(1.25)
    assert not any(e["node"] == "abandon" for e in events(path))


def test_quit_on_a_question_is_giving_up_on_it(player):
    token, app, path = player
    assert app.view["screen"] == "question"
    question = app.problem[0]
    out = web.quit_session(web.Timed(token=token, seq=app.seq, rt=3.5))
    assert out["view"]["screen"] == "closed" and out["view"]["abandoned"]
    last = events(path)[-1]
    assert last["node"] == "abandon" and last["via"] == "quit button"
    assert last["screen"] == "question" and last["question"] == question
    assert last["skipped"] and last["left"] and last["rt"] == pytest.approx(3.5)


def test_quit_needs_the_screen_on_display(player):
    token, app, _ = player
    with pytest.raises(web.HTTPException):
        web.quit_session(web.Timed(token=token, seq=app.seq - 1, rt=1.0))
