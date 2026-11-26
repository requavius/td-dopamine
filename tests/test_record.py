"""The Data view: a researcher's own record, human-readable, and read without writing."""
import pytest

from temporal.app import record, web


class Client:
    host = "127.0.0.1"


class Req:
    headers, cookies, client = {}, {}, Client()


@pytest.fixture
def played(monkeypatch, tmp_path):
    monkeypatch.setattr(web, "LOCAL_ADMIN", "tester")
    monkeypatch.setattr(web, "DATA_DIR", tmp_path)
    data = web.open_session(web.Open(researcher=True), Req())
    token = data["token"]
    _, app = web._sessions[token]
    first = app.problem[0]
    web.answer(web.Answer(token=token, seq=app.seq, raw=str(app.answer), rt=2.5))
    web.skip(web.Timed(token=token, seq=app.seq, rt=4.0))
    web.quit_session(web.Timed(token=token, seq=app.seq, rt=1.0))
    return tmp_path / "tester" / "decisions.jsonl", first


def test_the_record_reads_as_plain_events(played):
    path, first = played
    out = web.data(Req())
    s = out["summary"]
    assert s["sessions"] == 1 and s["sets"] == 1 and s["questions"] == 3
    assert s["accuracy"] == 1.0 and s["skips"] == 2  # a skip, then quitting on a question
    events = [r["event"] for r in out["rows"]][::-1]
    assert events[:3] == ["First launch", "Set started", "Consent"] and events[3] == "Answered"
    assert "Skipped" in events and events[-1] == "Left"
    answered = next(r for r in out["rows"] if r["event"] == "Answered")
    assert answered["detail"].startswith(f"{first} = ") and "(correct)" in answered["detail"]
    assert out["sessions"][0]["ended"] == "quit button"


def test_reading_it_writes_nothing(played):
    path, _ = played
    before = path.read_bytes()
    web.data(Req())
    web.data_csv(Req())
    web.data_jsonl(Req())
    assert path.read_bytes() == before


def test_csv_has_a_row_per_readable_event(played):
    path, _ = played
    lines = record.to_csv(record.load(path)).strip().splitlines()
    assert lines[0] == "time,session,set,event,detail,seconds"
    assert len(lines) - 1 == len(record.rows(record.load(path)))


def test_strangers_get_nothing(monkeypatch, played):
    monkeypatch.setattr(web, "LOCAL_ADMIN", "")
    with pytest.raises(web.HTTPException):
        web.data(Req())
