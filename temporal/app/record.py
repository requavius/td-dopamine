"""A person's record (decisions.jsonl) in human-readable form, for the dashboard's Data view.

Read-only: nothing here writes to the record or opens a session, so looking at the data
never changes it. `summary` gives the totals, `sessions` one row per session, and `rows`
one plain-language row per event, which is also what the CSV export holds.
"""
import csv
import io
import json
import statistics
import time
from pathlib import Path


def load(path):
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue  # a line cut off by a crash; the rest of the record still reads
    return out


def _when(t):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)) if t else ""


def _secs(x):
    return None if x is None else round(float(x), 3)


def _away(s):
    if s is None:
        return "first session"
    for unit, size in (("d", 86400), ("h", 3600), ("min", 60)):
        if s >= size:
            return f"after {s / size:.1f} {unit} away"
    return f"after {s:.0f} s away"


def _left(e):
    if e.get("unlogged"):
        return "not logged (crash or server restart)"
    if e.get("via") == "quit button":
        return "quit button"
    if e.get("via") == "process exit":
        return "app process exited"
    return "closed the window"


# One event as (what, detail, rt): None for bookkeeping events nobody needs to read.
def describe(e):
    n = e.get("node")
    q = e.get("question")
    tags = "".join(f" ({t})" for t, on in (("review", e.get("review")), ("redo", e.get("redo"))) if on)
    if n == "answer":
        ok = "correct" if e.get("correct") else f"incorrect, answer {e.get('answer')}"
        return "Answered", f"{q} = {e.get('given')} ({ok}){tags}", e.get("rt")
    if n == "skip":
        return "Skipped", f"{q}{tags}", e.get("rt")
    if n == "start":
        choice = {1: "started the next set", 0: "stopped (I'm done)"}.get(e.get("GO"), "no response")
        return "Start decision", f"{choice}; V {e.get('value')}, C {e.get('cost')}", e.get("RT")
    if n == "stage":
        choice = {1: "redid the miss", 0: "moved on"}.get(e.get("GO"), "deadline passed, moved on")
        return "Redo decision", f"{choice}; V {e.get('value')}, C {e.get('cost')}", e.get("RT")
    if n == "set_start":
        parts = [f"target {e['target']}" if e.get("target") is not None else "",
                 f"{e['stages']} questions" if e.get("stages") else "",
                 "feedback on" if e.get("feedback") else "feedback off",
                 "controller on" if e.get("controller") else "controller off"]
        parts = [p for p in parts if p]
        return "Set started", ", ".join(parts), None
    if n == "set_end":
        if e.get("abandoned"):
            return "Set ended", "abandoned", None
        share = e.get("passed")  # the share of the set's questions answered right
        return "Set ended", f"{100 * share:.0f}% correct" if isinstance(share, (int, float)) else "", None
    if n == "score":
        shown = "shown" if e.get("show_score") else "hidden"
        return "End of set", f"{e.get('passed')} of {e.get('stage_amt')} correct, {e.get('points', 0):.2f} points (score {shown})", None
    if n == "controller":
        what = ", ".join(f"{k} {e[k]:.2f}" for k in ("f", "k", "lam") if isinstance(e.get(k), (int, float)))
        return "Controller update", f"{what}; {e.get('reason', '')}".strip("; "), None
    if n == "abandon":
        screen = {"question": f"on question {q}", "start": "at a start prompt", "redo": "at a redo prompt",
                  "summary": "at the end-of-set summary"}.get(e.get("screen"), f"on {e.get('screen') or 'an unknown screen'}")
        return "Left", f"{_left(e)}, {screen}", e.get("rt") if e.get("screen") == "question" else e.get("prompt_seconds")
    if n == "return":
        return "Session opened", _away(e.get("gap_seconds")), None
    if n == "consent":
        return "Consent", "agreed" if e.get("consented") else "researcher session", None
    if n == "retired":
        return "Question retired", f"{e.get('question')} stops coming back", None
    if n in ("first_launch", "rebuilt", "controller_reset"):
        return {"first_launch": "First launch", "rebuilt": "Record replayed under new rules",
                "controller_reset": "Controller reset"}[n], "", None
    return None


def rows(events):
    out = []
    for e in events:
        d = describe(e)
        if d is None:
            continue
        what, detail, rt = d
        out.append({"time": _when(e.get("time")), "t": e.get("time"), "session": e.get("session"),
                    "set": e.get("set"), "event": what, "detail": detail, "rt": _secs(rt)})
    return out


def _median(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 2) if xs else None


def sessions(events):
    by = {}
    for e in events:
        s = e.get("session")
        if s is None:
            continue
        by.setdefault(s, []).append(e)
    out = []
    for s, ev in sorted(by.items()):
        ts = [e["time"] for e in ev if e.get("time")]
        answers = [e for e in ev if e.get("node") == "answer"]
        skips = [e for e in ev if e.get("node") == "skip"
                 or (e.get("node") == "abandon" and e.get("screen") == "question")]
        starts = [e for e in ev if e.get("node") == "start"]
        redos = [e for e in ev if e.get("node") == "stage"]
        stop = next((e for e in starts if e.get("GO") == 0), None)
        left = next((e for e in ev if e.get("node") == "abandon"), None)
        ended = "stopped (I'm done)" if stop else _left(left) if left else "open or unrecorded"
        out.append({
            "session": s, "start": _when(min(ts)) if ts else "", "t": min(ts) if ts else None,
            "minutes": round((max(ts) - min(ts)) / 60, 1) if ts else None,
            "sets": sum(e.get("node") == "set_start" for e in ev),
            "questions": len(answers) + len(skips),
            "correct": sum(bool(e.get("correct")) for e in answers),
            "skips": len(skips),
            "starts": len(starts), "redos_taken": sum(e.get("GO") == 1 for e in redos),
            "redos_offered": len(redos),
            "start_rt": _median([e.get("RT") for e in starts]),
            "answer_rt": _median([e.get("rt") for e in answers]),
            "ended": ended,
        })
    return out


def summary(events):
    ses = sessions(events)
    answers = [e for e in events if e.get("node") == "answer"]
    starts = [e for e in events if e.get("node") == "start"]
    ts = [e["time"] for e in events if e.get("time")]
    return {
        "events": len(events), "sessions": len(ses), "first": _when(min(ts)) if ts else "",
        "last": _when(max(ts)) if ts else "",
        "sets": sum(e.get("node") == "set_start" for e in events),
        "questions": sum(s["questions"] for s in ses),
        "accuracy": round(sum(bool(e.get("correct")) for e in answers) / len(answers), 3) if answers else None,
        "skips": sum(s["skips"] for s in ses),
        "start_decisions": len(starts), "stops": sum(e.get("GO") == 0 for e in starts),
        "redo_decisions": sum(e.get("node") == "stage" for e in events),
        "start_rt": _median([e.get("RT") for e in starts]),
    }


def to_csv(events):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["time", "session", "set", "event", "detail", "seconds"])
    for r in rows(events):
        w.writerow([r["time"], r["session"], r["set"], r["event"], r["detail"], r["rt"]])
    return buf.getvalue()
