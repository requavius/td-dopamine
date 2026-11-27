"""The task as a website: python -m temporal.app.web

The browser only draws screens and times them; every rule is session.Session's, run
here, one Session per open page. Run a single worker process: the live sessions are kept
in memory.

Nothing is kept from anyone but the researchers unless TEMPORAL_COLLECT=1, which waits on
approval for research with human participants. Until then other people can only play
as guests, whose records live in a temporary folder deleted when they leave.

A researcher is someone Cloudflare Access has signed in (its signed token names their
email, which must be in TEMPORAL_RESEARCHERS), or, on your own computer only,
TEMPORAL_LOCAL_ADMIN. A typed email address never makes anyone a researcher. Researchers
see the Research views, including the taskboard (TEMPORAL_TASKBOARD), which this app
passes requests through to.
"""

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import jwt
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..model.persistence import attempts_to_frame
from . import record
from .live import model_view, question_view
from .session import DEFAULTS, LEVERS, MIN_FIT_ROWS, Session, fit_summary
from .store import DATA_DIR as DESKTOP_DATA_DIR

DATA_DIR = Path(os.environ.get("TEMPORAL_DATA", DESKTOP_DATA_DIR / "web"))
COLLECT = os.environ.get("TEMPORAL_COLLECT", "0") == "1" # keep records of consenting players
# Whose records are always kept, and who always sees dev stuff: the researchers themselves.
RESEARCHERS = {e.strip().lower() for e in os.environ.get("TEMPORAL_RESEARCHERS", "").split(",")
               if e.strip()}
PANEL = os.environ.get("TEMPORAL_PANEL", "0") == "1" # dev stuff for every player
CONTROLLER_ON = os.environ.get("TEMPORAL_CONTROLLER", "0") == "1" # new players start with it on
# Fit and plan processes; 0 means all but one core. Set lower on a shared server.
WORKERS = int(os.environ.get("TEMPORAL_WORKERS", 0)) or max(1, (os.cpu_count() or 2) - 1)
# Guests playing at once; 0 means no limit. A public server needs one.
MAX_GUESTS = int(os.environ.get("TEMPORAL_MAX_GUESTS", 0))
# Cloudflare Access: the team domain (name.cloudflareaccess.com) and the application's
# audience tag. Unset, nobody signs in through it.
ACCESS_TEAM = os.environ.get("TEMPORAL_ACCESS_TEAM", "").strip()
ACCESS_AUD = os.environ.get("TEMPORAL_ACCESS_AUD", "").strip()
# On your own computer: every request from this machine is this researcher. Never set it
# on a server, where the tunnel's requests come from this machine too.
LOCAL_ADMIN = os.environ.get("TEMPORAL_LOCAL_ADMIN", "").strip().lower()
TASKBOARD = os.environ.get("TEMPORAL_TASKBOARD", "").strip().rstrip("/") # e.g. http://127.0.0.1:8765
# The site's own name; requests for the names in TEMPORAL_REDIRECT are sent there.
HOST = os.environ.get("TEMPORAL_HOST", "").strip()
REDIRECT = {h.strip() for h in os.environ.get("TEMPORAL_REDIRECT", "").split(",") if h.strip()}
CONSENT_VERSION = 2 # bump when the consent text in static/index.html changes
IDLE_SECONDS = 2 * 3600 # a page silent this long is taken as closed
STATIC = Path(__file__).parent / "static"
PAGE = STATIC / "index.html"
TOKEN = re.compile(r"[0-9a-f]{32}")
EMAIL = re.compile(r"[a-z0-9_%+-][a-z0-9._%+-]*@[a-z0-9-]+(\.[a-z0-9-]+)*\.[a-z]{2,}")

# Range each setting may take, as the desktop app's widgets allow.
LIMITS = {"target": (0.3, 0.95), "stages": (2, 8), "cold": (0.05, 1.5), "review": (0.0, 1.0),
          "countdown": (0.0, 10.0)}
FORCED = ("continue", "repeat")

_pool = None
_pool_lock = threading.Lock()


# One process pool for every player's plans and fits.
def shared_pool():
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = ProcessPoolExecutor(max_workers=WORKERS)
        return _pool


class Var:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


# The session's scheduler: timers run on a thread, holding the player's lock.
class Root:
    def __init__(self, lock):
        self.lock = lock

    def after(self, ms, fn):
        def run():
            with self.lock:
                fn()
        timer = threading.Timer(ms / 1000, run)
        timer.daemon = True
        timer.start()
        return timer

    def after_cancel(self, timer):
        timer.cancel()

    def destroy(self):
        pass  # nothing to close: the page shows the "closed" screen


# A Session with the screens sent to a browser. Opening the page is launching the app,
# and closing or leaving it is closing the window: the same records, the same sessions.
class WebApp(Session):
    def __init__(self, root, data_dir, panel=False, ephemeral=False):
        self.panel = panel
        self.ephemeral = ephemeral # a guest's record, deleted when they leave
        self.view = {"screen": None}
        self.seq = 0
        self.flashes = []  # {"text", "kind"}, shown in order before the next screen
        self._decide = None
        self._deadline = None  # seconds on the countdown of the decision on screen, if any
        self._continue = None  # what the end-of-set summary on screen goes on to
        self._fit_future = None
        self.client_elapsed = None
        self.via = None  # how a session ended without a choice, when not by closing the page
        self.last_seen = time.time()
        fresh = not (Path(data_dir) / "state.json").exists()
        super().__init__(root, data_dir)
        # On the public site (TEMPORAL_CONTROLLER=1) a new player starts with the
        # controller on, every lever allowed. One who turned it off keeps it off. Elsewhere,
        # and in the tests, DEFAULTS stand.
        if fresh and CONTROLLER_ON:
            self.v_controller.set(True)

    make_var = staticmethod(Var)

    def build(self):
        pass

    def clear(self):
        self._decide = self._continue = None

    def refresh_stats(self):
        pass

    def show(self, **view):
        self.seq += 1
        self.view = {**view, "seq": self.seq}

    def render_problem(self, text, header):
        self.show(screen="question", text=f"{text} = ?", header="   ".join(header))

    # RT is timed in the browser, from the moment the buttons are drawn, and so is a
    # countdown: the page sends no choice when it runs out.
    def ask_decision(self, prompt, yes_label, no_label, on_done, deadline=None):
        self.clear()
        self.prompt_at = time.perf_counter()
        self._decide, self._deadline = on_done, deadline
        self.show(screen="decision", prompt=prompt, yes=yes_label, no=no_label,
                  deadline=deadline, node=self.decision_now.get("node"))
        self.decision_now["seq"] = self.seq  # the screen the browser times it from

    # The browser holds the flash before drawing what comes next, and starts the clock after.
    # "correct +0.42" is styled as "correct".
    def flash(self, text, then):
        self.flashes.append({"text": text, "kind": text.split()[0]})
        then()

    def show_summary(self, rows, total, then):
        self.clear()
        self._continue = then
        self.show(screen="summary", rows=[{"text": t, "outcome": o} for t, o in rows],
                  total=total)

    def proceed(self):
        then, self._continue = self._continue, None
        then()

    def decide(self, go, rt):
        on_done, self._decide = self._decide, None
        on_done(go, rt)

    # Times from the browser where it sent them: they exclude the network and the flash.
    def exit_record(self):
        rec = super().exit_record()
        if self.via:
            rec["via"] = self.via
        if self.client_elapsed is not None:
            if "rt" in rec:
                rec["rt"] = self.client_elapsed
            if "prompt_seconds" in rec:
                rec["prompt_seconds"] = self.client_elapsed
        return rec

    def quit(self, abandon=False):
        super().quit(abandon)
        self.show(screen="closed", abandoned=abandon)
        if self.ephemeral:
            shutil.rmtree(self.store.root, ignore_errors=True)

    def executor(self):
        return shared_pool()

    # The pool is shared; only this player's work is dropped.
    def shutdown(self):
        for fut in (self._plan_future, self._fit_future):
            if fut is not None:
                fut.cancel()

    def run_fit(self):
        if self._fit_future is not None:
            return
        df = self.frame()
        if len(df) < MIN_FIT_ROWS:
            self.fit_result = f"only {len(df)} decided rows\nkeep going"
            return
        attempts = attempts_to_frame(self.state.persistence)
        self.fit_result = f"fitting {len(df)} rows, {len(attempts)} questions..."
        self._fit_future = self.executor().submit(fit_summary, self.decisions(), attempts)

    def poll_fit(self):
        fut = self._fit_future
        if fut is None or not fut.done():
            return
        self._fit_future = None
        try:
            self.fit_result = fut.result()
        except Exception as exc:
            self.fit_result = f"fit failed: {exc}"

    def payload(self):
        out = {"view": self.view, "flashes": self.flashes, "panel": self.panel,
               "saved": not self.ephemeral}
        self.flashes = []
        if self.panel:
            self.poll_fit()
            out.update(settings=self.settings(), stats=self.stats_text(), now=self.now_text(),
                       controller=self.controller_text(), fit=self.fit_result,
                       fitting=self._fit_future is not None, model=self.live_model(),
                       levers=[{"name": n, "label": label, "about": about}
                               for n, (label, about, _) in LEVERS.items()],
                       estimate=self.estimate_view())
        return out

    # The controller's estimate of all six parameters, with posterior SDs, for Fit.
    def estimate_view(self):
        est = getattr(self.controller, "est", None)
        if est is None or est.g is None:
            return None
        names = ("f", "k", "γ", "bound", "T0", "λ")
        means = (est.f, est.k, est.g, est.bound, est.t0, est.lam)
        return {"rows": est.rows, "fitted": est.raw is not None, "note": est.note,
                "params": [{"name": n, "mean": m, "sd": (est.sds or (None,) * 6)[i]}
                           for i, (n, m) in enumerate(zip(names, means))]}

    # The live accumulator: the question on screen (giving up on it), else the last decision.
    def live_model(self):
        if self.view.get("screen") == "question" and getattr(self, "problem", None) is not None:
            return question_view(self)
        return self.decision_now and model_view(self, self.decision_now)


# ---------------------------------------------------------------- players

# A guest, or one email address. Their sessions follow one another, never overlap.
class Player:
    def __init__(self):
        self.lock = threading.RLock()
        self.app = None


_players = {}
_sessions = {} # token -> (player, the app that page opened)
_players_lock = threading.Lock()


def session(token):
    if not token or not TOKEN.fullmatch(token):
        raise HTTPException(400, "bad session token")
    with _players_lock:
        found = _sessions.get(token)
    if found is None:
        raise HTTPException(409, "this session has ended")
    return found


# The page's app, if it is still the live one and the request is about the screen it is
# showing now.
def live(pl, app, seq=None):
    if app is not pl.app or app.closed:
        raise HTTPException(409, "this session has ended")
    if seq is not None and seq != app.seq:
        raise HTTPException(409, "that screen has moved on")
    app.last_seen = time.time()
    return app


def settings_allowed(app):
    if not app.panel:
        raise HTTPException(403, "dev stuff is off for this player")


# Pages left open and silent: closed as if the window were. Tokens of closed pages go.
def reap():
    while True:
        time.sleep(60)
        with _players_lock:
            players = list(_players.values())
        for pl in players:
            with pl.lock:
                app = pl.app
                if app is not None and not app.closed and time.time() - app.last_seen > IDLE_SECONDS:
                    app.on_close()
        with _players_lock:
            for token, (_, app) in list(_sessions.items()):
                if app.closed:
                    del _sessions[token]
            for key, pl in list(_players.items()):
                if key.startswith("guest-") and (pl.app is None or pl.app.closed):
                    del _players[key]


# ---------------------------------------------------------------- routes

@asynccontextmanager
async def lifespan(_):
    threading.Thread(target=reap, daemon=True).start()
    yield


api = FastAPI(lifespan=lifespan)
api.mount("/static", StaticFiles(directory=STATIC), name="static")


# Other names for the site (play., www.) go to its own name.
@api.middleware("http")
async def canonical_host(request: Request, call_next):
    host = request.headers.get("host", "").split(":")[0]
    if HOST and host in REDIRECT:
        url = f"https://{HOST}{request.url.path}" + (f"?{request.url.query}" if request.url.query else "")
        return RedirectResponse(url, status_code=301)
    return await call_next(request)


_jwks = jwt.PyJWKClient(f"https://{ACCESS_TEAM}/cdn-cgi/access/certs") if ACCESS_TEAM else None


# The researcher making this request, or None: someone Cloudflare Access signed in (its
# token, in a header on protected paths and in a cookie on the rest, checked against the
# team's keys and this application's audience), or TEMPORAL_LOCAL_ADMIN on your own
# computer. A typed email address never counts.
def researcher_of(request: Request):
    if LOCAL_ADMIN:
        local = request.client is not None and request.client.host in ("127.0.0.1", "::1")
        return LOCAL_ADMIN if local and "cf-connecting-ip" not in request.headers else None
    if _jwks is None or not ACCESS_AUD:
        return None
    token = request.headers.get("cf-access-jwt-assertion") or request.cookies.get("CF_Authorization")
    if not token:
        return None
    try:
        key = _jwks.get_signing_key_from_jwt(token).key
        claims = jwt.decode(token, key, algorithms=["RS256"], audience=ACCESS_AUD,
                            issuer=f"https://{ACCESS_TEAM}")
    except Exception:
        return None
    email = str(claims.get("email", "")).strip().lower()
    return email if email in RESEARCHERS else None


def require_researcher(request: Request):
    email = researcher_of(request)
    if email is None:
        raise HTTPException(403, "researchers only: sign in first")
    return email


class Open(BaseModel):
    email: str | None = None # None plays as a guest
    consent: bool = False
    researcher: bool = False # play as the signed-in researcher


class Token(BaseModel):
    token: str


class Answer(Token):
    seq: int
    raw: str
    rt: float


class Timed(Token):
    seq: int
    rt: float | None = None


class Decide(Token):
    seq: int
    go: int | None  # None: the countdown ran out
    rt: float


class Settings(Token):
    settings: dict


# The page with each /static/ link tagged by a hash of its file, so a deploy changes the
# URLs and no cache (Cloudflare's, a browser's) serves the old scripts with the new page.
def _versioned(page):
    def tag(m):
        f = STATIC / m.group(1)
        return m.group(0) if not f.is_file() else \
            f'"/static/{m.group(1)}?v={hashlib.sha256(f.read_bytes()).hexdigest()[:12]}"'
    return re.sub(r'"/static/([^"?]+)"', tag, page.read_text())


@api.get("/")
def index():
    return Response(_versioned(PAGE), media_type="text/html; charset=utf-8",
                    headers={"Cache-Control": "no-cache"})


# Get Stuff Done (another project on this domain) keeps its two pages at these addresses.
@api.get("/getstuffdone.html")
def getstuffdone():
    return FileResponse(STATIC / "getstuffdone" / "getstuffdone.html")


@api.get("/privacy.html")
def privacy():
    return FileResponse(STATIC / "getstuffdone" / "privacy.html")


# The installer for generating data on your own computer (static/install.sh).
@api.get("/install.sh")
def install_script():
    return FileResponse(STATIC / "install.sh", media_type="text/plain; charset=utf-8")


# What each data-generating script measures, in plain words (taskboard/measures.json).
@api.get("/api/measures")
def measures():
    path = Path(__file__).resolve().parents[2] / "taskboard" / "measures.json"
    try:
        return {"groups": json.loads(path.read_text())["groups"]}
    except (OSError, ValueError, KeyError):
        return {"groups": []}


@api.get("/api/config")
def config():
    return {"collect": COLLECT, "consent_version": CONSENT_VERSION}


@api.get("/api/me")
def me(request: Request):
    email = researcher_of(request)
    return {"admin": email is not None, "email": email, "collect": COLLECT,
            "consent_version": CONSENT_VERSION, "access": bool(ACCESS_TEAM),
            "taskboard": bool(TASKBOARD), "panel": PANEL or email is not None}


# Cloudflare Access guards this path: reaching it means the sign-in worked.
@api.get("/admin/login")
def login():
    return RedirectResponse("/#/data")


# The signed-in researcher's own record, read-only and human-readable (record.py): opening
# it starts no session and writes nothing.
def own_record(request):
    return record.load(DATA_DIR / require_researcher(request) / "decisions.jsonl")


@api.get("/api/admin/data")
def data(request: Request):
    events = own_record(request)
    return {"summary": record.summary(events), "sessions": record.sessions(events),
            "rows": record.rows(events)[::-1][:2000]}


@api.get("/api/admin/data.csv")
def data_csv(request: Request):
    return Response(record.to_csv(own_record(request)), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="record.csv"'})


@api.get("/api/admin/data.jsonl")
def data_jsonl(request: Request):
    path = DATA_DIR / require_researcher(request) / "decisions.jsonl"
    body = path.read_bytes() if path.exists() else b""
    return Response(body, media_type="application/x-ndjson",
                    headers={"Content-Disposition": 'attachment; filename="decisions.jsonl"'})


# The taskboard, for researchers only. Writes must be JSON from this site's own pages,
# so another site can't post a run with the sign-in cookie.
@api.api_route("/api/admin/board/{path:path}", methods=["GET", "POST"])
async def board(path: str, request: Request):
    require_researcher(request)
    if not TASKBOARD:
        raise HTTPException(503, "the taskboard isn't set up on this server")
    body = None
    if request.method == "POST":
        origin = request.headers.get("origin")
        if origin and origin.split("://")[-1] != request.headers.get("host"):
            raise HTTPException(403, "cross-site request")
        if not request.headers.get("content-type", "").startswith("application/json"):
            raise HTTPException(415, "send JSON")
        body = await request.body()
    url = f"{TASKBOARD}/api/{path}" + (f"?{request.url.query}" if request.url.query else "")

    def fetch():
        req = urllib.request.Request(url, data=body, method=request.method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.status, r.headers.get("Content-Type", ""), r.read(), r.headers.get("Content-Disposition")
        except urllib.error.HTTPError as e:
            return e.code, e.headers.get("Content-Type", ""), e.read(), None
        except OSError:
            raise HTTPException(503, "the taskboard isn't running")

    status, kind, data, disposition = await run_in_threadpool(fetch)
    if status >= 400 and kind.startswith("application/json"):
        try:
            raise HTTPException(status, json.loads(data).get("error", "taskboard error"))
        except (ValueError, AttributeError):
            pass
    headers = {"Content-Disposition": disposition} if disposition else {}
    return Response(data, status_code=status, media_type=kind or None, headers=headers)


# Starting is launching the app. One still open for this player (another tab or device,
# or a reload whose close never arrived) is closed first, as an abandon.
@api.post("/api/open")
def open_session(body: Open, request: Request):
    if body.researcher:
        email, researcher = require_researcher(request), True
        key = email
    elif body.email is None:
        email, researcher = None, False
        if MAX_GUESTS:
            with _players_lock:
                playing = sum(1 for k, p in _players.items() if k.startswith("guest-")
                              and p.app is not None and not p.app.closed)
            if playing >= MAX_GUESTS:
                raise HTTPException(503, "Too many people are playing right now. "
                                         "Please try again in a few minutes.")
        key = "guest-" + uuid.uuid4().hex
    else:
        email = body.email.strip().lower()
        if len(email) > 254 or not EMAIL.fullmatch(email):
            raise HTTPException(400, "that doesn't look like an email address")
        researcher = False
        if email in RESEARCHERS:
            raise HTTPException(403, "that address belongs to a researcher: sign in instead")
        if not COLLECT:
            raise HTTPException(403, "Data collection isn't enabled yet, so only guest play "
                                     "is open. Nothing a guest does is saved.")
        if not body.consent:
            raise HTTPException(400, "please read and agree to the consent form first")
        key = email
    token = uuid.uuid4().hex
    with _players_lock:
        pl = _players.setdefault(key, Player())
    with pl.lock:
        if pl.app is not None and not pl.app.closed:
            pl.app.on_close()
        if email is None:
            data_dir, ephemeral = Path(tempfile.mkdtemp(prefix="temporal-guest-")), True
        else:
            data_dir, ephemeral = DATA_DIR / email, False
        pl.app = WebApp(Root(pl.lock), data_dir, panel=PANEL or researcher, ephemeral=ephemeral)
        pl.app.store.append({"node": "consent", "session": pl.app.session, "email": email,
                             "consented": body.consent, "researcher": researcher,
                             "consent_version": CONSENT_VERSION, "collect": COLLECT})
        with _players_lock:
            _sessions[token] = (pl, pl.app)
        return {"token": token, "email": email, **pl.app.payload()}


@api.post("/api/answer")
def answer(body: Answer):
    pl, app = session(body.token)
    with pl.lock:
        live(pl, app, body.seq)
        if app.screen != "question":
            raise HTTPException(409, "no question on screen")
        app.on_answer(body.raw[:32], max(body.rt, 0.0))
        return app.payload()


@api.post("/api/skip")
def skip(body: Timed):
    pl, app = session(body.token)
    with pl.lock:
        live(pl, app, body.seq)
        app.on_skip(None if body.rt is None else max(body.rt, 0.0))
        return app.payload()


@api.post("/api/decide")
def decide(body: Decide):
    pl, app = session(body.token)
    with pl.lock:
        live(pl, app, body.seq)
        if app._decide is None or body.go not in (0, 1, None):
            raise HTTPException(409, "no decision on screen")
        if body.go is None and app._deadline is None:
            raise HTTPException(409, "that decision has no countdown")
        app.decide(body.go, max(body.rt, 0.0))
        return app.payload()


@api.post("/api/continue")
def continue_(body: Timed):
    pl, app = session(body.token)
    with pl.lock:
        live(pl, app, body.seq)
        if app._continue is None:
            raise HTTPException(409, "no summary on screen")
        app.proceed()
        return app.payload()


# The page is going away: log it the way closing the window is logged.
@api.post("/api/close")
def close(body: Timed):
    try:
        pl, app = session(body.token)
    except HTTPException:
        return {"ok": False}
    with pl.lock:
        if app is not pl.app or app.closed or body.seq != app.seq:
            return {"ok": False}
        app.client_elapsed = body.rt
        app.on_close()
        return {"ok": True}


# The quit button. On a start prompt it is that prompt's "I'm done": the same start
# decision, GO 0, timed to the click. Anywhere else it ends the session as closing the
# page does (an abandon; from a question, giving up on it), marked as the button's.
@api.post("/api/quit")
def quit_session(body: Timed):
    pl, app = session(body.token)
    with pl.lock:
        live(pl, app, body.seq)
        now = app.decision_now
        if (app.view.get("screen") == "decision" and now and now.get("node") == "start"
                and not now.get("decided") and app._decide is not None):
            app.decide(0, max(body.rt or 0.0, 0.0))
        else:
            app.client_elapsed = body.rt
            app.via = "quit button"
            app.on_close()
        return app.payload()


@api.get("/api/state")
def state(token: str):
    pl, app = session(token)
    with pl.lock:
        live(pl, app)
        return app.payload()


@api.post("/api/settings")
def settings(body: Settings):
    pl, app = session(body.token)
    with pl.lock:
        live(pl, app)
        settings_allowed(app)
        for name, value in body.settings.items():
            if name not in DEFAULTS:
                continue
            kind = type(DEFAULTS[name])
            try:
                value = kind(value)
            except (TypeError, ValueError):
                continue
            if name in LIMITS:
                lo, hi = LIMITS[name]
                value = min(max(value, lo), hi)
            if name == "forced" and value not in FORCED:
                continue
            getattr(app, "v_" + name).set(value)
        app.persist()
        return app.payload()


@api.post("/api/fit")
def run_fit(body: Token):
    pl, app = session(body.token)
    with pl.lock:
        live(pl, app)
        settings_allowed(app)
        app.run_fit()
        return app.payload()


@api.get("/api/export")
def export(token: str):
    pl, app = session(token)
    with pl.lock:
        live(pl, app)
        settings_allowed(app)
        buf = io.StringIO()
        pd.json_normalize(app.store.events()).to_csv(buf, index=False)
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="decisions.csv"'})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Serve the playable task.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    args = ap.parse_args()
    uvicorn.run(api, host=args.host, port=args.port, workers=1)
