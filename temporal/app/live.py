"""What the accumulator predicts for the decision on screen, for the live model view.

The person decides; the model only predicts. Each start or redo prompt gets the
solution for its (value, cost) under the current (f, k, T0) estimate, a redo prompt under a
countdown at bound λ·BOUND and its own deadline, and the
frontends draw it: the bounds, the mean drift, the predicted RT densities at each bound,
and sample paths run in real time beside the person's own clock. Nothing here draws
from the global `random` or numpy generators, so a seeded session is unchanged.
"""
import random

import numpy as np

from .. import fastlik
from ..controller import PRIOR
from ..inference import LAM_PRIOR
from ..model.accumulator import BOUND, DT, SIGMA, T_DUR, initiation_drift, solution
from ..model.params import PATIENCE
from ..model.persistence import conditions, log_density, log_survival, quit_drift

try:  # the give-up discount (V5): a question's worth discounted to when it lands
    from ..model.persistence import lands_in
except ImportError:
    lands_in = None

BIN = 0.05  # seconds per point of the RT densities sent to the frontend


# (f, k, t0, λ, note): the controller's estimate if it has one, else its prior.
def current_estimate(session):
    est = getattr(session.controller, "est", None)
    if est is None:
        return PRIOR[0], PRIOR[1], 0.0, LAM_PRIOR[0], "prior (controller has no estimate yet)"
    return est.f, est.k, est.t0, est.lam, f"controller estimate from {est.rows} rows"


def _binned(pdf, n):
    pdf = np.asarray(pdf[: len(pdf) - len(pdf) % n], dtype=float)
    return pdf.reshape(-1, n).mean(axis=1)


# The view of one decision, as plain numbers. `decision` is Session.decision_now. A redo
# prompt under a countdown is drawn at bound λ·BOUND and its own deadline, in closed form.
def model_view(session, decision):
    f, k, t0, lam, note = current_estimate(session)
    value, cost = decision["value"], decision["cost"]
    drift = initiation_drift(value, cost, f, k)
    n = max(1, round(BIN / DT))
    deadline = decision.get("deadline")
    if deadline is None:
        sol = solution(f, k, value, cost, t0)
        top, bottom = sol.pdf("_top"), sol.pdf("_bottom")
        p_go, p_no = float(sol.prob("_top")), float(sol.prob("_bottom"))
        p_und, bound, t_dur = float(sol.prob_undecided()), BOUND, T_DUR
    else:
        bound, t_dur = lam * BOUND, deadline
        up, lo, und = fastlik.outcome_probs([drift], bound, t0, t_dur=t_dur, dt=DT)
        top, bottom = up[0] / DT, lo[0] / DT
        p_go, p_no, p_und = float(up.sum()), float(lo.sum()), float(und[0])
        note += f"; λ {lam:.2f} under the countdown"
    return {
        **decision,
        "f": f, "k": k, "t0": t0, "note": note, "drift": drift,
        "sigma": SIGMA, "bound": round(bound, 3), "t_dur": t_dur, "bin": BIN,
        "p_go": p_go, "p_no": p_no, "p_undecided": p_und,
        "top": _binned(top, n).round(5).tolist(), "bottom": _binned(bottom, n).round(5).tolist(),
    }


# The question on screen: the accumulator that builds toward giving up on it (persistence.py).
# One bound, at BOUND; drift k·cost − f·value, from the question's value and cost as the
# persistence fit computes them (with the give-up discount, worth discounted by γ 0.9 to
# when it lands); time in units of the person's patience. Answering ends it, so an answer
# is a time it never got to.
GAMMA = 0.9
QUESTION_SECONDS = 60.0  # how far ahead the give-up density is drawn, at most


def question_view(session):
    rec = session.question_record()
    f, k, _, _, note = current_estimate(session)
    est = getattr(session.controller, "est", None)
    patience = float(getattr(est, "patience", None) or PATIENCE)
    # The question's value and cost as the persistence fit computes them.
    args = (rec["p"], rec["stage_amt"], rec.get("delta") or 0.0)
    value, cost = conditions(*args, GAMMA ** lands_in(rec)) if lands_in else conditions(*args)
    value, cost = float(value), float(cost)
    mu = float(quit_drift(f, k, value, cost))
    p_ever = 1.0 if mu > 0 else float(np.exp(2 * mu * BOUND / SIGMA**2))
    seconds = np.arange(BIN, QUESTION_SECONDS + BIN / 2, BIN)
    survival = np.exp(log_survival(seconds / patience, mu))
    # Stop the axis once 98% of eventual give-ups have happened (at least 10 s).
    done = 1 - survival >= 0.98 * p_ever
    t_max = float(max(10.0, seconds[np.argmax(done)] if done.any() else QUESTION_SECONDS))
    keep = seconds <= t_max
    density = np.exp(log_density(seconds[keep] / patience, mu)) / patience
    return {
        "node": "question", "seq": session.seq, "p_right": float(rec["p"]),
        "value": value, "cost": cost, "f": f, "k": k, "patience": patience,
        "note": note if est is not None else note + f"; patience {patience:.0f}s default",
        "drift": mu, "sigma": SIGMA, "bound": BOUND, "t_dur": round(t_max, 2), "bin": BIN,
        "density": np.nan_to_num(density).round(5).tolist(),
        "survival": survival[keep].round(4).tolist(), "p_ever": p_ever,
    }


# Sample paths of the accumulator, stepped by the frontend in real time. Its own generator.
class Paths:
    def __init__(self, view, n=24, dt=0.01, seed=None):
        self.view, self.n, self.dt = view, n, dt
        self.rng = random.Random(seed)
        self.t = 0.0  # seconds since the prompt appeared
        self.x = [0.0] * n
        self.ended = [None] * n  # (time, +1 / -1) once a path reaches a bound
        self.trace = [[(view["t0"], 0.0)] for _ in range(n)]

    # Advance every path to `now` seconds after the prompt.
    def step_to(self, now):
        v = self.view
        now = min(now, v["t_dur"])
        sd = v["sigma"] * self.dt ** 0.5
        while self.t + self.dt <= now:
            self.t += self.dt
            if self.t < v["t0"]:
                continue
            for i in range(self.n):
                if self.ended[i] is not None:
                    continue
                self.x[i] += v["drift"] * self.dt + self.rng.gauss(0.0, sd)
                if abs(self.x[i]) >= v["bound"]:
                    side = 1 if self.x[i] > 0 else -1
                    self.x[i] = side * v["bound"]
                    self.ended[i] = (self.t, side)
                self.trace[i].append((self.t, self.x[i]))

    # (paths ended at the upper bound, at the lower bound) so far.
    def decided(self):
        go = sum(1 for e in self.ended if e and e[1] > 0)
        return go, sum(e is not None for e in self.ended) - go
