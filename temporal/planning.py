"""Planning with every parameter fitted: γ, the bound, T0 and λ besides f and k.

Moved here from experiments/ (gamma_profile, recovery_lhc, controller_full and
controller_all, 2026-11-26) unchanged, so the app's controller can use it; those
experiments import it back, and their saved results are unchanged.

- GridShadow: the simulator with one shadow TD learner per grid γ, which stamps every
  start and redo record with its value at each γ (`parts_by_g`).
- FullInfoController: InfoController with f, k, γ, BOUND and T0 fitted by MAP in closed
  form (the value at any γ from the shadow learners), drawn from the Laplace posterior,
  and scored by the information about all five.
- AllInfoController: the same over six parameters, λ (the share of BOUND kept under a
  redo countdown) included, and over redo settings at the end of the set and under a
  countdown.
"""
import contextlib
import copy
import dataclasses
import random

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

from . import fastlik
from .controller import (APP_CANDIDATES, COUNTDOWNS, DRAWS, MIN_ROWS, MU_GRID, SCHEDULED, TARGETS,
                         Environment,
                         Estimate, InfoController, Update, apply, decided_rows,
                         estimate_patience, logdet, measured)
from .inference import T0_BOUNDS
from .model import accumulator as acc
from .model import persistence
from .model.accumulator import snap_value
from .model.competence import success_prob
from .model.conditions import carried_delta
from .model.params import UserParams
from .model.simulation import Simulation
from .model.value import ACHIEVEMENT_SCALE, V, late_reward, slot_reward, value_of_stage

APP_G = 0.9  # what the app computed value with before it fitted γ

G_FINE = tuple(round(0.50 + 0.01 * i, 2) for i in range(50))  # 0.50 to 0.99
NAMES = ("f", "k", "g", "bound", "t0")
BOUNDS = [(0.0, 3.0), (0.0, 3.0), (0.5, 0.99), (0.5, 3.0), T0_BOUNDS]

PRIOR_MEAN = np.array([0.8, 0.8, 0.85, 1.5, 0.2])  # f, k, γ, BOUND, T0
PRIOR_SDS = np.array([0.5, 0.5, 0.1, 0.3, 0.15])
DRAW_LO = np.array([0.05, 0.05, 0.5, 0.8, 0.0])
DRAW_HI = np.array([2.5, 2.5, 0.99, 2.5, 0.5])
H_G = 0.02         # γ step for ∂v/∂γ in a rollout
BOUND_STEP = 0.05  # rollout bounds are snapped to this, so their draw tables are reused
STEPS = np.array([0.01, 0.01, 0.005, 0.01, 0.005])


class GridShadow(Simulation):
    """The person learns at their own γ and α; one shadow TD learner per grid γ, at the
    app's α, runs on the rewards the model assumes. Every start and redo record gets
    `v_by_g`, its value under each grid γ, and `parts_by_g`, that value's two parts before
    snapping: (V(0), carried error) at a start, (slot share, carried error) at a redo.

    With `reward="achievement"` the shadows are paid exactly what the person is. With
    another reward the person learns from it, and the shadows are paid the achievement
    reward, as the app would compute it."""

    def __init__(self, params, grid, **kw):
        super().__init__(params, **kw)
        self.grid = grid
        self.shadow = {g: {"theta": np.zeros_like(self.state.theta), "slot": 0.0,
                           "set": 0.0, "deltas": []} for g in grid}
        self.model_credited = 0.0

    def _V0(self, g):
        own, self.state.theta = self.state.theta, self.shadow[g]["theta"]
        v = V(self.state, 0)
        self.state.theta = own
        return v

    def step_stage(self, s, reward=0.0):
        delta = super().step_stage(s, reward)
        if self.reward != "achievement":
            reward, self.model_credited = slot_reward(
                self.state, self.achievement_so_far, self.model_credited, self.feedback,
                s == self.state.stage_amt - 1)
        for g, sh in self.shadow.items():
            own, self.state.theta = self.state.theta, sh["theta"]
            sh["slot"] = value_of_stage(self.state, UserParams(f=1.0, k=1.0, g=g), s, reward)
            sh["theta"], self.state.theta = self.state.theta, own
            sh["deltas"].append(sh["slot"])
        return delta

    def run_episode(self):
        for sh in self.shadow.values():
            sh["deltas"] = []
        self.model_credited = 0.0
        abandoned = self.state.abandoned
        out = super().run_episode()
        for sh in self.shadow.values():
            sh["set"] = 0.0 if self.state.abandoned > abandoned else float(sum(sh["deltas"]))
        return out

    def initiate(self):
        parts = {g: (self._V0(g), carried_delta(sh["set"])) for g, sh in self.shadow.items()}
        out = super().initiate()
        rec = self.state.initiation_passages[-1]
        rec["parts_by_g"] = parts
        rec["v_by_g"] = {g: acc.snap_value(v0 + d) for g, (v0, d) in parts.items()}
        return out

    def _redoes(self, s, item):
        n = self.state.stage_amt
        parts = {g: ((1.0 / n) * g ** (n - 1 - s), carried_delta(sh["slot"]))
                 for g, sh in self.shadow.items()}
        out = super()._redoes(s, item)
        rec = self.state.first_passage[-1]
        rec["parts_by_g"] = parts
        rec["v_by_g"] = {g: acc.snap_value(a + d) for g, (a, d) in parts.items()}
        return out

    # An end-of-set redo whose outcome is shown (`end_feedback`) lands its reward on the
    # set's last step, and the error adds to the set's; each shadow takes the same, at its
    # own γ and the app's α, paid the achievement reward as the app would compute it.
    def _extra_question(self, item, set_delta):
        p_item = success_prob(self.state, item)
        self._at_end = True
        try:
            landed = super()._extra_question(item, set_delta)
        finally:
            self._at_end = False
        if landed:
            n = self.state.stage_amt
            reward = landed if self.reward == "achievement" else ACHIEVEMENT_SCALE * (1.0 - p_item) / n
            for g, sh in self.shadow.items():
                own, self.state.theta = self.state.theta, sh["theta"]
                sh["deltas"].append(late_reward(self.state, UserParams(f=1.0, k=1.0, g=g),
                                                n - 1, reward))
                sh["theta"], self.state.theta = self.state.theta, own
        return landed

    # Every question worked on records its carried error under each grid γ, `delta_by_g`,
    # as start and redo records carry their value: mid-set the error from the slot just
    # left (none at the first slot), on the end-of-set screen the set's error so far.
    _at_end = False

    def _gives_up(self, item, p_true, review, lands_in=0):
        if self._at_end:
            carried = {g: float(sum(sh["deltas"])) for g, sh in self.shadow.items()}
        else:
            carried = {g: (sh["deltas"][-1] if sh["deltas"] else 0.0)
                       for g, sh in self.shadow.items()}
        out = super()._gives_up(item, p_true, review, lands_in)
        self.state.persistence[-1]["delta_by_g"] = carried
        return out

    # An end-of-set redo: the undiscounted slot share, and each shadow's error for the set.
    def _redoes_at_end(self, item, set_delta):
        n = self.state.stage_amt
        parts = {g: (1.0 / n, carried_delta(float(sum(sh["deltas"]))))
                 for g, sh in self.shadow.items()}
        out = super()._redoes_at_end(item, set_delta)
        rec = self.state.first_passage[-1]
        rec["parts_by_g"] = parts
        rec["v_by_g"] = {g: acc.snap_value(a + d) for g, (a, d) in parts.items()}
        return out

    # What the app holds: value from the γ = 0.9 learner, not the person's own.
    def app_view(self, ratings):
        view = measured(self.state, ratings)
        sh = self.shadow[APP_G]
        view.theta = sh["theta"].copy()
        view.slot_delta, view.last_set_delta = sh["slot"], sh["set"]
        view.initiation_passages = [dict(p, value=p["v_by_g"][APP_G])
                                    for p in self.state.initiation_passages]
        view.first_passage = [dict(p, value=p["v_by_g"][APP_G]) for p in self.state.first_passage]
        return view




class RolloutBound:
    """Decisions at a bound of the rollout's own, drawn from the closed-form likelihood.

    Inside `with self(bound):` accumulator._sampler builds its draw table from
    fastlik.outcome_probs instead of a pyddm solution, and the give-up process uses the same
    bound. Tables are cached per (f, k, value, cost, T0, bound) across plans."""

    CAP = 5000  # tables kept, about 22 kB each

    def __init__(self):
        self.cache = {}

    def _table(self, key, bound):
        f, k, value, cost, t0 = key
        drift = acc.initiation_drift(value, cost, f, k)
        up, lo, und = fastlik.outcome_probs([drift], bound, t0, dt=acc.DT)
        up, lo = up[0], lo[0]
        t = np.arange(len(up)) * acc.DT  # bin starts; _draw adds a uniform within the bin
        shift = t[-1] + 1
        domain = np.concatenate([t, t + shift, [-1]])
        probs = np.concatenate([up, lo, und])
        probs = probs / probs.sum()
        # Where an undecided draw ends up, with the lapses taken out (as _upper_after_deadline).
        up0, _, und0 = fastlik.outcome_probs([drift], bound, t0, lapse=0.0, dt=acc.DT)
        p_und = float(und0[0])
        after = 0.5 if p_und < 1e-12 else float(
            np.clip((acc._upper_eventually(drift) - up0.sum()) / p_und, 0.0, 1.0))
        return domain, probs, shift, acc.DT, after

    @contextlib.contextmanager
    def __call__(self, bound):
        saved = acc._sampler, acc.BOUND, persistence.BOUND
        if len(self.cache) > self.CAP:
            self.cache.clear()

        def sampler(key):
            k = (*key, bound)
            if k not in self.cache:
                self.cache[k] = self._table(key, bound)
            return self.cache[k]
        acc._sampler = sampler
        acc.BOUND = persistence.BOUND = bound
        try:
            yield
        finally:
            acc._sampler, acc.BOUND, persistence.BOUND = saved


# Fisher information of one decision about (μ, BOUND, T0), on MU_GRID: the six distinct
# entries of the 3 × 3 matrix, each an array over MU_GRID.
def info_table(bound, t0, h=(0.01, 0.01, 0.005)):
    def probs(mu, b, t):
        up, lo, und = fastlik.outcome_probs(mu, b, max(t, 0.0))
        return np.concatenate([up, lo, und[:, None]], axis=1)
    mid = probs(MU_GRID, bound, t0)
    d = [(probs(MU_GRID + h[0], bound, t0) - probs(MU_GRID - h[0], bound, t0)) / (2 * h[0]),
         (probs(MU_GRID, bound + h[1], t0) - probs(MU_GRID, bound - h[1], t0)) / (2 * h[1]),
         (probs(MU_GRID, bound, t0 + h[2]) - probs(MU_GRID, bound, max(t0 - h[2], 0.0)))
         / (h[2] + min(h[2], t0))]
    w = 1.0 / np.maximum(mid, 1e-300)
    return {(a, b): np.sum(d[a] * d[b] * w, axis=1) for a in range(3) for b in range(a, 3)}


# Information about (f, k, γ, BOUND, T0) in decisions with value v, cost c and ∂v/∂γ vg.
def information(v, c, vg, draw, table):
    f, k = draw[0], draw[1]
    mu = f * v - k * c
    info = {key: np.interp(mu, MU_GRID, arr) for key, arr in table.items()}
    a = np.stack([v, -c, f * vg])
    M = np.zeros((5, 5))
    M[:3, :3] = (a * info[0, 0]) @ a.T
    M[:3, 3] = M[3, :3] = a @ info[0, 1]
    M[:3, 4] = M[4, :3] = a @ info[0, 2]
    M[3, 3], M[3, 4], M[4, 4] = info[1, 1].sum(), info[1, 2].sum(), info[2, 2].sum()
    M[4, 3] = M[3, 4]
    return M


def _hessian(fn, x, steps=STEPS):
    n = len(x)
    H = np.zeros((n, n))
    f0 = fn(x)
    e = np.eye(n) * steps
    for i in range(n):
        H[i, i] = (fn(x + e[i]) - 2 * f0 + fn(x - e[i])) / steps[i] ** 2
        for j in range(i):
            H[i, j] = H[j, i] = (fn(x + e[i] + e[j]) - fn(x + e[i] - e[j]) - fn(x - e[i] + e[j])
                                 + fn(x - e[i] - e[j])) / (4 * steps[i] * steps[j])
    return H


class History:
    """Recorded decisions as arrays, with value at any γ from the shadow learners."""

    def __init__(self, records, grid):
        self.go = np.array([-1 if p["GO"] is None else p["GO"] for p in records])
        self.rt = np.array([np.nan if p["RT"] is None else p["RT"] for p in records])
        self.cost = np.array([p["cost"] for p in records], dtype=float)
        vals = np.array([[sum(p["parts_by_g"][g]) for g in grid] for p in records])
        self.value = CubicSpline(np.array(grid), vals.T, axis=0)

    def nll(self, th):
        mu = th[0] * self.value(th[2]) - th[1] * self.cost
        return fastlik.neg_log_likelihood(self.go, self.rt, mu, th[3], th[4])


class FullInfoController(InfoController):
    """InfoController with γ, BOUND and T0 estimated, drawn and scored (module docstring).
    `plan(state, shadow)`: `state` as measured, its records carrying `parts_by_g`;
    `shadow` the replay learners, γ → {"theta", "slot", "set"} (GridShadow.shadow)."""

    same_luck = False  # one seed per draw, shared by every setting
    scored = "information about 5 parameters"

    def __init__(self, grid=G_FINE, **kw):
        super().__init__(**kw)
        self.grid = tuple(grid)
        self.map = None
        self.cov = None
        self.bounds = RolloutBound()
        self.tables = {}

    def plan(self, state, shadow):
        self.replay = shadow
        return super().plan(state, UserParams(f=0.8, k=0.8))

    def _snap_g(self, g):
        return min(self.grid, key=lambda x: abs(x - g))

    def _fit(self, hist):
        def loss(th):
            return hist.nll(th) + 0.5 * float(np.sum(((th - PRIOR_MEAN) / PRIOR_SDS) ** 2))
        starts = [PRIOR_MEAN] + ([self.map] if self.map is not None else [])
        best = min((minimize(loss, s, method="L-BFGS-B", bounds=BOUNDS) for s in starts),
                   key=lambda r: r.fun)
        self.map = best.x
        inner = np.clip(best.x, np.array([b[0] for b in BOUNDS]) + 2 * STEPS,
                        np.array([b[1] for b in BOUNDS]) - 2 * STEPS)
        try:
            cov = np.linalg.inv(_hessian(loss, inner))
            ok = np.all(np.linalg.eigvalsh(cov) > 0)
        except np.linalg.LinAlgError:
            ok = False
        self.cov = cov if ok else np.diag(PRIOR_SDS ** 2)

    def _table(self, bound, t0):
        key = (round(bound / BOUND_STEP) * BOUND_STEP, round(t0, 2))
        if key not in self.tables:
            self.tables[key] = info_table(*key)
        return self.tables[key]

    # A rollout person for one draw: value weights and carried errors from the shadow
    # learner nearest the draw's γ, and two more learners at γ ± H_G for ∂v/∂γ.
    def _rollout(self, state, draw, env, patience, seed):
        g = self._snap_g(draw[2])
        lo, hi = self._snap_g(max(g - H_G, self.grid[0])), self._snap_g(min(g + H_G, self.grid[-1]))
        own = self.replay[g]
        st = copy.deepcopy(dataclasses.replace(
            state, initiation_passages=[], first_passage=[], persistence=[],
            theta=own["theta"].copy(), slot_delta=own["slot"], last_set_delta=own["set"]))
        model = UserParams(f=snap_value(draw[0]), k=snap_value(draw[1]), g=g, a=0.05,
                           patience=patience)
        sim = GridShadow(model, (lo, hi), review_mode=env.review_mode,
                         review_rate=env.review_rate, target_p=env.target_p,
                         feedback=env.feedback, skips=True, return_skipped=env.return_skipped)
        sim.state = st
        apply(sim, env)  # end-of-set redos, their feedback and set length too
        for x in (lo, hi):
            sim.shadow[x].update(theta=self.replay[x]["theta"].copy(),
                                 slot=self.replay[x]["slot"], set=self.replay[x]["set"])
        random.seed(seed)
        np.random.seed(seed)
        e0, a0 = st.episodes, st.away
        with self.bounds(round(draw[3] / BOUND_STEP) * BOUND_STEP):
            for _ in range(self.info_horizon):
                sim.tick()
        in_task = 1.0 - (st.away - a0) / self.info_horizon
        recs = st.initiation_passages + st.first_passage
        if not recs:
            return np.zeros((0,)), np.zeros((0,)), np.zeros((0,)), st.episodes - e0, in_task
        v = np.array([p["value"] for p in recs])
        c = np.array([p["cost"] for p in recs])
        vg = np.array([(sum(p["parts_by_g"][hi]) - sum(p["parts_by_g"][lo])) / (hi - lo)
                       for p in recs])
        return v, c, vg, st.episodes - e0, in_task

    # What one rollout earns a setting: here the rise in log det of the information.
    def _score(self, base, v, c, vg, d, table, in_task):
        return logdet(base + information(v, c, vg, d, table)) - logdet(base) if len(v) else 0.0

    def _plan(self, state, params):
        rows = decided_rows(state)
        data = state.initiation_passages + state.first_passage
        hist = History(data, self.grid) if data else None
        if rows >= MIN_ROWS and (self.map is None or rows - self.rows_at_fit >= self.refit_every):
            self._fit(hist)
            self.rows_at_fit = rows
        mean, cov = ((PRIOR_MEAN, np.diag(PRIOR_SDS ** 2)) if self.map is None
                     else (self.map, self.cov))
        draws = np.clip(self.np_rng.multivariate_normal(mean, cov, size=DRAWS), DRAW_LO, DRAW_HI)
        patience, pnote = estimate_patience(state, mean[0], mean[1], float(mean[2]))
        self.est = Estimate(float(mean[0]), float(mean[1]), rows=rows,
                            raw=None if self.map is None else tuple(self.map),
                            t0=float(mean[4]), patience=patience,
                            note=("prior only" if self.map is None else
                                  "MAP " + ", ".join(f"{n} {x:.2f}" for n, x in zip(NAMES, mean)))
                            + "; " + pnote)

        prior = np.diag(1.0 / PRIOR_SDS ** 2)
        bases, tables = [], []
        for d in draws:
            table = self._table(d[3], d[4])
            base = prior.copy()
            if hist is not None:
                v = hist.value(d[2])
                vg = hist.value(d[2], 1)
                base += information(v, hist.cost, vg, d, table)
            bases.append(base)
            tables.append(table)

        seeds = [self.rng.randrange(2**31) for _ in draws] if self.same_luck else None
        scores, sets = {}, {}
        for env in self.candidates:
            gains, started = [], []
            for j, (d, base, table) in enumerate(zip(draws, bases, tables)):
                seed = seeds[j] if seeds else self.rng.randrange(2**31)
                v, c, vg, n_sets, in_task = self._rollout(state, d, env, patience, seed)
                gains.append(self._score(base, v, c, vg, d, table, in_task))
                started.append(n_sets)
            scores[env], sets[env] = float(np.mean(gains)), float(np.mean(started))
        floor = self.safety * max(sets.values())
        chosen = max((e for e in self.candidates if sets[e] >= floor), key=scores.get)

        previous = self.env
        self.env = chosen
        self.last_plan = len(state.initiation_passages)
        update = Update(len(state.initiation_passages), self.est, previous, chosen,
                        f"{self.scored} +{scores[chosen]:.2f} over {DRAWS} draws",
                        scores)
        self.log.append(update)
        return update


# Information about the parameters in `interest` once the others are unknown: the Schur
# complement M_ii − M_in M_nn⁻¹ M_ni (as experiments.controller_all).
def marginal(M, interest):
    rest = [j for j in range(len(M)) if j not in interest]
    i, n = np.ix_(interest, interest), np.ix_(interest, rest)
    return M[i] - M[n] @ np.linalg.solve(M[np.ix_(rest, rest)], M[n].T)




NAMES6 = (*NAMES, "lam")
BOUNDS6 = [*BOUNDS, (0.2, 1.5)]
PRIOR_MEAN6 = np.array([*PRIOR_MEAN, 0.7])
PRIOR_SDS6 = np.array([*PRIOR_SDS, 0.2])
DRAW_LO6 = np.array([*DRAW_LO, 0.2])
DRAW_HI6 = np.array([*DRAW_HI, 1.2])
STEPS6 = np.array([*STEPS, 0.01])
LAM_STEP = 0.05  # rollout λ is snapped to this, so pressure.py's draw tables are reused

# Redo prompts mid-set (feedback shown) or at the end of the set (hidden), each untimed or
# under one of the countdowns.
REDO_ALL = tuple(Environment(t, 0.0, mid, False, True, not mid, c is not None,
                             c if c is not None else Environment.countdown)
                 for t in TARGETS for mid in (True, False) for c in (None, *COUNTDOWNS))
CANDIDATES_ALL = SCHEDULED + REDO_ALL


# Fisher information of one decision about (μ, b, T0) at deadline `t_dur`, on MU_GRID:
# info_table with the deadline free.
def info_table_at(bound, t0, t_dur, h=(0.01, 0.01, 0.005)):
    def probs(mu, b, t):
        up, lo, und = fastlik.outcome_probs(mu, b, max(t, 0.0), t_dur=t_dur)
        return np.concatenate([up, lo, und[:, None]], axis=1)
    mid = probs(MU_GRID, bound, t0)
    d = [(probs(MU_GRID + h[0], bound, t0) - probs(MU_GRID - h[0], bound, t0)) / (2 * h[0]),
         (probs(MU_GRID, bound + h[1], t0) - probs(MU_GRID, bound - h[1], t0)) / (2 * h[1]),
         (probs(MU_GRID, bound, t0 + h[2]) - probs(MU_GRID, bound, max(t0 - h[2], 0.0)))
         / (h[2] + min(h[2], t0))]
    w = 1.0 / np.maximum(mid, 1e-300)
    return {(a, b): np.sum(d[a] * d[b] * w, axis=1) for a in range(3) for b in range(a, 3)}


class Decisions:
    """Decisions as arrays for the information score: value, cost, ∂v/∂γ, and each one's
    countdown in seconds (NaN for none)."""

    def __init__(self, v, c, vg, deadline):
        self.v, self.c, self.vg = (np.asarray(x, float) for x in (v, c, vg))
        self.deadline = np.asarray(deadline, float)

    def __len__(self):
        return len(self.v)


def _deadlines(records):
    return np.array([p.get("deadline", np.nan) for p in records], dtype=float)


class History6(History):
    """controller_full.History with countdown decisions read at λ · BOUND and their own
    deadline. θ = (f, k, γ, BOUND, T0, λ)."""

    def __init__(self, records, grid):
        super().__init__(records, grid)
        self.deadline = _deadlines(records)
        self.timed = ~np.isnan(self.deadline)
        self.t_dur = np.where(self.timed, self.deadline, acc.T_DUR)

    def nll(self, th):
        mu = th[0] * self.value(th[2]) - th[1] * self.cost
        bound = th[3] * np.where(self.timed, th[5], 1.0)
        return fastlik.neg_log_likelihood(self.go, self.rt, mu, bound, th[4], t_dur=self.t_dur)


class AllInfoController(FullInfoController):
    """FullInfoController over six parameters and CANDIDATES_ALL (module docstring)."""

    def __init__(self, candidates=None, **kw):
        candidates = CANDIDATES_ALL if candidates is None else candidates
        super().__init__(candidates=candidates, **kw)

    def _fit(self, hist):
        def loss(th):
            return hist.nll(th) + 0.5 * float(np.sum(((th - PRIOR_MEAN6) / PRIOR_SDS6) ** 2))
        starts = [PRIOR_MEAN6] + ([self.map] if self.map is not None else [])
        best = min((minimize(loss, s, method="L-BFGS-B", bounds=BOUNDS6) for s in starts),
                   key=lambda r: r.fun)
        self.map = best.x
        inner = np.clip(best.x, np.array([b[0] for b in BOUNDS6]) + 2 * STEPS6,
                        np.array([b[1] for b in BOUNDS6]) - 2 * STEPS6)
        try:
            cov = np.linalg.inv(_hessian(loss, inner, STEPS6))
            ok = np.all(np.linalg.eigvalsh(cov) > 0)
        except np.linalg.LinAlgError:
            ok = False
        self.cov = cov if ok else np.diag(PRIOR_SDS6 ** 2)

    def _table(self, bound, t0, t_dur=acc.T_DUR):
        key = (round(bound / BOUND_STEP) * BOUND_STEP, round(t0, 2), t_dur)
        if key not in self.tables:
            self.tables[key] = info_table_at(*key)
        return self.tables[key]

    # Information about (f, k, γ, BOUND, T0, λ) in `dec` for one draw.
    def information(self, dec, draw):
        f, k, bound, t0, lam = draw[0], draw[1], draw[3], draw[4], draw[5]
        M = np.zeros((6, 6))
        if not len(dec):
            return M
        mu = f * dec.v - k * dec.c
        timed = ~np.isnan(dec.deadline)
        n = len(dec)
        J = np.zeros((n, 3, 6))  # d(μ, b, T0) / dθ for each decision
        J[:, 0, 0], J[:, 0, 1], J[:, 0, 2] = dec.v, -dec.c, f * dec.vg
        J[:, 1, 3] = np.where(timed, lam, 1.0)
        J[:, 1, 5] = np.where(timed, bound, 0.0)
        J[:, 2, 4] = 1.0
        info = np.zeros((n, 3, 3))  # about (μ, b, T0), per decision
        groups = [(~timed, bound, acc.T_DUR)] + [(dec.deadline == t, lam * bound, float(t))
                                                 for t in np.unique(dec.deadline[timed])]
        for rows, b, t_dur in groups:
            if not rows.any():
                continue
            for (a, c), arr in self._table(b, t0, t_dur).items():
                info[rows, a, c] = info[rows, c, a] = np.interp(mu[rows], MU_GRID, arr)
        return np.einsum("nai,nab,nbj->ij", J, info, J)

    # A rollout person for one draw, in `env`: controller_full's, with its own λ, and redos
    # at the end of the set or under a countdown when `env` has them.
    def _rollout(self, state, draw, env, patience, seed):
        g = self._snap_g(draw[2])
        lo, hi = self._snap_g(max(g - H_G, self.grid[0])), self._snap_g(min(g + H_G, self.grid[-1]))
        own = self.replay[g]
        st = copy.deepcopy(dataclasses.replace(
            state, initiation_passages=[], first_passage=[], persistence=[],
            theta=own["theta"].copy(), slot_delta=own["slot"], last_set_delta=own["set"]))
        model = UserParams(f=snap_value(draw[0]), k=snap_value(draw[1]), g=g, a=0.05,
                           patience=patience, pressure=round(draw[5] / LAM_STEP) * LAM_STEP)
        sim = GridShadow(model, (lo, hi), review_mode=env.review_mode,
                         review_rate=env.review_rate, target_p=env.target_p,
                         feedback=env.feedback, skips=True, return_skipped=env.return_skipped,
                         end_redos=env.end_redos, redo_deadline=env.redo_deadline)
        sim.state = st
        for x in (lo, hi):
            sim.shadow[x].update(theta=self.replay[x]["theta"].copy(),
                                 slot=self.replay[x]["slot"], set=self.replay[x]["set"])
        random.seed(seed)
        np.random.seed(seed)
        e0 = st.episodes
        with self.bounds(round(draw[3] / BOUND_STEP) * BOUND_STEP):
            for _ in range(self.info_horizon):
                sim.tick()
        recs = st.initiation_passages + st.first_passage
        vg = [(sum(p["parts_by_g"][hi]) - sum(p["parts_by_g"][lo])) / (hi - lo) for p in recs]
        dec = Decisions([p["value"] for p in recs], [p["cost"] for p in recs], vg,
                        _deadlines(recs))
        return dec, st.episodes - e0

    def _plan(self, state, params):
        rows = decided_rows(state)
        data = state.initiation_passages + state.first_passage
        hist = History6(data, self.grid) if data else None
        if rows >= MIN_ROWS and (self.map is None or rows - self.rows_at_fit >= self.refit_every):
            self._fit(hist)
            self.rows_at_fit = rows
        mean, cov = ((PRIOR_MEAN6, np.diag(PRIOR_SDS6 ** 2)) if self.map is None
                     else (self.map, self.cov))
        draws = np.clip(self.np_rng.multivariate_normal(mean, cov, size=DRAWS), DRAW_LO6, DRAW_HI6)
        patience, pnote = estimate_patience(state, mean[0], mean[1], float(mean[2]))
        self.est = Estimate(float(mean[0]), float(mean[1]), rows=rows,
                            raw=None if self.map is None else tuple(self.map),
                            t0=float(mean[4]), patience=patience,
                            note=("prior only" if self.map is None else
                                  "MAP " + ", ".join(f"{n} {x:.2f}" for n, x in zip(NAMES6, mean)))
                            + "; " + pnote)

        prior = np.diag(1.0 / PRIOR_SDS6 ** 2)
        bases = []
        for d in draws:
            base = prior.copy()
            if hist is not None:
                base += self.information(
                    Decisions(hist.value(d[2]), hist.cost, hist.value(d[2], 1), hist.deadline), d)
            bases.append(base)

        scores, sets = {}, {}
        for env in self.candidates:
            gains, started = [], []
            for d, base in zip(draws, bases):
                dec, n_sets = self._rollout(state, d, env, patience, self.rng.randrange(2**31))
                gains.append(self.gain(base, self.information(dec, d)) if len(dec) else 0.0)
                started.append(n_sets)
            scores[env], sets[env] = float(np.mean(gains)), float(np.mean(started))
        floor = self.safety * max(sets.values())
        chosen = max((e for e in self.candidates if sets[e] >= floor), key=scores.get)

        previous = self.env
        self.env = chosen
        self.last_plan = len(state.initiation_passages)
        update = Update(len(state.initiation_passages), self.est, previous, chosen,
                        f"information about {self.scored} +{scores[chosen]:.2f} over {DRAWS} draws",
                        scores)
        self.log.append(update)
        return update

    scored = "6 parameters"

    # What `add` (a setting's rollout) adds to `base` (prior and data so far): the rise in
    # log det of the information about all six parameters.
    def gain(self, base, add):
        return logdet(base + add) - logdet(base)



# A decision record's parts as History reads them: γ → (base, carried error). An app
# record holds them as a list in G_FINE order (app/shadows.py), a simulated one as a dict.
# Records made before the shadows existed have none: their value is the recorded one at
# every γ, so they inform f, k, the bound, T0 and λ but not γ.
def parts_by_g(record, grid=G_FINE):
    parts = record.get("parts_by_g")
    if isinstance(parts, list) and len(parts) == len(grid):
        return {g: tuple(p) for g, p in zip(grid, parts)}
    if isinstance(parts, dict):
        return {float(g): tuple(p) for g, p in parts.items()}
    return {g: (float(record["value"]), 0.0) for g in grid}


class AppController(AllInfoController):
    """The controller the app runs since 2026-11-26: AllInfoController over the app's
    settings (APP_CANDIDATES: set length, score display and "repeats" besides
    AllInfoController's), so the app fits and scores what the simulations do.

    - f, k, γ, BOUND, T0 and λ are fitted by MAP in closed form, with AllInfoController's
      priors; a decision's value at any γ comes from the session's shadow learners
      (app/shadows.py), passed to `plan` as the replay.
    - Each setting is rolled out with all of it applied (controller.apply), and scored by
      the rise in log det of the information about all six parameters.
    - As the app's controller before it, planning screens every setting on
      `screen_draws` of the draws, then scores the `finalists` best on all of them, within
      the safety floor each time, every setting on the same seeds.
    """

    def __init__(self, candidates=APP_CANDIDATES, screen_draws=2, finalists=24, **kw):
        super().__init__(candidates=candidates, **kw)
        self.screen_draws = screen_draws
        self.finalists = finalists

    def _rollout(self, state, draw, env, patience, seed):
        g = self._snap_g(draw[2])
        lo, hi = self._snap_g(max(g - H_G, self.grid[0])), self._snap_g(min(g + H_G, self.grid[-1]))
        own = self.replay[g]
        st = copy.deepcopy(dataclasses.replace(
            state, initiation_passages=[], first_passage=[], persistence=[],
            theta=own["theta"].copy(), slot_delta=own["slot"], last_set_delta=own["set"]))
        model = UserParams(f=snap_value(draw[0]), k=snap_value(draw[1]), g=g, a=0.05,
                           patience=patience, pressure=round(draw[5] / LAM_STEP) * LAM_STEP)
        sim = GridShadow(model, (lo, hi), skips=True)
        sim.state = st
        apply(sim, env)  # every part of the setting, set length and score display included
        for x in (lo, hi):
            sim.shadow[x].update(theta=self.replay[x]["theta"].copy(),
                                 slot=self.replay[x]["slot"], set=self.replay[x]["set"])
        random.seed(seed)
        np.random.seed(seed)
        e0 = st.episodes
        with self.bounds(round(draw[3] / BOUND_STEP) * BOUND_STEP):
            for _ in range(self.info_horizon):
                sim.tick()
        recs = st.initiation_passages + st.first_passage
        vg = [(sum(p["parts_by_g"][hi]) - sum(p["parts_by_g"][lo])) / (hi - lo) for p in recs]
        dec = Decisions([p["value"] for p in recs], [p["cost"] for p in recs], vg,
                        _deadlines(recs))
        return dec, st.episodes - e0

    def _plan(self, state, params):
        rows = decided_rows(state)
        data = [dict(p, parts_by_g=parts_by_g(p, self.grid))
                for p in state.initiation_passages + state.first_passage]
        hist = History6(data, self.grid) if data else None
        if rows >= MIN_ROWS and (self.map is None or rows - self.rows_at_fit >= self.refit_every):
            self._fit(hist)
            self.rows_at_fit = rows
        mean, cov = ((PRIOR_MEAN6, np.diag(PRIOR_SDS6 ** 2)) if self.map is None
                     else (self.map, self.cov))
        draws = np.clip(self.np_rng.multivariate_normal(mean, cov, size=DRAWS), DRAW_LO6, DRAW_HI6)
        patience, pnote = estimate_patience(state, mean[0], mean[1], float(mean[2]))
        sds = np.sqrt(np.diag(cov))
        self.est = Estimate(float(mean[0]), float(mean[1]), rows=rows,
                            raw=None if self.map is None else tuple(self.map),
                            t0=float(mean[4]), patience=patience, lam=float(mean[5]),
                            g=float(mean[2]), bound=float(mean[3]),
                            sds=tuple(float(x) for x in sds),
                            note=("prior only" if self.map is None else
                                  "MAP " + ", ".join(f"{n} {x:.2f}" for n, x in zip(NAMES6, mean)))
                            + "; " + pnote)

        prior = np.diag(1.0 / PRIOR_SDS6 ** 2)
        bases = []
        for d in draws:
            base = prior.copy()
            if hist is not None:
                base += self.information(
                    Decisions(hist.value(d[2]), hist.cost, hist.value(d[2], 1), hist.deadline), d)
            bases.append(base)
        seeds = [self.rng.randrange(2**31) for _ in draws]  # shared by every setting

        # (score, sets started) of `env`, averaged over the draws numbered in `which`.
        def evaluate(env, which):
            gains, started = [], []
            for j in which:
                dec, n_sets = self._rollout(state, draws[j], env, patience, seeds[j])
                gains.append(self.gain(bases[j], self.information(dec, draws[j])) if len(dec) else 0.0)
                started.append(n_sets)
            return float(np.mean(gains)), float(np.mean(started))

        # Settings above the safety floor, best first.
        def ranked(results):
            floor = self.safety * max(n for _, n in results.values())
            return sorted((e for e in results if results[e][1] >= floor),
                          key=lambda e: results[e][0], reverse=True)

        screen = {env: evaluate(env, range(min(self.screen_draws, DRAWS))) for env in self.candidates}
        final = {env: evaluate(env, range(DRAWS)) for env in ranked(screen)[:self.finalists]}
        chosen = ranked(final)[0]

        previous = self.env
        self.env = chosen
        self.last_plan = len(state.initiation_passages)
        update = Update(len(state.initiation_passages), self.est, previous, chosen,
                        f"information about {self.scored} +{final[chosen][0]:.2f} over {DRAWS} "
                        f"draws, best of {len(final)} finalists from {len(screen)} settings",
                        {e: s for e, (s, _) in final.items()})
        self.log.append(update)
        return update
