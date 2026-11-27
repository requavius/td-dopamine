"""Shadow TD learners for the app: the person's value at every γ on the grid.

The session learns value at one γ (the app's 0.9). To fit γ, the controller needs each
start and redo decision's value at any γ (planning.History), so one shadow learner per
grid γ runs beside the session's own, on the same rewards and at the same moments: each
is a copy of the session's learner (θ, the slot's carried error, the set's errors)
stepped through the same functions with its own γ. The shadow at the session's γ
therefore reproduces the session's own values exactly (tests/test_shadows.py).

Each decision record gets `parts_by_g`, one (base, carried error) pair per grid γ in
G_FINE order: (V(0), set error) at a start, (the slot's discounted share, slot error) at
a redo. Its value at γ is their sum, as in planning.GridShadow.
"""
import numpy as np

from ..model.conditions import carried_delta
from ..model.params import UserParams
from ..model.value import V, late_reward, value_of_stage
from ..planning import G_FINE, parts_by_g  # noqa: F401  (re-exported)


class Shadows:
    def __init__(self, theta, grid=G_FINE):
        self.grid = tuple(grid)
        self.learners = {g: {"theta": np.array(theta, dtype=float), "slot": 0.0, "set": 0.0,
                             "deltas": []} for g in self.grid}

    # Run `step(state, params)` for each learner with its own θ swapped into `state`.
    def _each(self, state, a, step):
        own = state.theta
        try:
            for g, sh in self.learners.items():
                state.theta = sh["theta"]
                out = step(state, UserParams(f=1.0, k=1.0, g=g, a=a), sh)
                sh["theta"] = state.theta
                yield g, sh, out
        finally:
            state.theta = own

    # Session.start_episode: no slot precedes the first one.
    def start_set(self):
        for sh in self.learners.values():
            sh["deltas"], sh["slot"] = [], 0.0

    # Session.land: the TD step at slot `s` with `reward` landing there.
    def land(self, state, s, reward, a):
        for _, sh, delta in self._each(state, a, lambda st, p, sh: value_of_stage(st, p, s, reward)):
            sh["slot"] = delta
            sh["deltas"].append(delta)

    # Session.end_of_set with feedback hidden: the score's error is the whole set's.
    def score(self):
        for sh in self.learners.values():
            sh["slot"] = float(sum(sh["deltas"]))

    # Session.land_late: a right redo after the score, on the set's last step.
    def late(self, state, s, reward, a):
        for _, sh, delta in self._each(state, a, lambda st, p, sh: late_reward(st, p, s, reward)):
            sh["deltas"].append(delta)
            sh["slot"] += delta

    # Session.end_episode: a set walked out of was never judged.
    def end_set(self, abandoned):
        for sh in self.learners.values():
            sh["set"] = 0.0 if abandoned else float(sum(sh["deltas"]))

    # A start decision's value at each γ: conditions.value_at_choice_point's two parts.
    def start_parts(self, state):
        own = state.theta
        try:
            out = []
            for sh in self.learners.values():
                state.theta = sh["theta"]
                out.append([round(V(state, 0), 9), round(carried_delta(sh["set"]), 9)])
            return out
        finally:
            state.theta = own

    # A redo decision's value at each γ: conditions.stage_conditions's two parts.
    def redo_parts(self, state, slot):
        n = state.stage_amt
        return [[round((1.0 / n) * g ** (n - 1 - slot), 9), round(carried_delta(sh["slot"]), 9)]
                for g, sh in self.learners.items()]

    # What the planner's rollouts start from: γ → θ and the carried errors.
    def replay(self):
        return {g: {"theta": sh["theta"].copy(), "slot": sh["slot"], "set": sh["set"]}
                for g, sh in self.learners.items()}

    def to_dict(self):
        return {"grid": list(self.grid),
                "learners": [{"theta": sh["theta"].tolist(), "slot": sh["slot"], "set": sh["set"],
                              "deltas": list(sh["deltas"])} for sh in self.learners.values()]}

    # Saved shadows, or (with none saved, or saved on another grid) a fresh set, each
    # starting from the session's own θ.
    @classmethod
    def from_dict(cls, saved, theta):
        out = cls(theta)
        if saved and tuple(saved.get("grid", ())) == out.grid:
            for sh, s in zip(out.learners.values(), saved["learners"]):
                sh.update(theta=np.array(s["theta"], dtype=float), slot=float(s["slot"]),
                          set=float(s["set"]), deltas=[float(x) for x in s["deltas"]])
        return out
