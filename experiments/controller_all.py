"""Planning with every fitted parameter, choosing every setting the model can see.

FullInfoController (experiments.controller_full) fits, draws and scores f, k, γ, BOUND and
T0, but it chooses among InfoController's settings. Redo prompts there need feedback on,
because a hidden miss cannot be offered back, so it showed feedback before 98% of start
decisions and never used the lever that measures γ. AllInfoController, here, removes both
limits:

- **Parameters.** f, k, γ, BOUND, T0 and λ, the share of BOUND kept on a redo prompt
  under a countdown (model/pressure.py, experiments.redo_pressure). All six are fitted by
  MAP with the closed-form likelihood, drawn from the Laplace posterior for rollouts, and
  scored. A countdown decision is read at bound λ · BOUND and its own deadline.
- **Settings.** InfoController's 84 scheduled-review settings, and redo prompts at each of
  the 6 targets in two places, mid-set with feedback shown or on the end-of-set screen with
  feedback hidden (controller.REDO_END), each with no countdown or one of COUNTDOWNS
  seconds: 84 + 6 · 2 · 4 = 132. Feedback, where redos are offered and whether and how
  long they are timed are all chosen by the score, never on a schedule.
- **Score.** The rise in log det of the Fisher information about all six parameters. A
  decision's outcome depends on (μ, b, T0) at its deadline, with μ = f·v(γ) − k·c and
  b = BOUND, or λ · BOUND under a countdown. Its information is Jᵀ I(μ, b, T0) J with J's
  rows (v, −c, f·∂v/∂γ, 0, 0, 0), (0, 0, 0, s, 0, BOUND·[countdown]) with s = λ under a
  countdown and 1 otherwise, and (0, 0, 0, 0, 1, 0). I is from fastlik at that deadline.
- The prior on f, k, γ, BOUND and T0, the 6 draws, the 25-tick rollouts, the safety floor,
  the plan every 25 start decisions and the re-fit every 15 decided rows are
  FullInfoController's. λ's prior is 0.7 ± 0.2.

The experiment. The 128 people and seeds of experiments.controller_full, each given a λ
drawn uniformly from 0.4 to 1.0 by a seeded generator of its own. Each plays the app's task
(question types with Elo ratings, skips on, cold-start cost 0.6) for 300 ticks under
AllInfoController. The other two arms are controller_full's saved runs of the same people
on the same seeds (InfoController as the app runs it, and FullInfoController): neither
offers a countdown, so λ never enters them. The simulated person sees the score at the end
of a hidden set, which the app does not show yet. α 0.05 for person, shadows and
controller; SIGMA 0.7, ACHIEVEMENT_SCALE 4, continuing bootstrap, T_DUR 7.0. At 100, 200
and 300 ticks this arm's data are fitted by maximum likelihood, all six parameters (λ is
flat for a person who never met a countdown), as controller_full fits its arms' five.

Claims, fixed before any run (2026-10-28), paired on person, at 300 ticks:
    A1  squared error in γ, all − current, is below zero beyond 2 SE
    A2  squared error in k, all − current, is not above zero beyond 2 SE
    A3  P(start next set), all − current, is not below zero beyond 2 SE
    A4  none: f, BOUND, T0 and λ errors (λ against redo_pressure's, which had 300 start
        decisions); the same against full; reward, time away, decisions, redo decisions;
        the share of start decisions after a hidden set, of redo decisions under each
        countdown, and of redos at the end of the set, by true γ and λ

A second arm, ds (added 2026-10-29, after the all arm's results were read):
DsInfoController is AllInfoController with the score on f, k and γ only (Ds-optimal). It
still fits, draws and rolls out all six parameters, but scores a setting by the rise in
log det of the Schur complement of the information about (f, k, γ), so measuring BOUND, T0
or λ earns nothing for its own sake. Same people, seeds and fits.

Claims, fixed before the ds run (2026-10-29), paired on person, at 300 ticks:
    D1  squared error in k, ds − all, is below zero beyond 2 SE
    D2  squared error in γ, ds − current, is below zero beyond 2 SE
    D3  P(start next set), ds − current, is not below zero beyond 2 SE
    D4  none: the A4 quantities for ds, and ds against all

    python -m experiments.controller_all --people 0-63 --tag server
    python -m experiments.controller_all --arms ds --tag server_ds
    python -m experiments.controller_all --replot
"""
import argparse
import random

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize

from temporal import fastlik
from temporal.controller import (SCHEDULED, TARGETS, Environment,
                                 apply, logdet, measured)
from temporal.model import accumulator as acc
from temporal.model.params import UserParams
from temporal.model.questions import Ratings, synthetic_type_diffs

from . import controller_full as full
from .common import Quiet, _design_args, design, out_dir, run_pool, save_conditions, se
from .controller_full import (_records_until)
from .gamma_profile import CACHE_CAP, GridShadow
from .misspecification import PersonConstants
from .recovery_lhc import G_FINE, NAMES, Person, span
from temporal import planning
from temporal.planning import (BOUNDS6, DRAW_HI6, DRAW_LO6, LAM_STEP, NAMES6,  # noqa: F401
                               PRIOR_MEAN6, PRIOR_SDS6, STEPS6, Decisions, History6, _deadlines,
                               info_table_at, marginal)

D = design("controller_all", people=full.N_PEOPLE, seed=full.SEED, lam_seed=20261033,
           lam_range=(0.4, 1.0), checkpoints=full.CHECKPOINTS, countdowns=(2.0, 3.0, 5.0))
OUT = out_dir(D.out)
N_PEOPLE = D.people
SEED = D.seed
CHECKPOINTS = D.checkpoints
N_TICKS = CHECKPOINTS[-1]
COUNTDOWNS = tuple(D.countdowns)


# Redo prompts mid-set (feedback shown) or at the end of the set (hidden), each untimed or
# under one of the countdowns.
REDO_ALL = tuple(Environment(t, 0.0, mid, False, True, not mid, c is not None,
                             c if c is not None else Environment.countdown)
                 for t in TARGETS for mid in (True, False) for c in (None, *COUNTDOWNS))
CANDIDATES_ALL = SCHEDULED + REDO_ALL


class AllInfoController(planning.AllInfoController):
    """temporal.planning.AllInfoController over this design's settings (its countdowns)."""

    def __init__(self, candidates=CANDIDATES_ALL, **kw):
        super().__init__(candidates=candidates, **kw)


def people():
    lam = np.random.default_rng(D.lam_seed).uniform(*D.lam_range, N_PEOPLE)
    return [dict(p, lam=float(x)) for p, x in zip(full.people(), lam)]




class DsInfoController(AllInfoController):
    """AllInfoController scored only on f, k and γ (Ds-optimal): BOUND, T0 and λ are still
    fitted, drawn and rolled out, but a setting earns nothing for measuring them."""

    INTEREST = (0, 1, 2)
    scored = "f, k and γ"

    def gain(self, base, add):
        return (logdet(marginal(base + add, self.INTEREST))
                - logdet(marginal(base, self.INTEREST)))


# ---------------------------------------------------------------- the experiment

class Person6(Person):
    """recovery_lhc.Person with countdown decisions read at λ · BOUND and their own
    deadline. θ = (f, k, γ, BOUND, T0, λ)."""

    def __init__(self, i, h, deadline):
        super().__init__(i, h=h)
        self.timed = ~np.isnan(deadline)
        self.t_dur = np.where(self.timed, deadline, acc.T_DUR)

    def nll(self, th):
        bound = th[3] * np.where(self.timed, th[5], 1.0)
        return fastlik.neg_log_likelihood(self.go, self.rt, self.mu(th), bound, th[4],
                                          t_dur=self.t_dur)

    def fit6(self):
        res = differential_evolution(self.nll, BOUNDS6, seed=self.i, tol=1e-8, maxiter=2000,
                                     polish=False)
        res = minimize(self.nll, res.x, method="L-BFGS-B", bounds=BOUNDS6)
        return res.x, float(res.fun)


def _fit_records(records, i):
    node = np.array([p.get("node") == "stage" for p in records], dtype=np.int8)
    go = np.array([-1 if p["GO"] is None else p["GO"] for p in records], dtype=np.int8)
    rt = np.array([np.nan if p["RT"] is None else p["RT"] for p in records])
    parts = np.array([[p["parts_by_g"][g] for g in G_FINE] for p in records])
    h = dict(node=node, go=go, rt=rt, cost=np.array([p["cost"] for p in records]),
             base=parts[:, :, 0], delta=parts[:, :, 1], g_grid=np.array(G_FINE),
             **{f"true_{n}": 0.0 for n in NAMES})
    return Person6(i, h, _deadlines(records)).fit6()


ARMS = {"all": AllInfoController, "ds": DsInfoController}


def _one(task, n_ticks=N_TICKS, checkpoints=CHECKPOINTS):
    arm, i = task
    truth = people()[i]
    seed = SEED + i
    acc.clear_caches()
    random.seed(seed)
    np.random.seed(seed)
    ctl = ARMS[arm](seed=seed)
    start = ctl.env
    ratings = Ratings()
    person = PersonConstants(acc.SIGMA, truth["bound"])
    sim = GridShadow(UserParams(f=truth["f"], k=truth["k"], g=truth["g"], t0=truth["t0"],
                                pressure=truth["lam"]),
                     G_FINE, reentry_cost=0.6, review_rate=start.review_rate,
                     review_mode=start.review_mode, target_p=start.target_p,
                     feedback=start.feedback, ratings=ratings, skips=True,
                     return_skipped=start.return_skipped, end_redos=start.end_redos,
                     redo_deadline=start.redo_deadline)
    st = sim.state
    st.type_diffs = np.array(synthetic_type_diffs(1.0), dtype=float)
    st.ability = 0.0
    st.in_session = True
    blocks = []
    with Quiet():
        with person():
            sim.run_episode()
        t_start = st.t
        mark = dict(reward=st.total_reward, away=st.away, starts=0, ticks=0)
        while st.t < t_start + n_ticks:
            with person():
                sim.tick()
            person.trim()
            if len(acc._SOLUTION_CACHE) > CACHE_CAP:
                acc.clear_caches()
            if ctl.due(st):
                ctl.plan(measured(st, ratings), sim.shadow)
                apply(sim, ctl.env)
            if st.t - t_start in checkpoints:
                n = st.t - t_start
                starts = st.initiation_passages[mark["starts"]:]
                blocks.append(dict(ticks=n, t=st.t, reward=st.total_reward - mark["reward"],
                                   away=(st.away - mark["away"]) / (n - mark["ticks"]),
                                   p_go=float(np.mean([p["chose"] == 1 for p in starts]))
                                   if starts else np.nan))
                mark = dict(reward=st.total_reward, away=st.away,
                            starts=len(st.initiation_passages), ticks=n)
        redos = st.first_passage
        row = dict(arm=arm, person=i, seed=seed, **{f"true_{n}": truth[n] for n in NAMES6},
                   reward=sum(b["reward"] for b in blocks), away=st.away / n_ticks,
                   decisions=len(st.initiation_passages), redos=len(redos),
                   end_redos=sum(bool(p.get("end")) for p in redos),
                   p_go=float(np.mean([p["chose"] == 1 for p in st.initiation_passages])),
                   feedback_share=float(np.mean([p["feedback"] for p in st.initiation_passages])),
                   redo_settings=float(np.mean([u.chosen.redo_prompts for u in ctl.log]))
                   if ctl.log else np.nan,
                   target=float(np.mean([u.chosen.target_p for u in ctl.log]))
                   if ctl.log else np.nan)
        for c in COUNTDOWNS:
            row[f"redos_{c:g}s"] = sum(p.get("deadline") == c for p in redos)
        for b in blocks:
            n = b["ticks"]
            recs = _records_until(st, b["t"])
            row.update({f"reward_{n}": b["reward"], f"away_{n}": b["away"], f"pgo_{n}": b["p_go"],
                        f"rows_{n}": len(recs)})
            est, nll = _fit_records(recs, i) if len(recs) >= 10 else (np.full(6, np.nan), np.nan)
            row.update({f"{name}_{n}": est[j] for j, name in enumerate(NAMES6)})
            row[f"nll_{n}"] = nll
    return row


def _sq(x, name, n=N_TICKS):
    return (x[f"{name}_{n}"] - x[f"true_{name}"]) ** 2


def summarize(df):
    saved = pd.concat([pd.read_csv(f) for f in sorted(full.OUT.glob("runs_*.csv"))],
                      ignore_index=True)
    arms = {"current": saved[saved.arm == "current"], "full": saved[saved.arm == "full"],
            **{a: df[df.arm == a] for a in ARMS if (df.arm == a).any()}}
    arms = {a: g.set_index("person").sort_index() for a, g in arms.items()}
    common = sorted(set.intersection(*(set(g.index) for g in arms.values())))
    arms = {a: g.loc[common] for a, g in arms.items()}
    cur, ful = arms["current"], arms["full"]
    new = [a for a in ARMS if a in arms]
    print(f"== every parameter, every setting: {len(common)} paired people, {N_TICKS} ticks ==")
    print(f"{'RMSE at 100 / 200 / 300':>24} " + "".join(f"{a:>24}" for a in arms))
    for name in NAMES6:
        cells = []
        for x in arms.values():
            cells.append(" / ".join(f"{np.sqrt(np.nanmean(_sq(x, name, n))):.3f}"
                                    if f"{name}_{n}" in x else "-" for n in CHECKPOINTS))
        print(f"{name:>24} " + "".join(f"{c:>24}" for c in cells))

    def claim(label, d, absent=False, below=True):
        m, e = d.mean(), se(d)
        ok = (m < 2 * e if below else m > -2 * e) if absent else m < -2 * e
        print(f"  {label}: {m:+.4f} ± {e:.4f} ({'holds' if ok else 'does not hold'})")
    print("\nclaims, paired at 300 ticks:")
    if "all" in arms:
        al = arms["all"]
        claim("A1 γ sq. error, all − current", (_sq(al, "g") - _sq(cur, "g")).dropna())
        claim("A2 k sq. error, all − current (not above)",
              (_sq(al, "k") - _sq(cur, "k")).dropna(), absent=True)
        claim("A3 P(start), all − current (not below)", (al.p_go - cur.p_go).dropna(),
              absent=True, below=False)
    if "ds" in arms and "all" in arms:
        ds = arms["ds"]
        claim("D1 k sq. error, ds − all", (_sq(ds, "k") - _sq(arms["all"], "k")).dropna())
        claim("D2 γ sq. error, ds − current", (_sq(ds, "g") - _sq(cur, "g")).dropna())
        claim("D3 P(start), ds − current (not below)", (ds.p_go - cur.p_go).dropna(),
              absent=True, below=False)

    pairs = [(arms[a], cur, f"{a} − current") for a in new] + \
            [(arms[a], ful, f"{a} − full") for a in new]
    if "ds" in arms and "all" in arms:
        pairs.append((arms["ds"], arms["all"], "ds − all"))
    print("\ndescriptive, paired differences in squared error at 300 ticks:")
    for x, y, label in pairs:
        cells = [f"{n} {(_sq(x, n) - _sq(y, n)).mean():+.4f} ± {se((_sq(x, n) - _sq(y, n)).dropna()):.4f}"
                 for n in NAMES]
        print(f"  {label:<14} " + "  ".join(cells))
    for a in new:
        x = arms[a]
        fitted = x[x["lam_300"].notna()]
        err = fitted["lam_300"] - fitted.true_lam
        timed = fitted[[f"redos_{c:g}s" for c in COUNTDOWNS]].sum(axis=1) >= 20
        print(f"  {a} λ, {len(fitted)} people fitted: RMSE {np.sqrt(np.mean(err ** 2)):.3f}, "
              f"bias {err.mean():+.3f} ± {se(err):.3f}, "
              f"r {np.corrcoef(fitted['lam_300'], fitted.true_lam)[0, 1]:.3f}; with 20 or more "
              f"timed redos ({timed.sum()}): RMSE {np.sqrt(np.mean(err[timed] ** 2)):.3f}, "
              f"r {np.corrcoef(fitted['lam_300'][timed], fitted.true_lam[timed])[0, 1]:.3f}")
    cols = ("reward", "away", "p_go", "decisions", "redos", "feedback_share", "redo_settings",
            "target")
    print(f"\n{'mean per person':>16} " + "".join(f"{a:>12}" for a in arms))
    for col in cols:
        print(f"{col:>16} " + "".join(f"{x[col].mean():12.3f}" for x in arms.values()))
    for x, y, label in pairs:
        cells = [f"{c} {(x[c] - y[c]).mean():+.3f} ± {se((x[c] - y[c]).dropna()):.3f}"
                 for c in ("reward", "away", "p_go", "decisions")]
        print(f"  {label}: " + ", ".join(cells))
    timed = [f"redos_{c:g}s" for c in COUNTDOWNS]
    for a in new:
        x = arms[a]
        print(f"\n{a} arm: redos per person {x.redos.mean():.0f}, at the end of the set "
              f"{x.end_redos.mean():.0f}, under a countdown of "
              + ", ".join(f"{c:g} s {x[t].mean():.0f}" for c, t in zip(COUNTDOWNS, timed)))
        print(f"by true γ: feedback shown before a start (current / {a}), end-of-set redos")
        for b, idx in x.groupby(pd.cut(x.true_g, [0.6, 0.7, 0.8, 0.9, 0.97],
                                       include_lowest=True), observed=True).groups.items():
            print(f"  γ {b}: {cur.loc[idx, 'feedback_share'].mean():.2f} / "
                  f"{x.loc[idx, 'feedback_share'].mean():.2f}, {x.loc[idx, 'end_redos'].mean():.0f} "
                  f"({len(idx)} people)")
        print("by true λ: redos under a countdown (" + ", ".join(f"{c:g} s" for c in COUNTDOWNS)
              + ")")
        for b, g in x.groupby(pd.cut(x.true_lam, [0.4, 0.55, 0.7, 0.85, 1.0],
                                     include_lowest=True), observed=True):
            print(f"  λ {b}: " + ", ".join(f"{g[t].mean():.0f}" for t in timed)
                  + f" ({len(g)} people)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--replot", action="store_true", help="merge and summarize the saved results")
    p.add_argument("--people", type=span, default=list(range(N_PEOPLE)), help="for example 0-63")
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--tag", default="local", help="names this machine's file, runs_<tag>.csv")
    _design_args(p)
    a = p.parse_args()
    if not a.replot:
        save_conditions(D)
        tasks = [(arm, i) for arm in a.arms.split(",") for i in a.people]
        run_pool(_one, tasks, OUT / f"runs_{a.tag}.csv", fresh=True,
                 label=lambda r: f"{r['arm']} person {r['person']}")
    files = sorted(OUT.glob("runs_*.csv"))
    summarize(pd.concat([pd.read_csv(f) for f in files], ignore_index=True))
